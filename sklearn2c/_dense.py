"""Emitters for linear models and multilayer perceptrons.

Float mode computes in ``float`` (``SKLEARN2C_REAL`` for linear models), so labels
equal scikit-learn's except within rounding distance of a decision boundary; see
``sklearn2c.parity.linear_rounding_bound``. Scalers in front of the model are
folded into the first layer, which costs nothing at run time.

Fixed-point mode stores int16/int8 weights with one power-of-two scale per layer
and accumulates in int32. Scales are chosen so that no accumulator can overflow
for any input.
"""

from __future__ import annotations

import numpy as np

from .codegen import ModelSpec, c_array, c_double, c_float
from .errors import UnsupportedModelError

UNROLL_MAX_TERMS = 256  # linear models up to this many coefficients are emitted as straight-line code


def layers_of(spec: ModelSpec, model, pre):
    """``[(W, b)]`` with ``W`` of shape (n_out, n_in) in float64, scalers folded into the first layer."""
    if spec.family == "linear":
        coef = np.atleast_2d(np.asarray(model.coef_, dtype=np.float64))
        intercept = np.atleast_1d(np.asarray(model.intercept_, dtype=np.float64))
        if intercept.size == 1 and coef.shape[0] > 1:
            intercept = np.repeat(intercept, coef.shape[0])
        layers = [(coef, intercept)]
    else:
        layers = [(np.asarray(w, dtype=np.float64).T, np.asarray(b, dtype=np.float64))
                  for w, b in zip(model.coefs_, model.intercepts_)]
    if pre:
        a, c = pre.affine()
        w, b = layers[0]
        layers[0] = (w * a, b + w @ c)
    for w, b in layers:
        if not (np.all(np.isfinite(w)) and np.all(np.isfinite(b))):
            raise UnsupportedModelError(f"{spec.name} has non-finite parameters")
    return layers


_ACTIVATION = {
    "relu": "(acc > 0.0f) ? acc : 0.0f",
    "tanh": "tanhf(acc)",
    "logistic": "1.0f / (1.0f + expf(-acc))",
    "identity": "acc",
}


def _decide(spec: ModelSpec, p: str, q: str, arg: str, x: str, n_out: int, typ: str, zero: str, fill: str) -> str:
    """predict_index / predict on top of ``fill`` which computes ``s[n_out]``."""
    P = p.upper()
    if not spec.is_classifier:
        return ""
    if n_out == 1:
        return f"""
/* binary: class index 1 when the score is positive */
int32_t {p}_predict_index{q}({arg}) {{
    {typ} s[1];
{fill}
    return (s[0] > {zero}) ? 1 : 0;
}}
"""
    return f"""
/* multiclass: first argmax of the scores */
int32_t {p}_predict_index{q}({arg}) {{
    {typ} s[{P}_N_SCORES];
{fill}
    int32_t best = 0;
    for (int32_t c = 1; c < {P}_N_SCORES; c++) {{
        if (s[c] > s[best]) {{
            best = c;
        }}
    }}
    return best;
}}
"""


_UNROLL = """
/* With a hardware FPU the loop counter costs as much as the multiply-add, so the dot
 * product is unrolled by 16 there. Define SKLEARN2C_UNROLL as 0 or 1 to choose. */
#ifndef SKLEARN2C_UNROLL
#if defined(__ARM_FP) || defined(__SSE2__)
#define SKLEARN2C_UNROLL 1
#else
#define SKLEARN2C_UNROLL 0
#endif
#endif

"""


def _emit_linear(spec: ModelSpec, layers, p: str) -> str:
    P = p.upper()
    (w, b), = layers
    n_out, n_in = w.shape
    out = [f"#define {P}_N_SCORES {n_out}\n"]
    R = "(SKLEARN2C_REAL)"
    if w.size <= UNROLL_MAX_TERMS:
        rows = []
        for r in range(n_out):
            terms = [f"{R}{c_double(b[r])}"] + [f"{R}{c_double(v)} * x[{i}]" for i, v in enumerate(w[r]) if v != 0.0]
            rows.append(f"    scores[{r}] = " + "\n        + ".join(terms) + ";")
        body = "\n".join(rows)
        out.append(f"""
/* scores[r] = intercept[r] + sum_i coef[r][i] * x[i]  (sklearn's decision_function) */
void {p}_decision_function(const float *x, SKLEARN2C_REAL *scores) {{
{body}
}}
""")
    else:
        out.append(_UNROLL)
        steps = "\n".join(f"            z += w[{i}] * (SKLEARN2C_REAL)in[{i}];" for i in range(16))
        out.append(c_array("SKLEARN2C_REAL", f"{P}_INTERCEPT", [c_double(v) for v in b], 4))
        out.append(c_array("SKLEARN2C_REAL", f"{P}_COEF", [c_double(v) for v in w.ravel()], 4))
        out.append(f"""
/* scores[r] = intercept[r] + sum_i coef[r][i] * x[i]  (sklearn's decision_function) */
void {p}_decision_function(const float *x, SKLEARN2C_REAL *scores) {{
    const SKLEARN2C_REAL *w = {P}_COEF;
    for (uint32_t r = 0u; r < {P}_N_SCORES; r++) {{
        const float *in = x;
        SKLEARN2C_REAL z = {P}_INTERCEPT[r];
        uint32_t n = {P}_N_FEATURES;
#if SKLEARN2C_UNROLL
        for (; n >= 16u; n -= 16u) {{ /* same order of additions as the plain loop */
{steps}
            w += 16;
            in += 16;
        }}
#endif
        for (; n > 0u; n--) {{
            z += *w * (SKLEARN2C_REAL)*in;
            w++;
            in++;
        }}
        scores[r] = z;
    }}
}}
""")
    if not spec.is_classifier:
        out.append(f"""
SKLEARN2C_REAL {p}_predict(const float *x) {{
    SKLEARN2C_REAL z;
    {p}_decision_function(x, &z);
    return z;
}}
""")
    out.append(_decide(spec, p, "", "const float *x", "x", n_out, "SKLEARN2C_REAL", "0",
                       f"    {p}_decision_function(x, s);"))
    return "".join(out)


def _emit_mlp(spec: ModelSpec, model, layers, p: str) -> str:
    P = p.upper()
    act = model.activation
    n_out = layers[-1][0].shape[0]
    width = max((w.shape[0] for w, _ in layers[:-1]), default=1)
    out = ["#include <math.h>\n\n"] if act in ("tanh", "logistic") else []
    out.append(f"#define {P}_N_SCORES {n_out}\n\n")
    for l, (w, b) in enumerate(layers):
        out.append(f"/* layer {l}: {w.shape[1]} -> {w.shape[0]}, one row per neuron: bias, then weights */\n")
        out.append(c_array("float", f"{P}_W{l}", [c_float(v) for v in np.c_[b, w].ravel()]))
    out.append(f"""
static void {p}_dense(const float *w, const float *in, uint32_t n_in, float *out, uint32_t n_out, int32_t hidden) {{
    uint32_t k = 0u;
    for (uint32_t j = 0u; j < n_out; j++) {{
        float acc = w[k];
        k++;
        for (uint32_t i = 0u; i < n_in; i++) {{
            acc += w[k] * in[i];
            k++;
        }}
        if (hidden != 0) {{
            acc = {_ACTIVATION[act]};
        }}
        out[j] = acc;
    }}
}}

/* scores before the output activation ({model.out_activation_}), which does not change the argmax */
void {p}_decision_function(const float *x, float *scores) {{
""")
    bufs = ["a", "b"]
    n_hidden = len(layers) - 1
    for name in bufs[: min(n_hidden, 2)]:
        out.append(f"    float {name}[{width}];\n")
    src = "x"
    for l, (w, _) in enumerate(layers):
        last = l == n_hidden
        dst = "scores" if last else bufs[l % 2]
        out.append(f"    {p}_dense({P}_W{l}, {src}, {w.shape[1]}u, {dst}, {w.shape[0]}u, {0 if last else 1});\n")
        src = dst
    out.append("}\n")
    if not spec.is_classifier:
        out.append(f"""
SKLEARN2C_REAL {p}_predict(const float *x) {{
    float z;
    {p}_decision_function(x, &z);
    return (SKLEARN2C_REAL)z;
}}
""")
    out.append(_decide(spec, p, "", "const float *x", "x", n_out, "float", "0.0f",
                       f"    {p}_decision_function(x, s);"))
    return "".join(out)


def _quantize_layer(w, b, in_max: int, qmax: int):
    """Integer weights, biases and the exponent m with ``real = acc * 2^-m``."""
    reach = (np.abs(w).sum(axis=1) * in_max + np.abs(b)).max()
    peak = np.abs(w).max()
    limits = [qmax / peak if peak > 0 else np.inf, (2**31 - 1) / reach if reach > 0 else np.inf]
    m = int(np.floor(np.log2(min(limits)))) if np.isfinite(min(limits)) else 0
    while True:
        wq, bq = np.rint(w * 2.0**m).astype(np.int64), np.rint(b * 2.0**m).astype(np.int64)
        if np.abs(wq).max(initial=0) <= qmax and (np.abs(wq).sum(axis=1) * in_max + np.abs(bq)).max() <= 2**31 - 1:
            return wq, bq, m
        m -= 1


def _emit_quantized(spec: ModelSpec, model, layers, p: str, quant) -> str:
    P = p.upper()
    if spec.family == "mlp" and len(layers) > 1 and model.activation != "relu":
        raise UnsupportedModelError(
            f"fixed-point output supports MLP hidden activation 'relu' only, not {model.activation!r}.")
    alpha, beta = quant.dequant()
    w0, b0 = layers[0]
    layers = [(w0 * alpha, b0 + w0 @ beta)] + layers[1:]
    wt = quant.ctype
    n_out = layers[-1][0].shape[0]
    width = max(w.shape[0] for w, _ in layers)
    out = [f"#define {P}_N_SCORES {n_out}\n\n"]
    calls = []
    in_scale, in_max, src = 1.0, quant.half, "xq"
    # activations on the quantized calibration data, to size the hidden layers
    real = quant.quantize(quant.X).astype(np.float64)
    for l, (w, b) in enumerate(layers):
        last = l == len(layers) - 1
        wq, bq, m = _quantize_layer(w * in_scale, b, in_max, quant.qmax)
        out.append(f"/* layer {l}: {w.shape[1]} -> {w.shape[0]}, weights and biases in steps of 2^{-m} */\n")
        out.append(c_array(wt, f"{P}_W{l}", [str(v) for v in wq.ravel()], 12))
        out.append(c_array("int32_t", f"{P}_B{l}", [str(v) for v in bq], 8))
        calls.append(f"    {p}_dense_q({P}_W{l}, {P}_B{l}, {src}, {w.shape[1]}u, acc, {w.shape[0]}u);")
        real = real @ (w * in_scale).T + b
        if last:
            out_step = 2.0**-m
            break
        real = np.maximum(real, 0.0)
        peak = float(real.max())
        shift = max(0, int(np.ceil(np.log2(peak * 2.0**m / quant.qmax)))) if peak > 0 else 0
        calls.append(f"""    for (uint32_t j = 0u; j < {w.shape[0]}u; j++) {{ /* relu, rescale to steps of 2^{shift - m}, saturate */
        int32_t v = (acc[j] > 0) ? (int32_t)((uint32_t)acc[j] >> {shift}u) : 0;
        h[j] = ({wt})((v > {quant.qmax}) ? {quant.qmax} : v);
    }}""")
        in_scale, in_max, src = 2.0 ** (shift - m), quant.qmax, "h"
        real = np.minimum(np.floor(real / in_scale), quant.qmax)
    hidden = f"    {wt} h[{max(w.shape[0] for w, _ in layers[:-1])}];\n" if len(layers) > 1 else ""
    body = "\n".join(calls)
    out.append(f"""
static void {p}_dense_q(const {wt} *w, const int32_t *b, const {wt} *in, uint32_t n_in, int32_t *acc, uint32_t n_out) {{
    uint32_t k = 0u;
    for (uint32_t j = 0u; j < n_out; j++) {{
        int32_t sum = b[j];
        for (uint32_t i = 0u; i < n_in; i++) {{
            sum += (int32_t)w[k] * (int32_t)in[i];
            k++;
        }}
        acc[j] = sum;
    }}
}}

/* integer scores in steps of {out_step:.6g}; acc needs room for {width} values */
static void {p}_scores_q(const {wt} *xq, int32_t *acc) {{
{hidden}{body}
}}
""")
    fill = f"    int32_t acc[{width}];\n    {p}_scores_q(xq, acc);"
    arg = f"const {wt} *xq"
    if not spec.is_classifier:
        out.append(f"""
SKLEARN2C_REAL {p}_predict_q({arg}) {{
{fill}
    return (SKLEARN2C_REAL)acc[0] * (SKLEARN2C_REAL){c_double(out_step)};
}}
""")
    elif n_out == 1:
        out.append(f"""
/* binary: class index 1 when the score is positive */
int32_t {p}_predict_index_q({arg}) {{
{fill}
    return (acc[0] > 0) ? 1 : 0;
}}
""")
    else:
        out.append(f"""
/* multiclass: first argmax of the scores */
int32_t {p}_predict_index_q({arg}) {{
{fill}
    int32_t best = 0;
    for (int32_t c = 1; c < {P}_N_SCORES; c++) {{
        if (acc[c] > acc[best]) {{
            best = c;
        }}
    }}
    return best;
}}
""")
    return "".join(out)


def emit(spec: ModelSpec, model, p: str, pre, quant) -> str:
    layers = layers_of(spec, model, pre)
    if quant is not None:
        return _emit_quantized(spec, model, layers, p, quant)
    if spec.family == "linear":
        return _emit_linear(spec, layers, p)
    return _emit_mlp(spec, model, layers, p)
