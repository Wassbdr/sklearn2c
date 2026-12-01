"""C code generation for fitted scikit-learn estimators.

Every generated file exposes the same contract (``<prefix>`` defaults to ``model``)::

    #define MODEL_N_FEATURES n
    /* classifiers */
    int32_t model_predict_index(const float *x);  /* index into classes_  */
    int32_t model_predict(const float *x);        /* classes_[index]      */
    /* regressors */
    SKLEARN2C_REAL model_predict(const float *x); /* float unless -DSKLEARN2C_REAL=double */

With ``quantize="int16"`` or ``"int8"`` the file also exposes ``model_quantize`` and
``model_predict_q`` which work on integer features (see :mod:`sklearn2c._quant`).

Inputs are ``float`` because scikit-learn's tree models cast inputs to float32
before predicting. A split ``x <= threshold`` is emitted as an integer compare
of the IEEE-754 bit pattern of ``x`` against the largest float32 that is
``<=`` the float64 threshold, which is bit-identical to scikit-learn's
``(double)x <= threshold`` for every finite float input.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import numpy as np
from sklearn.utils.validation import check_is_fitted

from .errors import UnsupportedLabelError, UnsupportedModelError

INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1

# estimator class name -> (family, is_classifier)
SUPPORTED_MODELS = {
    "DecisionTreeClassifier": ("tree", True),
    "DecisionTreeRegressor": ("tree", False),
    "ExtraTreeClassifier": ("tree", True),
    "ExtraTreeRegressor": ("tree", False),
    "RandomForestClassifier": ("forest", True),
    "RandomForestRegressor": ("forest", False),
    "ExtraTreesClassifier": ("forest", True),
    "ExtraTreesRegressor": ("forest", False),
    "GradientBoostingClassifier": ("boosting", True),
    "GradientBoostingRegressor": ("boosting", False),
    "HistGradientBoostingClassifier": ("boosting", True),
    "HistGradientBoostingRegressor": ("boosting", False),
    "LinearRegression": ("linear", False),
    "Ridge": ("linear", False),
    "Lasso": ("linear", False),
    "ElasticNet": ("linear", False),
    "LogisticRegression": ("linear", True),
    "RidgeClassifier": ("linear", True),
    "LinearSVC": ("linear", True),
    "MLPClassifier": ("mlp", True),
    "MLPRegressor": ("mlp", False),
}

# transformers accepted in front of a supported estimator inside a Pipeline
SUPPORTED_TRANSFORMERS = ("StandardScaler", "MinMaxScaler")

QUANTIZE_BITS = {"int16": 16, "int8": 8}

_HINTS = {
    "SVC": "kernel SVMs are not supported; LinearSVC is.",
    "NuSVC": "kernel SVMs are not supported; LinearSVC is.",
    "SGDClassifier": "export an equivalent LogisticRegression or LinearSVC.",
    "XGBClassifier": "only scikit-learn estimators are supported; HistGradientBoostingClassifier is.",
    "LGBMClassifier": "only scikit-learn estimators are supported; HistGradientBoostingClassifier is.",
}


@dataclass
class ModelSpec:
    """What sklearn2c learned about a model before generating code."""

    name: str
    family: str
    is_classifier: bool
    n_features: int
    classes: list[int] = field(default_factory=list)
    transformers: list[str] = field(default_factory=list)

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    @property
    def description(self) -> str:
        return " -> ".join([*self.transformers, self.name])


def _int_labels(model) -> list[int]:
    classes = np.asarray(model.classes_)
    name = type(model).__name__
    preview = ", ".join(repr(c.item() if hasattr(c, "item") else c) for c in classes[:4])
    if len(classes) > 4:
        preview += ", ..."
    hint = (
        "sklearn2c returns labels as C int32_t. Encode the target with "
        "sklearn.preprocessing.LabelEncoder (y = le.fit_transform(y)) before fitting, "
        "and keep le.classes_ on the host to decode the integer the C code returns."
    )
    if classes.dtype.kind == "b":
        return [int(c) for c in classes]
    if classes.dtype.kind in "iu":
        values = [int(c) for c in classes]
    elif classes.dtype.kind == "f" and np.all(np.isfinite(classes)) and np.all(classes == np.round(classes)):
        values = [int(c) for c in classes]
    else:
        raise UnsupportedLabelError(
            f"{name}.classes_ = [{preview}] (dtype {classes.dtype}) is not integer-valued. {hint}"
        )
    bad = [v for v in values if not INT32_MIN <= v <= INT32_MAX]
    if bad:
        raise UnsupportedLabelError(f"{name}.classes_ contains {bad[0]}, outside the int32_t range. {hint}")
    return values


def _unsupported(name: str, extra: str = "") -> UnsupportedModelError:
    supported = ", ".join(sorted(SUPPORTED_MODELS))
    hint = extra or _HINTS.get(name, "")
    return UnsupportedModelError(
        f"{name} is not supported by sklearn2c. {hint + ' ' if hint else ''}"
        f"Supported estimators: {supported}; optionally behind "
        f"{' / '.join(SUPPORTED_TRANSFORMERS)} steps in a Pipeline."
    )


def split_pipeline(model):
    """Return ``(transformers, final_estimator)``; ``transformers`` is empty for a bare estimator."""
    if type(model).__name__ != "Pipeline":
        return [], model
    check_is_fitted(model)
    steps = [est for _, est in model.steps if est is not None and est != "passthrough"]
    if not steps:
        raise _unsupported("Pipeline", "the pipeline has no estimator.")
    for tr in steps[:-1]:
        tname = type(tr).__name__
        if tname not in SUPPORTED_TRANSFORMERS:
            raise _unsupported(f"Pipeline step {tname}")
    if type(steps[-1]).__name__ in SUPPORTED_TRANSFORMERS:
        raise _unsupported("Pipeline", "the last step must be an estimator, not a transformer.")
    return steps[:-1], steps[-1]


def _check_family(name: str, family: str, is_clf: bool, model) -> None:
    if family in ("tree", "forest") and getattr(model, "n_outputs_", 1) != 1:
        raise UnsupportedModelError(f"{name} with n_outputs_={model.n_outputs_} (multi-output) is not supported.")
    if family == "linear" and not is_clf and np.ndim(model.coef_) != 1:
        if np.shape(model.coef_)[0] != 1:
            raise UnsupportedModelError(f"{name} with a 2-D target (multi-output regression) is not supported.")
    if family == "tree" and model.tree_.max_depth > 256:
        raise UnsupportedModelError(f"{name} has depth {model.tree_.max_depth}; sklearn2c limits trees to depth 256.")
    if family == "boosting" and name.startswith("Hist"):
        if getattr(model, "_preprocessor", None) is not None or bool(np.any(getattr(model, "is_categorical_", None))):
            raise UnsupportedModelError(f"{name} with categorical features is not supported.")
        if not is_clf and getattr(model, "loss", "squared_error") in ("poisson", "gamma"):
            raise UnsupportedModelError(f"{name} with loss={model.loss!r} (log link) is not supported.")
    if family == "boosting" and not name.startswith("Hist"):
        init = model.init_
        if not (isinstance(init, str) or type(init).__name__ in ("DummyClassifier", "DummyRegressor")):
            raise UnsupportedModelError(f"{name} with a custom init estimator ({type(init).__name__}) is not supported.")
    if family == "mlp":
        if model.n_outputs_ != 1 and not (is_clf and model.out_activation_ == "softmax"):
            raise UnsupportedModelError(f"{name} with {model.n_outputs_} outputs (multi-output or multi-label) "
                                        "is not supported.")
        if not is_clf and model.out_activation_ != "identity":
            raise UnsupportedModelError(f"{name} with output activation {model.out_activation_!r} is not supported.")


def inspect_model(model) -> ModelSpec:
    """Validate ``model`` and describe it, or raise a clear error."""
    transformers, final = split_pipeline(model)
    name = type(final).__name__
    if name not in SUPPORTED_MODELS:
        raise _unsupported(name)
    check_is_fitted(final)
    family, is_clf = SUPPORTED_MODELS[name]
    n_features = int(final.n_features_in_)
    _check_family(name, family, is_clf, final)
    classes = _int_labels(final) if is_clf else []
    if is_clf and len(classes) < 2:
        raise UnsupportedModelError(f"{name} was fitted on a single class; nothing to predict.")
    return ModelSpec(name=name, family=family, is_classifier=is_clf, n_features=n_features, classes=classes,
                     transformers=[type(t).__name__ for t in transformers])


def float32_at_or_below(t):
    """Largest float32 ``f`` with ``f <= t``: for float32 x, ``x <= f`` iff ``x <= t``."""
    with np.errstate(over="ignore"):
        f = np.asarray(t, dtype=np.float64).astype(np.float32)
    over = f.astype(np.float64) > t
    f = np.where(over, np.nextafter(f, np.float32(-np.inf), dtype=np.float32), f).astype(np.float32)
    return f if f.ndim else f[()]


def c_float(v) -> str:
    """Shortest decimal literal that a C compiler parses back to the same float32."""
    f = np.float32(v)
    if not np.isfinite(f):
        raise UnsupportedModelError(f"non-finite parameter {v!r} cannot be emitted as C")
    s = np.format_float_scientific(f, unique=True, trim="-") if (f != 0 and not 1e-4 <= abs(f) < 1e7) \
        else np.format_float_positional(f, unique=True, trim="0")
    return s + "f"


def c_double(v) -> str:
    """Shortest decimal literal that round-trips the float64 value exactly."""
    v = float(v)
    if not np.isfinite(v):
        raise UnsupportedModelError(f"non-finite parameter {v!r} cannot be emitted as C")
    s = repr(v)
    return s if any(ch in s for ch in ".e") else s + ".0"


def uint_type(max_value: int) -> str:
    return "uint8_t" if max_value <= 0xFF else "uint16_t" if max_value <= 0xFFFF else "uint32_t"


def c_array(ctype: str, name: str, values: list[str], per_line: int = 8) -> str:
    rows = [", ".join(values[i : i + per_line]) for i in range(0, len(values), per_line)]
    body = ",\n    ".join(rows)
    return f"static const {ctype} {name}[{len(values)}] = {{\n    {body}\n}};\n"


_PRELUDE = """\
#include <stdint.h>

#ifndef SKLEARN2C_REAL
#define SKLEARN2C_REAL float /* output type of regressors, accumulator of linear models */
#endif
"""


def _emit_main(spec: ModelSpec, p: str) -> str:
    P = p.upper()
    fmt, cast = ('"%ld\\n"', "(long)") if spec.is_classifier else ('"%.9g\\n"', "(double)")
    return f"""
#ifndef SKLEARN2C_NO_MAIN
#include <stdio.h>
#include <stdlib.h>

/* usage: ./model f0 f1 ... f{spec.n_features - 1}   -> prints the prediction */
int main(int argc, char **argv) {{
    float x[{P}_N_FEATURES];
    if (argc != {P}_N_FEATURES + 1) {{
        fprintf(stderr, "usage: %s <%d features>\\n", argv[0], {P}_N_FEATURES);
        return 2;
    }}
    for (int i = 0; i < {P}_N_FEATURES; i++) x[i] = strtof(argv[i + 1], NULL);
    printf({fmt}, {cast}{p}_predict(x));
    return 0;
}}
#endif
"""


class Preprocess:
    """The fitted scalers in front of the estimator, as one per-feature monotone map."""

    def __init__(self, transformers, n_features: int):
        self.transformers = transformers
        self.n_features = n_features

    def __bool__(self) -> bool:
        return bool(self.transformers)

    def transform(self, X):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for tr in self.transformers:
                X = tr.transform(X)
        return X

    def affine(self):
        """``(a, c)`` with ``transform(x) = a * x + c`` per feature, in float64."""
        for tr in self.transformers:
            if getattr(tr, "clip", False):
                raise UnsupportedModelError(
                    "MinMaxScaler(clip=True) is not affine; it is supported in front of tree models only.")
        zero = np.asarray(self.transform(np.zeros((1, self.n_features))), dtype=np.float64)[0]
        one = np.asarray(self.transform(np.ones((1, self.n_features))), dtype=np.float64)[0]
        return one - zero, zero


def transpile(model, prefix: str = "model", with_main: bool = False, *, quantize: str | None = None,
              calibration=None, vote: str = "exact") -> str:
    """Return C99 source implementing ``model.predict`` for one sample.

    ``quantize`` is ``None`` (float inputs, parity with scikit-learn), ``"int16"`` or
    ``"int8"`` (integer features and parameters; needs ``calibration``, an array of
    representative inputs, and trades accuracy for size and speed).

    Raises :class:`UnsupportedModelError` or :class:`UnsupportedLabelError`
    instead of emitting code that would disagree with scikit-learn.
    """
    from . import __version__, _dense, _quant, _trees

    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", prefix):
        raise ValueError(f"prefix {prefix!r} is not a valid C identifier")
    if vote not in ("exact", "majority"):
        raise ValueError(f"vote must be 'exact' or 'majority', got {vote!r}")
    if quantize is not None and quantize not in QUANTIZE_BITS:
        raise ValueError(f"quantize must be None, 'int16' or 'int8', got {quantize!r}")
    spec = inspect_model(model)
    transformers, final = split_pipeline(model)
    pre = Preprocess(transformers, spec.n_features)
    quant = None
    if quantize is not None:
        if calibration is None:
            raise ValueError("quantize needs calibration data: transpile(model, quantize='int16', calibration=X_train)")
        quant = _quant.Quantizer(calibration, QUANTIZE_BITS[quantize], spec.n_features)
    p, P = prefix, prefix.upper()

    kind = f"{spec.n_classes}-class classifier" if spec.is_classifier else "regressor"
    mode = "float inputs" if quant is None else f"{quantize} fixed point"
    what = (f"{p}_predict(x) returns what {spec.name}.predict() returns for x." if quant is None else
            f"{p}_predict(x) approximates {spec.name}.predict(); measure the loss on your data.")
    head = [
        f"/* Generated by sklearn2c {__version__} from {spec.description}\n"
        f" * ({kind}, {spec.n_features} features, {mode}).\n"
        f" * {what} Do not edit. */\n",
        _PRELUDE,
        f"\n#define {P}_N_FEATURES {spec.n_features}\n",
    ]
    if spec.is_classifier:
        head.append(f"#define {P}_N_CLASSES {spec.n_classes}\n")
        if spec.classes == list(range(spec.n_classes)):
            head.append(f"/* class labels are 0..{spec.n_classes - 1}: label == class index */\n")
        else:
            head.append(c_array("int32_t", f"{P}_CLASSES", [str(c) for c in spec.classes], 16))
    head.append("\n")
    if quant is not None:
        head.append(quant.emit(p))

    if spec.family in ("tree", "forest", "boosting"):
        if vote == "majority" and not (spec.family == "forest" and spec.is_classifier):
            raise ValueError("vote='majority' applies to RandomForestClassifier and ExtraTreesClassifier only")
        body = _trees.emit(spec, final, p, pre, quant, vote)
    else:
        body = _dense.emit(spec, final, p, pre, quant)

    q = "_q" if quant is not None else ""
    arg = "const float *x" if quant is None else f"const {quant.ctype} *xq"
    if spec.is_classifier:
        # one inlined core shared by both entry points, so neither pays for a call
        sig = f"int32_t {p}_predict_index{q}({arg})"
        if sig not in body:  # pragma: no cover - emitter invariant
            raise AssertionError("emitter did not define predict_index")
        body = body.replace(sig, f"static inline int32_t {p}_index{q}({arg})")
        v = "x" if quant is None else "xq"
        identity = spec.classes == list(range(spec.n_classes))
        label = f"{p}_index{q}({v})" if identity else f"{P}_CLASSES[{p}_index{q}({v})]"
        exact = f", exactly what {spec.name}.predict() returns" if quant is None else ""
        note = " (the labels are 0..n-1, so label == index)" if identity else ""
        body += f"""
/* class index, 0..{P}_N_CLASSES-1 */
int32_t {p}_predict_index{q}({arg}) {{
    return {p}_index{q}({v});
}}

/* label = classes_[index]{exact}{note} */
int32_t {p}_predict{q}({arg}) {{
    return {label};
}}
"""
    if quant is not None:
        ret = "int32_t" if spec.is_classifier else "SKLEARN2C_REAL"
        body += f"""
/* float front end: quantize, then predict */
{ret} {p}_predict(const float *x) {{
    {quant.ctype} xq[{P}_N_FEATURES];
    {p}_quantize(x, xq);
    return {p}_predict_q(xq);
}}
"""
    src = "".join(head) + body
    if with_main:
        src += _emit_main(spec, p)
    return src


def emit_selftest(model, X=None, *, prefix: str = "model", n_samples: int = 5, seed: int = 0,
                  vote: str = "exact") -> str:
    """Return a standalone C99 test file checking ``<prefix>_predict`` on ``n_samples`` inputs."""
    from . import __version__
    from ._trees import majority_vote_predict
    from .parity import probe_inputs, regression_tolerance

    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", prefix):
        raise ValueError(f"prefix {prefix!r} is not a valid C identifier")
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    spec = inspect_model(model)
    if vote == "majority" and not (spec.family == "forest" and spec.is_classifier):
        raise ValueError("vote='majority' applies to RandomForestClassifier and ExtraTreesClassifier only")
    if X is None:
        X_arr = probe_inputs(model, n_random=max(16, n_samples), seed=seed)
    else:
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim != 2 or X_arr.shape[1] != spec.n_features:
            raise ValueError(f"X must have shape (N, {spec.n_features})")
    X_arr = X_arr[np.isfinite(X_arr).all(axis=1)][:n_samples]
    if len(X_arr) == 0:
        raise ValueError("no finite input rows available for --selftest")
    k = len(X_arr)
    rows_c = ",\n        ".join(
        "{" + ", ".join(c_float(v) for v in row) + "}" for row in X_arr
    )
    if spec.is_classifier:
        exp = majority_vote_predict(model, X_arr) if vote == "majority" else model.predict(X_arr)
        exp_c = ", ".join(str(int(v)) for v in exp)
        return (
            f"/* Generated by sklearn2c {__version__} --selftest ({spec.description}). */\n"
            f"#include <stdint.h>\n"
            f"#include <stdio.h>\n\n"
            f"extern int32_t {prefix}_predict(const float *x);\n\n"
            f"int main(void) {{\n"
            f"    const float xs[{k}][{spec.n_features}] = {{\n"
            f"        {rows_c}\n"
            f"    }};\n"
            f"    const int32_t expected[{k}] = {{{exp_c}}};\n"
            f"    for (int i = 0; i < {k}; ++i) {{\n"
            f"        int32_t got = {prefix}_predict(xs[i]);\n"
            f"        if (got != expected[i]) {{\n"
            f'            printf("FAIL row %d: got %ld expected %ld\\n", i, (long)got, (long)expected[i]);\n'
            f"            return 1;\n"
            f"        }}\n"
            f"    }}\n"
            f'    printf("PASS {k}/{k}\\n");\n'
            f"    return 0;\n"
            f"}}\n"
        )
    exp = np.asarray(model.predict(X_arr), dtype=np.float64).ravel()
    tol = regression_tolerance(model, X_arr, exp)
    exp_c = ", ".join(c_float(v) for v in exp)
    tol_c = ", ".join(c_float(v) for v in tol)
    return (
        f"/* Generated by sklearn2c {__version__} --selftest ({spec.description}). */\n"
        f"#include <stdint.h>\n"
        f"#include <stdio.h>\n\n"
        f"#ifndef SKLEARN2C_REAL\n"
        f"#define SKLEARN2C_REAL float\n"
        f"#endif\n"
        f"extern SKLEARN2C_REAL {prefix}_predict(const float *x);\n\n"
        f"int main(void) {{\n"
        f"    const float xs[{k}][{spec.n_features}] = {{\n"
        f"        {rows_c}\n"
        f"    }};\n"
        f"    const float expected[{k}] = {{{exp_c}}};\n"
        f"    const float tol[{k}] = {{{tol_c}}};\n"
        f"    for (int i = 0; i < {k}; ++i) {{\n"
        f"        float got = (float){prefix}_predict(xs[i]);\n"
        f"        float err = got - expected[i];\n"
        f"        if (err < 0.0f) err = -err;\n"
        f"        if (err > tol[i]) {{\n"
        f'            printf("FAIL row %d: got %.9g expected %.9g (tol %.3g)\\n",\n'
        f"                   i, (double)got, (double)expected[i], (double)tol[i]);\n"
        f"            return 1;\n"
        f"        }}\n"
        f"    }}\n"
        f'    printf("PASS {k}/{k}\\n");\n'
        f"    return 0;\n"
        f"}}\n"
    )
