"""Emitters for decision trees, forests and gradient boosting.

Each tree becomes one ``static`` function of nested ``if``s. What makes the
output exact and small:

* A split is an integer compare on the IEEE-754 bits of the input, so no FPU
  and no soft-float call is needed (see ``_HELPERS``).
* Classifier forests whose leaves are all pure are a plain vote, which is what
  ``predict`` computes. Forests with mixed leaves and boosted classifiers sum
  integer leaf values first; the integer result is returned only when its
  margin is larger than the worst-case rounding error, otherwise the sum is
  redone in ``double`` in scikit-learn's order.
* Regressors sum 32-bit fixed-point leaf values and convert once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sklearn

from .codegen import ModelSpec, c_array, c_double, c_float, float32_at_or_below, uint_type
from .errors import UnsupportedModelError

FLT_MAX_KEY = 0x7F7FFFFF
NEVER, SPLIT, ALWAYS = -1, 0, 1


@dataclass
class Tree:
    feature: np.ndarray
    threshold: np.ndarray  # float64
    left: np.ndarray  # -1 for leaves
    right: np.ndarray
    value: np.ndarray  # (n_nodes, n_values) float64
    cut: np.ndarray = None  # float32 (float mode) or int level (quantized)
    state: np.ndarray = None  # NEVER / SPLIT / ALWAYS go left


def _sk_tree(t) -> Tree:
    return Tree(t.feature, t.threshold, t.children_left, t.children_right, t.value[:, 0, :].astype(np.float64))


def _hgb_tree(predictor) -> Tree:
    n = predictor.nodes
    if n["is_categorical"].any():
        raise UnsupportedModelError("HistGradientBoosting models with categorical splits are not supported.")
    leaf = n["is_leaf"].astype(bool)
    return Tree(n["feature_idx"].astype(np.int64), n["num_threshold"].astype(np.float64),
                np.where(leaf, -1, n["left"].astype(np.int64)), np.where(leaf, -1, n["right"].astype(np.int64)),
                n["value"].astype(np.float64)[:, None])


def extract(spec: ModelSpec, model):
    """Return ``(trees, n_groups, init, input_dtype)``; tree ``t`` adds to score ``t % n_groups``."""
    if spec.family == "tree":
        return [_sk_tree(model.tree_)], 1, np.zeros(1), np.float32
    if spec.family == "forest":
        return [_sk_tree(e.tree_) for e in model.estimators_], 1, np.zeros(1), np.float32
    if spec.name.startswith("Hist"):
        trees = [_hgb_tree(pr) for stage in model._predictors for pr in stage]
        k = int(model.n_trees_per_iteration_)
        return trees, k, np.asarray(model._baseline_prediction, dtype=np.float64).ravel(), np.float64
    k = model.estimators_.shape[1]
    trees = []
    for stage in model.estimators_:
        for est in stage:
            t = _sk_tree(est.tree_)
            t.value = model.learning_rate * t.value  # what predict_stages adds, rounded once like sklearn
            trees.append(t)
    init = np.asarray(model._raw_predict_init(np.zeros((1, spec.n_features), dtype=np.float32)), dtype=np.float64)
    return trees, k, init.ravel(), np.float32


def _key_to_float32(key: np.ndarray) -> np.ndarray:
    bits = np.where(key >= 0, key, (-key) | 0x80000000).astype(np.uint32)
    return bits.view(np.float32)


def _folded_cuts(pre, dtype, feature, threshold, chunk: int = 4096):
    """Largest float32 raw input that still goes left once the scalers ran, per split.

    The scalers are monotone per feature, so a bisection over all finite float32
    values with the real ``transform`` as the oracle is exact."""
    n = len(feature)
    lo = np.full(n, -FLT_MAX_KEY - 1, dtype=np.int64)  # goes left (virtual below -FLT_MAX)
    hi = np.full(n, FLT_MAX_KEY + 1, dtype=np.int64)  # goes right (virtual above FLT_MAX)
    rows = np.arange(n)
    while np.any(hi - lo > 1):
        mid = (lo + hi) // 2
        go_left = np.empty(n, dtype=bool)
        for s in range(0, n, chunk):
            sl = slice(s, s + chunk)
            X = np.zeros((len(rows[sl]), pre.n_features), dtype=np.float32)
            X[np.arange(X.shape[0]), feature[sl]] = _key_to_float32(mid[sl])
            out = np.asarray(pre.transform(X))[np.arange(X.shape[0]), feature[sl]]
            go_left[sl] = out.astype(dtype).astype(np.float64) <= threshold[sl]
        active = hi - lo > 1
        lo = np.where(active & go_left, mid, lo)
        hi = np.where(active & ~go_left, mid, hi)
    state = np.where(lo < -FLT_MAX_KEY, NEVER, np.where(lo >= FLT_MAX_KEY, ALWAYS, SPLIT))
    return _key_to_float32(np.clip(lo, -FLT_MAX_KEY, FLT_MAX_KEY)), state


def resolve_splits(trees, dtype, pre, quant) -> None:
    """Fill ``cut`` and ``state`` of every tree."""
    for t in trees:
        inner = t.left != -1
        feat, thr = t.feature[inner], t.threshold[inner]
        if pre:
            cut, state = _folded_cuts(pre, dtype, feat, thr)
        else:
            cut = np.atleast_1d(float32_at_or_below(np.where(np.isnan(thr), np.inf, thr)))
            state = np.where(cut == np.inf, ALWAYS, np.where(cut == -np.inf, NEVER, SPLIT))
        cut = np.where(cut == 0, np.float32(0.0), cut).astype(np.float32)  # -0.0 and +0.0 compare equal
        if quant is not None:
            with np.errstate(invalid="ignore", over="ignore"):
                level = np.floor(quant.level(feat, np.where(state == SPLIT, cut, 0.0)))
            state = np.where(state != SPLIT, state, np.where(level < 0, NEVER, np.where(level >= quant.levels, ALWAYS, SPLIT)))
            cut = np.clip(level, 0, quant.levels).astype(np.int64) - quant.half
        t.cut = np.zeros(len(t.feature), dtype=cut.dtype)
        t.state = np.zeros(len(t.feature), dtype=np.int64)
        t.cut[inner], t.state[inner] = cut, state


def split_cuts(model):
    """``(feature, float32 cut)`` for every split of a tree model: raw inputs ``<= cut`` go left."""
    from .codegen import Preprocess, inspect_model, split_pipeline

    spec = inspect_model(model)
    if spec.family not in ("tree", "forest", "boosting"):
        return []
    transformers, final = split_pipeline(model)
    trees, _, _, dtype = extract(spec, final)
    resolve_splits(trees, dtype, Preprocess(transformers, spec.n_features), None)
    out = []
    for t in trees:
        keep = (t.left != -1) & (t.state == SPLIT)
        out.extend(zip(t.feature[keep].tolist(), t.cut[keep].tolist()))
    return out


def _helpers(p: str) -> str:
    return f"""\
/* Splits compare IEEE-754 binary32 bit patterns, which needs no FPU:
 *   x <= t with t >= 0  <=>  (int32_t)bits(x)  <= (int32_t)bits(t)
 *   x <= t with t <  0  <=>  (uint32_t)bits(x) >= (uint32_t)bits(t)
 * Inputs must not be NaN. */
typedef char {p}_assert_float_is_binary32[(sizeof(float) == 4u) ? 1 : -1];

static inline int32_t {p}_bits(const float *x, uint32_t i) {{
    union {{ float f; int32_t i; }} u;
    u.f = x[i];
    return u.i;
}}

static inline int32_t {p}_le(const float *x, uint32_t i, int32_t t_bits) {{
    return {p}_bits(x, i) <= t_bits;
}}

static inline int32_t {p}_le_neg(const float *x, uint32_t i, uint32_t t_bits) {{
    return (uint32_t){p}_bits(x, i) >= t_bits;
}}

"""


class _Emitter:
    def __init__(self, p: str, quant):
        self.p, self.quant = p, quant
        self.arg = "const float *x" if quant is None else f"const {quant.ctype} *xq"
        self.x = "x" if quant is None else "xq"

    def condition(self, t: Tree, node: int) -> str:
        f = int(t.feature[node])
        if self.quant is not None:
            return f"if (xq[{f}] <= {int(t.cut[node])}) {{"
        cut = np.float32(t.cut[node])
        bits = int(cut.view(np.uint32))
        fn = f"{self.p}_le_neg" if bits & 0x80000000 else f"{self.p}_le"
        return f"if ({fn}(x, {f}u, 0x{bits:08x}{'u' if bits & 0x80000000 else ''})) {{ /* x[{f}] <= {c_float(cut)[:-1]} */"

    def leaves(self, t: Tree) -> list[int]:
        """Reachable leaves in emission order."""
        out, stack = [], [0]
        while stack:
            node = stack.pop()
            if t.left[node] == -1:
                out.append(node)
            elif t.state[node] == ALWAYS:
                stack.append(int(t.left[node]))
            elif t.state[node] == NEVER:
                stack.append(int(t.right[node]))
            else:
                stack.extend((int(t.right[node]), int(t.left[node])))
        return out

    def function(self, name: str, ret: str, t: Tree, leaf) -> str:
        lines: list[str] = []
        stack = [(0, 1, "")]
        while stack:
            node, depth, tail = stack.pop()
            pad = "    " if depth <= 1 else "    " + "  " * (depth - 1)
            if node < 0:
                lines.append(pad + tail)
                continue
            while t.left[node] != -1 and t.state[node] != SPLIT:
                node = int(t.left[node] if t.state[node] == ALWAYS else t.right[node])
            if t.left[node] == -1:
                lines.append(f"{pad}return {leaf(node)};")
            else:
                lines.append(pad + self.condition(t, node))
                stack.append((-1, depth, "}"))
                stack.append((int(t.right[node]), depth + 1, ""))
                stack.append((-1, depth, "} else {"))
                stack.append((int(t.left[node]), depth + 1, ""))
        body = "\n".join(lines)
        return f"{ret} {name}({self.arg}) {{\n{body}\n}}\n"


def _class_rows(t: Tree) -> np.ndarray:
    """Per-node class probabilities exactly as DecisionTreeClassifier.predict_proba computes them."""
    proba = t.value.copy()
    norm = proba.sum(axis=1)[:, np.newaxis]
    norm[norm == 0.0] = 1.0
    proba /= norm
    return proba


def _argmax_code(scores: str, n: str) -> str:
    return f"""    int32_t best = 0;
    for (int32_t c = 1; c < {n}; c++) {{
        if ({scores}[c] > {scores}[best]) {{
            best = c;
        }}
    }}
"""


def _fixed_unit(trees, leaves, init, n_groups: int) -> float:
    """Value of one int32 step so that no partial sum can overflow."""
    reach = np.zeros(n_groups)
    for i, (t, ls) in enumerate(zip(trees, leaves)):
        reach[i % n_groups] += np.abs(t.value[ls, 0]).max()
    bound = float((reach + np.abs(init)).max())
    return bound / (2**31 - 2 - len(trees)) if bound > 0 else 1.0


def emit(spec: ModelSpec, model, p: str, pre, quant) -> str:
    P = p.upper()
    trees, k, init, dtype = extract(spec, model)
    resolve_splits(trees, dtype, pre, quant)
    em = _Emitter(p, quant)
    leaves = [em.leaves(t) for t in trees]
    n_trees = len(trees)
    q = "_q" if quant is not None else ""
    out = [_helpers(p)] if quant is None else []
    sig_index = f"int32_t {p}_predict_index{q}({em.arg})"
    sig_value = f"SKLEARN2C_REAL {p}_predict{q}({em.arg})"
    calls = [f"{p}_tree_{i}({em.x})" for i in range(n_trees)]

    # ---- single tree -------------------------------------------------------
    if spec.family == "tree":
        t = trees[0]
        if spec.is_classifier:
            out.append(em.function(f"{p}_predict_index{q}", "int32_t", t, lambda n: str(int(np.argmax(t.value[n])))))
        else:
            out.append(em.function(f"{p}_predict{q}", "SKLEARN2C_REAL", t,
                                   lambda n: f"(SKLEARN2C_REAL){c_double(t.value[n, 0])}"))
        return "".join(out)

    out.append(f"#define {P}_N_TREES {n_trees}\n\n")

    # ---- regressors: 32-bit fixed-point sum, one conversion ---------------
    if not spec.is_classifier:
        unit = _fixed_unit(trees, leaves, init, 1)
        div = n_trees if spec.family == "forest" else 1
        for i, t in enumerate(trees):
            out.append("static " + em.function(f"{p}_tree_{i}", "int32_t", t,
                                               lambda n, t=t: str(int(round(t.value[n, 0] / unit)))) + "\n")
        mean = "mean of the trees" if div > 1 else "initial value plus the sum of the trees"
        adds = "\n".join(f"    acc += {c};" for c in calls)
        out.append(f"""/* {mean}, accumulated in fixed point: one step is {unit / div:.6g} */
{sig_value} {{
    int32_t acc = {int(round(init[0] / unit))};
{adds}
    return (SKLEARN2C_REAL)acc * (SKLEARN2C_REAL){c_double(unit / div)};
}}
""")
        return "".join(out)

    n_classes = spec.n_classes
    if spec.family == "forest":
        rows = [_class_rows(t) for t in trees]
        pure = all(np.all((r[ls] == 0.0) | (r[ls] == 1.0)) for r, ls in zip(rows, leaves))
        # ---- pure leaves: majority vote is exactly the mean of one-hot probabilities
        if pure:
            for i, (t, r) in enumerate(zip(trees, rows)):
                out.append("static " + em.function(f"{p}_tree_{i}", "uint32_t", t,
                                                   lambda n, r=r: f"{int(np.argmax(r[n]))}u") + "\n")
            if n_classes == 2:
                adds = "\n".join(f"    ones += {c};" for c in calls)
                out.append(f"""/* every leaf is pure, so each tree votes for one class; ties go to class index 0 */
{sig_index} {{
    uint32_t ones = 0u;
{adds}
    return ((2u * ones) > {n_trees}u) ? 1 : 0;
}}
""")
            else:
                vt = uint_type(n_trees)
                adds = "\n".join(f"    votes[{c}]++;" for c in calls)
                out.append(f"""/* every leaf is pure, so each tree votes for one class; ties go to the lowest index */
{sig_index} {{
    {vt} votes[{P}_N_CLASSES] = {{0}};
{adds}
{_argmax_code('votes', f'{P}_N_CLASSES')}    return best;
}}
""")
            return "".join(out)

        # ---- mixed leaves: certified fixed-point soft vote ------------------
        table: dict[tuple, int] = {}
        for i, (t, r, ls) in enumerate(zip(trees, rows, leaves)):
            ids = {n: table.setdefault(tuple(r[n].tolist()), len(table)) for n in ls}
            out.append("static " + em.function(f"{p}_tree_{i}", "uint32_t", t, lambda n, ids=ids: f"{ids[n]}u") + "\n")
        dist = np.array(list(table))
        lt = uint_type(len(table) - 1)
        out.append(f"/* {len(table)} distinct leaf distributions, in 1/32768 steps */\n")
        out.append(c_array("uint16_t", f"{P}_LEAF_Q", [str(int(v)) for v in np.rint(dist * 32768).ravel()], 12))
        accumulate = f"""    uint32_t q[{P}_N_CLASSES] = {{0u}};
    for (uint32_t t = 0u; t < {P}_N_TREES; t++) {{
        const uint16_t *row = &{P}_LEAF_Q[(uint32_t)leaf[t] * {P}_N_CLASSES];
        for (uint32_t c = 0u; c < {P}_N_CLASSES; c++) {{
            q[c] += row[c];
        }}
    }}
{_argmax_code('q', f'{P}_N_CLASSES')}"""
        fill = "\n".join(f"    leaf[{i}] = ({lt}){c};" for i, c in enumerate(calls))
        if quant is not None:
            out.append(f"""
/* sum of the per-tree class distributions, first argmax */
{sig_index} {{
    {lt} leaf[{P}_N_TREES];
{fill}
{accumulate}    return best;
}}
""")
            return "".join(out)
        margin = n_trees + 2 + int(np.ceil(n_trees * n_trees * 2.0**-37))
        out.append(c_array("double", f"{P}_LEAF_PROBA", [c_double(v) for v in dist.ravel()], 4))
        out.append(f"""
/* RandomForestClassifier.predict: sum the per-tree probabilities in tree order
 * (double), divide by the number of trees, take the first argmax. */
static int32_t {p}_exact_index(const {lt} *leaf) {{
    double acc[{P}_N_CLASSES] = {{0.0}};
    for (uint32_t t = 0u; t < {P}_N_TREES; t++) {{
        const double *row = &{P}_LEAF_PROBA[(uint32_t)leaf[t] * {P}_N_CLASSES];
        for (uint32_t c = 0u; c < {P}_N_CLASSES; c++) {{
            acc[c] += row[c];
        }}
    }}
    int32_t best = 0;
    double best_v = acc[0] / {P}_N_TREES;
    for (int32_t c = 1; c < {P}_N_CLASSES; c++) {{
        double v = acc[c] / {P}_N_TREES;
        if (v > best_v) {{
            best_v = v;
            best = c;
        }}
    }}
    return best;
}}

/* The integer sums are off by at most {n_trees}/2 steps each. A lead of more than
 * {margin} steps therefore fixes the argmax; closer calls are recomputed exactly. */
{sig_index} {{
    {lt} leaf[{P}_N_TREES];
{fill}
{accumulate}    for (int32_t c = 0; c < {P}_N_CLASSES; c++) {{
        if ((c != best) && ((q[best] - q[c]) <= {margin}u)) {{
            return {p}_exact_index(leaf);
        }}
    }}
    return best;
}}
""")
        return "".join(out)

    # ---- boosted classifiers -----------------------------------------------
    hist = spec.name.startswith("Hist")
    ge = (not hist) and tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 4)
    positive = ">= 0" if ge else "> 0"
    peak = max(float(np.abs(t.value[ls, 0]).max()) for t, ls in zip(trees, leaves))
    unit = peak / 32767 if peak > 0 else 1.0
    qv = [np.rint(t.value[:, 0] / unit).astype(np.int64) for t in trees]
    qinit = [int(round(v / unit)) for v in init]
    per_score = -(-n_trees // k)

    if quant is not None:
        for i, t in enumerate(trees):
            out.append("static " + em.function(f"{p}_tree_{i}", "int32_t", t, lambda n, i=i: str(int(qv[i][n]))) + "\n")
        if k == 1:
            adds = "\n".join(f"    s += {c};" for c in calls)
            out.append(f"""/* raw score in steps of {unit:.6g} */
{sig_index} {{
    int32_t s = {qinit[0]};
{adds}
    return (s {positive}) ? 1 : 0;
}}
""")
        else:
            adds = "\n".join(f"    s[{i % k}] += {c};" for i, c in enumerate(calls))
            out.append(f"""/* raw scores in steps of {unit:.6g} */
{sig_index} {{
    int32_t s[{P}_N_CLASSES] = {{{', '.join(map(str, qinit))}}};
{adds}
{_argmax_code('s', f'{P}_N_CLASSES')}    return best;
}}
""")
        return "".join(out)

    offsets, flat_q, flat_v = [], [], []
    for i, (t, ls) in enumerate(zip(trees, leaves)):
        ids = {n: j for j, n in enumerate(ls)}
        offsets.append(len(flat_q))
        flat_q.extend(int(qv[i][n]) for n in ls)
        flat_v.extend(float(t.value[n, 0]) for n in ls)
        out.append("static " + em.function(f"{p}_tree_{i}", "uint32_t", t, lambda n, ids=ids: f"{ids[n]}u") + "\n")
    lt = uint_type(max(len(ls) for ls in leaves) - 1)
    ot = uint_type(offsets[-1])
    out.append(f"/* leaf values of all trees: 16-bit steps of {unit:.6g} for the fast path, double for the exact path */\n")
    out.append(c_array("int16_t", f"{P}_LEAF_Q", [str(v) for v in flat_q], 12))
    out.append(c_array("double", f"{P}_LEAF_VALUE", [c_double(v) for v in flat_v], 4))
    out.append(c_array(ot, f"{P}_LEAF_OFFSET", [str(v) for v in offsets], 16))
    slack = int(np.ceil(per_score * per_score * 32767 * 2.0**-50)) + 2
    how = "GradientBoostingClassifier" if not hist else "HistGradientBoostingClassifier"
    if k == 1:
        margin = (n_trees + 1) // 2 + slack
        adds = "\n".join(f"    l = {c};\n    leaf[{i}] = ({lt})l;\n    s += {P}_LEAF_Q[{offsets[i]}u + l];"
                         for i, c in enumerate(calls))
        out.append(f"""
/* {how}: raw score summed in double in boosting order */
static int32_t {p}_exact_index(const {lt} *leaf) {{
    double s = {c_double(init[0])};
    for (uint32_t t = 0u; t < {P}_N_TREES; t++) {{
        s += {P}_LEAF_VALUE[(uint32_t){P}_LEAF_OFFSET[t] + leaf[t]];
    }}
    return (s {positive}.0) ? 1 : 0;
}}

/* The integer score is off by less than {margin} steps, so a larger magnitude
 * fixes the sign; closer calls are recomputed exactly. */
{sig_index} {{
    {lt} leaf[{P}_N_TREES];
    int32_t s = {qinit[0]};
    uint32_t l;
{adds}
    if (s > {margin}) {{
        return 1;
    }}
    if (s < -{margin}) {{
        return 0;
    }}
    return {p}_exact_index(leaf);
}}
""")
    else:
        margin = 2 * ((per_score + 1) // 2 + slack)
        adds = "\n".join(f"    l = {c};\n    leaf[{i}] = ({lt})l;\n    s[{i % k}] += {P}_LEAF_Q[{offsets[i]}u + l];"
                         for i, c in enumerate(calls))
        out.append(f"""
/* {how}: raw scores summed in double in boosting order, first argmax */
static int32_t {p}_exact_index(const {lt} *leaf) {{
    double s[{P}_N_CLASSES] = {{{', '.join(c_double(v) for v in init)}}};
    uint32_t c = 0u;
    for (uint32_t t = 0u; t < {P}_N_TREES; t++) {{
        s[c] += {P}_LEAF_VALUE[(uint32_t){P}_LEAF_OFFSET[t] + leaf[t]];
        c = ((c + 1u) == {P}_N_CLASSES) ? 0u : (c + 1u);
    }}
{_argmax_code('s', f'{P}_N_CLASSES')}    return best;
}}

/* Two integer scores are each off by less than {margin // 2} steps, so a lead of more
 * than {margin} fixes the argmax; closer calls are recomputed exactly. */
{sig_index} {{
    {lt} leaf[{P}_N_TREES];
    int32_t s[{P}_N_CLASSES] = {{{', '.join(map(str, qinit))}}};
    uint32_t l;
{adds}
{_argmax_code('s', f'{P}_N_CLASSES')}    for (int32_t c = 0; c < {P}_N_CLASSES; c++) {{
        if ((c != best) && ((s[best] - s[c]) <= {margin})) {{
            return {p}_exact_index(leaf);
        }}
    }}
    return best;
}}
""")
    return "".join(out)
