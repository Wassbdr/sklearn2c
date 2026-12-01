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
NAN_ONLY = 2  # the split only separates NaN from the rest


@dataclass
class Tree:
    feature: np.ndarray
    threshold: np.ndarray  # float64
    left: np.ndarray  # -1 for leaves
    right: np.ndarray
    value: np.ndarray  # (n_nodes, n_values) float64
    cut: np.ndarray = None  # float32 (float mode) or int level (quantized)
    state: np.ndarray = None  # NEVER / SPLIT / ALWAYS go left
    nan_left: np.ndarray = None  # where NaN goes, for models that route missing values


def _sk_tree(t) -> Tree:
    return Tree(t.feature, t.threshold, t.children_left, t.children_right, t.value[:, 0, :].astype(np.float64))


def _hgb_tree(predictor) -> Tree:
    n = predictor.nodes
    if n["is_categorical"].any():
        raise UnsupportedModelError("HistGradientBoosting models with categorical splits are not supported.")
    leaf = n["is_leaf"].astype(bool)
    return Tree(n["feature_idx"].astype(np.int64), n["num_threshold"].astype(np.float64),
                np.where(leaf, -1, n["left"].astype(np.int64)), np.where(leaf, -1, n["right"].astype(np.int64)),
                n["value"].astype(np.float64)[:, None], nan_left=n["missing_go_to_left"].astype(bool))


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
        if quant is not None:
            t.nan_left = None  # fixed-point inputs have no NaN
        elif t.nan_left is not None:
            # "x <= inf" with NaN going right, or "x <= -inf" with NaN going left, is a test for NaN
            t.state[(t.left != -1) & (((t.state == ALWAYS) & ~t.nan_left) | ((t.state == NEVER) & t.nan_left))] = NAN_ONLY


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


_NAN = """\
/* Missing values: a NaN input follows the side the fitted split chose for it, as in
 * scikit-learn. Define SKLEARN2C_FINITE_INPUTS when no input can be NaN: the tests go away. */
#ifdef SKLEARN2C_FINITE_INPUTS
#define PREFIX_IS_NAN(x, i) (0)
#else
#define PREFIX_IS_NAN(x, i) (((uint32_t)prefix_bits((x), (i)) & 0x7fffffffu) > 0x7f800000u)
#endif

"""


def _helpers(p: str, nan: bool = False) -> str:
    tail = _NAN.replace("PREFIX", p.upper()).replace("prefix", p) if nan else ""
    return f"""\
/* Splits compare IEEE-754 binary32 bit patterns, which needs no FPU:
 *   x <= t with t >= 0  <=>  (int32_t)bits(x)  <= (int32_t)bits(t)
 *   x <= t with t <  0  <=>  (uint32_t)bits(x) >= (uint32_t)bits(t)
 * {"NaN inputs are handled apart, see below." if nan else "Inputs must not be NaN."} */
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

"""+ tail


class _Emitter:
    def __init__(self, p: str, quant):
        self.p, self.quant = p, quant
        self.arg = "const float *x" if quant is None else f"const {quant.ctype} *xq"
        self.x = "x" if quant is None else "xq"

    def condition(self, t: Tree, node: int) -> str:
        f = int(t.feature[node])
        if self.quant is not None:
            return f"if (xq[{f}] <= {int(t.cut[node])}) {{"
        nan = f"{self.p.upper()}_IS_NAN(x, {f}u)"
        if t.state[node] == NAN_ONLY:
            return f"if ({nan}) {{" if t.nan_left[node] else f"if (!{nan}) {{"
        cut = np.float32(t.cut[node])
        bits = int(cut.view(np.uint32))
        fn = f"{self.p}_le_neg" if bits & 0x80000000 else f"{self.p}_le"
        test = f"{fn}(x, {f}u, 0x{bits:08x}{'u' if bits & 0x80000000 else ''})"
        note = f"/* x[{f}] <= {c_float(cut)[:-1]} */"
        if t.nan_left is None:
            return f"if ({test}) {{ {note}"
        if t.nan_left[node]:
            return f"if ({test} || {nan}) {{ {note[:-3]}, or NaN */"
        return f"if ({test} && !{nan}) {{ {note}"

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
            while t.left[node] != -1 and t.state[node] in (ALWAYS, NEVER):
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


def _proba_renormalizes() -> bool:
    """Whether this scikit-learn divides tree_.value by its row sum in predict_proba.

    Releases that store counts do; later ones store fractions and return them as they
    are. Dividing 1/6 + 2/3 + 1/6 by its float sum moves the last bit, which decides ties."""
    import inspect

    from sklearn.tree import DecisionTreeClassifier

    return "normalizer" in inspect.getsource(DecisionTreeClassifier.predict_proba)


_PROBA_RENORMALIZES = _proba_renormalizes()


def _class_rows(t: Tree) -> np.ndarray:
    """Per-node class probabilities exactly as DecisionTreeClassifier.predict_proba computes them."""
    proba = t.value.copy()
    if _PROBA_RENORMALIZES:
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


def emit(spec: ModelSpec, model, p: str, pre, quant, vote: str = "exact") -> str:
    P = p.upper()
    trees, k, init, dtype = extract(spec, model)
    resolve_splits(trees, dtype, pre, quant)
    em = _Emitter(p, quant)
    leaves = [em.leaves(t) for t in trees]
    n_trees = len(trees)
    q = "_q" if quant is not None else ""
    out = [_helpers(p, trees[0].nan_left is not None)] if quant is None else []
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

    out.append(f"#define {P}_N_TREES {n_trees}\n\n" + _NOINLINE)
    TREE = "SKLEARN2C_NOINLINE static "
    x = em.x

    def tree_functions(ret, leaf_of):
        for i, t in enumerate(trees):
            out.append(TREE + em.function(f"{p}_tree_{i}", ret, t, leaf_of(i, t)) + "\n")

    def total(typ, value_of, name, start):
        """C statements leaving the sum of all trees in the local ``name``."""
        tree_functions(typ, value_of)
        return f"    {typ} {name} = {start};\n" + "\n".join(f"    {name} += {c};" for c in calls)

    def tree_table():
        names = ",\n    ".join(", ".join(f"{p}_tree_{i}" for i in range(s, min(s + 6, n_trees)))
                               for s in range(0, n_trees, 6))
        out.append(f"\nstatic uint32_t (*const {P}_TREES[{P}_N_TREES])({em.arg}) = {{\n    {names}\n}};\n")

    # ---- regressors: 32-bit fixed-point sum, one conversion ---------------
    if not spec.is_classifier:
        unit = _fixed_unit(trees, leaves, init, 1)
        div = n_trees if spec.family == "forest" else 1
        body = total("int32_t", lambda i, t: lambda n: str(int(round(t.value[n, 0] / unit))),
                     "sum", str(int(round(init[0] / unit))))
        mean = "mean of the trees" if div > 1 else "initial value plus the sum of the trees"
        out.append(f"""/* {mean}, accumulated in fixed point: one step is {unit / div:.6g} */
{sig_value} {{
{body}
    return (SKLEARN2C_REAL)sum * (SKLEARN2C_REAL){c_double(unit / div)};
}}
""")
        return "".join(out)

    n_classes = spec.n_classes
    exact_call = f"{p}_exact_index(x)"

    if spec.family == "forest":
        rows = [_class_rows(t) for t in trees]
        if vote == "majority":
            # Each tree votes for its leaf's first argmax class (emlearn and micromlgen semantics).
            # This is not RandomForestClassifier.predict when leaves hold several classes.
            rows = [np.eye(n_classes)[np.argmax(r, axis=1)] for r in rows]
        pure = all(np.all((r[ls] == 0.0) | (r[ls] == 1.0)) for r, ls in zip(rows, leaves))
        # ---- pure leaves: majority vote is exactly the mean of one-hot probabilities
        if pure:
            bits = n_trees.bit_length()
            packed = n_classes > 2 and n_classes * bits <= 32
            if n_classes == 2:
                body = total("uint32_t", lambda i, t: lambda n, r=rows[i]: f"{int(np.argmax(r[n]))}u", "ones", "0u")
                out.append(f"""/* every leaf is pure, so each tree votes for one class; ties go to class index 0 */
{sig_index} {{
{body}
    return ((2u * ones) > {n_trees}u) ? 1 : 0;
}}
""")
            elif packed:
                body = total("uint32_t", lambda i, t: lambda n, r=rows[i]:
                             f"0x{1 << (bits * int(np.argmax(r[n]))):x}u", "votes", "0u")
                out.append(f"""/* Every leaf is pure, so each tree votes for one class. The {n_classes} counters share
 * one word, {bits} bits each; ties go to the lowest index. */
{sig_index} {{
{body}
    int32_t best = 0;
    uint32_t top = votes & 0x{(1 << bits) - 1:x}u;
    for (int32_t c = 1; c < {P}_N_CLASSES; c++) {{
        uint32_t n = (votes >> ({bits}u * (uint32_t)c)) & 0x{(1 << bits) - 1:x}u;
        if (n > top) {{
            top = n;
            best = c;
        }}
    }}
    return best;
}}
""")
            else:
                tree_functions("uint32_t", lambda i, t: lambda n, r=rows[i]: f"{int(np.argmax(r[n]))}u")
                adds = "\n".join(f"    votes[{c}]++;" for c in calls)
                out.append(f"""/* every leaf is pure, so each tree votes for one class; ties go to the lowest index */
{sig_index} {{
    {uint_type(n_trees)} votes[{P}_N_CLASSES] = {{0}};
{adds}
{_argmax_code('votes', f'{P}_N_CLASSES')}    return best;
}}
""")
            return "".join(out)

        # ---- mixed leaves: certified fixed-point soft vote ------------------
        table: dict[tuple, int] = {}
        ids = [{n: table.setdefault(tuple(r[n].tolist()), len(table)) for n in ls} for r, ls in zip(rows, leaves)]
        dist = np.array(list(table))
        # Class scores share one word when that leaves at least 8 fractional bits per tree.
        need = n_trees.bit_length()
        word = next((w for w in (32, 64) if min(15, w // n_classes - need) >= (10 if w == 32 else 8)), None)
        if n_classes > SCALAR_MAX_CLASSES:
            word = None
        frac = min(15, word // n_classes - need) if word else 15
        field = word // n_classes if word else 0
        counts = _leaf_counts(dist) if quant is None else None
        compact = counts is not None and not word  # one small table serves both paths
        stride = 1 if (word or compact) else n_classes
        tree_functions("uint32_t", lambda i, t: lambda n, i=i: f"{ids[i][n] * stride}u")
        steps = np.rint(dist * 2**frac).astype(np.int64)
        margin = n_trees + 3
        if counts is not None:
            ctype = uint_type(int(counts.max()))
            t_max = int(counts.sum(axis=1).max())
        if compact:
            # s[c] sums count * round(2^F / total): each term is off by at most count / 2 steps
            F = min(24, 31 - n_trees.bit_length())
            margin = n_trees * t_max + 3
            out.append(f"/* {len(table)} distinct leaf distributions as class counts: P(class) = count / sum of the row.\n"
                       f" * The trees return the index of their row. */\n")
            out.append(c_array(ctype, f"{P}_LEAF_N", [str(int(v)) for v in counts.ravel()], 16))
            out.append(f"/* round(2^{F} / sum of the row): one multiply turns a count into a probability in 2^-{F} steps */\n")
            out.append(c_array("uint32_t", f"{P}_LEAF_R",
                               [str(int(round(2**F / int(t)))) for t in counts.sum(axis=1)], 8))
        elif word:
            out.append(f"/* {len(table)} distinct leaf distributions, in 1/{2**frac} steps, {field} bits per class in one\n"
                       f" * word (class 0 lowest); the trees return the index of their row */\n")
            packed = [sum(int(v) << (field * c) for c, v in enumerate(row)) for row in steps]
            out.append(c_array(f"uint{word}_t", f"{P}_LEAF_Q", [f"0x{v:0{word // 4}x}u" for v in packed], 4))
        else:
            out.append(f"/* {len(table)} distinct leaf distributions, one row of {P}_N_CLASSES each, in 1/32768 steps;\n"
                       " * the trees return the offset of their row */\n")
            out.append(c_array("uint16_t", f"{P}_LEAF_Q", [str(int(v)) for v in steps.ravel()], 12))
        if quant is None:
            if n_trees >= 1 << 20:  # pragma: no cover
                raise UnsupportedModelError("forests of 2^20 or more trees are not supported")
            if counts is None:
                out.append(f"/* the same rows as IEEE-754 binary64 bit patterns, for the exact path */\n")
                out.append(c_array("uint64_t", f"{P}_LEAF_PROBA",
                                   [f"0x{int(np.float64(v).view(np.uint64)):016x}u" for v in dist.ravel()], 3))
                row_scale = f" * {P}_N_CLASSES" if word else ""
                add_row = f"""        const uint64_t *row = &{P}_LEAF_PROBA[{P}_TREES[t](x){row_scale}];
        for (uint32_t c = 0u; c < {P}_N_CLASSES; c++) {{
            acc[c] = {p}_f64_add(acc[c], row[c]);
        }}"""
            else:
                if not compact:
                    out.append(f"/* the same rows as class counts, for the exact path: P(class) = count / sum of the row */\n")
                    out.append(c_array(ctype, f"{P}_LEAF_N", [str(int(v)) for v in counts.ravel()], 16))
                add_row = f"""        const {ctype} *row = &{P}_LEAF_N[{P}_TREES[t](x) * {P}_N_CLASSES];
        uint32_t total = 0u;
        for (uint32_t c = 0u; c < {P}_N_CLASSES; c++) {{
            total += row[c];
        }}
        for (uint32_t c = 0u; c < {P}_N_CLASSES; c++) {{
            if (row[c] != 0u) {{ /* the binary64 quotient is what the fitted tree stores */
                acc[c] = {p}_f64_add(acc[c], {p}_f64_div({p}_f64_from_u32(row[c]), total));
            }}
        }}"""
            tree_table()
            out.append(EXACT_HELPERS.replace("PREFIX", p))
            if counts is not None:
                out.append(F64_FROM_U32.replace("PREFIX", p))
            out.append(f"""
/* RandomForestClassifier.predict: sum the per-tree probabilities in tree order
 * in binary64, divide by the number of trees, take the first argmax. */
SKLEARN2C_NOINLINE static int32_t {p}_exact_index(const float *x) {{
    uint64_t acc[{P}_N_CLASSES] = {{0u}};
    for (uint32_t t = 0u; t < {P}_N_TREES; t++) {{
{add_row}
    }}
    int32_t best = 0;
    uint64_t best_v = {p}_f64_div(acc[0], {P}_N_TREES);
    for (int32_t c = 1; c < {P}_N_CLASSES; c++) {{
        uint64_t v = {p}_f64_div(acc[c], {P}_N_TREES);
        if (v > best_v) {{ /* non-negative binary64 values order like their bit patterns */
            best_v = v;
            best = c;
        }}
    }}
    return best;
}}

/* The integer sums are off by at most {(margin - 3) // 2} steps each. A lead of more than
 * {margin} steps therefore fixes the argmax; closer calls are recomputed exactly. */
""")
        else:
            out.append("\n/* sum of the per-tree class distributions, first argmax */\n")
        fallback = (margin, exact_call) if quant is None else None
        if compact:
            lines = [f"{sig_index} {{", f"    uint32_t s[{P}_N_CLASSES] = {{0u}};",
                     f"    for (uint32_t t = 0u; t < {P}_N_TREES; t++) {{",
                     f"        uint32_t leaf = {P}_TREES[t](x);",
                     f"        const {ctype} *row = &{P}_LEAF_N[leaf * {P}_N_CLASSES];",
                     f"        uint32_t r = {P}_LEAF_R[leaf];",
                     *([f"        s[{c}] += (uint32_t)row[{c}] * r;" for c in range(n_classes)] if n_classes <= 16 else
                       [f"        for (uint32_t c = 0u; c < {P}_N_CLASSES; c++) {{",
                        "            s[c] += (uint32_t)row[c] * r;", "        }"]), "    }"]
            out.append("\n".join(lines) + "\n" + _argmax_tail(P, "u", fallback))
        elif word:
            mask = f"0x{(1 << field) - 1:x}u"
            lines = [f"{sig_index} {{", f"    uint{word}_t acc = 0u;"]
            lines += [f"    acc += {P}_LEAF_Q[{c}];" for c in calls]
            lines += [f"    uint32_t s{c} = (uint32_t)(acc >> {field * c}u) & {mask};" for c in range(n_classes)]
            out.append("\n".join(lines) + "\n" + _first_max(n_classes, "uint32_t", "u", fallback))
        else:
            out.append(_vote(sig_index, P, n_classes, "uint32_t", ["0u"] * n_classes, "u",
                             [(list(range(n_classes)), c) for c in calls], f"{P}_LEAF_Q", fallback))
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
    slack = int(np.ceil(per_score * per_score * 32767 * 2.0**-50)) + 2
    how = "GradientBoostingClassifier" if not hist else "HistGradientBoostingClassifier"

    if quant is not None:
        tree_functions("int32_t", lambda i, t: lambda n, i=i: str(int(qv[i][n])))
        out.append(f"/* raw score{'s' if k > 1 else ''} in steps of {unit:.6g} */\n")
    else:
        offsets, flat_q, flat_v = [], [], []
        ids = []
        for i, (t, ls) in enumerate(zip(trees, leaves)):
            ids.append({n: len(flat_q) + j for j, n in enumerate(ls)})
            flat_q.extend(int(qv[i][n]) for n in ls)
            flat_v.extend(float(t.value[n, 0]) for n in ls)
        tree_functions("uint32_t", lambda i, t: lambda n, i=i: f"{ids[i][n]}u")
        out.append(f"/* leaf values of all trees (the trees return an index into these):\n"
                   f" * 16-bit steps of {unit:.6g} for the fast path, double for the exact path */\n")
        out.append(c_array("int16_t", f"{P}_LEAF_Q", [str(v) for v in flat_q], 12))
        out.append(c_array("double", f"{P}_LEAF_VALUE", [c_double(v) for v in flat_v], 4))
        tree_table()

    if k == 1:
        margin = (n_trees + 1) // 2 + slack
        if quant is not None:
            adds = "\n".join(f"    s += {c};" for c in calls)
            tail = f"    return (s {positive}) ? 1 : 0;"
        else:
            adds = "\n".join(f"    s += {P}_LEAF_Q[{c}];" for c in calls)
            tail = f"""    if (s > {margin}) {{
        return 1;
    }}
    if (s < -{margin}) {{
        return 0;
    }}
    return {exact_call};"""
            out.append(f"""
/* {how}: raw score summed in double in boosting order */
SKLEARN2C_NOINLINE static int32_t {p}_exact_index(const float *x) {{
    double s = {c_double(init[0])};
    for (uint32_t t = 0u; t < {P}_N_TREES; t++) {{
        s += {P}_LEAF_VALUE[{P}_TREES[t](x)];
    }}
    return (s {positive}.0) ? 1 : 0;
}}

/* The integer score is off by less than {margin} steps, so a larger magnitude
 * fixes the sign; closer calls are recomputed exactly. */
""")
        out.append(f"""{sig_index} {{
    int32_t s = {qinit[0]};
{adds}
{tail}
}}
""")
        return "".join(out)

    margin = 2 * ((per_score + 1) // 2 + slack)
    if quant is None:
        out.append(f"""
/* {how}: raw scores summed in double in boosting order, first argmax */
SKLEARN2C_NOINLINE static int32_t {p}_exact_index(const float *x) {{
    double s[{P}_N_CLASSES] = {{{', '.join(c_double(v) for v in init)}}};
    uint32_t k = 0u;
    for (uint32_t t = 0u; t < {P}_N_TREES; t++) {{
        s[k] += {P}_LEAF_VALUE[{P}_TREES[t](x)];
        k = ((k + 1u) == {P}_N_CLASSES) ? 0u : (k + 1u);
    }}
{_argmax_code('s', f'{P}_N_CLASSES')}    return best;
}}

/* Two integer scores are each off by less than {margin // 2} steps, so a lead of more
 * than {margin} fixes the argmax; closer calls are recomputed exactly. */
""")
    out.append(_vote(sig_index, P, k, "int32_t", [str(v) for v in qinit], "",
                     [([i % k], c) for i, c in enumerate(calls)], f"{P}_LEAF_Q" if quant is None else None,
                     (margin, exact_call) if quant is None else None))
    return "".join(out)


# Round-to-nearest-even binary64 arithmetic on bit patterns, for values that are zero
# or positive and normal. Integer only: no FPU, no soft-float library.
EXACT_HELPERS = """
#define PREFIX_F64_ONE (UINT64_C(1) << 52)

/* a + b */
static uint64_t PREFIX_f64_add(uint64_t a, uint64_t b) {
    uint64_t hi = (a > b) ? a : b;
    uint64_t lo = (a > b) ? b : a;
    if (lo == 0u) {
        return hi;
    }
    uint32_t e = (uint32_t)(hi >> 52);
    uint32_t d = e - (uint32_t)(lo >> 52);
    /* 53-bit significands with three extra bits: guard, round, sticky */
    uint64_t m = ((hi & (PREFIX_F64_ONE - 1u)) | PREFIX_F64_ONE) << 3;
    uint64_t n = ((lo & (PREFIX_F64_ONE - 1u)) | PREFIX_F64_ONE) << 3;
    if (d >= 56u) {
        n = 1u;
    } else if (d > 0u) {
        uint64_t lost = n & ((UINT64_C(1) << d) - 1u);
        n = (n >> d) | ((lost != 0u) ? 1u : 0u);
    }
    m += n;
    if ((m >> 56) != 0u) {
        m = (m >> 1) | (m & 1u);
        e++;
    }
    uint32_t tail = (uint32_t)m & 7u;
    m >>= 3;
    if ((tail > 4u) || ((tail == 4u) && ((m & 1u) != 0u))) {
        m++;
        if ((m >> 53) != 0u) {
            m >>= 1;
            e++;
        }
    }
    return ((uint64_t)e << 52) | (m & (PREFIX_F64_ONE - 1u));
}

/* a / n for an integer 1 <= n < 2^20, by long division */
static uint64_t PREFIX_f64_div(uint64_t a, uint32_t n) {
    if (a == 0u) {
        return 0u;
    }
    uint32_t e = (uint32_t)(a >> 52) + 2u;
    uint64_t m = (a & (PREFIX_F64_ONE - 1u)) | PREFIX_F64_ONE;
    uint64_t q = 0u;
    uint32_t r = 0u;
    for (int32_t i = 52; i >= 0; i--) {
        r = (r << 1) | ((uint32_t)(m >> (uint32_t)i) & 1u);
        q <<= 1;
        if (r >= n) {
            r -= n;
            q |= 1u;
        }
    }
    while ((q >> 54) == 0u) { /* extend to 55 quotient bits: 53 plus guard and round */
        r <<= 1;
        q <<= 1;
        e--;
        if (r >= n) {
            r -= n;
            q |= 1u;
        }
    }
    uint32_t tail = (uint32_t)q & 3u;
    q >>= 2;
    if ((tail == 3u) || ((tail == 2u) && ((r != 0u) || ((q & 1u) != 0u)))) {
        q++;
        if ((q >> 53) != 0u) {
            q >>= 1;
            e++;
        }
    }
    return ((uint64_t)e << 52) | (q & (PREFIX_F64_ONE - 1u));
}
"""

F64_FROM_U32 = """
/* an integer 1 <= v < 2^32 as binary64 */
static uint64_t PREFIX_f64_from_u32(uint32_t v) {
    uint32_t e = 1023u + 31u;
    uint32_t m = v;
    while ((m & 0x80000000u) == 0u) {
        m <<= 1;
        e--;
    }
    return ((uint64_t)e << 52) | ((uint64_t)(m & 0x7fffffffu) << 21);
}
"""


def _leaf_counts(dist: np.ndarray):
    """Integer class counts whose binary64 quotient count / row sum is each stored
    probability bit for bit, or None when a row has no such form (fractional weights)."""
    from fractions import Fraction
    from math import lcm

    out = np.zeros(dist.shape, dtype=np.int64)
    for i, row in enumerate(dist):
        fr = [Fraction(float(v)).limit_denominator(1 << 16) for v in row]
        total = lcm(*(f.denominator for f in fr))
        if total >= 1 << 16:
            return None
        out[i] = [int(f * total) for f in fr]
    if not np.array_equal(out / out.sum(axis=1, keepdims=True), dist):
        return None
    return out


_NOINLINE = """\
/* One function per tree keeps the stack of a prediction to a few words. Define
 * SKLEARN2C_NOINLINE as empty to let the compiler merge them: faster, more stack. */
#ifndef SKLEARN2C_NOINLINE
#if defined(__GNUC__)
#define SKLEARN2C_NOINLINE __attribute__((noinline))
#else
#define SKLEARN2C_NOINLINE
#endif
#endif

"""

SCALAR_MAX_CLASSES = 4  # up to here the class scores are separate locals, which stay in registers


def _first_max(n: int, typ: str, suffix: str, fallback) -> str:
    """Tail of a function: first argmax of the locals ``s0..``, close calls deferred to ``fallback``."""
    lines = ["    int32_t best = 0;", f"    {typ} top = s0;"]
    for c in range(1, n):
        lines += [f"    if (s{c} > top) {{", f"        top = s{c};", f"        best = {c};", "    }"]
    if fallback:
        margin, call = fallback
        close = " ||\n        ".join(f"((best != {c}) && ((top - s{c}) <= {margin}{suffix}))" for c in range(n))
        lines += [f"    if ({close}) {{", f"        return {call};", "    }"]
    lines += ["    return best;", "}", ""]
    return "\n".join(lines)


def _vote(sig: str, P: str, n: int, typ: str, init: list, suffix: str, terms, table, fallback) -> str:
    """Accumulate per-class scores, take the first argmax, optionally defer close calls.

    ``terms`` is ``[(classes, call)]``: with a ``table`` the call returns the offset of
    the values for ``classes`` in it, without one it returns the value itself."""
    scalar = n <= SCALAR_MAX_CLASSES
    at = (lambda c: f"s{c}") if scalar else (lambda c: f"s[{c}]")
    lines = [f"{sig} {{"]
    if scalar:
        lines += [f"    {typ} s{c} = {init[c]};" for c in range(n)]
    else:
        lines.append(f"    {typ} s[{P}_N_CLASSES] = {{{', '.join(init)}}};")
    if table and any(len(classes) > 1 for classes, _ in terms):
        lines.append("    uint32_t row;")
    for classes, call in terms:
        if not table:
            lines.append(f"    {at(classes[0])} += {call};")
        elif len(classes) == 1:
            lines.append(f"    {at(classes[0])} += {table}[{call}];")
        else:
            lines.append(f"    row = {call};")
            lines += [f"    {at(c)} += {table}[row + {j}u];" for j, c in enumerate(classes)]
    if scalar:
        return "\n".join(lines) + "\n" + _first_max(n, typ, suffix, fallback)
    return "\n".join(lines) + "\n" + _argmax_tail(P, suffix, fallback)


def _argmax_tail(P: str, suffix: str, fallback) -> str:
    """Tail of a function: first argmax of the array ``s``, close calls deferred to ``fallback``."""
    lines = ["    int32_t best = 0;"]
    lines += [f"    for (int32_t c = 1; c < {P}_N_CLASSES; c++) {{", "        if (s[c] > s[best]) {",
              "            best = c;", "        }", "    }"]
    if fallback:
        margin, call = fallback
        lines += [f"    for (int32_t c = 0; c < {P}_N_CLASSES; c++) {{",
                  f"        if ((c != best) && ((s[best] - s[c]) <= {margin}{suffix})) {{",
                  f"            return {call};", "        }", "    }"]
    lines += ["    return best;", "}", ""]
    return "\n".join(lines)


def majority_vote_predict(model, X) -> np.ndarray:
    """Labels of a forest classifier under ``vote="majority"``: every tree votes for the
    first argmax class of its leaf, ties go to the lowest class index."""
    X = np.asarray(X, dtype=np.float32)
    pipeline = hasattr(model, "steps")
    final = model.steps[-1][1] if pipeline else model
    Xt = model[:-1].transform(X) if pipeline and len(model.steps) > 1 else X
    votes = np.zeros((len(X), len(final.classes_)), dtype=np.int64)
    rows = np.arange(len(X))
    for est in final.estimators_:
        leaf = est.apply(Xt)
        np.add.at(votes, (rows, np.argmax(est.tree_.value[leaf, 0, :], axis=1)), 1)
    return final.classes_[np.argmax(votes, axis=1)]
