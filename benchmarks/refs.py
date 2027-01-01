"""Adapters that turn one fitted model into a `uint32_t bench_predict(const float *x)`
for sklearn2c and for each reference generator, with that generator's default options.

Classifiers return the class index (sklearn2c returns the label, as its API does);
regressors return the float32 bit pattern of the prediction. A tool that cannot convert
a model raises Unsupported with its own error message.
"""
from __future__ import annotations

import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TOOLS = ["sklearn2c", "m2cgen", "emlearn", "micromlgen", "tl2cgen"]
# gen_tl2cgen sets data[i].missing = -1 on NaN. report.py withholds TL2cgen parity from results without this flag.
TL2CGEN_MARKS_MISSING = True

_FLOAT_BITS = """#include <stdint.h>
#include <string.h>
static uint32_t float_bits(float v) { uint32_t u; memcpy(&u, &v, sizeof u); return u; }
"""


class Unsupported(Exception):
    pass


@dataclass
class Ref:
    tool: str
    adapter: str  # file name of the translation unit that defines bench_predict
    returns: str  # "label" | "index" | "float"
    include_dirs: list = field(default_factory=list)
    options: str = "defaults"


def versions() -> dict:
    out = {}
    for tool in TOOLS[1:] + ["treelite"]:
        try:
            from importlib.metadata import version
            out[tool] = version(tool)
        except Exception:
            out[tool] = None
    return out


def _is_clf(model) -> bool:
    return hasattr(model, "classes_")


def _n_features(model) -> int:
    return int(model.n_features_in_)


def gen_sklearn2c(model, work: Path, **kw) -> Ref:
    import sklearn2c

    (work / "model.c").write_text(sklearn2c.transpile(model, **kw))
    if _is_clf(model):
        body = "uint32_t bench_predict(const float *x) { return (uint32_t)model_predict(x); }\n"
    else:
        body = "uint32_t bench_predict(const float *x) { return float_bits((float)model_predict(x)); }\n"
    (work / "adapter.c").write_text(_FLOAT_BITS + '#include "model.c"\n' + body)
    return Ref("sklearn2c", "adapter.c", "label" if _is_clf(model) else "float")


def gen_m2cgen(model, work: Path) -> Ref:
    import m2cgen

    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(100000)
    try:
        src = m2cgen.export_to_c(model)
    except NotImplementedError as exc:
        raise Unsupported(str(exc)) from None
    finally:
        sys.setrecursionlimit(limit)
    (work / "m2cgen_model.c").write_text(src)
    n = _n_features(model)
    head = _FLOAT_BITS + f'#include "m2cgen_model.c"\nuint32_t bench_predict(const float *x) {{\n' \
        f"    double in[{n}];\n    for (int i = 0; i < {n}; i++) in[i] = x[i];\n"
    if re.search(r"^double score\(double \* input\)", src, re.M):  # scalar output
        tail = "    return score(in) > 0;\n}\n" if _is_clf(model) else "    return float_bits((float)score(in));\n}\n"
    else:
        k = len(model.classes_)
        tail = f"    double out[{k}];\n    score(in, out);\n    uint32_t best = 0;\n" \
               f"    for (uint32_t c = 1; c < {k}; c++) if (out[c] > out[best]) best = c;\n    return best;\n}}\n"
    (work / "adapter.c").write_text(head + tail)
    return Ref("m2cgen", "adapter.c", "index" if _is_clf(model) else "float")


def gen_emlearn(model, work: Path) -> Ref:
    import emlearn

    is_mlp = type(model).__name__.startswith("MLP")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kw = {} if is_mlp else {"method": "inline", "dtype": "float"}
            if not _is_clf(model) and not is_mlp:
                kw["return_type"] = "regressor"
            emlearn.convert(model, **kw).save(file=str(work / "em_model.h"), name="em")
    except Exception as exc:
        raise Unsupported(str(exc).splitlines()[0][:120]) from None
    n = _n_features(model)
    if _is_clf(model):
        body = f"uint32_t bench_predict(const float *x) {{ return (uint32_t)em_predict(x, {n}); }}\n"
    elif is_mlp:
        body = f"uint32_t bench_predict(const float *x) {{ return float_bits(em_regress1(x, {n})); }}\n"
    else:
        body = f"uint32_t bench_predict(const float *x) {{ return float_bits(em_predict(x, {n})); }}\n"
    (work / "adapter.c").write_text(_FLOAT_BITS + '#include "em_model.h"\n' + body)
    return Ref("emlearn", "adapter.c", "index" if _is_clf(model) else "float",
               include_dirs=[emlearn.includedir], options="defaults" if is_mlp else "method=inline, dtype=float")


def gen_micromlgen(model, work: Path) -> Ref:
    import micromlgen

    try:
        src = micromlgen.port(model)
    except Exception as exc:
        raise Unsupported(str(exc).splitlines()[0][:120]) from None
    cls = re.search(r"class (\w+)", src).group(1)
    (work / "micromlgen_model.h").write_text(src)
    ret = "(uint32_t)clf.predict((float *)x)" if _is_clf(model) else "float_bits((float)clf.predict((float *)x))"
    (work / "adapter.cpp").write_text(
        _FLOAT_BITS + '#include "micromlgen_model.h"\n'
        f"static Eloquent::ML::Port::{cls} clf;\n"
        f'extern "C" uint32_t bench_predict(const float *x) {{ return {ret}; }}\n')
    return Ref("micromlgen", "adapter.cpp", "index" if _is_clf(model) else "float")


def gen_tl2cgen(model, work: Path) -> Ref:
    import contextlib
    import os

    import tl2cgen
    import treelite

    out = work / "tl2cgen_model"
    try:
        with warnings.catch_warnings(), open(os.devnull, "w") as null, contextlib.redirect_stderr(null):
            warnings.simplefilter("ignore")
            tl_model = treelite.sklearn.import_model(model)
            tl2cgen.generate_c_code(tl_model, dirpath=str(out), params={})
    except Exception as exc:
        raise Unsupported(str(exc).splitlines()[0][:120]) from None
    main = (out / "main.c").read_text()
    k = int(re.search(r"num_class\[\] = \{\s*(\d+)", main).group(1))
    n = _n_features(model)
    real = re.search(r"void predict\(union Entry\* data, int pred_margin, (\w+)\* result\)", main).group(1)
    head = _FLOAT_BITS + '#include "tl2cgen_model/main.c"\nuint32_t bench_predict(const float *x) {\n' \
        f"    union Entry data[{n}];\n    {real} out[{k}] = {{0}};\n" \
        f"    for (int i = 0; i < {n}; i++) {{\n        if (x[i] != x[i]) data[i].missing = -1;\n" \
        "        else data[i].fvalue = x[i];\n    }\n    predict(data, 1, out);\n"
    if not _is_clf(model):
        tail = "    return float_bits((float)out[0]);\n}\n"
    elif k == 1:
        tail = "    return out[0] > 0;\n}\n"
    else:
        tail = f"    uint32_t best = 0;\n    for (uint32_t c = 1; c < {k}; c++) if (out[c] > out[best]) best = c;\n" \
               "    return best;\n}\n"
    (work / "adapter.c").write_text(head + tail)
    return Ref("tl2cgen", "adapter.c", "index" if _is_clf(model) else "float", include_dirs=[str(out)],
               options="defaults, pred_margin=1")


_GENERATORS = {"sklearn2c": gen_sklearn2c, "m2cgen": gen_m2cgen, "emlearn": gen_emlearn,
               "micromlgen": gen_micromlgen, "tl2cgen": gen_tl2cgen}


def generate(tool: str, model, work: Path, **kw) -> Ref:
    """Run one generator. Importing some reference packages switches numpy to
    raise on floating-point errors, so the caller's error state is restored."""
    state = np.geterr()
    try:
        return _GENERATORS[tool](model, work, **kw)
    finally:
        np.seterr(**state)


def expected(model, ref: Ref, X) -> np.ndarray:
    """What bench_predict must return (uint32) to equal scikit-learn on X."""
    X = np.asarray(X, dtype=np.float32)
    pred = model.predict(X)
    if ref.returns == "label":
        return np.asarray(pred).astype(np.int64).astype(np.int32).view(np.uint32)
    if ref.returns == "index":
        return np.searchsorted(model.classes_, pred).astype(np.uint32)
    return np.asarray(pred, dtype=np.float32).ravel().view(np.uint32)


def host_predict(work: Path, ref: Ref, X) -> np.ndarray:
    """Compile the adapter natively (gcc -O2) and run it on X: the x86 parity check."""
    import ctypes
    import subprocess

    X = np.ascontiguousarray(X, dtype=np.float32)
    src = work / ref.adapter
    so = work / "host.so"
    cc = ["g++", "-std=gnu++11"] if src.suffix == ".cpp" else ["gcc", "-std=gnu99"]
    proc = subprocess.run([*cc, "-O2", "-shared", "-fPIC", f"-I{work}", *[f"-I{d}" for d in ref.include_dirs],
                           str(src), "-lm", "-o", str(so)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-1500:])
    fn = ctypes.CDLL(str(so)).bench_predict
    fn.restype = ctypes.c_uint32
    fn.argtypes = [ctypes.c_void_p]
    base, step = X.ctypes.data, X.strides[0]
    return np.array([fn(base + i * step) for i in range(len(X))], dtype=np.uint32)
