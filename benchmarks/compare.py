#!/usr/bin/env python3
"""sklearn2c against m2cgen, emlearn, micromlgen and TL2cgen on bare-metal Cortex-M.

For every (dataset, model, seed) the same fitted estimator goes through each tool that
accepts it. Recorded per tool:

* parity: predictions of the generated C (host gcc -O2) against scikit-learn on the test
  split plus sklearn2c.probe_inputs (random rows and, for trees, inputs on every split);
* flash and static RAM from arm-none-eabi-size, peak stack and executed instructions
  per prediction from QEMU, for Cortex-M0+, M4F and M7 (see target_build.py);
* x86 latency on this host, labelled as such.

    python benchmarks/compare.py [--quick] [--jobs N]

Datasets are the ones bundled with scikit-learn. Seeds: 0, 1, 2 for the train/test
split and the estimator. Writes benchmarks/results/compare.json; report.py renders it.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]  # refs.py, target_build.py and a source checkout of sklearn2c
OUT = HERE / "results"
SEEDS = [0, 1, 2]
N_TARGET, REPS = 40, 10  # rows and repetitions timed on the emulated target
INLINE_FLAG = "-DSKLEARN2C_NOINLINE="

CLASSIFICATION = ["iris", "wine", "breast_cancer", "digits"]
REGRESSION = ["diabetes"]


def load(name):
    from sklearn import datasets

    X, y = getattr(datasets, f"load_{name}")(return_X_y=True)
    return X.astype(np.float32), y


def models(task: str, seed: int) -> dict:
    from sklearn import ensemble, linear_model, neural_network, pipeline, preprocessing, svm, tree

    if task == "regression":
        return {
            "DecisionTreeRegressor": tree.DecisionTreeRegressor(max_depth=6, random_state=seed),
            "RandomForestRegressor": ensemble.RandomForestRegressor(20, max_depth=6, random_state=seed),
            "ExtraTreesRegressor": ensemble.ExtraTreesRegressor(20, max_depth=6, random_state=seed),
            "GradientBoostingRegressor": ensemble.GradientBoostingRegressor(n_estimators=50, random_state=seed),
            "HistGradientBoostingRegressor":
                ensemble.HistGradientBoostingRegressor(max_iter=50, max_leaf_nodes=8, random_state=seed),
            "Ridge": linear_model.Ridge(),
            "MLPRegressor": pipeline.make_pipeline(
                preprocessing.StandardScaler(),
                neural_network.MLPRegressor(hidden_layer_sizes=(16,), max_iter=3000, random_state=seed)),
        }
    return {
        "DecisionTreeClassifier": tree.DecisionTreeClassifier(random_state=seed),
        "RandomForestClassifier": ensemble.RandomForestClassifier(20, random_state=seed),
        "RandomForestClassifier(min_samples_leaf=5)":
            ensemble.RandomForestClassifier(20, min_samples_leaf=5, random_state=seed),
        "ExtraTreesClassifier": ensemble.ExtraTreesClassifier(20, max_depth=8, random_state=seed),
        "GradientBoostingClassifier": ensemble.GradientBoostingClassifier(n_estimators=30, random_state=seed),
        "HistGradientBoostingClassifier":
            ensemble.HistGradientBoostingClassifier(max_iter=30, max_leaf_nodes=8, random_state=seed),
        "LogisticRegression": linear_model.LogisticRegression(max_iter=10000),
        "LinearSVC": svm.LinearSVC(random_state=seed, max_iter=20000),
        "MLPClassifier": neural_network.MLPClassifier(hidden_layer_sizes=(16,), max_iter=3000, random_state=seed),
        "StandardScaler+LogisticRegression": pipeline.make_pipeline(
            preprocessing.StandardScaler(), linear_model.LogisticRegression(max_iter=10000)),
        "MinMaxScaler+MLPClassifier": pipeline.make_pipeline(
            preprocessing.MinMaxScaler(),
            neural_network.MLPClassifier(hidden_layer_sizes=(16,), max_iter=3000, random_state=seed)),
    }


# name -> (generator in refs.py, transpile options, extra compiler flags)
VARIANTS = {
    "sklearn2c": ("sklearn2c", {}, []),
    "sklearn2c inline": ("sklearn2c", {}, [INLINE_FLAG]),
    "sklearn2c majority": ("sklearn2c", {"vote": "majority"}, []),
    "sklearn2c int16": ("sklearn2c", {"quantize": "int16"}, []),
    "sklearn2c int8": ("sklearn2c", {"quantize": "int8"}, []),
    "m2cgen": ("m2cgen", {}, []),
    "emlearn": ("emlearn", {}, []),
    "micromlgen": ("micromlgen", {}, []),
    "tl2cgen": ("tl2cgen", {}, []),
}

_LOOP = """
#include <stdint.h>
#include <time.h>
uint32_t bench_predict(const float *x);
double bench_loop(const float *X, uint32_t n, uint32_t f, uint32_t reps) {
    struct timespec a, b;
    volatile uint32_t sink = 0;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (uint32_t r = 0; r < reps; r++)
        for (uint32_t i = 0; i < n; i++) sink += bench_predict(&X[i * f]);
    clock_gettime(CLOCK_MONOTONIC, &b);
    return ((b.tv_sec - a.tv_sec) * 1e9 + (b.tv_nsec - a.tv_nsec)) / ((double)n * reps);
}
"""


def x86_ns(work: Path, X) -> float:
    """Median over five runs of the mean time per prediction, host gcc -O2, single thread."""
    import ctypes

    loop = work / "loop.c"
    loop.write_text(_LOOP)
    so = work / "loop.so"
    subprocess.run(["gcc", "-O2", "-shared", "-fPIC", str(loop), str((work / "host.so").resolve()), "-o", str(so),
                    f"-Wl,-rpath,{work.resolve()}"], check=True, capture_output=True)
    fn = ctypes.CDLL(str(so)).bench_loop
    fn.restype = ctypes.c_double
    fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    X = np.ascontiguousarray(X, dtype=np.float32)
    reps = max(1, 200000 // len(X))
    return float(np.median([fn(X.ctypes.data, len(X), X.shape[1], reps) for _ in range(5)]))


def score(model, is_clf: bool, pred_bits: np.ndarray, ref, y) -> float:
    """Accuracy (classifiers) or R^2 (regressors) of the generated code on the test split."""
    if not is_clf:
        pred = pred_bits.view(np.float32).astype(np.float64)
        return float(1.0 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    labels = pred_bits.view(np.int32) if ref.returns == "label" else model.classes_[pred_bits]
    return float(np.mean(labels == y))


def run_job(job):
    dataset, task, name, seed, root, cores = job
    warnings.filterwarnings("ignore")
    import refs
    import target_build as tb
    from sklearn.model_selection import train_test_split

    import sklearn2c
    from sklearn2c.parity import regression_tolerance

    rows = []
    try:
        X, y = load(dataset)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)
        model = models(task, seed)[name].fit(Xtr, ytr)
        is_clf = task == "classification"
        probes = np.vstack([Xte, sklearn2c.probe_inputs(model, seed=seed, X_ref=Xtr)]).astype(np.float32)
        Xt = Xte[:N_TARGET]
        work = Path(root) / f"{dataset}-{name}-{seed}".replace("(", "_").replace(")", "").replace("+", "_").replace("=", "")
        base_dir = work / "base"
        base_dir.mkdir(parents=True)
        tb.write_cases(base_dir / "cases.h", Xt, REPS)
        baseline = {c: tb.measure_baseline(base_dir, c) for c in cores}
        sk_score = float(model.score(Xte, yte))
        tree_family = sklearn2c.inspect_model(model).family in ("forest", "boosting")
        forest_clf = is_clf and sklearn2c.inspect_model(model).family == "forest"
        majority = sklearn2c.majority_vote_predict(model, probes) if forest_clf else None
    except Exception:
        return [{"dataset": dataset, "model": name, "seed": seed, "error": traceback.format_exc()[-800:]}]

    for variant, (tool, opts, flags) in VARIANTS.items():
        row = {"dataset": dataset, "task": task, "model": name, "seed": seed, "tool": variant,
               "sklearn_score": sk_score}
        if flags and not tree_family:
            continue  # the inline switch only exists for tree ensembles
        if opts.get("vote") and not forest_clf:
            continue  # the vote switch only exists for forest classifiers
        w = work / variant.replace(" ", "_")
        w.mkdir()
        try:
            kw = dict(opts, calibration=Xtr) if "quantize" in opts else dict(opts)
            ref = refs.generate(tool, model, w, **kw)
        except Exception as exc:
            row.update(supported=False, reason=f"{type(exc).__name__}: {str(exc).strip()[:160]}")
            rows.append(row)
            continue
        try:
            want = refs.expected(model, ref, probes)
            got = refs.host_predict(w, ref, probes)
            if is_clf:
                bad = int((want != got).sum())
                row["parity"] = {"n": len(probes), "mismatches": bad}
                if forest_clf:  # agreement with one-vote-per-tree semantics, the "majority" reference
                    classes = sklearn2c.inspect_model(model).classes
                    m = (np.searchsorted(classes, majority) if ref.returns == "index" else majority)
                    row["majority"] = {"n": len(probes),
                                       "mismatches": int((np.asarray(m).astype(np.int64).astype(np.uint32) != got).sum())}
            else:
                a, b = want.view(np.float32).astype(np.float64), got.view(np.float32).astype(np.float64)
                tol = regression_tolerance(model, probes, a)
                row["parity"] = {"n": len(probes), "mismatches": int((np.abs(a - b) > tol).sum()),
                                 "max_rel_err": float((np.abs(a - b) / np.maximum(1.0, np.abs(a))).max())}
            row["score"] = score(model, is_clf, got[: len(Xte)], ref, yte)
            row["x86_ns"] = x86_ns(w, Xte)
            tb.write_cases(w / "cases.h", Xt, REPS)
            row["cores"] = {}
            for c in cores:
                r = tb.measure(w, c, [w / ref.adapter], ref.include_dirs, len(Xt), REPS, baseline[c], flags)
                if is_clf:
                    same = np.array_equal(r["pred"], got[: len(Xt)])
                else:  # an FPU may contract or reorder float operations, so compare with the tolerance
                    h = got[: len(Xt)].view(np.float32).astype(np.float64)
                    t = r["pred"].view(np.float32).astype(np.float64)
                    same = bool(np.all(np.abs(h - t) <= 2 * regression_tolerance(model, Xt, h)))
                row["cores"][c] = {"flash": r["flash"], "ram_static": r["ram_static"], "stack": r["stack"],
                                   "insn": round(r["insn"], 1), "same_as_host": bool(same)}
            row["supported"] = True
        except Exception as exc:
            row.update(supported=False, reason=f"build or run failed: {str(exc).strip()[-300:]}")
        rows.append(row)
    shutil.rmtree(work, ignore_errors=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="one seed, wine and diabetes only; writes compare_quick.json")
    ap.add_argument("--jobs", type=int, default=mp.cpu_count())
    args = ap.parse_args()

    import refs
    import sklearn
    import target_build as tb

    import sklearn2c

    seeds = SEEDS[:1] if args.quick else SEEDS
    clf = ["wine"] if args.quick else CLASSIFICATION
    cores = list(tb.CORES)
    root = tempfile.mkdtemp(prefix="sklearn2c_compare_")
    jobs = [(d, "classification", m, s, root, cores) for d in clf for s in seeds for m in models("classification", s)]
    jobs += [(d, "regression", m, s, root, cores) for d in REGRESSION for s in seeds for m in models("regression", s)]
    t0 = time.time()
    rows = []
    with mp.Pool(args.jobs) as pool:
        for i, part in enumerate(pool.imap_unordered(run_job, jobs), 1):
            rows.extend(part)
            print(f"[{i}/{len(jobs)}] {part[0]['dataset']} {part[0]['model']} seed {part[0]['seed']}", flush=True)
    shutil.rmtree(root, ignore_errors=True)
    rows.sort(key=lambda r: (r["dataset"], r["model"], r["seed"], r.get("tool", "")))

    def tool_version(cmd):
        return subprocess.run(cmd, capture_output=True, text=True).stdout.splitlines()[0]

    meta = {
        "tl2cgen_marks_missing": refs.TL2CGEN_MARKS_MISSING,
        "seeds": seeds, "datasets": clf + REGRESSION, "target_rows": N_TARGET, "target_reps": REPS,
        "opt": tb.OPT, "cores": {k: {"name": v["name"], "flags": v["flags"], "qemu_machine": v["machine"]}
                                 for k, v in tb.CORES.items()},
        "versions": {"sklearn2c": sklearn2c.__version__, "scikit-learn": sklearn.__version__,
                     "numpy": np.__version__, **refs.versions(),
                     "arm-none-eabi-gcc": tool_version(["arm-none-eabi-gcc", "--version"]),
                     "qemu": tool_version(["qemu-system-arm", "--version"]),
                     "host": f"{platform.machine()}, {tool_version(['gcc', '--version'])}"},
        "minutes": round((time.time() - t0) / 60, 1),
    }
    OUT.mkdir(exist_ok=True)
    out = OUT / ("compare_quick.json" if args.quick else "compare.json")
    out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1) + "\n")
    errors = [r for r in rows if "error" in r]
    print(f"wrote {out}: {len(rows)} rows, {len(errors)} failed jobs, {meta['minutes']} min")
    for r in errors:
        print(r["dataset"], r["model"], r["seed"], r["error"])


if __name__ == "__main__":
    main()
