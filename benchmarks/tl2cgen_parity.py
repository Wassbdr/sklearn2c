"""tl2cgen parity only, on the benchmark's models and inputs: old adapter and fixed one, one process."""
import json, shutil, sys, tempfile, warnings
from dataclasses import replace
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "benchmarks"), str(REPO)]
import compare
import refs
import sklearn
from sklearn.model_selection import train_test_split

import sklearn2c

NEW = ("        if (x[i] != x[i]) data[i].missing = -1;\n        else data[i].fvalue = x[i];\n")
out = {"versions": {"sklearn": sklearn.__version__, "numpy": np.__version__, **refs.versions()}, "rows": []}
jobs = [(d, "classification", m, s) for d in compare.CLASSIFICATION for s in compare.SEEDS
        for m in compare.models("classification", s)]
jobs += [(d, "regression", m, s) for d in compare.REGRESSION for s in compare.SEEDS
         for m in compare.models("regression", s)]
for dataset, task, name, seed in jobs:
    if "Pipeline" in name or "+" in name or not any(k in name for k in ("Forest", "Trees", "Boosting", "DecisionTree")):
        continue
    X, y = compare.load(dataset)
    Xtr, Xte, ytr, _ = train_test_split(X, y, test_size=0.25, random_state=seed)
    model = compare.models(task, seed)[name].fit(Xtr, ytr)
    probes = np.vstack([Xte, sklearn2c.probe_inputs(model, seed=seed, X_ref=Xtr)]).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        try:
            ref = refs.generate("tl2cgen", model, work)
        except refs.Unsupported:
            continue
        adapter = (work / ref.adapter).read_text()
        assert adapter.count(NEW) == 1
        row = {"dataset": dataset, "model": name, "seed": seed, "n": len(probes),
               "nan_inputs": int(np.isnan(probes).any(axis=1).sum())}
        want = refs.expected(model, ref, probes)
        for label, text in (("new", adapter), ("old", adapter.replace(NEW, "        data[i].fvalue = x[i];\n"))):
            # one directory per variant: dlopen keeps the first library loaded from a path
            vdir = work.parent / (work.name + "_" + label)
            shutil.copytree(work, vdir)
            (vdir / ref.adapter).write_text(text)
            got = refs.host_predict(vdir, replace(ref, include_dirs=[str(vdir / "tl2cgen_model")]), probes)
            shutil.rmtree(vdir)
            if task == "classification":
                bad = want != got
            else:
                from sklearn2c.parity import regression_tolerance
                w, g = want.view(np.float32).astype(np.float64), got.view(np.float32).astype(np.float64)
                bad = ~(np.abs(w - g) <= regression_tolerance(model, probes, w))
            row[label] = int(bad.sum())
        out["rows"].append(row)
    print(len(out["rows"]), dataset, name, seed, row["old"], row["new"], flush=True)
rows = out["rows"]
for k in ("old", "new"):
    out[k] = {"models": len(rows), "models_with_mismatch": sum(r[k] > 0 for r in rows),
              "mismatches": sum(r[k] for r in rows), "inputs": sum(r["n"] for r in rows)}
    print(k, out[k])
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
