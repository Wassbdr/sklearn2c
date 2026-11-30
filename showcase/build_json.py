#!/usr/bin/env python3
"""Write showcase/showcase.json from the measured results (no hand-typed numbers)."""
import json
import platform
from collections import defaultdict
from statistics import median
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
cmp_ = json.loads((ROOT / "benchmarks" / "results" / "compare.json").read_text())
summ = json.loads((ROOT / "benchmarks" / "results" / "compare_summary.json").read_text())
meta = cmp_["meta"]
rows = [r for r in cmp_["rows"] if r.get("supported")]
tests = (ROOT / "showcase" / "results" / "pytest.txt").read_text().strip().splitlines()[-1]
par = summ["parity"]
CMD = "python benchmarks/compare.py && python benchmarks/report.py --summary"
data = (f"scikit-learn datasets {', '.join(meta['datasets'])}; seeds {', '.join(map(str, meta['seeds']))}; "
        "same fitted estimator for every tool")
build = "arm-none-eabi-gcc 10.3.1 -Os, linked firmware minus an empty firmware; Cortex-M0+, M4F, M7"
qemu = "QEMU 6.2.0 mps2 boards, -icount shift=0: executed instructions, not cycle-accurate"


def wins(key, k):
    w, n = summ[key][k]
    return f"{w} / {n}"


def wins_of(v):
    return f"{v[0]} / {v[1]}"


def med(model, tool, core, k):
    v = [r["cores"][core]["ram_static"] + r["cores"][core]["stack"] if k == "ram" else r["cores"][core][k]
         for r in rows if r["model"] == model and r["tool"] == tool]
    return f"{median(v):,.0f}"


def loss(q):
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[(r["dataset"], r["model"])][r["tool"]].append(r["score"])
    d = [sum(t["sklearn2c"]) / len(t["sklearn2c"]) - sum(t[q]) / len(t[q]) for t in by.values() if q in t]
    return f"mean {sum(d) / len(d):+.4f}, worst {max(d):+.4f}"


refs = ", ".join(f"{t} {par[t]['mismatches']:,} / {par[t]['inputs']:,}" for t in ["m2cgen", "emlearn", "micromlgen", "tl2cgen"])
RF = "RandomForestClassifier"
results = [
    {"label": f"Compiled-C outputs that differ from scikit-learn predict(), {par['sklearn2c']['models']} models",
     "value": f"{par['sklearn2c']['mismatches']} / {par['sklearn2c']['inputs']:,} inputs", "command": CMD,
     "setup": f"{data}; test rows + 1000 random rows + inputs on, below and above every split value + NaN rows for HistGradientBoosting; "
              "labels exact, regression within 1e-5 relative (1e-4 for MLP regressors)"},
    {"label": "Same check for the reference tools (inputs that differ / checked)", "value": refs, "command": CMD,
     "setup": f"{data}; m2cgen 0.10.0, emlearn 0.23.2, micromlgen 1.1.28, tl2cgen 1.0.0, default options"},
    {"label": "Runs with less flash than the reference", "value": wins("sklearn2c", "flash"), "command": CMD,
     "setup": f"{data}; one run per (dataset, model, seed, core, reference); {build}"},
    {"label": "Runs with less RAM (static + peak stack) than the reference", "value": wins("sklearn2c", "ram"),
     "command": CMD, "setup": f"{data}; {build}; stack painted and read back in QEMU"},
    {"label": "Runs with fewer instructions per prediction than the reference", "value": wins("sklearn2c", "insn"),
     "command": CMD, "setup": f"{data}; {qemu}"},
    {"label": "Same three counts against references that return the scikit-learn output on every input",
     "value": " ; ".join(f"{n} {wins('sklearn2c, exact references', k)}"
                         for k, n in [("flash", "flash"), ("ram", "RAM"), ("insn", "instructions")]),
     "command": CMD, "setup": f"{data}; {build}; {qemu}"},
    {"label": "Same semantics: runs where sklearn2c --vote majority is smaller than emlearn / micromlgen "
              "(flash, RAM, instructions)",
     "value": " ; ".join(f"{ref} " + ", ".join(wins_of(summ["majority"][f"{ref}, all"][k]) for k in ("flash", "ram", "insn"))
                         for ref in ("emlearn", "micromlgen")),
     "command": CMD, "setup": f"{data}; forest classifiers only; {build}; {qemu}; sklearn2c --vote majority differs "
                              f"from the majority-vote reference on {summ['majority_agreement']['sklearn2c majority']['mismatches']} "
                              f"of {summ['majority_agreement']['sklearn2c majority']['inputs']:,} inputs"},
    {"label": f"{RF} (10 trees) on Cortex-M0+, median flash / RAM / instructions",
     "value": " / ".join(med(RF, "sklearn2c", "m0plus", k) for k in ("flash", "ram", "insn")) + " (emlearn "
              + " / ".join(med(RF, "emlearn", "m0plus", k) for k in ("flash", "ram", "insn")) + ", m2cgen "
              + " / ".join(med(RF, "m2cgen", "m0plus", k) for k in ("flash", "ram", "insn")) + ")",
     "command": CMD, "setup": f"{data}; {build}; {qemu}; Cortex-M0+ binary on the mps2-an385 board"},
    {"label": "Fixed-point score loss against float, per (dataset, model), mean over seeds",
     "value": f"int16: {loss('sklearn2c int16')}; int8: {loss('sklearn2c int8')}", "command": CMD,
     "setup": f"{data}; test accuracy (R^2 for diabetes); calibrated on the training split"},
    {"label": "Test suite (pytest, compiles every model with gcc)", "value": tests,
     "command": "python -m pytest", "setup": f"python {platform.python_version()}, scikit-learn "
                                             f"{meta['versions']['scikit-learn']}, {meta['versions']['host']}"},
]

doc = {
    "slug": "sklearn2c",
    "title": "sklearn2c",
    "tagline": "Transpile fitted scikit-learn models to plain C99 for microcontrollers, with the same predictions "
               "as scikit-learn, checked against the compiled code and measured against four other tools.",
    "problem": "scikit-learn does not run on a microcontroller, and existing transpilers either cover few model "
               "types, return labels that differ from predict() on forests with mixed leaves, or spend flash and "
               "stack on double arithmetic that a Cortex-M0+ has to emulate.",
    "approach": "sklearn2c reads the fitted parameters and emits one C99 file with const tables and "
                "predict(const float *x). Tree splits are the largest float32 at or below the float64 threshold, "
                "compared as integer bit patterns, so every input takes the scikit-learn branch without an FPU. "
                "Forest classifiers vote in integers and fall back to emulated binary64 only inside the rounding "
                "margin; --vote majority is an opt-in one-vote-per-tree mode. Scalers in a Pipeline are folded into split values and first-layer weights. Each result "
                "is checked by compiling the C, on the host through ctypes and on Cortex-M firmware in QEMU.",
    "stack": ["Python", "scikit-learn", "NumPy", "C99", "gcc", "arm-none-eabi-gcc", "QEMU", "ctypes", "pytest",
              "GitHub Actions"],
    "demo": {
        "gif": "showcase/demo.gif", "mp4": "showcase/videos/demo.mp4", "explainer": "showcase/videos/explainer.mp4",
        "poster": "showcase/poster.png", "media": "showcase/media.json", "kind": "live",
        "caption": "Real terminal runs. GIF: export a tree to C, check it against scikit-learn, run a wine forest as "
                   "bare-metal Cortex-M0+ firmware in QEMU. demo.mp4 adds training, int8 export and the comparison "
                   "with m2cgen, emlearn, micromlgen and TL2cgen. explainer.mp4 is drawn by code from the results.",
    },
    "reproduce": ["pip install '.[test,bench]'", "python -m pytest",
                  "python benchmarks/compare.py && python benchmarks/report.py --summary",
                  "bash showcase/make_showcase.sh", "bash showcase/make_showcase.sh --video"],
    "results": results,
    "limits": [
        "Not smaller than every reference in every run: in the default exact mode, forests with mixed leaves "
        "take more flash than emlearn and micromlgen, which take a majority vote that does not reproduce "
        "predict(); with --vote majority sklearn2c is smaller in flash in every run but still loses RAM on "
        "Cortex-M4F and M7 in some runs and instructions to micromlgen on Cortex-M7.",
        "Instruction counts come from QEMU and are not cycle counts; no measurement on hardware. The Cortex-M0+ "
        "binary runs on a Cortex-M3 board model because QEMU has no Cortex-M0+ board.",
        "Fixed-point output is not label-exact, and on Cortex-M0+ its integer front end still makes it slower "
        "than float for tree models.",
        "Integer class labels only (int32); string labels must be encoded with LabelEncoder first.",
        "NaN (missing value) routing for HistGradientBoosting only; no categorical splits, no kernel SVM, KNN or predict_proba output; "
        "pipelines accept StandardScaler and MinMaxScaler steps only.",
        "Linear classifiers accumulate in float32: inputs within the rounding bound of the decision boundary "
        "can flip label.",
    ],
    "role": "Started as a team project. I now develop and maintain it alone.",
    "repo": "https://github.com/Wassbdr/sklearn2c",
}
(ROOT / "showcase" / "showcase.json").write_text(json.dumps(doc, indent=2) + "\n")
print("wrote showcase/showcase.json")
