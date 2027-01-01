#!/usr/bin/env python3
"""showcase/poster.png (1280x720): Python model | generated C | parity table.

Everything is computed here: the model is trained (seed 0), transpiled, and the
numbers are read from benchmarks/results/compare_summary.json and compare.md, written by report.py."""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples"))
from train_fault_classifier import make_data  # noqa: E402

from sklearn.model_selection import train_test_split  # noqa: E402

from sklearn2c import transpile, verify_predictions  # noqa: E402

sys.path.insert(0, str(ROOT / "showcase" / "video"))
from style import ACCENT as ACC, BAD, BG, DIM, FG, LINE, OK, PANEL, use_matplotlib_font  # noqa: E402

MONO = use_matplotlib_font()
plt.rcParams["font.family"] = MONO

X, y = make_data()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
model = DecisionTreeClassifier(max_depth=5, random_state=0).fit(Xtr, ytr)  # as in the example
report = verify_predictions(model, X=Xte)
c_lines = transpile(model).splitlines()
start = next(i for i, l in enumerate(c_lines) if "model_index(const float *x) {" in l)
c_snippet = (["/* splits compare float bit patterns", "   as integers: no FPU needed */"] + [l.replace("static inline ", "").split(" /* x[")[0] for l in c_lines[start:start + 11]]
             + ["        ...", "}", ""] + c_lines[-3:])

py = """import joblib
from sklearn.tree import DecisionTreeClassifier

# synthetic vibration data (seed 0)
# features: rms_g, peak_g, kurtosis, temp_c
# labels: 10 healthy, 20 imbalance,
#         30 bearing wear
model = DecisionTreeClassifier(max_depth=5)
model.fit(X_train, y_train)
joblib.dump(model, "fault_tree.joblib")
""".splitlines() + ["", "$ sklearn2c fault_tree.joblib \\", "    -o fault_tree.c \\", "    --verify-data fault_test.csv",
                    report.summary().split(" (")[0], "(" + report.summary().split(" (", 1)[1]]

summ = json.loads((ROOT / "benchmarks" / "results" / "compare_summary.json").read_text())
compare_md = (ROOT / "benchmarks" / "results" / "compare.md").read_text()

fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
fig.text(0.03, 0.93, "sklearn2c", color=ACC, fontsize=30, weight="bold")
fig.text(0.235, 0.935, "scikit-learn models -> plain C for microcontrollers,\n"
         "same predictions, checked against the compiled code", color=FG, fontsize=13, va="center")


def panel(x, w, title, lines, size=9.6, colors=None):
    ax = fig.add_axes([x, 0.10, w, 0.76])
    ax.set_facecolor(PANEL)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(LINE)
    ax.set_title(title, color=DIM, fontsize=11, loc="left")
    for i, line in enumerate(lines):
        col = (colors or {}).get(i, FG)
        ax.text(0.03, 0.97 - i * 0.045, line, color=col, fontsize=size, family=MONO,
                va="top", transform=ax.transAxes)


py_colors = {i: DIM for i, l in enumerate(py) if l.startswith("#")}
py_colors.update({len(py) - 2: OK, len(py) - 1: OK})
panel(0.03, 0.285, "Python (train_fault_classifier.py)", py, 8.4, py_colors)
panel(0.33, 0.30, "generated C (fault_tree.c)", c_snippet, 8.8,
      {i: ACC for i, l in enumerate(c_snippet) if "return MODEL_CLASSES" in l or "MODEL_CLASSES" in l})

ax = fig.add_axes([0.645, 0.10, 0.335, 0.76])
ax.set_facecolor(PANEL); ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_color(LINE)
ax.set_title("against four tools, same fitted models", color=DIM, fontsize=11, loc="left")


def text(x, y, t, color=FG, ha="left", size=9.3):
    ax.text(x, y, t, color=color, fontsize=size, ha=ha, transform=ax.transAxes, family=MONO)


par = summ["parity"]
text(0.03, 0.95, "inputs that differ from predict()", DIM)
for i, t in enumerate(["sklearn2c", "m2cgen", "emlearn", "micromlgen", "tl2cgen"]):
    y = 0.895 - i * 0.052
    bad = par[t]["mismatches"]
    text(0.03, y, t, ACC if t == "sklearn2c" else FG)
    shown = "remeasuring" if bad is None else f"{bad:,}"
    text(0.97, y, f"{shown} / {par[t]['inputs']:,}", OK if bad == 0 else BAD, "right")

text(0.03, 0.60, "runs where sklearn2c is smaller", DIM)
xs = [0.03, 0.55, 0.76, 0.97]
for x, h in zip(xs, ["reference", "flash", "RAM", "instr."]):
    text(x, 0.548, h, DIM, "left" if x < 0.1 else "right")
wins = {}
for ref in ["m2cgen", "emlearn", "micromlgen", "tl2cgen"]:
    # the first "wins / runs" table of compare.md is the default build
    row = re.search(rf"^\| {ref} \| (\d+) / (\d+) \| (\d+) / (\d+) \| (\d+) / (\d+) \|$", compare_md, re.M)
    n = [int(v) for v in row.groups()]
    wins[ref] = {"flash": n[0:2], "ram": n[2:4], "insn": n[4:6]}
for k in ("flash", "ram", "insn"):
    assert [sum(w[k][i] for w in wins.values()) for i in (0, 1)] == summ["sklearn2c"][k], k
table = [(ref, [f"{w[k][0]}/{w[k][1]}" for k in ("flash", "ram", "insn")]) for ref, w in wins.items()]
table.append(("all", [f"{summ['sklearn2c'][k][0]}/{summ['sklearn2c'][k][1]}" for k in ("flash", "ram", "insn")]))
exact = summ["sklearn2c, exact references"]
table.append(("exact refs", ["n/a" if exact[k] is None else f"{exact[k][0]}/{exact[k][1]}" for k in ("flash", "ram", "insn")]))
for i, (name, vals) in enumerate(table):
    y = 0.496 - i * 0.052
    for x, v in zip(xs, [name, *vals]):
        text(x, y, v, FG, "left" if x < 0.1 else "right")
meta = summ["meta"]
for i, line in enumerate([  # one call per line: the height of a multi-line text depends on the matplotlib version
        f"data: {', '.join(meta['datasets'])}",
        f"seeds {', '.join(map(str, meta['seeds']))}; Cortex-M0+, M4F, M7",
        "flash, RAM: arm-none-eabi-gcc -Os, linked",
        "instructions: QEMU -icount, not cycles",
        "exact refs: reference equals predict()"]):
    text(0.03, 0.145 - i * 0.03, line, DIM, size=8.4)
p = par["sklearn2c"]
fig.text(0.03, 0.045, f"{p['inputs']:,} inputs compared across {p['models']} models, {p['mismatches']} mismatches.   "
         "pip install .  ->  sklearn2c model.joblib -o model.c --verify", color=FG, fontsize=11)
out = ROOT / "showcase" / "poster.png"
fig.savefig(out, dpi=100, facecolor=BG)
print(f"wrote {out.relative_to(ROOT)}")
