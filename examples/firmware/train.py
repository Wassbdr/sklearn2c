#!/usr/bin/env python3
"""Tutorial step 1: train on the wine dataset, write model.c and a few test rows for the firmware.

    python examples/firmware/train.py [--quantize int16|int8] [--out DIR]

Writes model.c (model_predict), rows.h (test inputs) and expected.txt (scikit-learn labels).
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

import sklearn2c

SEED = 0
N_ROWS = 20


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quantize", choices=["int16", "int8"])
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X, y = load_wine(return_X_y=True)
    X = X.astype(np.float32)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)
    model = RandomForestClassifier(n_estimators=20, random_state=SEED).fit(X_train, y_train)

    kw = {"quantize": args.quantize, "calibration": X_train} if args.quantize else {}
    src = sklearn2c.transpile(model, prefix="model", **kw)
    report = sklearn2c.verify_predictions(model, src, X_test, prefix="model", **kw)
    print(report.summary())
    (out / "model.c").write_text(src)

    rows = X_test[:N_ROWS]
    body = ",\n".join("    {" + ", ".join(f"{float(v)!r}f" for v in r) + "}" for r in rows)
    (out / "rows.h").write_text(
        f"#define N_ROWS {len(rows)}\n#define N_FEATURES {rows.shape[1]}\n"
        f"static const float ROWS[N_ROWS][N_FEATURES] = {{\n{body}\n}};\n")
    (out / "expected.txt").write_text("".join(f"{int(v)}\n" for v in model.predict(rows)))
    print(f"wrote {out / 'model.c'}, {out / 'rows.h'}, {out / 'expected.txt'} "
          f"(test accuracy {model.score(X_test, y_test):.3f})")


if __name__ == "__main__":
    main()
