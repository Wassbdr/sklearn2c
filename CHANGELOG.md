# Changelog

## 0.3.0 (unreleased)

Added
- `GradientBoostingClassifier/Regressor`, `HistGradientBoostingClassifier/Regressor`,
  `MLPClassifier/Regressor`.
- `Pipeline` with `StandardScaler` and `MinMaxScaler` steps. Scalers are folded into the
  split values of trees and into the first layer of linear models and MLPs.
- Fixed point: `transpile(model, quantize="int16" | "int8", calibration=X)` and
  `sklearn2c --quantize int8 --calibration X.npy`. Adds `<prefix>_quantize` and
  `<prefix>_predict_q`.
- `benchmarks/compare.py` and `benchmarks/report.py`: flash, RAM and instructions per
  prediction on Cortex-M0+, M4F and M7 (arm-none-eabi-gcc, QEMU) against m2cgen, emlearn,
  micromlgen and TL2cgen.
- `transpile(model, vote="majority")` and `sklearn2c --vote majority` for forest classifiers:
  one vote per tree, the rule emlearn and micromlgen use. Opt-in; the reference for
  `--verify` is `sklearn2c.majority_vote_predict`. The default still equals `predict()`.
- `HistGradientBoosting` models route NaN inputs as scikit-learn routes missing values.
  `-DSKLEARN2C_FINITE_INPUTS` removes the tests.
- `make -C examples/firmware show` prints each firmware label next to the scikit-learn label;
  `benchmarks/report.py --bars` prints flash and RAM per core as text bars.
- `docs/tutorial.md` and `examples/firmware/`: a model in a bare-metal firmware, run in QEMU.

Fixed
- The benchmark adapter passed NaN to TL2cgen without its `missing = -1` marker. Remeasured: TL2cgen
  differs on 2 of 188,092 inputs (1 model of 72), not 1,433 (16 models).
- `benchmarks/report.py --summary` and `showcase/make_poster.py` work from a clean clone: they read the
  committed results when the raw runs (`compare.json`) are absent.

Removed
- `transpile_simple_model.py`: use `sklearn2c model.joblib -o generated_model.c --main --verify`.

Changed
- Trees compare IEEE-754 bit patterns with integer instructions; no FPU or soft-float
  call on the split path.
- Forest classifiers vote in integers. Pure-leaf forests count votes; mixed-leaf forests sum
  fixed-point probabilities and recompute in emulated binary64 only when the lead is within
  the rounding margin, so labels still equal `predict()`.
- Mixed-leaf forests store class counts (one byte per class when they fit) and one
  reciprocal per distinct leaf instead of fixed-point rows plus binary64 rows.
- `<prefix>_quantize` uses integer arithmetic on the float bit pattern: no soft-float call
  on cores without an FPU. `Quantizer.quantize` is the same arithmetic, bit for bit.
- Linear models with a coefficient table unroll the dot product by 16 on cores with an FPU
  (`SKLEARN2C_UNROLL`), keeping the order of additions.
- Each tree is its own function (`SKLEARN2C_NOINLINE`), which keeps the stack small.
  Compile with `-DSKLEARN2C_NOINLINE=` to let the compiler merge them.
- `<PREFIX>_CLASSES` is emitted only when the labels are not `0..n-1`.
- MLP regressors use a tolerance of 1e-4 (`sklearn2c.parity.MLP_RTOL`); other regressors
  keep 1e-5.

## 0.2.0

- Classifiers return the labels in `classes_`, not class indices.
- `verify_predictions` compiles the generated C and compares it with scikit-learn.
- CLI (`sklearn2c model.joblib -o model.c --verify`), parity tests in CI, Cortex-M4 link example.
