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
- `docs/tutorial.md` and `examples/firmware/`: a model in a bare-metal firmware, run in QEMU.

Changed
- Trees compare IEEE-754 bit patterns with integer instructions; no FPU or soft-float
  call on the split path.
- Forest classifiers vote in integers. Pure-leaf forests count votes; mixed-leaf forests sum
  fixed-point probabilities and recompute in emulated binary64 only when the lead is within
  the rounding margin, so labels still equal `predict()`.
- Each tree is its own function (`SKLEARN2C_NOINLINE`), which keeps the stack small.
  Compile with `-DSKLEARN2C_NOINLINE=` to let the compiler merge them.
- `<PREFIX>_CLASSES` is emitted only when the labels are not `0..n-1`.
- MLP regressors use a tolerance of 1e-4 (`sklearn2c.parity.MLP_RTOL`); other regressors
  keep 1e-5.

## 0.2.0

- Classifiers return the labels in `classes_`, not class indices.
- `verify_predictions` compiles the generated C and compares it with scikit-learn.
- CLI (`sklearn2c model.joblib -o model.c --verify`), parity tests in CI, Cortex-M4 link example.
