# sklearn2c

A small microcontroller cannot run Python. sklearn2c turns a fitted scikit-learn model into one C file that runs there and gives the same answers as `model.predict()`.

The C99 file has no dependencies. Trees, forests, gradient boosting, linear models, MLPs and scaler pipelines are supported, in `float` (default) or `int16`/`int8` fixed point. sklearn2c can compile the file with gcc and compare it with scikit-learn input by input.

**Result:** on 153 models fitted on five small datasets that ship with scikit-learn, the compiled C differed from `predict()` on 0 of 283,523 inputs ([report](benchmarks/results/compare.md)). "Same" means identical class labels, and regression values within a rounding tolerance. The exceptions are listed under [Limits](#limits).

![sklearn2c exports a tree to C, checks it against predict() and runs a forest as Cortex-M0+ firmware in QEMU (real run)](showcase/demo.gif)

| [![demo video: train, export, verify, firmware in QEMU, comparison](showcase/videos/demo_still.png)](showcase/videos/demo.mp4) | [![explainer video: a decision tree becomes integer compares in C](showcase/videos/explainer_still.png)](showcase/videos/explainer.mp4) |
|---|---|
| [Demo](showcase/videos/demo.mp4): the full run in a terminal, with captions (its comparison still shows the old TL2cgen count and the old counts against exact references) | [Explainer](showcase/videos/explainer.mp4): how a tree becomes integer compares, the packed vote, flash and RAM (its chart says 10 trees, the measured forests have 20; its last screen shows the old TL2cgen count) |

## Quickstart

Needs Python 3.9 or later, and gcc on `PATH` for `--verify`. Install from this repository: the name `sklearn2c` on PyPI belongs to [another project](https://github.com/EmbeddedML/sklearn2c), so `pip install sklearn2c` does not install this tool.

```bash
git clone https://github.com/Wassbdr/sklearn2c && cd sklearn2c
python3 -m venv .venv && . .venv/bin/activate
pip install .
python examples/train_fault_classifier.py        # synthetic sensor data, labels 10/20/30 -> fault_tree.joblib
sklearn2c fault_tree.joblib -o fault_tree.c --verify-data fault_test.csv --selftest fault_selftest.c
gcc -std=c99 -Wall -Wextra -Werror fault_tree.c fault_selftest.c -o fault_selftest && ./fault_selftest
```

## Measured parity and Cortex-M0+ footprint

Evaluated on 153 fitted models across five scikit-learn datasets (`iris`, `wine`, `breast_cancer`, `digits`, `diabetes`; seeds `0, 1, 2`), passing the exact same fitted estimator to every transpiler ([full report, `--vote majority` comparison and int16/int8 accuracy tables](benchmarks/results/compare.md)). Regenerate with `pip install '.[bench]' && python benchmarks/compare.py && python benchmarks/report.py --summary` (about 16 min; needs gcc, `arm-none-eabi-gcc` with newlib and `qemu-system-arm`). Without the ARM tools, `python benchmarks/report.py --bars` prints the random forest flash and RAM from the committed summary.

### 1. Parity with `scikit-learn` (`predict()`)

Checked on compiled C binaries across test rows, random probes, exact float32 split boundaries (`<= cut` vs `+1 ulp`), and `NaN` rows for `HistGradientBoosting`:

| Tool | Models converted | Models with a mismatch | Inputs that differ / checked |
|---|---:|---:|---:|
| **sklearn2c** | **153** | **0** | **0 / 283,523** |
| m2cgen `0.10.0` | 84 | 1 | 2 / 158,826 |
| emlearn `0.23.2` | 69 | 55 | 9,175 / 141,465 |
| micromlgen `1.1.28` | 54 | 14 | 7,347 / 97,440 |
| tl2cgen `1.0.0` | 72 | 1 | 2 / 188,092 |

TL2cgen parity was remeasured on 2027-01-01 with `python benchmarks/tl2cgen_parity.py` (Python 3.10, scikit-learn 1.7.2, gcc 15.2). An earlier version of this table gave 16 models and 1,433 inputs: the benchmark adapter passed NaN to TL2cgen without its `missing = -1` marker. That was our error, not TL2cgen's.

Each reference runs with its default options, except emlearn on trees and forests (`method="inline"`, `dtype="float"`), through the adapters in [`benchmarks/refs.py`](benchmarks/refs.py). These tools do not all aim at what is measured here. By default emlearn and micromlgen give one vote per tree (compared like for like with `--vote majority` below). emlearn also has a weighted vote (`leaf_bits` 3 to 8), which was not measured. m2cgen targets many languages, and TL2cgen is a general tree compiler rather than a microcontroller tool. Part of the micromlgen count comes from binary `LogisticRegression`, where version 1.1.28 returns the other class.

Across all 837 `(dataset, model, seed, core, reference)` pairs on Cortex-M0+, M4F and M7 (`arm-none-eabi-gcc -Os`, QEMU `mps2`), `sklearn2c` uses strictly less flash on **758 / 837** runs, less RAM (static + painted peak stack) on **725 / 837**, and fewer instructions on **767 / 837**. Against references that agree with `predict()` on every checked input, the counts are **622 / 624** flash, **597 / 624** RAM and **606 / 624** instructions.

The TL2cgen programs that were measured did not test for that marker, so they were slightly shorter than with the fixed adapter. Its flash, RAM and instruction figures, and the wins against it, come from those programs and have not been remeasured. The missing test does not count in sklearn2c's favour.

### 2. Representative Cortex-M0+ footprint (flash B / RAM B / QEMU instructions)

Medians across datasets and seeds on ARMv6-M (`-Os`, no FPU). Forests have 20 trees; every model is defined in [`benchmarks/compare.py`](benchmarks/compare.py):

| Estimator family | **sklearn2c** | m2cgen | emlearn | micromlgen | tl2cgen |
|---|---:|---:|---:|---:|---:|
| `DecisionTreeClassifier` | **142 / 12 / 20** | 1,224 / 296 / 984 | 706 / 76 / 218 | 1,568 / 56 / 224 | n/a |
| `RandomForestClassifier` | **3,376 / 32 / 441** | 10,512 / 1,224 / 11,321 | 4,774 / 92 / 3,274 | 6,506 / 116 / 4,222 | 14,206 / 324 / 11,583 |
| `HistGradientBoostingClassifier` | **16,756 / 48 / 2,110** | n/a | n/a | n/a | 25,952 / 404 / 25,704 |
| `LogisticRegression` | **3,496 / 88 / 7,040** | 6,744 / 356 / 15,240 | n/a | 3,716 / 272 / 9,157 | n/a |
| `MLPClassifier` | **3,790 / 208 / 76,536** | n/a | 9,004 / 560 / 86,191 | n/a | n/a |
| `Ridge` | **1,788 / 72 / 1,997** | 3,816 / 184 / 4,317 | n/a | n/a | n/a |

Where `sklearn2c` is larger: on mixed-leaf forests in default `exact` mode, preserving `predict()` class-probability sums takes more flash than one-vote-per-tree (`emlearn`/`micromlgen`). Passing `--vote majority` switches to one-vote-per-tree and wins **108 / 108** flash comparisons against `emlearn` (**72 / 72** vs `micromlgen`). It does not win RAM on 40 / 108 runs against `emlearn` and 14 / 72 against `micromlgen`, nor instructions on 29 / 72 runs against `micromlgen`, all on Cortex-M4F and M7.

## C ABI, `--selftest` and Python API

```c
#include <stdint.h>
extern int32_t model_predict(const float *x);   /* classifiers return classes_[idx]; regressors return float */

float x[4] = {0.41f, 1.2f, 3.9f, 41.0f};
int32_t fault = model_predict(x);               /* 10, 20 or 30 */
```

- **Zero runtime dependencies:** one C99 translation unit, `const` tables in flash, no `malloc`, no recursion, no mutable globals (`<stdint.h>` only; `<math.h>` only for `tanh`/`logistic` MLPs).
- **Target self-test (`--selftest FILE.c`):** emits a standalone 5-vector C99 harness with reference `scikit-learn` outputs (exact `int32_t` labels for classifiers, `REG_RTOL` / `MLP_RTOL` bounds for regressors) so you can compile and verify parity directly on your cross-compiler, simulator or target MCU (`PASS 5/5`).
- **Fixed-point quantization (`--quantize int8|int16 --calibration X.npy`):** exports integer `model_quantize` (pure integer bit-unpacking, zero soft-float calls) and `model_predict_q` (with `int8`, the `digits` `MLPClassifier` goes from 197,460 to 19,004 instructions on Cortex-M0+, and test accuracy from 0.9548 to 0.9533; [table](benchmarks/results/compare.md#fixed-point)).
- **Scaler folding:** `Pipeline` steps (`StandardScaler`, `MinMaxScaler`) are folded into split thresholds or first-layer weights at transpile time with zero runtime overhead.

```python
from sklearn2c import emit_selftest, transpile, verify_predictions

c_source = transpile(model, prefix="motor")
report = verify_predictions(model, c_source, X_test, prefix="motor")
assert report.ok, report.summary()
selftest_c = emit_selftest(model, X_test, prefix="motor")
```

## Numeric contract & bare-metal tutorial

- **Tree splits without FPU:** thresholds are lowered to the largest `float32 <= threshold` and compared on IEEE-754 integer bit patterns, matching `scikit-learn`'s `(double)x <= threshold` on every finite `float32` input without soft-float calls.
- **Tolerances:** labels must be identical on every checked input (linear models and MLPs have a rounding exception, see [Limits](#limits)); float regression matches within `1e-5 * max(1, |y|, sum|w_i x_i|)` (`1e-4` for multi-layer float32 MLPs).
- **Supported estimators:** `DecisionTree*`, `ExtraTree*`, `RandomForest*`, `ExtraTrees*`, `GradientBoosting*`, `HistGradientBoosting*` (numerical features, `NaN` routed), `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `LogisticRegression`, `RidgeClassifier`, `LinearSVC`, `MLPClassifier`, `MLPRegressor`, optionally behind `StandardScaler` / `MinMaxScaler`.
- **Firmware walkthrough ([`docs/tutorial.md`](docs/tutorial.md)):** [`examples/firmware/`](examples/firmware) links a 20-tree forest with bare-metal startup code and runs it on Cortex-M0+, M4F and M7 in QEMU (`cd examples/firmware && make check`).

## Limits

- Classifiers require integer-valued `classes_` in the `int32_t` range (encode string labels with `LabelEncoder` on the host).
- `NaN` routing is supported on `HistGradientBoosting` only. Other models, including a forest fitted on data with missing values, are transpiled without an error, and their answer on a `NaN` input is not guaranteed.
- Categorical splits, multi-output models, kernel SVMs, KNN and `predict_proba` are rejected explicitly.
- Linear classifiers and MLP classifiers compute in `float`. An input within rounding distance of a decision boundary can get another label than scikit-learn. For linear models, compiling with `-DSKLEARN2C_REAL=double` narrows that band ([measured](benchmarks/results/parity.md)).
- Fixed point (`int16`, `int8`) is not label-exact. `--verify` reports the rows that differ.
- Instruction counts come from QEMU `-icount` (executed instructions, not cycle-accurate hardware counters). `.joblib` files use pickle: load trusted artifacts only.

## License

MIT, see [`LICENSE`](LICENSE) and [`CHANGELOG.md`](CHANGELOG.md).
