# sklearn2c

**Turn a fitted scikit-learn model into one C99 file for a microcontroller, with the same predictions as `model.predict`, checked by compiling and running the C.** Trees, forests, gradient boosting, linear models, small MLPs and scaler pipelines; float by default, int16 or int8 on request.

![sklearn2c exports a tree to C, checks it against predict() and runs a forest as Cortex-M0+ firmware in QEMU (real run)](showcase/demo.gif)

| [![demo video: train, export, verify, firmware in QEMU, comparison](showcase/videos/demo_still.png)](showcase/videos/demo.mp4) | [![explainer video: a decision tree becomes integer compares in C](showcase/videos/explainer_still.png)](showcase/videos/explainer.mp4) |
|---|---|
| [Demo](showcase/videos/demo.mp4): the full run in a terminal, with captions | [Explainer](showcase/videos/explainer.mp4): how a tree becomes integer compares, the packed vote, flash and RAM |

```bash
pip install .                                    # Python >= 3.9; gcc on PATH for --verify
python examples/train_fault_classifier.py        # synthetic sensor data, labels 10/20/30 -> fault_tree.joblib
sklearn2c fault_tree.joblib -o fault_tree.c --verify-data fault_test.csv
```

## Key results

Same fitted estimator given to each tool, 153 models: iris, wine, breast_cancer, digits and diabetes from scikit-learn, seeds 0, 1, 2. Full report: [`benchmarks/results/compare.md`](benchmarks/results/compare.md).

**Parity with scikit-learn** (compiled C against `predict()`; test rows, random rows, inputs on, just below and just above every split value, and rows with NaN for `HistGradientBoosting`):

| tool | models converted | models with a mismatch | inputs that differ / checked |
|---|---:|---:|---:|
| **sklearn2c** | 153 | 0 | 0 / 283,523 |
| sklearn2c inline | 72 | 0 | 0 / 188,092 |
| m2cgen | 84 | 1 | 2 / 158,826 |
| emlearn | 69 | 55 | 9,175 / 141,465 |
| micromlgen | 54 | 14 | 7,347 / 97,440 |
| tl2cgen | 72 | 16 | 1,433 / 188,092 |

1,431 of the tl2cgen differences are `HistGradientBoosting` rows that contain NaN; on finite inputs it differs on 2.

**Exact against exact: size and speed** on Cortex-M0+, M4F and M7 (`arm-none-eabi-gcc -Os`, linked firmware minus an empty firmware; instructions counted in QEMU). sklearn2c here is the default build, which returns what `predict()` returns. Runs where it is strictly smaller than the reference, per (dataset, model, seed, core):

| reference | flash | RAM | instructions |
|---|---:|---:|---:|
| m2cgen | 252 / 252 | 252 / 252 | 252 / 252 |
| emlearn | 162 / 207 | 129 / 207 | 169 / 207 |
| micromlgen | 128 / 162 | 128 / 162 | 130 / 162 |
| tl2cgen | 216 / 216 | 216 / 216 | 216 / 216 |
| all | 758 / 837 | 725 / 837 | 767 / 837 |
| all, reference agrees with scikit-learn | 577 / 579 | 552 / 579 | 561 / 579 |

**Same semantics against same semantics.** emlearn and micromlgen let each tree of a forest classifier vote for one class, which is not `predict()` when leaves hold several classes. `sklearn2c --vote majority` emits that rule, so the forests can be compared like with like (36 forest classifiers; "mixed leaves" keeps the forests where the reference differs from `predict()`):

| tool | differs from the majority-vote reference | differs from `predict()` |
|---|---:|---:|
| sklearn2c `--vote majority` | 0 / 90,808 | 7,498 / 90,808 |
| emlearn | 641 / 90,808 | 7,957 / 90,808 |
| micromlgen | 0 / 55,948 | 3,918 / 55,948 |

| `--vote majority` strictly smaller than | forests | flash | RAM | instructions |
|---|---|---:|---:|---:|
| emlearn | all | 108 / 108 | 68 / 108 | 108 / 108 |
| emlearn | mixed leaves | 105 / 105 | 67 / 105 | 105 / 105 |
| micromlgen | all | 72 / 72 | 58 / 72 | 43 / 72 |
| micromlgen | mixed leaves | 33 / 33 | 25 / 33 | 19 / 33 |

Median on Cortex-M0+ for `RandomForestClassifier(min_samples_leaf=5)`, flash bytes / RAM bytes / instructions:

| dataset | model | sklearn2c exact | sklearn2c majority | emlearn | micromlgen |
|---|---|---:|---:|---:|---:|
| breast_cancer | RandomForestClassifier(min_samples_leaf=5) | 4,236 / 32 / 490 | 1,804 / 32 / 364 | 2,832 / 80 / 2,540 | 4,184 / 148 / 3,367 |
| digits | RandomForestClassifier(min_samples_leaf=5) | 40,216 / 100 / 2,492 | 15,532 / 60 / 984 | 21,196 / 112 / 5,724 | 22,612 / 120 / 6,129 |
| iris | RandomForestClassifier(min_samples_leaf=5) | 3,092 / 32 / 457 | 1,000 / 24 / 292 | 1,544 / 96 / 1,742 | 3,076 / 100 / 2,160 |
| wine | RandomForestClassifier(min_samples_leaf=5) | 3,668 / 32 / 505 | 1,380 / 24 / 332 | 2,068 / 104 / 2,093 | 3,428 / 132 / 2,714 |

sklearn2c is not smaller everywhere. The runs it loses are listed in the report; the main ones:

- Exact mode on mixed-leaf forests: keeping the class counts that reproduce `predict()` costs more flash than one label per leaf (table above), and more instructions on M4F and M7. `--vote majority` removes that cost and that guarantee.
- On Cortex-M4F and M7, emlearn forests use the FPU compare and need 16 to 24 bytes of stack where sklearn2c needs 16 to 44, and about 10% fewer instructions on regressor forests. With `--vote majority` the RAM loss to emlearn is 4 bytes or a tie.
- micromlgen inlines every tree into one function. On Cortex-M7 its random forests take fewer instructions than `--vote majority` (281 against 325 with `min_samples_leaf=5`), at 2 to 3 times the RAM on Cortex-M0+.

Median over datasets and seeds on Cortex-M0+, flash bytes / RAM bytes (static + peak stack) / instructions per prediction:

| model | sklearn2c | sklearn2c inline | m2cgen | emlearn | micromlgen | tl2cgen |
|---|---:|---:|---:|---:|---:|---:|
| DecisionTreeClassifier | 142 / 12 / 20 |  | 1,224 / 296 / 984 | 706 / 76 / 218 | 1,568 / 56 / 224 |  |
| ExtraTreesClassifier | 9,166 / 44 / 709 | 9,174 / 116 / 713 | 22,092 / 1,228 / 14,365 | 9,530 / 92 / 4,928 |  | 28,916 / 340 / 14,604 |
| GradientBoostingClassifier | 18,856 / 40 / 1,970 | 18,852 / 60 / 1,971 |  |  |  | 34,456 / 400 / 28,077 |
| HistGradientBoostingClassifier | 16,756 / 48 / 2,110 | 16,748 / 72 / 2,113 |  |  |  | 25,952 / 404 / 25,704 |
| LinearSVC | 3,496 / 88 / 7,057 |  | 6,744 / 356 / 15,277 |  |  |  |
| LogisticRegression | 3,496 / 88 / 7,040 |  | 6,744 / 356 / 15,240 |  | 3,716 / 272 / 9,157 |  |
| MLPClassifier | 3,790 / 208 / 76,536 |  |  | 9,004 / 560 / 86,191 |  |  |
| MinMaxScaler+MLPClassifier | 3,790 / 208 / 77,349 |  |  |  |  |  |
| RandomForestClassifier | 3,376 / 32 / 441 | 3,332 / 54 / 360 | 10,512 / 1,224 / 11,321 | 4,774 / 92 / 3,274 | 6,506 / 116 / 4,222 | 14,206 / 324 / 11,583 |
| RandomForestClassifier(min_samples_leaf=5) | 3,912 / 32 / 499 | 3,924 / 104 / 504 | 10,696 / 1,220 / 11,586 | 2,466 / 96 / 2,264 | 3,724 / 120 / 2,776 | 14,432 / 324 / 11,514 |
| StandardScaler+LogisticRegression | 3,496 / 88 / 7,068 |  |  |  |  |  |
| DecisionTreeRegressor | 980 / 16 / 28 |  | 2,916 / 180 / 688 | 2,652 / 56 / 292 | 2,788 / 68 / 347 |  |
| ExtraTreesRegressor | 21,536 / 56 / 877 | 21,744 / 80 / 805 | 41,560 / 384 / 9,689 | 28,792 / 88 / 6,631 |  | 46,652 / 216 / 10,574 |
| GradientBoostingRegressor | 9,028 / 56 / 1,292 | 8,180 / 88 / 1,069 |  |  |  | 20,872 / 192 / 15,935 |
| HistGradientBoostingRegressor | 12,504 / 56 / 1,563 | 12,308 / 104 / 1,412 |  |  |  | 21,744 / 200 / 17,924 |
| MLPRegressor | 2,964 / 192 / 36,521 |  |  |  |  |  |
| RandomForestRegressor | 20,276 / 56 / 878 | 20,200 / 72 / 792 | 37,500 / 368 / 9,671 | 27,404 / 80 / 6,587 | 35,168 / 108 / 9,942 | 42,884 / 224 / 10,740 |
| Ridge | 1,788 / 72 / 1,997 |  | 3,816 / 184 / 4,317 |  |  |  |
Instruction counts come from QEMU `-icount`; they count executed instructions and are not cycle-accurate. QEMU has no Cortex-M0+ board, so the ARMv6-M binary runs on the mps2-an385 (Cortex-M3) board. x86 latency is reported separately in the report and labelled as such.

```mermaid
flowchart LR
    A[fitted estimator<br/>or Pipeline] --> B[inspect_model<br/>allow-list, label check]
    B --> C[codegen<br/>const tables + model_predict]
    C --> D[model.c<br/>C99, no malloc]
    D --> E[host gcc + ctypes] --> H{equal to<br/>model.predict?}
    D --> I[arm-none-eabi-gcc] --> J[QEMU mps2<br/>flash, RAM, instructions]
```

## Using the generated C

```c
#include <stdint.h>
extern int32_t model_predict(const float *x);      /* classifiers: returns the label from classes_ */
/* regressors:  float model_predict(const float *x); */

float x[4] = {0.41f, 1.2f, 3.9f, 41.0f};           /* same feature order as model.fit(X) */
int32_t fault = model_predict(x);                   /* 10, 20 or 30, not a class index */
```

- One translation unit, `const` tables, no heap, no recursion, no global state. Only `<stdint.h>`; MLPs with `tanh` or `logistic` hidden units also need `<math.h>`.
- Classifiers also export `<prefix>_predict_index(x)`. `<PREFIX>_CLASSES` is emitted when the labels are not `0..n-1`.
- `--prefix motor` renames everything to `motor_predict`, so several models can share a firmware.
- `--main` appends a `main()` that reads features from `argv` for host testing.
- Each tree is its own non-inlined function, which keeps the stack small. `-DSKLEARN2C_NOINLINE=` lets the compiler merge them: fewer instructions, more stack (`sklearn2c inline` in the report).

### Python API

```python
from sklearn2c import transpile, verify_predictions

c_source = transpile(model, prefix="model")           # raises UnsupportedModelError / UnsupportedLabelError
report = verify_predictions(model, c_source, X_test)  # compiles with gcc, calls it through ctypes
assert report.ok, report.summary()                    # report.mismatches -> [(row, sklearn, c), ...]
```

Without `X`, `verify_predictions` builds probe inputs: random rows inside the feature ranges plus, for tree models, the float32 values exactly on, just below and just above every split.

### Majority vote

```python
c_source = transpile(forest, vote="majority")
```

```bash
sklearn2c forest.joblib -o forest.c --vote majority --verify
```

Forest classifiers only, opt-in. Every tree votes for the largest class of its leaf, as emlearn and micromlgen do. The code is smaller, but it is not `predict()` when leaves hold several classes; `--verify` then checks against `sklearn2c.majority_vote_predict(model, X)`. The default, `vote="exact"`, returns what `predict()` returns.

### Fixed point

```python
c_source = transpile(model, quantize="int8", calibration=X_train)   # or "int16"
```

```bash
sklearn2c model.joblib -o model.c --quantize int8 --calibration X_train.npy --verify
```

The file then exports `model_quantize(const float *x, int8_t *xq)` and `model_predict_q(const int8_t *xq)`, plus `model_predict(x)` that chains them. `model_quantize` works on the bit pattern of each float with integer arithmetic only, so a core without an FPU makes no soft-float call. Fixed point is not label-exact; `--verify` reports the loss instead of failing. Measured on the test split, mean over the three seeds ([full table](benchmarks/results/compare.md#fixed-point)):

| dataset | models | int16 loss: mean / worst | int8 loss: mean / worst (model) |
|---|---:|---:|---:|
| breast_cancer (accuracy) | 11 | -0.0002 / +0.0000 | +0.0064 / +0.0443 (MLPClassifier) |
| diabetes (R^2) | 7 | -0.0013 / +0.0006 | +0.0023 / +0.0191 (DecisionTreeRegressor) |
| digits (accuracy) | 11 | -0.0004 / +0.0015 | -0.0003 / +0.0015 (MLPClassifier) |
| iris (accuracy) | 11 | +0.0000 / +0.0000 | -0.0008 / +0.0088 (StandardScaler+LogisticRegression) |
| wine (accuracy) | 11 | -0.0007 / +0.0000 | +0.0000 / +0.0148 (MLPClassifier) |

On a Cortex-M0+ the integer front end still costs more than a float tree, whose splits are already integer compares (RandomForestClassifier, median instructions: 441 in float, 1,783 in int8). Fixed point pays off for linear models and MLPs (digits MLP on Cortex-M0+: 197,460 instructions in float, 19,004 in int8) and when the firmware already holds integer features and calls `model_predict_q`.

## Supported models

Detection is an exact class-name allow-list. Anything else (KNN, kernel SVC, a subclass with a lookalike name, an unfitted model, multi-output) raises `UnsupportedModelError` with a hint.

| Family | Estimators | Generated code |
|---|---|---|
| Trees | `DecisionTreeClassifier/Regressor`, `ExtraTreeClassifier/Regressor` | nested `if` on IEEE-754 bit patterns |
| Forests | `RandomForestClassifier/Regressor`, `ExtraTreesClassifier/Regressor` | one function per tree; integer votes for classifiers |
| Boosting | `GradientBoostingClassifier/Regressor`, `HistGradientBoostingClassifier/Regressor` | one function per tree, summed raw scores |
| Linear | `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `LogisticRegression` (binary, multiclass), `RidgeClassifier`, `LinearSVC` | dot product, `argmax` |
| MLP | `MLPClassifier`, `MLPRegressor` (`relu`, `tanh`, `logistic`, `identity`) | dense layers, two scratch buffers on the stack |
| Pipelines | `Pipeline` of `StandardScaler` / `MinMaxScaler` steps and one estimator above | scalers folded into split values or first-layer weights; no scaling code at run time |

**Label contract.** Classifiers return `int32_t` labels taken from `classes_`. Labels must be integers, booleans or integer-valued floats in the `int32_t` range. String, fractional, NaN or out-of-range labels raise `UnsupportedLabelError` with the fix: encode with `LabelEncoder` and keep `le.classes_` on the host.

## Numeric contract

| Topic | Behaviour |
|---|---|
| Inputs | `const float *x` (float32). `HistGradientBoosting` models route NaN as scikit-learn routes missing values (compile with `-DSKLEARN2C_FINITE_INPUTS` to drop those tests); every other model needs finite inputs. |
| Tree splits | The largest float32 at or below the float64 threshold, compared as integer bit patterns. Every float32 input takes the scikit-learn branch, including inputs equal to a split value. No FPU or soft-float call on the split path. |
| Forest classifiers | Leaves with one class: integer vote count. Mixed leaves: fixed-point probability sums; when the lead is inside the rounding margin the sum is redone in emulated binary64, so ties break as in scikit-learn. |
| Classification parity | Exact label equality, no tolerance. |
| Regression parity | `abs(C - sklearn) <= 1e-5 * max(1, abs(y), sum(abs(w * x)))` (`sklearn2c.parity.REG_RTOL`); `1e-4` for MLP regressors (`MLP_RTOL`), which chain float32 layers. |
| Linear classifiers | float32 accumulation. Inputs within the float rounding bound of the decision boundary (about 6e-7 relative for 8 features) can flip; `python benchmarks/parity_table.py` measures this band. `-DSKLEARN2C_REAL=double` narrows it to about 1e-15. |
| HistGradientBoosting | Numerical features only. Categorical splits and log-link losses (`poisson`, `gamma`) are rejected. |

## Tutorial: a model in a firmware

[`docs/tutorial.md`](docs/tutorial.md) walks through [`examples/firmware/`](examples/firmware): a 20-tree wine forest, a startup file, a linker script and a `main.c` with no libc calls, built for Cortex-M0+, M4F or M7 and run in QEMU.

```bash
sudo apt-get install gcc-arm-none-eabi libnewlib-arm-none-eabi qemu-system-arm make
cd examples/firmware
make check                                         # Cortex-M4F: firmware labels == scikit-learn labels
make check CORE=m0plus TRAIN_ARGS="--quantize int8"
make show CORE=m0plus                              # each firmware label next to the scikit-learn label
```

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install ".[test,bench]"
python -m pytest                                   # compiles every supported model with gcc, checks parity
python benchmarks/compare.py                       # about 16 min; needs arm-none-eabi-gcc and qemu-system-arm
python benchmarks/report.py --summary              # writes benchmarks/results/compare.md
python benchmarks/report.py --bars                 # flash and RAM per core as text bars
python benchmarks/parity_table.py                  # per-estimator parity and linear boundary stress
bash showcase/make_showcase.sh                     # all of the above + demo.gif/mp4 + poster + showcase.json
```

Tool versions used for the numbers above: sklearn2c 0.3.0, scikit-learn 1.7.2, numpy 2.2.6, m2cgen 0.10.0, emlearn 0.23.2, micromlgen 1.1.28, tl2cgen 1.0.0, treelite 4.7.2, arm-none-eabi-gcc 10.3.1, QEMU 6.2.0.

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs the gcc parity tests on four Python / scikit-learn combinations, builds the sdist and wheel and installs the wheel in a clean environment, and runs the tutorial firmware in QEMU on the three cores.

## Layout

```
sklearn2c/            codegen.py (entry, linear), _trees.py, _dense.py (MLP), _quant.py, native.py (gcc + ctypes), parity.py, cli.py
tests/                pytest: label parity, split values, every estimator, pipelines, fixed point, errors, CLI
benchmarks/           compare.py + report.py (references, Cortex-M), target_build.py (QEMU harness), parity_table.py
examples/             training scripts, firmware/ (tutorial), arm_cortex_m/ (link-only size check)
docs/tutorial.md      model to firmware, step by step
showcase/             demo.gif, videos/, poster.png, media.json, showcase.json, make_showcase.sh; video/ holds the code that renders them
```

## Limits

- Integer labels only; string labels need `LabelEncoder` on the host.
- Missing values (NaN) are routed for `HistGradientBoosting` only. No categorical splits, no kernel SVM, KNN or `predict_proba` output.
- Pipelines: `StandardScaler` and `MinMaxScaler` steps only.
- Fixed point supports MLPs with `relu` hidden units only and is not label-exact.
- Instruction counts are from QEMU, not from hardware, and are not cycle counts.
- `.joblib` files are pickles: only load models you trust.

See [`CHANGELOG.md`](CHANGELOG.md) for what changed in 0.3.0.

## License

MIT
