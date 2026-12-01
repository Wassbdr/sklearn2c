"""Scaler pipelines (exact), fixed-point output (bounded loss) and warning-clean C."""
import shutil
import subprocess

import numpy as np
import pytest
from conftest import requires_gcc
from sklearn.datasets import load_diabetes, load_wine
from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from sklearn2c import probe_inputs, transpile, verify_predictions

Xw, yw = load_wine(return_X_y=True)
Xw = Xw.astype(np.float32)
Xd, yd = load_diabetes(return_X_y=True)
Xd = Xd.astype(np.float32)

CLASSIFIERS = {
    "tree": lambda: DecisionTreeClassifier(random_state=0),
    "forest": lambda: RandomForestClassifier(10, min_samples_leaf=3, random_state=0),
    "gb": lambda: GradientBoostingClassifier(n_estimators=10, random_state=0),
    "hgb": lambda: HistGradientBoostingClassifier(max_iter=10, max_leaf_nodes=6, random_state=0),
    "logreg": lambda: LogisticRegression(max_iter=5000),
    "svc": lambda: LinearSVC(max_iter=20000, random_state=0),
    "mlp": lambda: MLPClassifier(hidden_layer_sizes=(8,), max_iter=2000, random_state=0),
}


@requires_gcc
@pytest.mark.parametrize("scaler", [StandardScaler, MinMaxScaler])
@pytest.mark.parametrize("name", list(CLASSIFIERS))
def test_scaler_pipeline_label_parity(scaler, name):
    model = make_pipeline(scaler(), CLASSIFIERS[name]()).fit(Xw, yw)
    src = transpile(model)
    X = np.vstack([Xw, probe_inputs(model, seed=1, X_ref=Xw)])  # includes inputs on the folded split values
    report = verify_predictions(model, src, X)
    assert report.ok, report.summary()


@requires_gcc
def test_two_scalers_then_regressor():
    model = make_pipeline(MinMaxScaler(), StandardScaler(), Ridge()).fit(Xd, yd)
    report = verify_predictions(model, transpile(model), Xd)
    assert report.ok, report.summary()


@requires_gcc
@pytest.mark.parametrize("quantize,floor", [("int16", 0.97), ("int8", 0.90)])
@pytest.mark.parametrize("name", list(CLASSIFIERS))
def test_fixed_point_agrees_on_calibration_data(name, quantize, floor):
    scaled = name in ("logreg", "svc", "mlp")
    model = (make_pipeline(StandardScaler(), CLASSIFIERS[name]()) if scaled else CLASSIFIERS[name]()).fit(Xw, yw)
    src = transpile(model, quantize=quantize, calibration=Xw)
    assert "double" not in src.split("*/", 1)[1].replace("SKLEARN2C_REAL double", "")
    report = verify_predictions(model, src, Xw, quantize=quantize, calibration=Xw)
    assert not report.exact
    assert 1 - report.n_mismatches / report.n_samples >= floor, report.summary()


@requires_gcc
def test_fixed_point_regressor_close():
    model = RandomForestRegressor(10, max_depth=5, random_state=0).fit(Xd, yd)
    report = verify_predictions(model, transpile(model, quantize="int16", calibration=Xd), Xd,
                                quantize="int16", calibration=Xd)
    assert report.max_abs_error < 0.05 * np.ptp(yd)


def test_quantize_arguments():
    model = DecisionTreeClassifier(random_state=0).fit(Xw, yw)
    with pytest.raises(ValueError, match="calibration"):
        transpile(model, quantize="int8")
    with pytest.raises(ValueError, match="int16"):
        transpile(model, quantize="int4", calibration=Xw)


@requires_gcc
@pytest.mark.parametrize("quantize", [None, "int16", "int8"])
@pytest.mark.parametrize("name", list(CLASSIFIERS))
def test_generated_c_is_warning_clean(name, quantize, tmp_path):
    model = CLASSIFIERS[name]().fit(Xw, yw)
    src = transpile(model, quantize=quantize, calibration=Xw if quantize else None)
    assert "malloc" not in src and "printf" not in src
    path = tmp_path / "m.c"
    path.write_text(src)
    proc = subprocess.run(
        [shutil.which("gcc"), "-std=c99", "-Os", "-Wall", "-Wextra", "-Wpedantic", "-Wshadow", "-Wdouble-promotion",
         "-Wunused-const-variable", "-Werror", "-c", str(path), "-o", str(tmp_path / "m.o")],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[:2000]
