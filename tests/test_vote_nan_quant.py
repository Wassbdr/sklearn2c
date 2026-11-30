"""Majority vote, compact leaf tables, NaN routing, the integer quantizer and the unrolled dot product."""

import ctypes
import subprocess

import numpy as np
import pytest
from sklearn.datasets import load_diabetes, load_digits, load_wine
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import sklearn2c
from sklearn2c._quant import Quantizer
from sklearn2c._trees import _leaf_counts
from sklearn2c.cli import main
from sklearn2c.native import compile_shared

WINE = load_wine(return_X_y=True)
DIGITS = load_digits(return_X_y=True)


def _forests():
    yield "wine", WINE, RandomForestClassifier(10, min_samples_leaf=5, random_state=0)
    yield "wine", WINE, ExtraTreesClassifier(10, max_depth=5, random_state=1)
    yield "wine", WINE, make_pipeline(StandardScaler(), RandomForestClassifier(10, min_samples_leaf=5, random_state=2))
    yield "digits", DIGITS, RandomForestClassifier(8, min_samples_leaf=5, random_state=0)
    yield "digits", DIGITS, RandomForestClassifier(8, random_state=0)  # pure leaves: both votes agree


@pytest.mark.parametrize("name,data,model", list(_forests()), ids=lambda v: v if isinstance(v, str) else "")
def test_majority_vote_matches_its_reference_and_exact_stays_default(name, data, model):
    X, y = data
    model.fit(X, y)
    assert sklearn2c.verify_predictions(model).ok  # default: model.predict
    report = sklearn2c.verify_predictions(model, vote="majority")
    assert report.ok and "majority" in report.tolerance
    assert len(sklearn2c.transpile(model, vote="majority")) <= len(sklearn2c.transpile(model))


def test_majority_vote_differs_from_predict_on_mixed_leaves():
    X, y = DIGITS
    model = RandomForestClassifier(8, min_samples_leaf=5, random_state=0).fit(X, y)
    probes = sklearn2c.probe_inputs(model)
    assert np.any(sklearn2c.majority_vote_predict(model, probes) != model.predict(probes))


def test_majority_vote_is_rejected_elsewhere():
    X, y = WINE
    with pytest.raises(ValueError, match="majority"):
        sklearn2c.transpile(DecisionTreeClassifier(max_depth=3).fit(X, y), vote="majority")
    with pytest.raises(ValueError, match="vote"):
        sklearn2c.transpile(RandomForestClassifier(3).fit(X, y), vote="plurality")


def test_cli_vote_majority(tmp_path, capsys):
    import joblib

    X, y = WINE
    path = tmp_path / "rf.joblib"
    joblib.dump(RandomForestClassifier(10, min_samples_leaf=5, random_state=0).fit(X, y), path)
    assert main([str(path), "-o", str(tmp_path / "rf.c"), "--vote", "majority", "--verify"]) == 0
    assert "majority-vote reference" in capsys.readouterr().out
    tree = tmp_path / "tree.joblib"
    joblib.dump(DecisionTreeClassifier(max_depth=3).fit(X, y), tree)
    assert main([str(tree), "--vote", "majority"]) == 2


def test_mixed_forest_uses_count_tables_and_falls_back_for_fractional_weights():
    X, y = DIGITS
    plain = RandomForestClassifier(8, min_samples_leaf=5, random_state=0).fit(X, y)
    src = sklearn2c.transpile(plain)
    assert "MODEL_LEAF_N" in src and "MODEL_LEAF_PROBA" not in src
    weighted = RandomForestClassifier(8, min_samples_leaf=5, random_state=0,
                                      class_weight={i: float(np.sqrt(2.0 + i)) for i in range(10)}).fit(X, y)
    # which table a weighted forest gets depends on how the scikit-learn version stores leaf values
    src = sklearn2c.transpile(weighted)
    assert ("MODEL_LEAF_PROBA" in src) != ("MODEL_LEAF_N" in src)
    irrational = np.array([[2.0**-0.5, 1.0 - 2.0**-0.5], [0.25, 0.75]])
    assert _leaf_counts(irrational) is None
    assert np.array_equal(_leaf_counts(np.array([[0.25, 0.75], [1.0, 0.0]])), [[1, 3], [1, 0]])
    assert sklearn2c.verify_predictions(plain).ok
    assert sklearn2c.verify_predictions(weighted).ok


@pytest.mark.parametrize("train_with_gaps", [False, True])
@pytest.mark.parametrize("scaler", [None, StandardScaler, MinMaxScaler])
def test_hist_gradient_boosting_routes_nan_like_sklearn(train_with_gaps, scaler):
    rng = np.random.default_rng(0)
    for (X, y), est in ((WINE, HistGradientBoostingClassifier), (load_diabetes(return_X_y=True), HistGradientBoostingRegressor)):
        Xg = np.where(rng.random(X.shape) < 0.15, np.nan, X)
        model = est(max_iter=15, random_state=0)
        if scaler is not None:
            model = make_pipeline(scaler(), model)
        model.fit(Xg if train_with_gaps else X, y)
        assert "MODEL_IS_NAN" in sklearn2c.transpile(model)
        probes = sklearn2c.probe_inputs(model)
        assert np.isnan(probes).any()
        neg_nan = np.array([0xFFC00000], dtype=np.uint32).view(np.float32)[0]
        half = np.where(rng.random(X.shape) < 0.5, neg_nan, X).astype(np.float32)
        assert sklearn2c.verify_predictions(model, X=np.vstack([probes, Xg, half])).ok


@pytest.mark.parametrize("bits", [8, 16])
def test_integer_quantizer_matches_python_and_stays_near_the_real_formula(bits, tmp_path):
    rng = np.random.default_rng(0)
    X = WINE[0]
    X = np.hstack([X, np.full((len(X), 1), 7.0), X[:, :1] * 1e-30, X[:, :1] * 1e6 + 1e9, -X[:, :2]])
    q = Quantizer(X, bits, X.shape[1])
    src = f"#include <stdint.h>\n#define M_N_FEATURES {X.shape[1]}\n" + q.emit("m")
    c = tmp_path / "q.c"
    c.write_text(src)
    assert "float v" not in src  # no float arithmetic in the front end
    subprocess.check_call(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-o", str(tmp_path / "q.so"), str(c)])
    lib = ctypes.CDLL(str(tmp_path / "q.so"))
    lo, hi = X.min(axis=0), X.max(axis=0)
    T = np.vstack([X, lo + (hi - lo) * rng.uniform(-0.5, 1.5, (2000, X.shape[1])),
                   rng.standard_normal((200, X.shape[1])) * 1e30,
                   [np.zeros(X.shape[1]), np.full(X.shape[1], np.inf), np.full(X.shape[1], -np.inf),
                    np.full(X.shape[1], 1e-42)]]).astype(np.float32)
    out = np.zeros(T.shape, dtype=f"int{bits}")
    for i in range(len(T)):
        lib.m_quantize(T[i].ctypes.data_as(ctypes.c_void_p), out[i].ctypes.data_as(ctypes.c_void_p))
    assert np.array_equal(out, q.quantize(T))
    live = hi > lo
    ideal = np.clip(np.rint((X - lo) / np.where(live, hi - lo, 1) * q.levels), 0, q.levels) - q.half
    assert np.abs(q.quantize(X).astype(float) - ideal)[:, live].max() <= 4


def test_unrolled_dot_product_gives_the_same_scores():
    X, y = DIGITS
    model = LogisticRegression(max_iter=200).fit(X, y)
    src = sklearn2c.transpile(model)
    assert "SKLEARN2C_UNROLL" in src
    probes = sklearn2c.probe_inputs(model)[:500]
    got = [compile_shared(src, prefix="model", is_classifier=True, n_features=64,
                          cflags=("-O2", f"-DSKLEARN2C_UNROLL={v}")).predict(probes) for v in (0, 1)]
    assert np.array_equal(got[0], got[1])
    assert np.array_equal(got[0], model.predict(probes))
