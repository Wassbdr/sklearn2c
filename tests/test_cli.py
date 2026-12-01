import subprocess
import sys

import joblib
import numpy as np
import pytest
from conftest import requires_gcc
from sklearn.tree import DecisionTreeClassifier

from sklearn2c.cli import main

X = np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [0.0, 0.0]])


@pytest.fixture
def tree_path(tmp_path):
    p = tmp_path / "tree.joblib"
    joblib.dump(DecisionTreeClassifier(random_state=0).fit(X, [10, 10, 20, 20]), p)
    return p


@requires_gcc
def test_cli_writes_and_verifies(tree_path, tmp_path, capsys):
    out = tmp_path / "tree.c"
    assert main([str(tree_path), "-o", str(out), "--verify"]) == 0
    assert "model_predict" in out.read_text()
    assert "parity OK" in capsys.readouterr().out


@requires_gcc
def test_cli_verify_data_csv(tree_path, tmp_path, capsys):
    csv = tmp_path / "x.csv"
    csv.write_text("a,b\n" + "\n".join(",".join(map(str, r)) for r in X))
    assert main([str(tree_path), "-o", str(tmp_path / "t.c"), "--verify-data", str(csv)]) == 0
    assert "4/4 samples match" in capsys.readouterr().out


@requires_gcc
def test_cli_main_binary(tree_path, tmp_path):
    out = tmp_path / "tree.c"
    assert main([str(tree_path), "-o", str(out), "--main"]) == 0
    exe = tmp_path / "tree"
    subprocess.run(["gcc", "-std=c99", "-Wall", "-Werror", str(out), "-o", str(exe)], check=True)
    preds = [subprocess.run([str(exe), *map(str, row)], capture_output=True, text=True).stdout.strip()
             for row in X]
    assert preds == ["10", "10", "20", "20"]


def test_cli_unsupported_labels_exit_2(tmp_path, capsys):
    p = tmp_path / "s.joblib"
    joblib.dump(DecisionTreeClassifier().fit(X, ["a", "a", "b", "b"]), p)
    assert main([str(p), "-o", str(tmp_path / "s.c")]) == 2
    assert "LabelEncoder" in capsys.readouterr().err
    assert not (tmp_path / "s.c").exists()


def test_cli_missing_file(tmp_path, capsys):
    assert main([str(tmp_path / "nope.joblib")]) == 2


def test_module_entry_point():
    r = subprocess.run([sys.executable, "-m", "sklearn2c", "--version"], capture_output=True, text=True)
    assert r.returncode == 0 and "sklearn2c" in r.stdout


@requires_gcc
def test_cli_quantize_needs_calibration(tmp_path, capsys):
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=200, n_features=4, random_state=0)
    path = tmp_path / "m.joblib"
    joblib.dump(DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y), path)
    assert main([str(path), "--quantize", "int8"]) == 2
    assert "--calibration" in capsys.readouterr().err
    np.save(tmp_path / "X.npy", X)
    assert main([str(path), "--quantize", "int8", "--calibration", str(tmp_path / "X.npy"), "--verify"]) == 0
    out = capsys.readouterr().out
    assert "int8 fixed point" in out
    assert "model_predict_q" in (tmp_path / "m.c").read_text()


@requires_gcc
def test_cli_selftest_classifier_and_regressor(tmp_path):
    from sklearn.datasets import make_classification, make_regression
    from sklearn.linear_model import Ridge

    Xc, yc = make_classification(n_samples=60, n_features=4, random_state=0)
    clf_path = tmp_path / "clf.joblib"
    joblib.dump(DecisionTreeClassifier(max_depth=4, random_state=0).fit(Xc, yc * 10 + 5), clf_path)
    clf_c, clf_st, clf_exe = tmp_path / "clf.c", tmp_path / "clf_selftest.c", tmp_path / "clf_selftest"
    assert main([str(clf_path), "-o", str(clf_c), "--selftest", str(clf_st)]) == 0
    subprocess.run(
        ["gcc", "-std=c99", "-Wall", "-Wextra", "-Werror", str(clf_c), str(clf_st), "-o", str(clf_exe)],
        check=True,
    )
    res = subprocess.run([str(clf_exe)], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "PASS 5/5"

    Xr, yr = make_regression(n_samples=60, n_features=4, random_state=1)
    reg_path = tmp_path / "reg.joblib"
    joblib.dump(Ridge().fit(Xr, yr), reg_path)
    reg_c, reg_st, reg_exe = tmp_path / "reg.c", tmp_path / "reg_selftest.c", tmp_path / "reg_selftest"
    assert main([str(reg_path), "-o", str(reg_c), "--prefix", "ridge", "--selftest", str(reg_st)]) == 0
    subprocess.run(
        ["gcc", "-std=c99", "-Wall", "-Wextra", "-Werror", str(reg_c), str(reg_st), "-o", str(reg_exe)],
        check=True,
    )
    res_reg = subprocess.run([str(reg_exe)], capture_output=True, text=True, check=True)
    assert res_reg.stdout.strip() == "PASS 5/5"

