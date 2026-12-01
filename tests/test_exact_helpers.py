"""The integer binary64 helpers of the exact forest path against numpy."""
import ctypes
import subprocess

import numpy as np
import pytest

from sklearn2c._trees import EXACT_HELPERS
from sklearn2c.native import find_compiler


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    d = tmp_path_factory.mktemp("f64")
    src = d / "f64.c"
    src.write_text("#include <stdint.h>\n" + EXACT_HELPERS.replace("PREFIX", "t") + """
void add_many(const uint64_t *a, const uint64_t *b, uint64_t *out, uint32_t n) {
    for (uint32_t i = 0u; i < n; i++) { out[i] = t_f64_add(a[i], b[i]); }
}
void div_many(const uint64_t *a, const uint32_t *d, uint64_t *out, uint32_t n) {
    for (uint32_t i = 0u; i < n; i++) { out[i] = t_f64_div(a[i], d[i]); }
}
""")
    so = d / "f64.so"
    subprocess.run([find_compiler(None), "-std=c99", "-Wall", "-Werror", "-O2", "-shared", "-fPIC",
                    str(src), "-o", str(so)], check=True)
    return ctypes.CDLL(str(so))


def _values(rng, n):
    """Zero or positive normal doubles: probabilities, their partial sums, awkward mantissas."""
    v = np.concatenate([
        rng.random(n), rng.random(n) * 2.0 ** rng.integers(-60, 12, n),
        rng.integers(0, 50, n) / rng.integers(1, 50, n), 2.0 ** rng.integers(-40, 12, n).astype(float),
        np.nextafter(2.0 ** rng.integers(-40, 12, n).astype(float), 0), np.zeros(n // 10),
    ])
    return rng.permutation(v)


def _ptr(a, t):
    return a.ctypes.data_as(ctypes.POINTER(t))


def test_add_matches_ieee(lib):
    rng = np.random.default_rng(0)
    a, b = _values(rng, 40000), _values(rng, 40000)
    out = np.empty(len(a), dtype=np.uint64)
    lib.add_many(_ptr(a.view(np.uint64), ctypes.c_uint64), _ptr(b.view(np.uint64), ctypes.c_uint64),
                 _ptr(out, ctypes.c_uint64), len(a))
    assert np.array_equal(out, (a + b).view(np.uint64))


def test_div_matches_ieee(lib):
    rng = np.random.default_rng(1)
    a = _values(rng, 40000)
    d = np.concatenate([rng.integers(1, 300, len(a) // 2), rng.integers(1, 2**20, len(a) - len(a) // 2)]).astype(np.uint32)
    out = np.empty(len(a), dtype=np.uint64)
    lib.div_many(_ptr(a.view(np.uint64), ctypes.c_uint64), _ptr(d, ctypes.c_uint32), _ptr(out, ctypes.c_uint64), len(a))
    assert np.array_equal(out, (a / d).view(np.uint64))
