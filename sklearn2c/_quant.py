"""Feature quantization for the fixed-point output.

Feature ``i`` is mapped to an integer level with the calibration range ``[lo_i, hi_i]``::

    level = clamp(round((x - lo_i) * scale_i), 0, 2^bits - 1)      scale_i = (2^bits - 1) / (hi_i - lo_i)
    xq    = level - 2^(bits-1)                                      (int16_t or int8_t)

The generated ``<prefix>_quantize`` does this in float; firmware that already has
integer sensor readings can produce ``xq`` itself from ``<PREFIX>_X_LO`` / ``<PREFIX>_X_SCALE``.
"""

from __future__ import annotations

import numpy as np

from .codegen import c_array, c_float


class Quantizer:
    def __init__(self, calibration, bits: int, n_features: int):
        X = np.asarray(calibration, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != n_features or len(X) == 0:
            raise ValueError(f"calibration must have shape (n, {n_features}), got {X.shape}")
        if not np.all(np.isfinite(X)):
            raise ValueError("calibration data contains NaN or infinity")
        self.X = X
        self.bits = bits
        self.ctype = f"int{bits}_t"
        self.levels = 2**bits - 1
        self.half = 2 ** (bits - 1)
        self.qmax = self.half - 1
        self.lo = X.min(axis=0).astype(np.float32).astype(np.float64)
        span = X.max(axis=0) - self.lo
        self.scale = np.where(span > 0, self.levels / np.where(span > 0, span, 1.0), 0.0)
        self.scale = self.scale.astype(np.float32).astype(np.float64)

    def level(self, feature, value):
        """Real-valued level of ``value`` on ``feature`` (before rounding and clamping)."""
        return (np.asarray(value, dtype=np.float64) - self.lo[feature]) * self.scale[feature]

    def quantize(self, X) -> np.ndarray:
        """Integer features for ``X``, as ``<prefix>_quantize`` computes them."""
        X = np.asarray(X, dtype=np.float32)
        v = (X - self.lo.astype(np.float32)) * self.scale.astype(np.float32)
        level = np.where(v >= self.levels, self.levels, np.where(v > 0, np.floor(v + np.float32(0.5)), 0))
        return (level.astype(np.int64) - self.half).astype(f"int{self.bits}")

    def dequant(self):
        """``(alpha, beta)`` with ``x_i ~= alpha_i * xq_i + beta_i``."""
        alpha = np.where(self.scale > 0, 1.0 / np.where(self.scale > 0, self.scale, 1.0), 0.0)
        return alpha, self.lo + self.half * alpha

    def emit(self, p: str) -> str:
        P = p.upper()
        return (
            f"/* xq[i] = clamp(round((x[i] - {P}_X_LO[i]) * {P}_X_SCALE[i]), 0, {self.levels}) - {self.half} */\n"
            + c_array("float", f"{P}_X_LO", [c_float(v) for v in self.lo])
            + c_array("float", f"{P}_X_SCALE", [c_float(v) for v in self.scale])
            + f"""
void {p}_quantize(const float *x, {self.ctype} *xq) {{
    for (int32_t i = 0; i < {P}_N_FEATURES; i++) {{
        float v = (x[i] - {P}_X_LO[i]) * {P}_X_SCALE[i];
        int32_t level = 0;
        if (v >= {self.levels}.0f) {{
            level = {self.levels};
        }} else if (v > 0.0f) {{
            level = (int32_t)(v + 0.5f);
        }}
        xq[i] = ({self.ctype})(level - {self.half});
    }}
}}

"""
        )
