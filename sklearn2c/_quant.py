"""Feature quantization for the fixed-point output.

Feature ``i`` is mapped to an integer level with the calibration range ``[lo_i, hi_i]``::

    level = clamp(round((x - lo_i) * scale_i), 0, 2^bits - 1)      scale_i = (2^bits - 1) / (hi_i - lo_i)
    xq    = level - 2^(bits-1)                                      (int16_t or int8_t)

The generated ``<prefix>_quantize`` does this on the bit pattern of the float with integer
arithmetic only (``lo_i`` and ``scale_i`` rounded to the ``<PREFIX>_X_*`` tables), so a core
without an FPU pays no soft-float calls. :meth:`Quantizer.quantize` is the same arithmetic.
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
        lo, hi = X.min(axis=0), X.max(axis=0)
        span = hi - lo
        live = span > 0
        peak = np.maximum(np.maximum(np.abs(lo), np.abs(hi)), np.finfo(np.float32).tiny)
        # x * 2^shift is the feature in table units: the range spans 2^15..2^16 units when the
        # offset allows it, and every calibration value stays below 2^29
        by_span = 15 - np.floor(np.log2(np.where(live, span, 1.0)))
        by_peak = 28 - np.floor(np.log2(peak))
        self.shift = np.clip(np.where(live, np.minimum(by_span, by_peak), by_peak), -100, 120).astype(np.int64)
        unit = 2.0 ** self.shift
        self.lo_fixed = np.rint(lo * unit).astype(np.int64)
        self.width = np.where(live, np.clip(np.rint(span * unit), 1, 65535), 65535).astype(np.int64)
        # level = (d * mult + half) >> k, with d * mult below 2^32
        self.k = np.floor(np.log2(65535.0 * self.width / self.levels)).astype(np.int64)
        self.mult = np.where(live, np.minimum(np.rint(self.levels * 2.0**self.k / self.width), 65535), 0).astype(np.int64)
        self.lo = self.lo_fixed / unit
        self.scale = self.mult / 2.0**self.k * unit

    def level(self, feature, value):
        """Real-valued level of ``value`` on ``feature`` (before rounding and clamping)."""
        return (np.asarray(value, dtype=np.float64) - self.lo[feature]) * self.scale[feature]

    def quantize(self, X) -> np.ndarray:
        """Integer features for ``X``, as ``<prefix>_quantize`` computes them."""
        b = np.ascontiguousarray(X, dtype=np.float32).view(np.uint32).astype(np.int64)
        field = (b >> 23) & 0xFF
        e = field - 150 + self.shift
        m = np.where(field == 0, 0, (b & 0x7FFFFF) | 0x800000)
        v = np.where(e >= 6, 0x3FFFFFFF, np.where(e >= 0, m << np.clip(e, 0, 5), np.where(e > -24, m >> np.clip(-e, 0, 23), 0)))
        v = np.where(field == 0, 0, v)
        d = np.where(b >> 31 != 0, -v, v) - self.lo_fixed
        inner = np.minimum((np.clip(d, 0, 65535) * self.mult + (1 << (self.k - 1))) >> self.k, self.levels)
        level = np.where(d >= self.width, self.levels, np.where(d > 0, inner, 0))
        return (level - self.half).astype(f"int{self.bits}")

    def dequant(self):
        """``(alpha, beta)`` with ``x_i ~= alpha_i * xq_i + beta_i``."""
        alpha = np.where(self.scale > 0, 1.0 / np.where(self.scale > 0, self.scale, 1.0), 0.0)
        return alpha, self.lo + self.half * alpha

    def emit(self, p: str) -> str:
        P = p.upper()
        ints = lambda a: [str(int(v)) for v in a]
        return (
            f"/* Feature i in table units is x[i] * 2^{P}_X_SHIFT[i]. With d = units - {P}_X_LO[i]:\n"
            f" *   xq[i] = clamp(round(d * {P}_X_MULT[i] / 2^{P}_X_K[i]), 0, {self.levels}) - {self.half}\n"
            f" * and d >= {P}_X_WIDTH[i] saturates. Integer arithmetic only: no FPU, no soft-float calls. */\n"
            + c_array("int32_t", f"{P}_X_LO", ints(self.lo_fixed))
            + c_array("uint16_t", f"{P}_X_WIDTH", ints(self.width), 12)
            + c_array("uint16_t", f"{P}_X_MULT", ints(self.mult), 12)
            + c_array("int8_t", f"{P}_X_SHIFT", ints(self.shift), 16)
            + c_array("uint8_t", f"{P}_X_K", ints(self.k), 16)
            + f"""
void {p}_quantize(const float *x, {self.ctype} *xq) {{
    for (uint32_t i = 0u; i < {P}_N_FEATURES; i++) {{
        union {{ float f; uint32_t u; }} bits;
        bits.f = x[i];
        uint32_t field = (bits.u >> 23) & 0xffu;
        int32_t e = (int32_t)field - 150 + {P}_X_SHIFT[i]; /* |x| = m * 2^e table units */
        uint32_t m = (bits.u & 0x7fffffu) | 0x800000u;
        int32_t v = 0;
        if (field == 0u) {{
            v = 0; /* zero and subnormals */
        }} else if (e >= 6) {{
            v = 0x3fffffff; /* far outside the calibrated range, infinity, NaN */
        }} else if (e >= 0) {{
            v = (int32_t)(m << (uint32_t)e);
        }} else if (e > -24) {{
            v = (int32_t)(m >> (uint32_t)(-e));
        }} else {{
            v = 0;
        }}
        if ((bits.u >> 31) != 0u) {{
            v = -v;
        }}
        int32_t d = v - {P}_X_LO[i];
        uint32_t level = 0u;
        if (d >= (int32_t){P}_X_WIDTH[i]) {{
            level = {self.levels}u;
        }} else if (d > 0) {{
            level = (((uint32_t)d * {P}_X_MULT[i]) + (1u << ({P}_X_K[i] - 1u))) >> {P}_X_K[i];
            if (level > {self.levels}u) {{
                level = {self.levels}u;
            }}
        }} else {{
            level = 0u;
        }}
        xq[i] = ({self.ctype})((int32_t)level - {self.half});
    }}
}}

"""
        )
