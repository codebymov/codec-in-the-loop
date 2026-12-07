"""Bjontegaard delta rate.

Average rate difference, in percent, of a test curve against an anchor at equal
quality. Negative means the test codec needs fewer bits. Curves are integrated
in the log-rate domain over the overlapping quality interval, with PCHIP
interpolation (the piecewise-cubic variant used by JVET) or the original cubic
polynomial fit (VCEG-M33).
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator


class BDRateError(ValueError):
    """The curves cannot support a BD-rate (too few points, no overlap, ...)."""


def _prepare(rate, quality) -> tuple[np.ndarray, np.ndarray]:
    r, q = np.asarray(rate, float), np.asarray(quality, float)
    if r.shape != q.shape or r.ndim != 1:
        raise BDRateError("rate and quality must be 1-D arrays of equal length")
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(q)) and np.all(r > 0)):
        raise BDRateError("non-finite or non-positive values in the curve")
    order = np.argsort(q)
    r, q = r[order], q[order]
    if len(q) < 4:
        raise BDRateError("at least 4 points are needed")
    if np.any(np.diff(q) <= 0) or np.any(np.diff(r) <= 0):
        raise BDRateError("curve is not strictly monotonic in rate and quality")
    return np.log(r), q


def bd_rate(rate_anchor, quality_anchor, rate_test, quality_test, method: str = "pchip") -> float:
    """BD-rate of test against anchor, in percent. Raises BDRateError if undefined."""
    la, qa = _prepare(rate_anchor, quality_anchor)
    lt, qt = _prepare(rate_test, quality_test)
    lo, hi = max(qa[0], qt[0]), min(qa[-1], qt[-1])
    if hi <= lo:
        raise BDRateError("quality ranges do not overlap")
    if method == "pchip":
        ia = PchipInterpolator(qa, la).integrate(lo, hi)
        it = PchipInterpolator(qt, lt).integrate(lo, hi)
    elif method == "cubic":
        pa, pt = np.polyfit(qa, la, 3), np.polyfit(qt, lt, 3)
        ia = np.polyval(np.polyint(pa), hi) - np.polyval(np.polyint(pa), lo)
        it = np.polyval(np.polyint(pt), hi) - np.polyval(np.polyint(pt), lo)
    else:
        raise ValueError(method)
    return float((np.exp((it - ia) / (hi - lo)) - 1) * 100)
