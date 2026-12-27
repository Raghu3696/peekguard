"""Classical fixed-horizon (large-sample z) inference.

These are only valid when the analysis is run exactly once, at a sample size fixed in
advance. They are included as a baseline so the cost of "peeking" can be measured.
"""

from __future__ import annotations

import math

from scipy.stats import norm

from peekguard.stats.sequential import Interval

__all__ = ["fixed_horizon_interval", "fixed_horizon_p_value"]


def _check(variance: float, alpha: float | None = None) -> None:
    if not (math.isfinite(variance) and variance > 0.0):
        raise ValueError(f"variance must be positive and finite, got {variance!r}")
    if alpha is not None and not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")


def fixed_horizon_interval(estimate: float, variance: float, alpha: float) -> Interval:
    """Two-sided ``1 - alpha`` Wald interval ``estimate +/- z * sqrt(variance)``."""
    _check(variance, alpha)
    z = float(norm.ppf(1.0 - alpha / 2.0))
    half = z * math.sqrt(variance)
    return Interval(estimate - half, estimate + half)


def fixed_horizon_p_value(estimate: float, variance: float, null: float = 0.0) -> float:
    """Two-sided Wald p-value for ``H0: effect == null``."""
    _check(variance)
    z = abs(estimate - null) / math.sqrt(variance)
    return float(min(1.0, 2.0 * norm.sf(z)))
