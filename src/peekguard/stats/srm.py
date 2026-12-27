"""Sample ratio mismatch (SRM) detection.

A sample ratio mismatch means the observed traffic split differs from the configured one
by more than chance allows. It almost always indicates a bug in assignment, logging or
filtering, and it invalidates every metric comparison, so it is checked first.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from scipy.stats import chisquare

__all__ = ["SRMResult", "sample_ratio_mismatch"]


@dataclass(frozen=True)
class SRMResult:
    """Outcome of a chi-square goodness-of-fit test on the traffic split."""

    observed: dict[str, int]
    expected_share: dict[str, float]
    statistic: float
    p_value: float
    alpha: float

    @property
    def mismatch(self) -> bool:
        """True when the split is inconsistent with the configured allocation."""
        return self.p_value < self.alpha


def sample_ratio_mismatch(
    counts: Mapping[str, int], expected_share: Mapping[str, float], alpha: float = 0.001
) -> SRMResult:
    """Test whether ``counts`` are consistent with ``expected_share``.

    Args:
        counts: Number of randomisation units observed per variant.
        expected_share: Configured traffic share per variant (normalised internally).
        alpha: Threshold below which the split is flagged as a mismatch.

    Returns:
        The test result.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if set(counts) != set(expected_share):
        raise ValueError("counts and expected_share must have the same variants")
    if len(counts) < 2:
        raise ValueError("at least two variants are required")
    for name, count in counts.items():
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"count for {name!r} must be a non-negative integer")
    for name, share in expected_share.items():
        if not (math.isfinite(share) and share > 0.0):
            raise ValueError(f"expected share for {name!r} must be positive")

    names = sorted(counts)
    total = sum(counts.values())
    share_total = sum(expected_share.values())
    shares = {name: expected_share[name] / share_total for name in names}
    if total == 0:
        return SRMResult(dict(counts), shares, 0.0, 1.0, alpha)

    observed = [counts[name] for name in names]
    expected = [total * shares[name] for name in names]
    statistic, p_value = chisquare(observed, f_exp=expected)
    return SRMResult(
        observed={name: counts[name] for name in names},
        expected_share=shares,
        statistic=float(statistic),
        p_value=float(p_value),
        alpha=alpha,
    )
