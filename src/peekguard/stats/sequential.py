"""Always-valid inference with the normal-mixture sequential probability ratio test.

The test statistic is the mixture likelihood ratio of Robbins (1970), applied to an
asymptotically normal effect estimate as in Johari, Koomen, Pekelis & Walsh,
"Always Valid Inference: Continuous Monitoring of A/B Tests" (Operations Research, 2022).

For an estimate ``theta_hat`` with sampling variance ``V`` and a ``N(0, tau2)`` mixing
distribution over the alternative, the mixture likelihood ratio against ``theta0`` is::

    Lambda = sqrt(V / (V + tau2)) * exp(tau2 * (theta_hat - theta0)**2 / (2 V (V + tau2)))

By Ville's inequality ``P(sup_n Lambda_n >= 1/alpha) <= alpha`` under the null, so the
test may be evaluated after every observation without inflating the type-I error.
Inverting the test gives a confidence *sequence*: intervals that contain the true effect
at every sample size simultaneously with probability at least ``1 - alpha``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize_scalar

__all__ = [
    "Interval",
    "NormalMixtureTest",
    "log_likelihood_ratio",
    "optimal_mixture_ratio",
]

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Interval:
    """A closed interval ``[lower, upper]``; bounds may be infinite."""

    lower: float
    upper: float

    @classmethod
    def unbounded(cls) -> Interval:
        """Return the interval covering the whole real line."""
        return cls(-math.inf, math.inf)

    @property
    def width(self) -> float:
        """Upper minus lower bound."""
        return self.upper - self.lower

    @property
    def is_empty(self) -> bool:
        """True if the lower bound exceeds the upper bound."""
        return self.lower > self.upper

    def contains(self, value: float) -> bool:
        """Return whether ``value`` lies inside the interval."""
        return self.lower <= value <= self.upper

    def intersect(self, other: Interval) -> Interval:
        """Return the intersection of two intervals (may be empty)."""
        return Interval(max(self.lower, other.lower), min(self.upper, other.upper))


def _check_alpha(alpha: float) -> None:
    if not (isinstance(alpha, (int, float)) and 0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")


@lru_cache(maxsize=128)
def optimal_mixture_ratio(alpha: float) -> float:
    """Return the ratio ``r = tau2 / V`` that minimises the confidence-sequence width.

    The half-width of the normal-mixture confidence sequence at variance ``V`` is
    ``sqrt(2 V (1 + 1/r) (log(1/alpha) + log(1 + r) / 2))``. Choosing
    ``tau2 = r* x V_planned`` therefore makes the interval tightest at the planned
    sample size, which is the usual way to tune the mixture without peeking at effects.

    Args:
        alpha: Significance level in ``(0, 1)``.

    Returns:
        The minimising ratio ``r*`` (about 8.2 for ``alpha = 0.05``).
    """
    _check_alpha(alpha)
    log_inv_alpha = math.log(1.0 / alpha)

    def objective(log_r: float) -> float:
        r = math.exp(log_r)
        return (1.0 + 1.0 / r) * (log_inv_alpha + 0.5 * math.log1p(r))

    result = minimize_scalar(
        objective, bounds=(-10.0, 15.0), method="bounded", options={"xatol": 1e-10}
    )
    return float(math.exp(float(result.x)))


def log_likelihood_ratio(
    estimate: FloatArray | float,
    variance: FloatArray | float,
    tau2: FloatArray | float,
    null: float = 0.0,
) -> FloatArray:
    """Vectorised log mixture likelihood ratio ``log Lambda``.

    Args:
        estimate: Effect estimate(s).
        variance: Sampling variance(s) of the estimate; must be positive.
        tau2: Mixing variance(s); must be positive.
        null: Null hypothesis value of the effect.

    Returns:
        Array of log likelihood ratios with the broadcast shape of the inputs.
    """
    est = np.asarray(estimate, dtype=np.float64)
    var = np.asarray(variance, dtype=np.float64)
    t2 = np.asarray(tau2, dtype=np.float64)
    shrink = 0.5 * np.log(var / (var + t2))
    drift = t2 * (est - null) ** 2 / (2.0 * var * (var + t2))
    result: FloatArray = shrink + drift
    return result


@dataclass(frozen=True)
class NormalMixtureTest:
    """Normal-mixture SPRT with its always-valid p-value and confidence sequence.

    Attributes:
        alpha: Significance level; the confidence sequence has coverage ``1 - alpha``.
        tau2: Variance of the normal mixing distribution, in squared effect units.
    """

    alpha: float
    tau2: float

    def __post_init__(self) -> None:
        _check_alpha(self.alpha)
        if not (math.isfinite(self.tau2) and self.tau2 > 0.0):
            raise ValueError(f"tau2 must be positive and finite, got {self.tau2!r}")

    @classmethod
    def tuned(cls, alpha: float, planned_variance: float) -> NormalMixtureTest:
        """Build a test whose interval is tightest when the variance hits ``planned_variance``.

        Args:
            alpha: Significance level.
            planned_variance: Expected sampling variance of the estimate at the planned
                sample size.
        """
        if not (math.isfinite(planned_variance) and planned_variance > 0.0):
            raise ValueError(
                f"planned_variance must be positive and finite, got {planned_variance!r}"
            )
        return cls(alpha=alpha, tau2=optimal_mixture_ratio(alpha) * planned_variance)

    @staticmethod
    def _check_variance(variance: float) -> None:
        if not (math.isfinite(variance) and variance > 0.0):
            raise ValueError(f"variance must be positive and finite, got {variance!r}")

    def log_likelihood_ratio(self, estimate: float, variance: float, null: float = 0.0) -> float:
        """Log mixture likelihood ratio of the data against ``null``."""
        self._check_variance(variance)
        return float(log_likelihood_ratio(estimate, variance, self.tau2, null))

    def p_value(self, estimate: float, variance: float, null: float = 0.0) -> float:
        """Always-valid p-value ``min(1, 1 / Lambda)``."""
        llr = self.log_likelihood_ratio(estimate, variance, null)
        if llr <= 0.0:
            return 1.0
        return math.exp(-llr)

    def rejects(self, estimate: float, variance: float, null: float = 0.0) -> bool:
        """Return whether the test rejects ``null`` at level ``alpha``."""
        return self.log_likelihood_ratio(estimate, variance, null) >= math.log(1.0 / self.alpha)

    def half_width(self, variance: float) -> float:
        """Half-width of the confidence sequence at sampling variance ``variance``."""
        self._check_variance(variance)
        v, t2 = variance, self.tau2
        radius_sq = (2.0 * v * (v + t2) / t2) * (
            math.log(1.0 / self.alpha) + 0.5 * math.log1p(t2 / v)
        )
        return math.sqrt(radius_sq)

    def confidence_interval(self, estimate: float, variance: float) -> Interval:
        """Always-valid ``1 - alpha`` confidence interval around ``estimate``."""
        h = self.half_width(variance)
        return Interval(estimate - h, estimate + h)
