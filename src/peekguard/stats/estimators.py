"""Treatment-effect estimators with large-sample (delta method) variances.

Supported estimands, each on an absolute or relative scale:

* **Mean metrics** - per-unit averages such as conversion or latency, optionally with
  CUPED variance reduction using a pre-experiment covariate (Deng et al., WSDM 2013).
* **Ratio metrics** - ratios of sums such as revenue per session, where the analysis unit
  (session) differs from the randomisation unit (user). The variance comes from the delta
  method so that within-unit correlation is handled correctly.

Relative effects are ``(treatment - control) / |control|`` (which is
``treatment / control - 1`` for a positive baseline) with delta-method variance
``V_t / m_c**2 + m_t**2 V_c / m_c**4`` for independent arms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np
import numpy.typing as npt

__all__ = [
    "ArmSummary",
    "EffectEstimate",
    "Scale",
    "mean_effect",
    "ratio_effect",
    "summarize_mean",
    "summarize_ratio",
]

FloatArray = npt.NDArray[np.float64]
ArrayLike = npt.ArrayLike  # validated to a finite 1-D float array on entry

# Spreads below this fraction of a value's magnitude are floating-point noise, not signal
# (e.g. the variance of a constant column after adding an offset is ~1e-31, not 0).
_RELATIVE_NOISE = 64.0 * float(np.finfo(np.float64).eps)


class Scale(str, Enum):
    """Scale on which an effect is reported."""

    ABSOLUTE = "absolute"
    RELATIVE = "relative"


@dataclass(frozen=True)
class ArmSummary:
    """Point estimate and sampling variance of one arm's metric value."""

    n: int
    mean: float
    variance_of_mean: float


@dataclass(frozen=True)
class EffectEstimate:
    """Estimated treatment effect.

    Attributes:
        estimate: Treatment minus control (absolute) or (treatment - control) / |control|
            (relative).
        variance: Large-sample variance of ``estimate``; ``nan`` when degenerate.
        scale: Scale of ``estimate``.
        control: Summary of the control arm (after CUPED adjustment, if any).
        treatment: Summary of the treatment arm (after CUPED adjustment, if any).
        cuped_theta: CUPED regression coefficient, when a covariate was used.
        variance_reduction: ``1 - V_adjusted / V_unadjusted`` when CUPED was used.
        degenerate_reason: Why no valid variance exists (e.g. too few units), else None.
    """

    estimate: float
    variance: float
    scale: Scale
    control: ArmSummary
    treatment: ArmSummary
    cuped_theta: float | None = None
    variance_reduction: float | None = None
    degenerate_reason: str | None = None

    @property
    def is_degenerate(self) -> bool:
        """True when the estimate cannot support inference."""
        return self.degenerate_reason is not None


def _as_vector(values: ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return arr


def summarize_mean(values: ArrayLike) -> ArmSummary:
    """Mean and variance of the mean for one arm (``nan`` variance if ``n < 2``)."""
    y = _as_vector(values, "values")
    n = int(y.size)
    if n == 0:
        return ArmSummary(0, math.nan, math.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        mean = float(np.mean(y))
        if n < 2:
            return ArmSummary(n, mean, math.nan)
        variance = float(np.var(y, ddof=1))
    if np.ptp(y) == 0.0 or math.sqrt(variance) <= _RELATIVE_NOISE * abs(mean):
        variance = 0.0
    return ArmSummary(n, mean, variance / n)


def summarize_ratio(numerator: ArrayLike, denominator: ArrayLike) -> ArmSummary:
    """Ratio of sums ``sum(num) / sum(den)`` with its delta-method variance."""
    num = _as_vector(numerator, "numerator")
    den = _as_vector(denominator, "denominator")
    if num.size != den.size:
        raise ValueError("numerator and denominator must have the same length")
    n = int(num.size)
    if n == 0:
        return ArmSummary(0, math.nan, math.nan)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mean_den = float(np.mean(den))
        if mean_den == 0.0:
            return ArmSummary(n, math.nan, math.nan)
        ratio = float(np.mean(num)) / mean_den
        if n < 2:
            return ArmSummary(n, ratio, math.nan)
        cov = np.cov(np.vstack([num, den]), ddof=1)
        var_num, var_den, cov_nd = float(cov[0, 0]), float(cov[1, 1]), float(cov[0, 1])
        linearised = var_num - 2.0 * ratio * cov_nd + ratio**2 * var_den
        # Cancellation can leave tiny (even negative) residue when num is proportional to den.
        if linearised <= 1e-10 * (var_num + ratio**2 * var_den):
            linearised = 0.0
        var_of_ratio = linearised / (n * mean_den**2)
    return ArmSummary(n, ratio, var_of_ratio)


def _degenerate_reason(control: ArmSummary, treatment: ArmSummary, scale: Scale) -> str | None:
    for label, arm in (("control", control), ("treatment", treatment)):
        if arm.n < 2:
            return f"{label} arm has fewer than 2 units"
        if not math.isfinite(arm.mean):
            return f"{label} arm metric is undefined (zero denominator or overflow)"
        if not math.isfinite(arm.variance_of_mean):
            return f"{label} arm values are too large to analyse"
    if scale is Scale.RELATIVE and control.mean == 0.0:
        return "control mean is zero, so a relative effect is undefined"
    return None


def _relative(m_c: float, m_t: float) -> float:
    """Relative change ``(m_t - m_c) / |m_c|``; equals ``m_t / m_c - 1`` when ``m_c > 0``.

    Dividing by the magnitude keeps the sign meaningful for negative baselines
    (e.g. a loss shrinking from -10 to -9.5 is a +5% change, not -5%).
    """
    return (m_t - m_c) / abs(m_c)


def _combine(control: ArmSummary, treatment: ArmSummary, scale: Scale) -> tuple[float, float]:
    """Combine two independent arm summaries into an effect and its variance."""
    m_c, v_c = control.mean, control.variance_of_mean
    m_t, v_t = treatment.mean, treatment.variance_of_mean
    with np.errstate(over="ignore"):
        if scale is Scale.ABSOLUTE:
            return m_t - m_c, v_t + v_c
        # Delta method; the squared partial derivatives are the same for either sign of m_c.
        return _relative(m_c, m_t), v_t / m_c**2 + (m_t**2) * v_c / m_c**4


def _build(
    control: ArmSummary,
    treatment: ArmSummary,
    scale: Scale,
    cuped_theta: float | None = None,
    unadjusted: tuple[ArmSummary, ArmSummary] | None = None,
) -> EffectEstimate:
    reason = _degenerate_reason(control, treatment, scale)
    if reason is None:
        estimate, variance = _combine(control, treatment, scale)
        if not math.isfinite(variance):
            reason = "metric values are too large to analyse"
        elif variance <= 0.0:
            # E.g. zero errors in both arms, or (relative scale) an all-zero treatment arm.
            reason = "effect has zero estimated variance (no variation in the data yet)"
    if reason is not None:
        estimate = math.nan
        if math.isfinite(control.mean) and math.isfinite(treatment.mean):
            if scale is Scale.ABSOLUTE:
                estimate = treatment.mean - control.mean
            elif control.mean != 0.0:
                estimate = _relative(control.mean, treatment.mean)
        return EffectEstimate(
            estimate, math.nan, scale, control, treatment, cuped_theta, None, reason
        )
    reduction: float | None = None
    if unadjusted is not None:
        raw_control, raw_treatment = unadjusted
        if _degenerate_reason(raw_control, raw_treatment, scale) is None:
            _, raw_variance = _combine(raw_control, raw_treatment, scale)
            if math.isfinite(raw_variance) and raw_variance > 0.0:
                reduction = 1.0 - variance / raw_variance
    return EffectEstimate(estimate, variance, scale, control, treatment, cuped_theta, reduction)


def mean_effect(
    control: ArrayLike,
    treatment: ArrayLike,
    scale: Scale = Scale.ABSOLUTE,
    control_covariate: ArrayLike | None = None,
    treatment_covariate: ArrayLike | None = None,
) -> EffectEstimate:
    """Effect on a per-unit mean metric, optionally CUPED-adjusted.

    With a covariate ``x`` measured before assignment, each outcome is replaced by
    ``y - theta (x - mean(x))`` where ``theta = cov(y, x) / var(x)`` is pooled over both
    arms. Because ``x`` is independent of assignment, the adjusted difference remains
    unbiased while its variance shrinks by roughly ``corr(y, x) ** 2``.

    Args:
        control: Outcomes of control units.
        treatment: Outcomes of treatment units.
        scale: Report the absolute difference or the relative lift.
        control_covariate: Pre-experiment covariate for control units.
        treatment_covariate: Pre-experiment covariate for treatment units.

    Returns:
        The effect estimate.
    """
    y_c = _as_vector(control, "control")
    y_t = _as_vector(treatment, "treatment")
    if (control_covariate is None) != (treatment_covariate is None):
        raise ValueError("provide covariates for both arms or for neither")
    if control_covariate is None or treatment_covariate is None:
        return _build(summarize_mean(y_c), summarize_mean(y_t), scale)

    x_c = _as_vector(control_covariate, "control_covariate")
    x_t = _as_vector(treatment_covariate, "treatment_covariate")
    if x_c.size != y_c.size or x_t.size != y_t.size:
        raise ValueError("covariates must have the same length as the outcomes")

    unadjusted = (summarize_mean(y_c), summarize_mean(y_t))
    x_all = np.concatenate([x_c, x_t])
    y_all = np.concatenate([y_c, y_t])
    theta = 0.0
    if x_all.size >= 2:
        var_x = float(np.var(x_all, ddof=1))
        if var_x > 0.0:
            theta = float(np.cov(y_all, x_all, ddof=1)[0, 1]) / var_x
    x_bar = float(np.mean(x_all)) if x_all.size else 0.0
    adj_c = y_c - theta * (x_c - x_bar)
    adj_t = y_t - theta * (x_t - x_bar)
    return _build(summarize_mean(adj_c), summarize_mean(adj_t), scale, theta, unadjusted)


def ratio_effect(
    control_numerator: ArrayLike,
    control_denominator: ArrayLike,
    treatment_numerator: ArrayLike,
    treatment_denominator: ArrayLike,
    scale: Scale = Scale.ABSOLUTE,
) -> EffectEstimate:
    """Effect on a ratio-of-sums metric such as revenue per session."""
    control = summarize_ratio(control_numerator, control_denominator)
    treatment = summarize_ratio(treatment_numerator, treatment_denominator)
    return _build(control, treatment, scale)
