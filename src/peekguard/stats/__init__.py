"""Statistical building blocks: estimators, sequential and fixed-horizon tests, SRM."""

from peekguard.stats.estimators import (
    ArmSummary,
    EffectEstimate,
    Scale,
    mean_effect,
    ratio_effect,
    summarize_mean,
    summarize_ratio,
)
from peekguard.stats.fixed import fixed_horizon_interval, fixed_horizon_p_value
from peekguard.stats.sequential import (
    Interval,
    NormalMixtureTest,
    log_likelihood_ratio,
    optimal_mixture_ratio,
)
from peekguard.stats.srm import SRMResult, sample_ratio_mismatch

__all__ = [
    "ArmSummary",
    "EffectEstimate",
    "Interval",
    "NormalMixtureTest",
    "SRMResult",
    "Scale",
    "fixed_horizon_interval",
    "fixed_horizon_p_value",
    "log_likelihood_ratio",
    "mean_effect",
    "optimal_mixture_ratio",
    "ratio_effect",
    "sample_ratio_mismatch",
    "summarize_mean",
    "summarize_ratio",
]
