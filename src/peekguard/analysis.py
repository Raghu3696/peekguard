"""End-to-end analysis: data -> estimates -> always-valid intervals -> release decision."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from peekguard.config import Config, MetricConfig, MetricType
from peekguard.data import ArmFrames, split_arms, variant_labels
from peekguard.decision import Decision, MetricVerdict, metric_verdict, release_decision
from peekguard.errors import ConfigError, DataError
from peekguard.stats.estimators import EffectEstimate, mean_effect, ratio_effect
from peekguard.stats.sequential import Interval, NormalMixtureTest, optimal_mixture_ratio
from peekguard.stats.srm import SRMResult, sample_ratio_mismatch

__all__ = ["AnalysisResult", "MetricResult", "analyze", "first_terminal", "replay"]


@dataclass(frozen=True)
class MetricResult:
    """Inference for one metric at one look.

    Attributes:
        metric: The metric's configuration.
        effect: Point estimate, variance and arm summaries.
        alpha: Significance level used for this metric (after multiple-testing correction).
        tau2: Mixing variance of the sequential test (``nan`` if the estimate is degenerate).
        interval: Always-valid ``1 - alpha`` interval in natural units. When chained across
            looks it is the running intersection of all intervals so far.
        p_value: Always-valid p-value against "no effect" (running minimum across looks).
        verdict: Win/loss for primaries, pass/fail for guardrails, or pending.
        dropped: Rows dropped per arm because of missing values in this metric's columns.
    """

    metric: MetricConfig
    effect: EffectEstimate
    alpha: float
    tau2: float
    interval: Interval
    p_value: float
    verdict: MetricVerdict
    dropped: dict[str, int]


@dataclass(frozen=True)
class AnalysisResult:
    """Everything known about the experiment at one look."""

    experiment: str
    decision: Decision
    reasons: tuple[str, ...]
    srm: SRMResult
    sample_size: int
    planned_sample_size: int
    min_sample_size: int
    metrics: tuple[MetricResult, ...]
    warnings: tuple[str, ...]
    look: int | None = None

    @property
    def exit_code(self) -> int:
        """Process exit code corresponding to :attr:`decision`."""
        return self.decision.exit_code


def _estimate(metric: MetricConfig, arms: ArmFrames) -> tuple[EffectEstimate, dict[str, int]]:
    columns = metric.columns()
    control = arms.control[columns].dropna()
    treatment = arms.treatment[columns].dropna()
    dropped = {
        "control": len(arms.control) - len(control),
        "treatment": len(arms.treatment) - len(treatment),
    }

    def col(frame: pd.DataFrame, name: str | None) -> npt.NDArray[np.float64]:
        assert name is not None  # guaranteed by config validation
        return frame[name].to_numpy(dtype=np.float64)

    if metric.type is MetricType.RATIO:
        effect = ratio_effect(
            col(control, metric.numerator),
            col(control, metric.denominator),
            col(treatment, metric.numerator),
            col(treatment, metric.denominator),
            scale=metric.scale,
        )
    elif metric.covariate is not None:
        effect = mean_effect(
            col(control, metric.column),
            col(treatment, metric.column),
            scale=metric.scale,
            control_covariate=col(control, metric.covariate),
            treatment_covariate=col(treatment, metric.covariate),
        )
    else:
        effect = mean_effect(
            col(control, metric.column), col(treatment, metric.column), scale=metric.scale
        )
    return effect, dropped


def _infer(
    effect: EffectEstimate, metric: MetricConfig, alpha: float, planned_sample_size: int
) -> tuple[float, Interval, float]:
    """Return ``(tau2, interval, p_value)`` for one metric at one look."""
    if effect.is_degenerate:
        return math.nan, Interval.unbounded(), 1.0
    if metric.tau is not None:
        tau2 = metric.tau**2
    else:
        # Variance shrinks like 1/n, so project the current variance to the planned size.
        n_now = effect.control.n + effect.treatment.n
        planned_variance = effect.variance * n_now / planned_sample_size
        tau2 = optimal_mixture_ratio(alpha) * planned_variance
    test = NormalMixtureTest(alpha=alpha, tau2=tau2)
    return (
        tau2,
        test.confidence_interval(effect.estimate, effect.variance),
        test.p_value(effect.estimate, effect.variance),
    )


def analyze(
    data: pd.DataFrame,
    config: Config,
    *,
    previous: AnalysisResult | None = None,
    look: int | None = None,
) -> AnalysisResult:
    """Analyse the experiment on all data collected so far.

    Every interval and p-value is *always valid*: the analysis may be repeated after each
    new batch of data and the error guarantees still hold, so it is safe to call this from
    a scheduled CI job. Stop at the first terminal decision (ship, rollback or invalid).

    Args:
        data: One row per randomisation unit.
        config: Validated configuration.
        previous: Result of the previous look on a prefix of the same data stream. When
            given, intervals are intersected and p-values minimised across looks, which is
            valid for confidence sequences and can only sharpen the inference.
        look: Optional look index recorded on the result.

    Returns:
        The analysis result, including the release decision.
    """
    arms = split_arms(data, config)
    exp, settings = config.experiment, config.analysis
    counts = {exp.control: len(arms.control), exp.treatment: len(arms.treatment)}
    sample_size = sum(counts.values())
    if sample_size == 0:
        raise DataError(
            f"no rows match control {exp.control!r} or treatment {exp.treatment!r} in "
            f"column {exp.variant_column!r}"
        )
    srm = sample_ratio_mismatch(counts, exp.allocation, alpha=settings.srm_alpha)

    warnings: list[str] = []
    if arms.ignored_rows:
        warnings.append(
            f"ignored {arms.ignored_rows:,} row(s) with other variant labels: "
            f"{', '.join(arms.ignored_labels)}"
        )

    previous_by_name: dict[str, MetricResult] = {}
    if previous is not None:
        previous_by_name = {m.metric.name: m for m in previous.metrics}
        if set(previous_by_name) != {m.name for m in config.metrics}:
            raise ConfigError("previous result was produced with a different set of metrics")

    warming_up = sample_size < settings.min_sample_size
    alpha = config.metric_alpha
    results: list[MetricResult] = []
    for metric in config.metrics:
        effect, dropped = _estimate(metric, arms)
        tau2, interval, p_value = _infer(effect, metric, alpha, settings.planned_sample_size)
        if metric.name in previous_by_name:
            prior = previous_by_name[metric.name]
            interval = interval.intersect(prior.interval)
            p_value = min(p_value, prior.p_value)
        if sum(dropped.values()):
            warnings.append(
                f"{metric.name}: dropped {dropped['control']:,} control and "
                f"{dropped['treatment']:,} treatment row(s) with missing values"
            )
        if effect.is_degenerate and not warming_up:
            warnings.append(
                f"{metric.name}: no inference possible yet ({effect.degenerate_reason})"
            )
        if interval.is_empty:
            warnings.append(
                f"{metric.name}: intervals from different looks no longer overlap; the data "
                "may violate the model's assumptions (e.g. non-stationary traffic)"
            )
        verdict = (
            MetricVerdict.PENDING
            if warming_up
            else metric_verdict(metric.role, metric.direction, interval, metric.tolerance)
        )
        results.append(
            MetricResult(metric, effect, alpha, tau2, interval, p_value, verdict, dropped)
        )

    srm_detail = (
        f"observed {counts[exp.control]:,} control vs {counts[exp.treatment]:,} treatment, "
        f"expected shares {exp.allocation[exp.control]:.3g}/{exp.allocation[exp.treatment]:.3g}, "
        f"p = {srm.p_value:.2g}"
    )
    decision, reasons = release_decision(
        srm_mismatch=srm.mismatch,
        srm_detail=srm_detail,
        sample_size=sample_size,
        min_sample_size=settings.min_sample_size,
        planned_sample_size=settings.planned_sample_size,
        verdicts=[(r.metric.name, r.metric.role, r.verdict) for r in results],
    )
    return AnalysisResult(
        experiment=exp.name,
        decision=decision,
        reasons=reasons,
        srm=srm,
        sample_size=sample_size,
        planned_sample_size=settings.planned_sample_size,
        min_sample_size=settings.min_sample_size,
        metrics=tuple(results),
        warnings=tuple(warnings),
        look=look,
    )


def _sorted_by_time(data: pd.DataFrame, column: str) -> pd.DataFrame:
    if column not in data.columns:
        raise DataError(f"timestamp column {column!r} not found")
    stamps = data[column]
    if stamps.isna().any():
        raise DataError(f"timestamp column {column!r} contains missing values")
    if not (pd.api.types.is_numeric_dtype(stamps) or pd.api.types.is_datetime64_any_dtype(stamps)):
        try:
            stamps = pd.to_datetime(stamps, utc=True, format="mixed")
        except (ValueError, TypeError) as exc:
            raise DataError(f"cannot parse timestamp column {column!r}: {exc}") from exc
    order = np.argsort(stamps.to_numpy(), kind="stable")
    ordered: pd.DataFrame = data.iloc[order].reset_index(drop=True)
    return ordered


def replay(data: pd.DataFrame, config: Config, looks: int = 20) -> list[AnalysisResult]:
    """Re-run the analysis at ``looks`` evenly spaced points in time.

    This shows what a scheduled job would have decided as data arrived, and at which
    look a terminal decision would first have been reached. Requires
    ``experiment.timestamp_column``.

    Args:
        data: One row per randomisation unit, with an exposure timestamp.
        config: Validated configuration.
        looks: Number of cumulative looks.

    Returns:
        One result per look, chained so intervals and p-values are running summaries.
    """
    column = config.experiment.timestamp_column
    if column is None:
        raise ConfigError("replay requires experiment.timestamp_column in the config")
    if isinstance(looks, bool) or not isinstance(looks, int) or looks < 1:
        raise ValueError(f"looks must be a positive integer, got {looks!r}")
    ordered = _sorted_by_time(data, column)
    total = len(ordered)
    if total == 0:
        raise DataError("data is empty")
    sizes = sorted({max(1, math.ceil(total * k / looks)) for k in range(1, looks + 1)})

    exp = config.experiment
    if exp.variant_column not in ordered.columns:
        raise DataError(f"missing column(s) {exp.variant_column!r}")
    labels = variant_labels(ordered[exp.variant_column])
    in_arms = ((labels == exp.control) | (labels == exp.treatment)).to_numpy().cumsum()

    results: list[AnalysisResult] = []
    previous: AnalysisResult | None = None
    for size in sizes:
        if in_arms[size - 1] == 0:
            continue  # nothing to analyse yet at this point in time
        result = analyze(ordered.iloc[:size], config, previous=previous, look=len(results) + 1)
        results.append(result)
        previous = result
    if not results:
        raise DataError(
            f"no rows match control {exp.control!r} or treatment {exp.treatment!r} in "
            f"column {exp.variant_column!r}"
        )
    return results


def first_terminal(results: list[AnalysisResult]) -> AnalysisResult | None:
    """Return the first result whose decision is terminal, if any."""
    return next((r for r in results if r.decision.is_terminal), None)
