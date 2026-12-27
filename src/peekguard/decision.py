"""Turning always-valid intervals into metric verdicts and a release decision.

All verdicts are read off confidence intervals expressed in the *improvement* direction
(positive means better), so ``increase`` and ``decrease`` metrics are handled uniformly:

=========  =============================  ==============================
role       verdict                        condition on interval [lo, hi]
=========  =============================  ==============================
primary    ``LOSS``                       ``hi < 0``
primary    ``WIN``                        ``lo > 0``
guardrail  ``FAIL``                       ``hi < -tolerance``
guardrail  ``PASS``                       ``lo > -tolerance``
any        ``PENDING``                    otherwise
=========  =============================  ==============================

An *empty* interval (possible only when intervals from different looks are intersected
and stop overlapping) means the data contradict the model's assumptions, so its verdict is
always ``PENDING``: a broken model must never be able to ship or roll back on its own.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum

from peekguard.config import Direction, MetricRole
from peekguard.stats.sequential import Interval

__all__ = ["Decision", "MetricVerdict", "metric_verdict", "release_decision"]


class MetricVerdict(str, Enum):
    """Per-metric outcome."""

    WIN = "win"
    LOSS = "loss"
    PASS = "pass"
    FAIL = "fail"
    PENDING = "pending"


class Decision(str, Enum):
    """Overall release decision, each mapped to a distinct process exit code."""

    SHIP = "ship"
    CONTINUE = "continue"
    ROLLBACK = "rollback"
    INCONCLUSIVE = "inconclusive"
    INVALID = "invalid"

    @property
    def exit_code(self) -> int:
        """Exit code used by the CLI (0 for ship, distinct non-zero codes otherwise)."""
        return _EXIT_CODES[self]

    @property
    def is_terminal(self) -> bool:
        """Whether the experiment should stop at this decision."""
        return self in (Decision.SHIP, Decision.ROLLBACK, Decision.INVALID)


_EXIT_CODES = {
    Decision.SHIP: 0,
    Decision.CONTINUE: 10,
    Decision.ROLLBACK: 20,
    Decision.INCONCLUSIVE: 30,
    Decision.INVALID: 40,
}


def improvement_interval(interval: Interval, direction: Direction) -> Interval:
    """Re-express ``interval`` so that positive values mean improvement."""
    if direction is Direction.INCREASE:
        return interval
    return Interval(-interval.upper, -interval.lower)


def metric_verdict(
    role: MetricRole, direction: Direction, interval: Interval, tolerance: float = 0.0
) -> MetricVerdict:
    """Classify one metric from its always-valid interval.

    Args:
        role: Primary or guardrail.
        direction: Whether an increase is good.
        interval: Always-valid interval for treatment vs control, in natural units.
        tolerance: Allowed degradation for guardrails (ignored for primaries).
    """
    if tolerance < 0.0:
        raise ValueError("tolerance must be non-negative")
    if interval.is_empty:
        return MetricVerdict.PENDING
    good = improvement_interval(interval, direction)
    if role is MetricRole.PRIMARY:
        if good.upper < 0.0:
            return MetricVerdict.LOSS
        if good.lower > 0.0:
            return MetricVerdict.WIN
        return MetricVerdict.PENDING
    if good.upper < -tolerance:
        return MetricVerdict.FAIL
    if good.lower > -tolerance:
        return MetricVerdict.PASS
    return MetricVerdict.PENDING


def release_decision(
    *,
    srm_mismatch: bool,
    srm_detail: str,
    sample_size: int,
    min_sample_size: int,
    planned_sample_size: int,
    verdicts: Sequence[tuple[str, MetricRole, MetricVerdict]],
) -> tuple[Decision, tuple[str, ...]]:
    """Combine metric verdicts into a release decision with human-readable reasons.

    Precedence: invalid (SRM) > warm-up > rollback > ship > inconclusive > continue.
    """
    if srm_mismatch:
        return Decision.INVALID, (
            f"sample ratio mismatch ({srm_detail}); fix assignment or logging before "
            "trusting any metric",
        )
    if sample_size < min_sample_size:
        return Decision.CONTINUE, (
            f"warming up: {sample_size:,} units < min_sample_size {min_sample_size:,}",
        )

    losses = [name for name, _, v in verdicts if v is MetricVerdict.LOSS]
    failures = [name for name, _, v in verdicts if v is MetricVerdict.FAIL]
    if losses or failures:
        reasons = [f"primary metric {name!r} got significantly worse" for name in losses]
        reasons += [f"guardrail {name!r} degraded beyond its tolerance" for name in failures]
        return Decision.ROLLBACK, tuple(reasons)

    pending = [name for name, _, v in verdicts if v is MetricVerdict.PENDING]
    if not pending:
        has_primary = any(role is MetricRole.PRIMARY for _, role, _ in verdicts)
        message = (
            "all primary metrics improved and all guardrails are within tolerance"
            if has_primary
            else "all guardrails are within tolerance"
        )
        return Decision.SHIP, (message,)

    waiting = ", ".join(map(repr, pending))
    if sample_size >= planned_sample_size:
        return Decision.INCONCLUSIVE, (
            f"planned sample size {planned_sample_size:,} reached without a decisive "
            f"result for {waiting}",
        )
    return Decision.CONTINUE, (
        f"no decisive result yet ({sample_size:,} of {planned_sample_size:,} planned "
        f"units); waiting on {waiting}",
    )
