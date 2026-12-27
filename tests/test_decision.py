from __future__ import annotations

import pytest

from peekguard.config import Direction, MetricRole
from peekguard.decision import Decision, MetricVerdict, metric_verdict, release_decision
from peekguard.stats.sequential import Interval

P, G = MetricRole.PRIMARY, MetricRole.GUARDRAIL
UP, DOWN = Direction.INCREASE, Direction.DECREASE


@pytest.mark.parametrize(
    ("role", "direction", "interval", "tolerance", "expected"),
    [
        (P, UP, Interval(0.01, 0.05), 0.0, MetricVerdict.WIN),
        (P, UP, Interval(-0.05, -0.01), 0.0, MetricVerdict.LOSS),
        (P, UP, Interval(-0.01, 0.05), 0.0, MetricVerdict.PENDING),
        (P, DOWN, Interval(-0.05, -0.01), 0.0, MetricVerdict.WIN),
        (P, DOWN, Interval(0.01, 0.05), 0.0, MetricVerdict.LOSS),
        (G, DOWN, Interval(-0.01, 0.02), 0.03, MetricVerdict.PASS),
        (G, DOWN, Interval(0.04, 0.06), 0.03, MetricVerdict.FAIL),
        (G, DOWN, Interval(0.01, 0.05), 0.03, MetricVerdict.PENDING),
        (G, UP, Interval(-0.02, 0.01), 0.03, MetricVerdict.PASS),
        (G, UP, Interval(-0.06, -0.04), 0.03, MetricVerdict.FAIL),
        (G, UP, Interval(-0.01, 0.01), 0.0, MetricVerdict.PENDING),
        (G, UP, Interval(0.01, 0.02), 0.0, MetricVerdict.PASS),
        (P, UP, Interval.unbounded(), 0.0, MetricVerdict.PENDING),
        # Empty interval (looks disagree): the model is broken, so never decisive.
        (G, UP, Interval(-0.01, -0.05), 0.03, MetricVerdict.PENDING),
        (P, UP, Interval(0.02, -0.01), 0.0, MetricVerdict.PENDING),
        (P, UP, Interval(0.6, 0.5), 0.0, MetricVerdict.PENDING),
        (G, DOWN, Interval(0.6, 0.5), 0.03, MetricVerdict.PENDING),
    ],
)
def test_metric_verdicts(
    role: MetricRole,
    direction: Direction,
    interval: Interval,
    tolerance: float,
    expected: MetricVerdict,
) -> None:
    assert metric_verdict(role, direction, interval, tolerance) is expected


def test_negative_tolerance_rejected() -> None:
    with pytest.raises(ValueError, match="tolerance"):
        metric_verdict(G, UP, Interval(0, 1), -0.1)


def _decide(
    verdicts: list[tuple[MetricRole, MetricVerdict]],
    *,
    srm: bool = False,
    n: int = 5000,
    minimum: int = 100,
    planned: int = 10_000,
) -> tuple[Decision, tuple[str, ...]]:
    return release_decision(
        srm_mismatch=srm,
        srm_detail="detail",
        sample_size=n,
        min_sample_size=minimum,
        planned_sample_size=planned,
        verdicts=[(f"m{i}", role, v) for i, (role, v) in enumerate(verdicts)],
    )


WIN, LOSS, PASS, FAIL, PEND = (
    MetricVerdict.WIN,
    MetricVerdict.LOSS,
    MetricVerdict.PASS,
    MetricVerdict.FAIL,
    MetricVerdict.PENDING,
)


def test_ship() -> None:
    decision, reasons = _decide([(P, WIN), (G, PASS)])
    assert decision is Decision.SHIP
    assert "primary metrics improved" in reasons[0]


def test_guardrail_only_canary_can_ship() -> None:
    decision, reasons = _decide([(G, PASS), (G, PASS)])
    assert decision is Decision.SHIP
    assert reasons == ("all guardrails are within tolerance",)


def test_rollback_lists_every_cause() -> None:
    decision, reasons = _decide([(P, LOSS), (G, FAIL), (G, PASS)])
    assert decision is Decision.ROLLBACK
    assert len(reasons) == 2


def test_rollback_beats_ship_signals() -> None:
    assert _decide([(P, WIN), (G, FAIL)])[0] is Decision.ROLLBACK


def test_srm_beats_everything() -> None:
    decision, reasons = _decide([(P, WIN), (G, PASS)], srm=True)
    assert decision is Decision.INVALID
    assert "sample ratio mismatch (detail)" in reasons[0]


def test_warm_up() -> None:
    decision, reasons = _decide([(P, WIN)], n=50)
    assert decision is Decision.CONTINUE
    assert "warming up" in reasons[0]


def test_continue_and_inconclusive() -> None:
    assert _decide([(P, PEND), (G, PASS)])[0] is Decision.CONTINUE
    decision, reasons = _decide([(P, PEND)], n=10_000)
    assert decision is Decision.INCONCLUSIVE
    assert "'m0'" in reasons[0]


def test_exit_codes_are_distinct_and_stable() -> None:
    codes = {d: d.exit_code for d in Decision}
    assert codes == {
        Decision.SHIP: 0,
        Decision.CONTINUE: 10,
        Decision.ROLLBACK: 20,
        Decision.INCONCLUSIVE: 30,
        Decision.INVALID: 40,
    }
    assert {d for d in Decision if d.is_terminal} == {
        Decision.SHIP,
        Decision.ROLLBACK,
        Decision.INVALID,
    }
