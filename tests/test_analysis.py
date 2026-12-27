from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from peekguard.analysis import analyze, first_terminal, replay
from peekguard.config import Config
from peekguard.decision import Decision, MetricVerdict
from peekguard.errors import ConfigError, DataError

from .conftest import make_config, make_frame


def test_clear_win_ships(config: Config) -> None:
    result = analyze(make_frame(20_000, lift=0.1, seed=1), config)
    assert result.decision is Decision.SHIP
    assert result.exit_code == 0
    conv, lat = result.metrics
    assert conv.verdict is MetricVerdict.WIN
    assert lat.verdict is MetricVerdict.PASS
    assert conv.interval.contains(0.1)
    assert conv.alpha == pytest.approx(0.025)
    assert conv.p_value < conv.alpha


def test_guardrail_regression_rolls_back(config: Config) -> None:
    result = analyze(make_frame(20_000, lift=0.1, latency_lift=0.10, seed=2), config)
    assert result.decision is Decision.ROLLBACK
    assert result.metrics[1].verdict is MetricVerdict.FAIL
    assert result.metrics[1].interval.contains(0.10)


def test_no_effect_continues_then_is_inconclusive() -> None:
    config = make_config(analysis={"planned_sample_size": 20_000})
    early = analyze(make_frame(8_000, seed=3), config)
    assert early.decision is Decision.CONTINUE
    final = analyze(make_frame(20_000, seed=3), config)
    assert final.decision is Decision.INCONCLUSIVE
    assert final.exit_code == 30


def test_sample_ratio_mismatch_invalidates(config: Config) -> None:
    result = analyze(make_frame(20_000, lift=0.2, treatment_share=0.47, seed=4), config)
    assert result.decision is Decision.INVALID
    assert result.srm.mismatch


def test_warm_up_keeps_verdicts_pending() -> None:
    config = make_config(analysis={"min_sample_size": 5_000})
    result = analyze(make_frame(1_000, lift=1.0, seed=5), config)
    assert result.decision is Decision.CONTINUE
    assert all(m.verdict is MetricVerdict.PENDING for m in result.metrics)
    assert "warming up" in result.reasons[0]


def test_fixed_tau_is_used() -> None:
    raw_metric = {
        "name": "m",
        "role": "primary",
        "column": "y",
        "direction": "increase",
        "scale": "absolute",
        "tau": 0.05,
    }
    config = make_config(metrics=[raw_metric])
    result = analyze(make_frame(2_000, seed=6), config)
    assert result.metrics[0].tau2 == pytest.approx(0.0025)


def test_missing_values_are_dropped_with_warning(config: Config) -> None:
    frame = make_frame(2_000, seed=7)
    frame.loc[:99, "latency"] = np.nan
    result = analyze(frame, config)
    lat = result.metrics[1]
    assert sum(lat.dropped.values()) == 100
    assert lat.effect.control.n + lat.effect.treatment.n == 1_900
    assert any("latency: dropped" in w for w in result.warnings)


def test_ignored_variant_warning(config: Config) -> None:
    frame = make_frame(2_000, seed=8)
    frame.loc[:9, "variant"] = "C"
    result = analyze(frame, config)
    assert result.sample_size == 1_990
    assert any("ignored 10 row" in w for w in result.warnings)


def test_degenerate_metric_warns_and_stays_pending(config: Config) -> None:
    frame = make_frame(2_000, seed=9)
    frame["latency"] = 0.0  # relative effect undefined
    result = analyze(frame, config)
    lat = result.metrics[1]
    assert lat.effect.is_degenerate
    assert lat.verdict is MetricVerdict.PENDING
    assert math.isnan(lat.tau2)
    assert lat.p_value == 1.0
    assert any("no inference possible" in w for w in result.warnings)


def test_no_matching_rows(config: Config) -> None:
    frame = make_frame(100)
    frame["variant"] = "Z"
    with pytest.raises(DataError, match="no rows match"):
        analyze(frame, config)


def test_previous_must_have_same_metrics(config: Config) -> None:
    previous = analyze(make_frame(1_000), config)
    other = make_config(metrics=[config_metric("other")])
    with pytest.raises(ConfigError, match="different set of metrics"):
        analyze(make_frame(1_000), other, previous=previous)


def config_metric(name: str) -> dict[str, str]:
    return {"name": name, "role": "primary", "column": "y", "direction": "increase"}


def test_empty_interval_warning(config: Config) -> None:
    previous = analyze(make_frame(5_000, lift=0.5, seed=10), config)
    # A later look with the opposite effect cannot overlap the earlier interval.
    later = make_frame(5_000, lift=-0.5, seed=11)
    result = analyze(later, config, previous=previous)
    assert result.metrics[0].interval.is_empty
    assert result.metrics[0].verdict is MetricVerdict.PENDING
    assert result.decision is not Decision.SHIP
    assert any("no longer overlap" in w for w in result.warnings)


class TestReplay:
    def test_intervals_nest_and_p_values_fall(self, config: Config) -> None:
        results = replay(make_frame(20_000, lift=0.05, seed=12), config, looks=10)
        assert [r.look for r in results] == list(range(1, 11))
        for before, after in itertools.pairwise(results):
            for m0, m1 in zip(before.metrics, after.metrics, strict=True):
                assert m1.interval.lower >= m0.interval.lower
                assert m1.interval.upper <= m0.interval.upper
                assert m1.p_value <= m0.p_value
        assert results[-1].sample_size == 20_000

    def test_stops_early_on_large_effect(self, config: Config) -> None:
        results = replay(make_frame(20_000, lift=0.3, seed=13), config, looks=20)
        terminal = first_terminal(results)
        assert terminal is not None
        assert terminal.decision is Decision.SHIP
        assert terminal.look is not None
        assert terminal.look < 10

    def test_sorts_by_timestamp(self, config: Config) -> None:
        frame = make_frame(4_000, seed=14)
        shuffled = frame.sample(frac=1.0, random_state=0)
        a = replay(frame, config, looks=4)
        b = replay(shuffled, config, looks=4)
        assert [r.sample_size for r in a] == [r.sample_size for r in b]
        assert a[0].metrics[0].effect.estimate == pytest.approx(b[0].metrics[0].effect.estimate)

    def test_parses_string_timestamps(self, config: Config) -> None:
        frame = make_frame(2_000, seed=15)
        frame["ts"] = pd.Timestamp("2026-01-01T00:00:00Z") + pd.to_timedelta(frame["ts"], "s")
        frame["ts"] = frame["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        assert len(replay(frame, config, looks=3)) == 3

    def test_skips_looks_without_arm_rows(self, config: Config) -> None:
        frame = make_frame(1_000, seed=16)
        frame.loc[:499, "variant"] = "C"
        results = replay(frame, config, looks=4)
        assert [r.look for r in results] == [1, 2]

    def test_errors(self, config: Config) -> None:
        no_ts = make_config(experiment={"timestamp_column": None})
        with pytest.raises(ConfigError, match="timestamp_column"):
            replay(make_frame(100), no_ts)
        with pytest.raises(ValueError, match="looks"):
            replay(make_frame(100), config, looks=0)
        with pytest.raises(DataError, match="not found"):
            replay(make_frame(100).drop(columns=["ts"]), config)
        bad = make_frame(100)
        bad.loc[0, "ts"] = np.nan
        with pytest.raises(DataError, match="missing values"):
            replay(bad, config)
        text = make_frame(100)
        text["ts"] = "not a time"
        with pytest.raises(DataError, match="cannot parse"):
            replay(text, config)
        with pytest.raises(DataError, match="empty"):
            replay(make_frame(100).iloc[:0], config)
        none = make_frame(100)
        none["variant"] = "Z"
        with pytest.raises(DataError, match="no rows match"):
            replay(none, config)
        with pytest.raises(DataError, match="missing column"):
            replay(make_frame(100).drop(columns=["variant"]), config)


def test_all_zero_treatment_arm_is_pending_not_a_crash() -> None:
    # Regression: zero errors in treatment gave a relative variance of exactly 0, which
    # used to crash the sequential test (tau2 = 0) instead of waiting for more data.
    metric = {
        "name": "errors",
        "role": "guardrail",
        "column": "err",
        "direction": "decrease",
        "scale": "relative",
        "tolerance": 0.1,
    }
    config = make_config(metrics=[metric], analysis={"min_sample_size": 4})
    frame = make_frame(400, seed=20)
    frame["err"] = np.where((frame["variant"] == "A") & (frame.index % 50 == 0), 1.0, 0.0)
    for tau in (None, 0.1):
        cfg = config if tau is None else make_config(metrics=[{**metric, "tau": tau}])
        result = analyze(frame, cfg)
        err = result.metrics[0]
        assert err.effect.is_degenerate
        assert err.verdict is MetricVerdict.PENDING
        assert err.effect.estimate == pytest.approx(-1.0)


def test_negative_baseline_relative_effect_has_the_right_sign() -> None:
    # Regression: a loss shrinking from -10 to -9.5 is an improvement (+5%), not -5%.
    metric = {
        "name": "profit",
        "role": "primary",
        "column": "y",
        "direction": "increase",
        "scale": "relative",
    }
    config = make_config(metrics=[metric])
    frame = make_frame(20_000, lift=0.5, seed=21)
    frame["y"] -= 11.0  # control mean ~ -10, treatment mean ~ -9.5
    result = analyze(frame, config)
    profit = result.metrics[0]
    assert profit.effect.estimate == pytest.approx(0.05, abs=0.01)
    assert profit.verdict is MetricVerdict.WIN
    assert result.decision is Decision.SHIP


def test_huge_values_do_not_crash() -> None:
    frame = make_frame(1_000, seed=22)
    frame["y"] = frame["y"] * 1e200
    result = analyze(frame, make_config())
    assert result.metrics[0].effect.is_degenerate
    assert result.metrics[0].verdict is MetricVerdict.PENDING
