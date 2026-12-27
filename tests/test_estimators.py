from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from peekguard.stats.estimators import (
    Scale,
    mean_effect,
    ratio_effect,
    summarize_mean,
    summarize_ratio,
)
from peekguard.stats.fixed import fixed_horizon_interval, fixed_horizon_p_value

# Integer-valued data keeps shifts exact in float64; with arbitrary floats, adding an
# offset can legitimately erase tiny values (4e-95 + 1.0 == 1.0) and the property fails.
values = arrays(
    np.float64,
    st.integers(min_value=2, max_value=50),
    elements=st.integers(min_value=-1000, max_value=1000).map(float),
)


class TestMeanEffect:
    def test_absolute_matches_hand_computation(self) -> None:
        c = np.array([1.0, 2.0, 3.0, 4.0])
        t = np.array([2.0, 4.0, 6.0])
        eff = mean_effect(c, t)
        assert eff.estimate == pytest.approx(4.0 - 2.5)
        assert eff.variance == pytest.approx(np.var(t, ddof=1) / 3 + np.var(c, ddof=1) / 4)
        assert eff.scale is Scale.ABSOLUTE
        assert not eff.is_degenerate

    def test_relative_delta_method(self) -> None:
        c = np.array([10.0, 12.0, 8.0, 10.0])
        t = np.array([11.0, 13.0, 12.0, 12.0])
        eff = mean_effect(c, t, scale=Scale.RELATIVE)
        mc, mt = c.mean(), t.mean()
        vc, vt = np.var(c, ddof=1) / 4, np.var(t, ddof=1) / 4
        assert eff.estimate == pytest.approx(mt / mc - 1)
        assert eff.variance == pytest.approx(vt / mc**2 + mt**2 * vc / mc**4)

    @settings(max_examples=300, deadline=None)
    @given(c=values, t=values, shift=st.integers(min_value=-(10**6), max_value=10**6).map(float))
    def test_absolute_effect_is_shift_invariant(
        self, c: np.ndarray, t: np.ndarray, shift: float
    ) -> None:
        base = mean_effect(c, t)
        moved = mean_effect(c + shift, t + shift)
        if base.is_degenerate:
            assert moved.is_degenerate
            return
        assert moved.estimate == pytest.approx(base.estimate, abs=1e-6)
        assert moved.variance == pytest.approx(base.variance, rel=1e-6, abs=1e-9)

    def test_relative_variance_agrees_with_bootstrap(self) -> None:
        rng = np.random.default_rng(1)
        c = rng.exponential(2.0, 4000)
        t = rng.exponential(2.2, 4000)
        eff = mean_effect(c, t, scale=Scale.RELATIVE)
        boots = [
            rng.choice(t, t.size).mean() / rng.choice(c, c.size).mean() - 1 for _ in range(2000)
        ]
        assert eff.variance == pytest.approx(np.var(boots), rel=0.12)

    def test_cuped_is_unbiased_and_reduces_variance(self) -> None:
        rng = np.random.default_rng(2)
        raw, adjusted, reductions = [], [], []
        for _ in range(400):
            x_c, x_t = rng.normal(0, 1, 500), rng.normal(0, 1, 500)
            y_c = 2 + 0.9 * x_c + rng.normal(0, 0.5, 500)
            y_t = 2.1 + 0.9 * x_t + rng.normal(0, 0.5, 500)
            raw.append(mean_effect(y_c, y_t).estimate)
            eff = mean_effect(y_c, y_t, control_covariate=x_c, treatment_covariate=x_t)
            adjusted.append(eff.estimate)
            assert eff.variance_reduction is not None
            reductions.append(eff.variance_reduction)
        assert np.mean(adjusted) == pytest.approx(0.1, abs=0.005)
        # corr^2 = 0.81 / (0.81 + 0.25) ~= 0.764
        assert np.mean(reductions) == pytest.approx(0.764, abs=0.03)
        assert np.var(adjusted) < 0.35 * np.var(raw)

    def test_cuped_with_constant_covariate_is_a_no_op(self) -> None:
        y_c, y_t = np.array([1.0, 2.0, 3.0]), np.array([2.0, 3.0, 5.0])
        ones = np.ones(3)
        eff = mean_effect(y_c, y_t, control_covariate=ones, treatment_covariate=ones)
        assert eff.cuped_theta == 0.0
        assert eff.estimate == pytest.approx(mean_effect(y_c, y_t).estimate)
        assert eff.variance_reduction == pytest.approx(0.0)

    def test_covariate_validation(self) -> None:
        with pytest.raises(ValueError, match="both arms"):
            mean_effect([1.0, 2.0], [1.0, 2.0], control_covariate=[1.0, 2.0])
        with pytest.raises(ValueError, match="same length"):
            mean_effect(
                [1.0, 2.0], [1.0, 2.0], control_covariate=[1.0], treatment_covariate=[1.0, 2.0]
            )

    @pytest.mark.parametrize(
        ("control", "treatment", "scale", "reason"),
        [
            ([1.0], [1.0, 2.0], Scale.ABSOLUTE, "fewer than 2"),
            ([], [1.0, 2.0], Scale.ABSOLUTE, "fewer than 2"),
            ([0.0, 0.0], [1.0, 2.0], Scale.RELATIVE, "control mean is zero"),
            ([3.0, 3.0], [3.0, 3.0], Scale.ABSOLUTE, "zero estimated variance"),
            ([0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0], Scale.RELATIVE, "zero estimated variance"),
        ],
    )
    def test_degenerate_cases(
        self, control: list[float], treatment: list[float], scale: Scale, reason: str
    ) -> None:
        eff = mean_effect(control, treatment, scale=scale)
        assert eff.is_degenerate
        assert eff.degenerate_reason is not None
        assert reason in eff.degenerate_reason
        assert math.isnan(eff.variance)

    def test_degenerate_still_reports_point_estimate_when_possible(self) -> None:
        eff = mean_effect([3.0, 3.0], [4.0, 4.0])
        assert eff.estimate == 1.0
        rel = mean_effect([2.0, 2.0], [3.0, 3.0], scale=Scale.RELATIVE)
        assert rel.estimate == pytest.approx(0.5)

    @pytest.mark.parametrize("bad", [[1.0, math.nan], [1.0, math.inf], [[1.0, 2.0]]])
    def test_rejects_bad_input(self, bad: list[float]) -> None:
        with pytest.raises(ValueError, match="control"):
            mean_effect(bad, [1.0, 2.0])


class TestRatioEffect:
    def test_ratio_of_sums(self) -> None:
        summary = summarize_ratio([1.0, 3.0], [2.0, 2.0])
        assert summary.mean == pytest.approx(1.0)

    def test_variance_agrees_with_bootstrap(self) -> None:
        rng = np.random.default_rng(3)
        sessions_c = 1 + rng.poisson(3, 3000)
        sessions_t = 1 + rng.poisson(3, 3000)
        revenue_c = rng.gamma(2.0, 1.0, 3000) * sessions_c
        revenue_t = rng.gamma(2.0, 1.1, 3000) * sessions_t
        eff = ratio_effect(revenue_c, sessions_c, revenue_t, sessions_t, scale=Scale.RELATIVE)
        boots = []
        for _ in range(2000):
            i, j = rng.integers(0, 3000, 3000), rng.integers(0, 3000, 3000)
            rt = revenue_t[j].sum() / sessions_t[j].sum()
            rc = revenue_c[i].sum() / sessions_c[i].sum()
            boots.append(rt / rc - 1)
        assert eff.estimate == pytest.approx(0.1, abs=0.04)
        assert eff.variance == pytest.approx(np.var(boots), rel=0.12)

    def test_zero_denominator_is_degenerate(self) -> None:
        eff = ratio_effect([1.0, 2.0], [0.0, 0.0], [1.0, 2.0], [1.0, 1.0])
        assert eff.is_degenerate
        assert eff.degenerate_reason is not None
        assert "denominator" in eff.degenerate_reason
        assert math.isnan(eff.estimate)

    def test_small_samples(self) -> None:
        assert summarize_ratio([], []).n == 0
        single = summarize_ratio([2.0], [4.0])
        assert single.mean == 0.5
        assert math.isnan(single.variance_of_mean)

    def test_length_mismatch(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            summarize_ratio([1.0, 2.0], [1.0])


class TestSummaries:
    def test_summarize_mean(self) -> None:
        s = summarize_mean([1.0, 3.0])
        assert (s.n, s.mean, s.variance_of_mean) == (2, 2.0, 1.0)
        assert summarize_mean([]).n == 0
        assert math.isnan(summarize_mean([5.0]).variance_of_mean)


class TestFixedHorizon:
    def test_interval_and_p_value(self) -> None:
        iv = fixed_horizon_interval(1.0, 0.25, alpha=0.05)
        assert iv.lower == pytest.approx(1.0 - 1.959964 * 0.5, rel=1e-6)
        assert fixed_horizon_p_value(1.959964 * 0.5, 0.25) == pytest.approx(0.05, rel=1e-5)
        assert fixed_horizon_p_value(0.0, 1.0) == 1.0

    def test_validation(self) -> None:
        with pytest.raises(ValueError, match="variance"):
            fixed_horizon_p_value(1.0, 0.0)
        with pytest.raises(ValueError, match="alpha"):
            fixed_horizon_interval(1.0, 1.0, alpha=1.5)


class TestNumericalNoise:
    """Regression tests for a bug found by Hypothesis: rounding noise looked like signal."""

    def test_constant_column_after_offset_has_zero_variance(self) -> None:
        c = np.zeros(2) + 14.928799482332735
        t = np.zeros(9) + 14.928799482332735
        assert summarize_mean(t).variance_of_mean == 0.0
        assert mean_effect(c, t).is_degenerate

    def test_tiny_relative_spread_is_noise(self) -> None:
        base = 1e6
        y = np.array([base, base * (1 + 1e-15), base])
        assert summarize_mean(y).variance_of_mean == 0.0

    def test_genuine_small_spread_is_kept(self) -> None:
        y = np.array([1.0, 1.0 + 1e-9, 1.0 - 1e-9])
        assert summarize_mean(y).variance_of_mean > 0.0

    def test_proportional_ratio_has_zero_variance(self) -> None:
        den = np.array([1.0, 2.0, 3.0, 7.0])
        assert summarize_ratio(0.1 * den, den).variance_of_mean == 0.0


def test_relative_effect_with_negative_baseline() -> None:
    eff = mean_effect([-10.0, -11.0, -9.0], [-9.5, -10.0, -9.0], scale=Scale.RELATIVE)
    assert eff.estimate == pytest.approx((-9.5 + 10.0) / 10.0)
    assert eff.estimate > 0
    c, t = np.array([-10.0, -11.0, -9.0]), np.array([-9.5, -10.0, -9.0])
    vc, vt = np.var(c, ddof=1) / 3, np.var(t, ddof=1) / 3
    assert eff.variance == pytest.approx(vt / c.mean() ** 2 + t.mean() ** 2 * vc / c.mean() ** 4)
