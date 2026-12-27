from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from peekguard.simulate import _cumulative_arm, simulate_peeking
from peekguard.stats.sequential import (
    Interval,
    NormalMixtureTest,
    log_likelihood_ratio,
    optimal_mixture_ratio,
)

finite = st.floats(min_value=-1e3, max_value=1e3, allow_nan=False)
positive = st.floats(min_value=1e-6, max_value=1e3, allow_nan=False)


class TestInterval:
    def test_basic_properties(self) -> None:
        iv = Interval(-1.0, 2.0)
        assert iv.width == 3.0
        assert iv.contains(0.0)
        assert not iv.contains(2.5)
        assert not iv.is_empty

    def test_intersection(self) -> None:
        assert Interval(-1, 2).intersect(Interval(0, 3)) == Interval(0, 2)
        assert Interval(0, 1).intersect(Interval(2, 3)).is_empty

    def test_unbounded(self) -> None:
        iv = Interval.unbounded()
        assert iv.contains(1e300)
        assert iv.intersect(Interval(1, 2)) == Interval(1, 2)


class TestOptimalRatio:
    def test_known_value_for_alpha_005(self) -> None:
        # Minimiser of (1 + 1/r)(log 20 + log(1 + r)/2), checked against a fine grid.
        grid = np.exp(np.linspace(-5, 10, 200_001))
        values = (1 + 1 / grid) * (math.log(20) + 0.5 * np.log1p(grid))
        assert optimal_mixture_ratio(0.05) == pytest.approx(grid[np.argmin(values)], rel=1e-3)

    def test_smaller_alpha_needs_larger_ratio(self) -> None:
        assert optimal_mixture_ratio(0.001) > optimal_mixture_ratio(0.05)

    @pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 2.0])
    def test_rejects_invalid_alpha(self, alpha: float) -> None:
        with pytest.raises(ValueError, match="alpha"):
            optimal_mixture_ratio(alpha)


class TestNormalMixtureTest:
    def test_matches_closed_form_from_johari_et_al(self) -> None:
        # Paired normal case of Johari et al.: V = 2 sigma^2 / n.
        sigma2, n, tau2, diff = 1.5, 400, 0.04, 0.2
        v = 2 * sigma2 / n
        expected = 0.5 * math.log(2 * sigma2 / (2 * sigma2 + n * tau2)) + (
            n**2 * tau2 * diff**2 / (4 * sigma2 * (2 * sigma2 + n * tau2))
        )
        test = NormalMixtureTest(alpha=0.05, tau2=tau2)
        assert test.log_likelihood_ratio(diff, v) == pytest.approx(expected, rel=1e-12)

    @given(estimate=finite, variance=positive, tau2=positive)
    def test_interval_and_p_value_are_dual(
        self, estimate: float, variance: float, tau2: float
    ) -> None:
        test = NormalMixtureTest(alpha=0.05, tau2=tau2)
        iv = test.confidence_interval(estimate, variance)
        # At the boundary of the confidence sequence, Lambda equals exactly 1/alpha.
        for bound in (iv.lower, iv.upper):
            llr = test.log_likelihood_ratio(estimate, variance, null=bound)
            assert llr == pytest.approx(math.log(20), rel=1e-6, abs=1e-6)
        assert test.p_value(estimate, variance, null=estimate) == 1.0

    def test_rejection_agrees_with_interval(self) -> None:
        test = NormalMixtureTest(alpha=0.05, tau2=0.01)
        iv = test.confidence_interval(0.3, 0.005)
        assert test.rejects(0.3, 0.005) == (not iv.contains(0.0))
        assert test.rejects(0.3, 0.005, null=iv.lower - 1e-9)
        assert not test.rejects(0.3, 0.005, null=iv.lower + 1e-9)

    def test_wider_than_fixed_horizon_interval(self) -> None:
        test = NormalMixtureTest.tuned(0.05, planned_variance=1e-4)
        assert test.half_width(1e-4) > 1.96 * math.sqrt(1e-4)

    def test_tuned_is_tightest_at_planned_variance(self) -> None:
        planned = 2e-3
        best = NormalMixtureTest.tuned(0.05, planned).half_width(planned)
        for factor in (0.25, 0.5, 2.0, 4.0):
            other = NormalMixtureTest(0.05, optimal_mixture_ratio(0.05) * planned * factor)
            assert other.half_width(planned) > best

    def test_p_value_bounds(self) -> None:
        test = NormalMixtureTest(alpha=0.05, tau2=1.0)
        assert test.p_value(0.0, 1e-6) == 1.0
        assert 0.0 <= test.p_value(50.0, 1e-2) < 1e-10

    @pytest.mark.parametrize("tau2", [0.0, -1.0, math.inf, math.nan])
    def test_rejects_invalid_tau2(self, tau2: float) -> None:
        with pytest.raises(ValueError, match="tau2"):
            NormalMixtureTest(alpha=0.05, tau2=tau2)

    @pytest.mark.parametrize("variance", [0.0, -1.0, math.nan, math.inf])
    def test_rejects_invalid_variance(self, variance: float) -> None:
        test = NormalMixtureTest(alpha=0.05, tau2=1.0)
        with pytest.raises(ValueError, match="variance"):
            test.confidence_interval(0.0, variance)
        with pytest.raises(ValueError, match="planned_variance"):
            NormalMixtureTest.tuned(0.05, variance)

    def test_vectorised_llr_broadcasts(self) -> None:
        out = log_likelihood_ratio(np.zeros((3, 4)), np.ones(4), 2.0)
        assert out.shape == (3, 4)
        assert np.allclose(out, 0.5 * np.log(1 / 3))


@pytest.mark.slow
class TestValidityUnderContinuousMonitoring:
    """Monte Carlo checks of the guarantees that justify the whole package."""

    @pytest.mark.parametrize(("alpha", "looks"), [(0.05, 100), (0.10, 25), (0.01, 50)])
    def test_type_one_error_controlled_with_peeking(self, alpha: float, looks: int) -> None:
        result = simulate_peeking(
            runs=4000, looks=looks, n_per_arm=200 * looks, alpha=alpha, seed=11
        )
        # Binomial standard error at 4000 runs is <= 0.5 percentage points.
        assert result.peekguard_rejection_rate <= alpha + 3 * math.sqrt(alpha / 4000)

    def test_naive_peeking_inflates_type_one_error(self) -> None:
        result = simulate_peeking(runs=4000, looks=100, n_per_arm=20_000, seed=3)
        assert result.fixed_peeking_rejection_rate > 0.2
        assert abs(result.fixed_once_rejection_rate - 0.05) < 0.015

    def test_time_uniform_coverage(self) -> None:
        # Every interval along each path must contain the truth with prob >= 1 - alpha.
        rng = np.random.default_rng(5)
        runs, looks, block, effect = 2000, 40, 50, 0.3
        x = rng.normal(0.0, 1.0, (runs, looks * block)).cumsum(axis=1)[:, block - 1 :: block]
        y = rng.normal(effect, 2.0, (runs, looks * block)).cumsum(axis=1)[:, block - 1 :: block]
        n = block * np.arange(1, looks + 1)
        estimate = y / n - x / n
        variance = (1.0 + 4.0) / n  # known variances
        test = NormalMixtureTest.tuned(0.05, planned_variance=float(variance[-1]))
        half = np.array([test.half_width(float(v)) for v in variance])
        covered = (np.abs(estimate - effect) <= half).all(axis=1)
        assert covered.mean() >= 0.95 - 3 * math.sqrt(0.05 * 0.95 / runs)

    def test_detects_real_effects(self) -> None:
        result = simulate_peeking(runs=1000, looks=20, n_per_arm=10_000, effect=0.08, seed=2)
        assert result.peekguard_rejection_rate > 0.95
        assert result.average_stopping_fraction is not None
        assert result.average_stopping_fraction < 0.6


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"runs": 0}, "runs"),
        ({"looks": 0}, "looks"),
        ({"looks": 3, "n_per_arm": 10}, "multiple of looks"),
        ({"looks": 10, "n_per_arm": 10}, "multiple of looks"),
        ({"alpha": 1.0}, "alpha"),
        ({"effect": math.inf}, "effect"),
    ],
)
def test_simulation_argument_validation(kwargs: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        simulate_peeking(**kwargs)  # type: ignore[arg-type]


def test_simulation_without_rejections_has_no_stopping_time() -> None:
    result = simulate_peeking(runs=5, looks=2, n_per_arm=20, alpha=1e-12, seed=0)
    assert result.peekguard_rejection_rate == 0.0
    assert result.average_stopping_fraction is None
    assert result.to_dict()["runs"] == 5


@pytest.mark.slow
@pytest.mark.parametrize(("effect", "looks"), [(0.0, 50), (0.05, 20), (0.0, 100)])
def test_chained_intervals_with_data_dependent_tuning_keep_coverage(
    effect: float, looks: int
) -> None:
    """The engine's exact procedure: plug-in variances, tau re-tuned at every look, and
    intervals intersected across looks. The guarantee is asymptotic, so check it."""
    alpha, runs, block = 0.05, 4000, 100
    rng = np.random.default_rng(17)
    mean_c, var_c = _cumulative_arm(rng, runs, looks, block, 0.0)
    mean_t, var_t = _cumulative_arm(rng, runs, looks, block, effect)
    estimate, variance = mean_t - mean_c, var_t + var_c
    fraction = np.arange(1, looks + 1) / looks
    tau2 = optimal_mixture_ratio(alpha) * variance * fraction
    half = np.sqrt(
        2
        * variance
        * (variance + tau2)
        / tau2
        * (math.log(1 / alpha) + 0.5 * np.log1p(tau2 / variance))
    )
    # Running intersection misses the truth iff some individual look misses it.
    lower = np.maximum.accumulate(estimate - half, axis=1)
    upper = np.minimum.accumulate(estimate + half, axis=1)
    missed = ((lower > effect) | (upper < effect)).any(axis=1)
    assert missed.mean() <= alpha + 3 * math.sqrt(alpha * (1 - alpha) / runs)
