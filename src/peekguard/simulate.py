"""Monte Carlo demonstration of the peeking problem and how always-valid tests fix it.

Each simulated experiment streams ``n_per_arm`` standard-normal outcomes per arm (shifted
by ``effect`` standard deviations in treatment) and is analysed at ``looks`` evenly spaced
points. Three procedures are compared:

* **fixed horizon, analysed once** - a z-test at the final sample size only (valid);
* **fixed horizon, peeking** - the same z-test, stopping at the first significant look
  (invalid: the false-positive rate grows with the number of looks);
* **peekguard** - the normal-mixture sequential test, stopping at the first rejection.

Per-look sufficient statistics are drawn exactly (block sums are normal and within-block
sums of squares are chi-square), so large simulations run in well under a second.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

from peekguard.stats.sequential import log_likelihood_ratio, optimal_mixture_ratio

__all__ = ["SimulationResult", "simulate_peeking"]

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class SimulationResult:
    """Rejection rates of each procedure across simulated experiments.

    With ``effect == 0`` the rejection rates are false-positive rates; otherwise they
    are power. ``average_stopping_fraction`` is the mean fraction of the planned sample
    that peekguard needed among the experiments where it rejected.
    """

    runs: int
    looks: int
    n_per_arm: int
    alpha: float
    effect: float
    fixed_once_rejection_rate: float
    fixed_peeking_rejection_rate: float
    peekguard_rejection_rate: float
    average_stopping_fraction: float | None

    def to_dict(self) -> dict[str, float | int | None]:
        """Plain-dict representation (JSON serialisable)."""
        return asdict(self)


def _cumulative_arm(
    rng: np.random.Generator, runs: int, looks: int, block: int, mean: float
) -> tuple[FloatArray, FloatArray]:
    """Cumulative mean and variance-of-the-mean per look, shape ``(runs, looks)``."""
    sums = rng.normal(block * mean, math.sqrt(block), size=(runs, looks))
    within = rng.chisquare(block - 1, size=(runs, looks))
    n = block * np.arange(1, looks + 1, dtype=np.float64)
    cum_sum = np.cumsum(sums, axis=1)
    cum_sq = np.cumsum(within + sums**2 / block, axis=1)  # running sum of y**2
    sum_sq_dev = np.maximum(cum_sq - cum_sum**2 / n, 0.0)
    variance = sum_sq_dev / (n - 1.0)
    return cum_sum / n, variance / n


def simulate_peeking(
    *,
    runs: int = 2000,
    looks: int = 50,
    n_per_arm: int = 10_000,
    alpha: float = 0.05,
    effect: float = 0.0,
    seed: int | None = 0,
) -> SimulationResult:
    """Simulate continuously monitored A/B tests.

    Args:
        runs: Number of simulated experiments.
        looks: Number of evenly spaced analyses per experiment.
        n_per_arm: Units per arm at the final look; must be a multiple of ``looks`` with
            at least two units per look.
        alpha: Significance level.
        effect: True treatment effect in standard deviations (0 for an A/A test).
        seed: Seed for reproducibility.

    Returns:
        Rejection rates for each procedure.
    """
    if runs < 1:
        raise ValueError("runs must be at least 1")
    if looks < 1:
        raise ValueError("looks must be at least 1")
    if n_per_arm % looks != 0 or n_per_arm // looks < 2:
        raise ValueError("n_per_arm must be a multiple of looks with >= 2 units per look")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if not math.isfinite(effect):
        raise ValueError("effect must be finite")

    rng = np.random.default_rng(seed)
    block = n_per_arm // looks
    mean_c, var_c = _cumulative_arm(rng, runs, looks, block, 0.0)
    mean_t, var_t = _cumulative_arm(rng, runs, looks, block, effect)
    estimate = mean_t - mean_c
    variance = var_t + var_c

    z = np.abs(estimate) / np.sqrt(variance)
    z_crit = float(norm.ppf(1.0 - alpha / 2.0))
    fixed_once = z[:, -1] > z_crit
    fixed_peeking = (z > z_crit).any(axis=1)

    # Same tuning rule as the analysis engine: project the current variance to the
    # planned sample size and scale it by the width-optimal ratio.
    looks_index = np.arange(1, looks + 1, dtype=np.float64)
    planned_variance = variance * looks_index / looks
    tau2 = optimal_mixture_ratio(alpha) * planned_variance
    llr = log_likelihood_ratio(estimate, variance, tau2)
    crossed = llr >= math.log(1.0 / alpha)
    sequential = crossed.any(axis=1)

    stopping: float | None = None
    if sequential.any():
        first = np.argmax(crossed[sequential], axis=1) + 1
        stopping = float(np.mean(first / looks))

    return SimulationResult(
        runs=runs,
        looks=looks,
        n_per_arm=n_per_arm,
        alpha=alpha,
        effect=effect,
        fixed_once_rejection_rate=float(fixed_once.mean()),
        fixed_peeking_rejection_rate=float(fixed_peeking.mean()),
        peekguard_rejection_rate=float(sequential.mean()),
        average_stopping_fraction=stopping,
    )
