"""Generate the synthetic canary datasets used in the README and the test suite.

Scenario: a new ranking model (``treatment``) is canaried against the current model
(``control``) with a 50/50 split. One row per user, with:

* ``converted`` - did the user buy anything during the experiment (primary metric);
* ``pre_orders`` - orders in the 4 weeks *before* the experiment (CUPED covariate);
* ``latency_ms`` - the user's mean page latency (guardrail, lower is better);
* ``errors`` / ``requests`` - failed and total requests (guardrail ratio metric);
* ``revenue`` / ``sessions`` - revenue per session (guardrail ratio metric).

``good_canary.csv.gz`` has a real conversion lift and harmless side effects;
``bad_canary.csv.gz`` has a similar lift but a latency regression beyond tolerance.

Usage::

    python examples/generate_demo_data.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
START = pd.Timestamp("2026-11-02T00:00:00Z")


@dataclass(frozen=True)
class Scenario:
    """Relative effects of the treatment on each outcome."""

    name: str
    conversion_lift: float
    latency_lift: float
    error_lift: float
    revenue_lift: float


SCENARIOS = (
    Scenario(
        "good_canary", conversion_lift=0.06, latency_lift=0.01, error_lift=0.0, revenue_lift=0.02
    ),
    Scenario(
        "bad_canary", conversion_lift=0.05, latency_lift=0.08, error_lift=0.05, revenue_lift=0.0
    ),
)


def generate(scenario: Scenario, n_users: int = 40_000, seed: int = 7) -> pd.DataFrame:
    """Simulate one row per user for ``scenario``."""
    rng = np.random.default_rng(seed)
    treated = rng.random(n_users) < 0.5

    propensity = rng.gamma(shape=2.0, scale=0.5, size=n_users)
    pre_orders = rng.poisson(2.0 * propensity)
    p_convert = np.clip(0.04 + 0.16 * propensity, 0.0, 0.9)
    p_convert = np.where(treated, p_convert * (1 + scenario.conversion_lift), p_convert)
    converted = (rng.random(n_users) < p_convert).astype(int)

    sessions = 1 + rng.poisson(2 + 3 * propensity)
    requests = sessions * (5 + rng.poisson(3, size=n_users))
    error_rate = np.where(treated, 0.004 * (1 + scenario.error_lift), 0.004)
    errors = rng.binomial(requests, error_rate)

    basket = rng.lognormal(mean=3.5, sigma=0.6, size=n_users)
    revenue = converted * basket * np.where(treated, 1 + scenario.revenue_lift, 1.0)

    latency = rng.lognormal(mean=np.log(180.0), sigma=0.25, size=n_users)
    latency = np.where(treated, latency * (1 + scenario.latency_lift), latency)

    seconds = np.sort(rng.uniform(0, 7 * 24 * 3600, size=n_users))
    exposed_at = START + pd.to_timedelta(seconds, unit="s")

    frame: pd.DataFrame = pd.DataFrame(
        {
            "user_id": [f"u{i:06d}" for i in range(n_users)],
            "variant": np.where(treated, "treatment", "control"),
            "exposed_at": exposed_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "converted": converted,
            "pre_orders": pre_orders,
            "latency_ms": np.round(latency, 1),
            "errors": errors,
            "requests": requests,
            "revenue": np.round(revenue, 2),
            "sessions": sessions,
        }
    )
    return frame


def main() -> None:
    """Write every scenario next to this script."""
    for offset, scenario in enumerate(SCENARIOS):
        frame = generate(scenario, seed=7 + offset)
        path = HERE / f"{scenario.name}.csv.gz"
        # mtime=0 keeps the gzip bytes identical across runs.
        frame.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
        print(f"wrote {path.name}: {len(frame):,} rows")


if __name__ == "__main__":
    main()
