from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from peekguard.config import Config, parse_config

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"

BASE_CONFIG: dict[str, Any] = {
    "experiment": {
        "name": "unit-test",
        "variant_column": "variant",
        "control": "A",
        "treatment": "B",
        "unit_column": "unit",
        "timestamp_column": "ts",
    },
    "analysis": {"alpha": 0.05, "planned_sample_size": 20_000, "min_sample_size": 200},
    "metrics": [
        {
            "name": "conversion",
            "role": "primary",
            "column": "y",
            "direction": "increase",
            "scale": "absolute",
        },
        {
            "name": "latency",
            "role": "guardrail",
            "column": "latency",
            "direction": "decrease",
            "scale": "relative",
            "tolerance": 0.05,
        },
    ],
}


def make_raw_config(**overrides: Any) -> dict[str, Any]:
    """Deep copy of BASE_CONFIG with top-level sections shallow-updated."""
    raw = copy.deepcopy(BASE_CONFIG)
    for section, value in overrides.items():
        if isinstance(value, dict) and isinstance(raw.get(section), dict):
            raw[section].update(value)
        else:
            raw[section] = value
    return raw


def make_config(**overrides: Any) -> Config:
    return parse_config(make_raw_config(**overrides))


def make_frame(
    n: int = 20_000,
    *,
    lift: float = 0.0,
    latency_lift: float = 0.0,
    treatment_share: float = 0.5,
    seed: int = 0,
) -> pd.DataFrame:
    """Synthetic unit-level data matching BASE_CONFIG."""
    rng = np.random.default_rng(seed)
    treated = rng.random(n) < treatment_share
    y = rng.normal(1.0, 1.0, n) + lift * treated
    latency = rng.lognormal(np.log(100.0), 0.2, n) * np.where(treated, 1 + latency_lift, 1.0)
    frame: pd.DataFrame = pd.DataFrame(
        {
            "unit": np.arange(n),
            "variant": np.where(treated, "B", "A"),
            "ts": np.arange(n, dtype=float),
            "y": y,
            "latency": latency,
        }
    )
    return frame


@pytest.fixture
def config() -> Config:
    return make_config()
