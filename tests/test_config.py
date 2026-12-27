from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from peekguard.config import (
    Correction,
    Direction,
    MetricRole,
    MetricType,
    load_config,
    parse_config,
)
from peekguard.errors import ConfigError
from peekguard.stats.estimators import Scale

from .conftest import EXAMPLES, make_raw_config


def test_example_config_parses() -> None:
    config = load_config(EXAMPLES / "canary.yaml")
    assert config.experiment.name == "ranker-v2-canary"
    assert [m.name for m in config.metrics] == [
        "conversion",
        "latency",
        "error_rate",
        "revenue_per_session",
    ]
    assert config.metric_alpha == pytest.approx(0.05 / 4)
    ratio = config.metrics[2]
    assert ratio.type is MetricType.RATIO
    assert ratio.columns() == ["errors", "requests"]
    assert config.metrics[0].columns() == ["converted", "pre_orders"]


def test_defaults_are_applied() -> None:
    raw = {
        "experiment": {},
        "analysis": {"planned_sample_size": 1000},
        "metrics": [{"name": "m", "role": "primary", "column": "y", "direction": "increase"}],
    }
    config = parse_config(raw)
    assert config.experiment.variant_column == "variant"
    assert (config.experiment.control, config.experiment.treatment) == ("control", "treatment")
    assert config.experiment.allocation == {"control": 0.5, "treatment": 0.5}
    assert config.analysis.alpha == 0.05
    assert config.analysis.correction is Correction.BONFERRONI
    metric = config.metrics[0]
    assert metric.type is MetricType.MEAN
    assert metric.scale is Scale.RELATIVE
    assert metric.role is MetricRole.PRIMARY
    assert metric.direction is Direction.INCREASE


def test_no_correction_uses_full_alpha() -> None:
    raw = make_raw_config(analysis={"correction": "none"})
    assert parse_config(raw).metric_alpha == 0.05


def test_allocation_is_normalised_and_accepts_integer_labels() -> None:
    raw = make_raw_config(experiment={"control": 0, "treatment": 1, "allocation": {0: 3, 1: 1}})
    config = parse_config(raw)
    assert config.experiment.control == "0"
    assert config.experiment.allocation == {"0": 0.75, "1": 0.25}


def test_enum_values_are_case_insensitive() -> None:
    raw = make_raw_config()
    raw["metrics"][0]["direction"] = "Increase"
    assert parse_config(raw).metrics[0].direction is Direction.INCREASE


def test_integral_float_accepted_for_integers() -> None:
    raw = make_raw_config(analysis={"planned_sample_size": 5000.0})
    assert parse_config(raw).analysis.planned_sample_size == 5000


def _metric(**fields: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"name": "m", "role": "primary", "column": "y", "direction": "increase"}
    base.update(fields)
    return {k: v for k, v in base.items() if v is not None}


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"extra": 1}, r"config: unknown key\(s\) 'extra'"),
        ({"experiment": {"varient_column": "v"}}, "unknown key.*varient_column"),
        ({"experiment": {"control": "A", "treatment": "A"}}, "must be different"),
        ({"experiment": {"allocation": {"A": 0.5, "C": 0.5}}}, "keys must be exactly"),
        ({"experiment": {"allocation": {"A": 0.0, "B": 1.0}}}, "positive"),
        ({"experiment": {"allocation": [0.5, 0.5]}}, "mapping"),
        ({"experiment": {"name": ""}}, "must not be empty"),
        ({"experiment": {"name": ["x"]}}, "expected a string"),
        ({"experiment": "nope"}, "expected a mapping"),
        ({"analysis": {"alpha": 1.5}}, r"alpha: must be in \(0, 1\)"),
        ({"analysis": {"alpha": "0.05"}}, "expected a number"),
        ({"analysis": {"alpha": True}}, "expected a number"),
        ({"analysis": {"alpha": float("nan")}}, "finite"),
        ({"analysis": {"planned_sample_size": 100}}, "must be >= min_sample_size"),
        ({"analysis": {"planned_sample_size": 1e3 + 0.5}}, "expected an integer"),
        ({"analysis": {"min_sample_size": 2}}, "at least 4"),
        ({"analysis": {"correction": "holm"}}, "not one of bonferroni, none"),
        ({"metrics": []}, "non-empty list"),
        ({"metrics": [_metric(role="secondary")]}, "not one of primary, guardrail"),
        ({"metrics": [_metric(direction=None)]}, "direction: required"),
        ({"metrics": [_metric(column=None)]}, "column: required for mean metrics"),
        ({"metrics": [_metric(numerator="a")]}, "only apply to ratio metrics"),
        (
            {"metrics": [_metric(type="ratio", column=None, numerator="a")]},
            "need both numerator and denominator",
        ),
        (
            {"metrics": [_metric(type="ratio", numerator="a", denominator="b")]},
            "not used by ratio metrics",
        ),
        (
            {
                "metrics": [
                    _metric(
                        type="ratio", column=None, numerator="a", denominator="b", covariate="x"
                    )
                ]
            },
            "CUPED is only supported",
        ),
        ({"metrics": [_metric(tolerance=0.1)]}, "only applies to guardrail"),
        ({"metrics": [_metric(role="guardrail", tolerance=-0.1)]}, "non-negative"),
        ({"metrics": [_metric(tau=0)]}, "tau: must be positive"),
        ({"metrics": [_metric(), _metric()]}, "duplicate metric name"),
        ({"metrics": [_metric(column="variant")]}, "reads the variant column"),
        ({"metrics": [_metric(colour="red")]}, r"metrics\[0\].*unknown key.*colour"),
        ({"metrics": [{1: "x"}]}, "keys must be strings"),
    ],
)
def test_invalid_configs_are_rejected(overrides: dict[str, Any], match: str) -> None:
    raw = make_raw_config()
    if "metrics" in overrides:
        raw["metrics"] = overrides.pop("metrics")
    for section, value in overrides.items():
        if isinstance(value, dict) and isinstance(raw.get(section), dict):
            raw[section].update(value)
        else:
            raw[section] = value
    with pytest.raises(ConfigError, match=match):
        parse_config(raw)


@pytest.mark.parametrize("section", ["experiment", "analysis", "metrics"])
def test_missing_sections(section: str) -> None:
    raw = make_raw_config()
    del raw[section]
    with pytest.raises(ConfigError, match=f"config.{section}: required"):
        parse_config(raw)


def test_planned_sample_size_is_required() -> None:
    raw = make_raw_config()
    del raw["analysis"]["planned_sample_size"]
    with pytest.raises(ConfigError, match="planned_sample_size: required"):
        parse_config(raw)


def test_root_must_be_mapping() -> None:
    with pytest.raises(ConfigError, match="expected a mapping"):
        parse_config(["not", "a", "mapping"])


def test_load_config_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read config file"):
        load_config(tmp_path / "missing.yaml")
    empty = tmp_path / "empty.yaml"
    empty.write_text("")
    with pytest.raises(ConfigError, match="empty"):
        load_config(empty)
    broken = tmp_path / "broken.yaml"
    broken.write_text("experiment: [unclosed")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(broken)
