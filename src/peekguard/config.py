"""Experiment configuration: parsing and strict validation.

Configuration is deliberately strict - unknown keys are rejected - because a typo such as
``tolerence`` silently falling back to a default could ship a regression.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar

import yaml

from peekguard.errors import ConfigError
from peekguard.stats.estimators import Scale

__all__ = [
    "AnalysisConfig",
    "Config",
    "Correction",
    "Direction",
    "ExperimentConfig",
    "MetricConfig",
    "MetricRole",
    "MetricType",
    "load_config",
    "parse_config",
]


class MetricRole(str, Enum):
    """What a metric is for in the ship decision."""

    PRIMARY = "primary"
    GUARDRAIL = "guardrail"


class MetricType(str, Enum):
    """How a metric is computed from unit-level data."""

    MEAN = "mean"
    RATIO = "ratio"


class Direction(str, Enum):
    """Which direction of change is an improvement."""

    INCREASE = "increase"
    DECREASE = "decrease"


class Correction(str, Enum):
    """Multiple-testing correction applied across metrics."""

    BONFERRONI = "bonferroni"
    NONE = "none"


@dataclass(frozen=True)
class MetricConfig:
    """Configuration of a single metric.

    Attributes:
        name: Unique display name.
        role: ``primary`` metrics must improve to ship; ``guardrail`` metrics must not
            degrade by more than ``tolerance``.
        type: ``mean`` (uses ``column``) or ``ratio`` (uses ``numerator``/``denominator``).
        direction: Whether an increase or a decrease is good.
        scale: Report and test the ``absolute`` difference or the ``relative`` lift.
        column: Outcome column of a mean metric.
        numerator: Numerator column of a ratio metric.
        denominator: Denominator column of a ratio metric.
        covariate: Optional pre-experiment column for CUPED (mean metrics only).
        tolerance: Largest acceptable degradation of a guardrail, in units of ``scale``
            (``0.02`` means 2% on the relative scale).
        tau: Optional fixed standard deviation of the mixing distribution. By default it
            is tuned so the interval is tightest at the planned sample size.
    """

    name: str
    role: MetricRole
    type: MetricType
    direction: Direction
    scale: Scale
    column: str | None = None
    numerator: str | None = None
    denominator: str | None = None
    covariate: str | None = None
    tolerance: float = 0.0
    tau: float | None = None

    def columns(self) -> list[str]:
        """Data columns this metric reads."""
        candidates = (self.column, self.numerator, self.denominator, self.covariate)
        return [c for c in candidates if c is not None]


@dataclass(frozen=True)
class ExperimentConfig:
    """Where to find the experiment in the data."""

    name: str
    variant_column: str
    control: str
    treatment: str
    allocation: dict[str, float]
    unit_column: str | None = None
    timestamp_column: str | None = None


@dataclass(frozen=True)
class AnalysisConfig:
    """Statistical settings shared by all metrics."""

    planned_sample_size: int
    alpha: float = 0.05
    srm_alpha: float = 0.001
    correction: Correction = Correction.BONFERRONI
    min_sample_size: int = 200


@dataclass(frozen=True)
class Config:
    """Complete, validated configuration."""

    experiment: ExperimentConfig
    analysis: AnalysisConfig
    metrics: tuple[MetricConfig, ...]

    @property
    def metric_alpha(self) -> float:
        """Significance level applied to each metric after correction."""
        if self.analysis.correction is Correction.BONFERRONI:
            return self.analysis.alpha / len(self.metrics)
        return self.analysis.alpha


# --------------------------------------------------------------------------- parsing


class _StrictLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate keys instead of keeping the last one."""


def _construct_mapping(loader: _StrictLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    seen: set[Any] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=True)
        try:
            duplicate = key in seen
        except TypeError:  # unhashable key; let PyYAML report it
            continue
        if duplicate:
            raise ConfigError(
                f"duplicate key {key!r} on line {key_node.start_mark.line + 1}; "
                "each key may appear only once"
            )
        seen.add(key)
    return loader.construct_mapping(node, deep=True)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)

E = TypeVar("E", bound=Enum)


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{path}: expected a mapping, got {type(value).__name__}")
    for key in value:
        if not isinstance(key, str):
            raise ConfigError(f"{path}: keys must be strings, got {key!r}")
    return value


def _reject_unknown(section: Mapping[str, Any], allowed: set[str], path: str) -> None:
    unknown = sorted(set(section) - allowed)
    if unknown:
        raise ConfigError(
            f"{path}: unknown key(s) {', '.join(map(repr, unknown))}; "
            f"allowed keys are {', '.join(sorted(allowed))}"
        )


def _string(section: Mapping[str, Any], key: str, path: str, default: str | None = None) -> str:
    value = section.get(key, default)
    if value is None:
        raise ConfigError(f"{path}.{key}: required")
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ConfigError(f"{path}.{key}: expected a string, got {type(value).__name__}")
    text = str(value).strip()
    if not text:
        raise ConfigError(f"{path}.{key}: must not be empty")
    return text


def _optional_string(section: Mapping[str, Any], key: str, path: str) -> str | None:
    if section.get(key) is None:
        return None
    return _string(section, key, path)


def _number(section: Mapping[str, Any], key: str, path: str, default: float) -> float:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{path}.{key}: expected a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"{path}.{key}: must be finite")
    return number


def _integer(section: Mapping[str, Any], key: str, path: str, default: int | None = None) -> int:
    value = section.get(key, default)
    if value is None:
        raise ConfigError(f"{path}.{key}: required")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{path}.{key}: expected an integer, got {type(value).__name__}")
    return value


def _enum(
    section: Mapping[str, Any], key: str, enum: type[E], path: str, default: E | None = None
) -> E:
    value = section.get(key)
    if value is None:
        if default is None:
            raise ConfigError(f"{path}.{key}: required (one of {_choices(enum)})")
        return default
    try:
        return enum(str(value).strip().lower())
    except ValueError:
        raise ConfigError(f"{path}.{key}: {value!r} is not one of {_choices(enum)}") from None


def _choices(enum: type[Enum]) -> str:
    return ", ".join(str(member.value) for member in enum)


def _parse_experiment(raw: Any) -> ExperimentConfig:
    path = "experiment"
    section = _mapping(raw, path)
    _reject_unknown(
        section,
        {
            "name",
            "variant_column",
            "control",
            "treatment",
            "allocation",
            "unit_column",
            "timestamp_column",
        },
        path,
    )
    control = _string(section, "control", path, "control")
    treatment = _string(section, "treatment", path, "treatment")
    if control == treatment:
        raise ConfigError(f"{path}: control and treatment must be different labels")

    raw_alloc = section.get("allocation")
    if raw_alloc is None:
        allocation = {control: 0.5, treatment: 0.5}
    else:
        if not isinstance(raw_alloc, Mapping):
            raise ConfigError(f"{path}.allocation: expected a mapping of variant -> share")
        # Variant labels may be written as YAML integers (e.g. 0 / 1), so normalise keys.
        alloc_section = {str(k).strip(): v for k, v in raw_alloc.items()}
        if len(alloc_section) != len(raw_alloc) or set(alloc_section) != {control, treatment}:
            raise ConfigError(
                f"{path}.allocation: keys must be exactly {control!r} and {treatment!r}"
            )
        shares = {k: _number(alloc_section, k, f"{path}.allocation", 0.0) for k in alloc_section}
        if any(share <= 0.0 for share in shares.values()):
            raise ConfigError(f"{path}.allocation: shares must be positive")
        total = sum(shares.values())
        allocation = {k: v / total for k, v in shares.items()}

    return ExperimentConfig(
        name=_string(section, "name", path, "experiment"),
        variant_column=_string(section, "variant_column", path, "variant"),
        control=control,
        treatment=treatment,
        allocation=allocation,
        unit_column=_optional_string(section, "unit_column", path),
        timestamp_column=_optional_string(section, "timestamp_column", path),
    )


def _parse_analysis(raw: Any) -> AnalysisConfig:
    path = "analysis"
    section = _mapping(raw, path)
    _reject_unknown(
        section,
        {"alpha", "srm_alpha", "correction", "planned_sample_size", "min_sample_size"},
        path,
    )
    alpha = _number(section, "alpha", path, 0.05)
    srm_alpha = _number(section, "srm_alpha", path, 0.001)
    for key, value in (("alpha", alpha), ("srm_alpha", srm_alpha)):
        if not 0.0 < value < 1.0:
            raise ConfigError(f"{path}.{key}: must be in (0, 1), got {value}")
    planned = _integer(section, "planned_sample_size", path)
    minimum = _integer(section, "min_sample_size", path, 200)
    if minimum < 4:
        raise ConfigError(f"{path}.min_sample_size: must be at least 4, got {minimum}")
    if planned < minimum:
        raise ConfigError(
            f"{path}.planned_sample_size ({planned}) must be >= min_sample_size ({minimum})"
        )
    return AnalysisConfig(
        planned_sample_size=planned,
        alpha=alpha,
        srm_alpha=srm_alpha,
        correction=_enum(section, "correction", Correction, path, Correction.BONFERRONI),
        min_sample_size=minimum,
    )


def _parse_metric(raw: Any, index: int) -> MetricConfig:
    path = f"metrics[{index}]"
    section = _mapping(raw, path)
    _reject_unknown(
        section,
        {
            "name",
            "role",
            "type",
            "direction",
            "scale",
            "column",
            "numerator",
            "denominator",
            "covariate",
            "tolerance",
            "tau",
        },
        path,
    )
    name = _string(section, "name", path)
    path = f"metrics[{index}] ({name})"
    role = _enum(section, "role", MetricRole, path)
    metric_type = _enum(section, "type", MetricType, path, MetricType.MEAN)
    direction = _enum(section, "direction", Direction, path)
    scale = _enum(section, "scale", Scale, path, Scale.RELATIVE)

    column = _optional_string(section, "column", path)
    numerator = _optional_string(section, "numerator", path)
    denominator = _optional_string(section, "denominator", path)
    covariate = _optional_string(section, "covariate", path)
    if metric_type is MetricType.MEAN:
        if column is None:
            raise ConfigError(f"{path}.column: required for mean metrics")
        if numerator is not None or denominator is not None:
            raise ConfigError(f"{path}: numerator/denominator only apply to ratio metrics")
    else:
        if numerator is None or denominator is None:
            raise ConfigError(f"{path}: ratio metrics need both numerator and denominator")
        if column is not None:
            raise ConfigError(f"{path}.column: not used by ratio metrics; remove it")
        if covariate is not None:
            raise ConfigError(f"{path}.covariate: CUPED is only supported for mean metrics")

    tolerance = _number(section, "tolerance", path, 0.0)
    if tolerance < 0.0:
        raise ConfigError(f"{path}.tolerance: must be non-negative, got {tolerance}")
    if role is MetricRole.PRIMARY and "tolerance" in section:
        raise ConfigError(f"{path}.tolerance: only applies to guardrail metrics")

    tau: float | None = None
    if section.get("tau") is not None:
        tau = _number(section, "tau", path, 0.0)
        if not (tau > 0.0 and 0.0 < tau * tau < math.inf):
            raise ConfigError(f"{path}.tau: must be positive and not extreme, got {tau}")

    return MetricConfig(
        name=name,
        role=role,
        type=metric_type,
        direction=direction,
        scale=scale,
        column=column,
        numerator=numerator,
        denominator=denominator,
        covariate=covariate,
        tolerance=tolerance,
        tau=tau,
    )


def parse_config(raw: Any) -> Config:
    """Validate a configuration mapping (e.g. parsed YAML) and build a :class:`Config`.

    Raises:
        ConfigError: If anything is missing, unknown, mistyped or inconsistent.
    """
    root = _mapping(raw, "config")
    _reject_unknown(root, {"experiment", "analysis", "metrics"}, "config")
    for key in ("experiment", "analysis", "metrics"):
        if key not in root:
            raise ConfigError(f"config.{key}: required")

    experiment = _parse_experiment(root["experiment"])
    analysis = _parse_analysis(root["analysis"])

    raw_metrics = root["metrics"]
    if not isinstance(raw_metrics, list) or not raw_metrics:
        raise ConfigError("config.metrics: expected a non-empty list")
    metrics = tuple(_parse_metric(item, i) for i, item in enumerate(raw_metrics))

    seen: set[str] = set()
    for metric in metrics:
        if metric.name in seen:
            raise ConfigError(f"config.metrics: duplicate metric name {metric.name!r}")
        seen.add(metric.name)
        if experiment.variant_column in metric.columns():
            raise ConfigError(
                f"metric {metric.name!r} reads the variant column {experiment.variant_column!r}"
            )
    return Config(experiment=experiment, analysis=analysis, metrics=metrics)


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML configuration file."""
    file = Path(path)
    try:
        text = file.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config file {str(file)!r}: {exc.strerror}") from exc
    except UnicodeDecodeError as exc:
        raise ConfigError(f"config file {str(file)!r} is not valid UTF-8: {exc}") from exc
    try:
        raw = yaml.load(text, Loader=_StrictLoader)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{file}: invalid YAML: {exc}") from exc
    if raw is None:
        raise ConfigError(f"{file}: config file is empty")
    return parse_config(raw)
