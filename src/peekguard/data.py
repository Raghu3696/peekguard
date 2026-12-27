"""Loading unit-level experiment data and splitting it into arms."""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from peekguard.config import Config
from peekguard.errors import DataError

__all__ = ["ArmFrames", "read_table", "split_arms", "variant_labels"]

_MAX_EXAMPLES = 5


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV, TSV (optionally gzip-compressed) or Parquet file.

    Raises:
        DataError: If the file is missing, unsupported or unparsable.
    """
    file = Path(path)
    if not file.is_file():
        raise DataError(f"data file not found: {str(file)!r}")
    name = file.name.lower()
    try:
        if name.endswith(".parquet"):
            try:
                return pd.read_parquet(file)
            except ImportError as exc:
                raise DataError(
                    "reading Parquet requires pyarrow: pip install 'peekguard[parquet]'"
                ) from exc
        if name.endswith((".tsv", ".tsv.gz")):
            return pd.read_csv(file, sep="\t")
        if name.endswith((".csv", ".csv.gz")):
            return pd.read_csv(file)
    except DataError:
        raise
    except (OSError, EOFError, zlib.error, ValueError) as exc:
        # Covers unreadable files, corrupt/truncated gzip, malformed CSV (pandas' ParserError
        # and EmptyDataError are ValueErrors), bad encodings and corrupt Parquet files.
        raise DataError(f"cannot read {str(file)!r}: {exc}") from exc
    raise DataError(
        f"unsupported data format for {str(file)!r}; use .csv, .tsv (optionally .gz) or .parquet"
    )


@dataclass(frozen=True)
class ArmFrames:
    """Rows belonging to each arm, plus bookkeeping about rows that were set aside."""

    control: pd.DataFrame
    treatment: pd.DataFrame
    ignored_rows: int
    ignored_labels: tuple[str, ...]


def _check_numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    series = frame[column]
    if pd.api.types.is_bool_dtype(series):
        return series.astype(np.float64)
    if not pd.api.types.is_numeric_dtype(series):
        # Object columns are fine if every non-missing value is numeric (e.g. booleans
        # mixed with missing values, or a header-only file).
        as_object = series.astype(object).where(series.notna(), None)
        as_object = as_object.map(lambda v: float(v) if isinstance(v, (bool, np.bool_)) else v)
        coerced = pd.to_numeric(as_object, errors="coerce")
        bad = series[coerced.isna() & series.notna()]
        if len(bad):
            raise DataError(
                f"column {column!r} must be numeric (found {bad.iloc[0]!r} in a "
                f"{series.dtype} column)"
            )
        series = coerced
    values = series.astype(np.float64)
    if np.isinf(values.to_numpy()).any():
        raise DataError(f"column {column!r} contains infinite values")
    return values


def variant_labels(series: pd.Series) -> pd.Series:
    """Normalise variant labels to stripped strings (missing values stay missing).

    Integer labels read as floats because of a missing value (``0.0``/``1.0``) are
    converted back to ``"0"``/``"1"`` so they match the labels in the config.
    """
    if pd.api.types.is_float_dtype(series):
        present = series.dropna()
        if len(present) and bool((present == np.round(present)).all()):
            series = series.astype("Int64")
    labels = series.astype(str).str.strip()
    normalised: pd.Series = labels.where(series.notna(), None)
    return normalised


def split_arms(data: pd.DataFrame, config: Config) -> ArmFrames:
    """Validate ``data`` against ``config`` and split it into control and treatment rows.

    Rows whose variant label is neither the control nor the treatment label (for example
    a third arm of a multi-arm test) are set aside and reported, not silently mixed in.

    Raises:
        DataError: On missing or non-numeric columns or duplicate randomisation units.
    """
    exp = config.experiment
    needed: list[str] = [exp.variant_column]
    for metric in config.metrics:
        needed.extend(metric.columns())
    if exp.unit_column is not None:
        needed.append(exp.unit_column)
    missing = [c for c in dict.fromkeys(needed) if c not in data.columns]
    if missing:
        available = ", ".join(map(str, data.columns[:20]))
        raise DataError(
            f"missing column(s) {', '.join(map(repr, missing))}; available: {available}"
        )

    frame = data.copy()
    metric_columns = {c for metric in config.metrics for c in metric.columns()}
    for column in sorted(metric_columns):
        frame[column] = _check_numeric(frame, column)

    labels = variant_labels(frame[exp.variant_column])
    is_control = labels == exp.control
    is_treatment = labels == exp.treatment
    keep = is_control | is_treatment

    if exp.unit_column is not None:
        units = frame.loc[keep, exp.unit_column]
        duplicated = units[units.duplicated(keep=False) & units.notna()]
        if len(duplicated):
            examples = ", ".join(map(repr, duplicated.unique()[:_MAX_EXAMPLES].tolist()))
            raise DataError(
                f"{duplicated.nunique()} unit(s) in {exp.unit_column!r} appear more than once "
                f"(e.g. {examples}); data must have one row per randomisation unit"
            )

    ignored = labels[~keep]
    ignored_labels = tuple(sorted({str(v) for v in ignored.dropna().unique()}))
    if ignored.isna().any():
        ignored_labels = (*ignored_labels, "<missing>")
    return ArmFrames(
        control=frame.loc[is_control].reset_index(drop=True),
        treatment=frame.loc[is_treatment].reset_index(drop=True),
        ignored_rows=int((~keep).sum()),
        ignored_labels=ignored_labels,
    )
