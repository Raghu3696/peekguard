from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from peekguard.config import Config
from peekguard.data import read_table, split_arms
from peekguard.errors import DataError

from .conftest import make_config, make_frame


def test_split_arms_basic(config: Config) -> None:
    frame = make_frame(1000)
    arms = split_arms(frame, config)
    assert len(arms.control) + len(arms.treatment) == 1000
    assert set(arms.control["variant"]) == {"A"}
    assert arms.ignored_rows == 0
    assert arms.ignored_labels == ()


def test_other_variants_and_missing_labels_are_set_aside(config: Config) -> None:
    frame = make_frame(100)
    frame.loc[:9, "variant"] = "C"
    frame.loc[10:11, "variant"] = None
    arms = split_arms(frame, config)
    assert arms.ignored_rows == 12
    assert arms.ignored_labels == ("C", "<missing>")


def test_labels_are_stripped_and_compared_as_strings() -> None:
    config = make_config(experiment={"control": 0, "treatment": 1, "allocation": None})
    frame = make_frame(100)
    frame["variant"] = np.where(frame["variant"] == "A", 0, 1)
    arms = split_arms(frame, config)
    assert len(arms.control) + len(arms.treatment) == 100


def test_boolean_metrics_become_floats(config: Config) -> None:
    frame = make_frame(100)
    frame["y"] = frame["y"] > 1.0
    arms = split_arms(frame, config)
    assert arms.control["y"].dtype == np.float64


def test_missing_columns(config: Config) -> None:
    with pytest.raises(DataError, match=r"missing column.*'latency'"):
        split_arms(make_frame(10).drop(columns=["latency"]), config)


def test_non_numeric_metric(config: Config) -> None:
    frame = make_frame(10)
    frame["y"] = frame["y"].astype(object)
    frame.loc[3, "y"] = "oops"
    with pytest.raises(DataError, match=r"'y' must be numeric.*'oops'"):
        split_arms(frame, config)


def test_infinite_values(config: Config) -> None:
    frame = make_frame(10)
    frame.loc[0, "latency"] = np.inf
    with pytest.raises(DataError, match="infinite"):
        split_arms(frame, config)


def test_duplicate_units(config: Config) -> None:
    frame = make_frame(10)
    frame.loc[5, "unit"] = 0
    with pytest.raises(DataError, match=r"1 unit.*appear more than once"):
        split_arms(frame, config)


def test_duplicates_only_matter_within_analysed_arms(config: Config) -> None:
    frame = make_frame(10)
    frame.loc[5, "unit"] = 0
    frame.loc[5, "variant"] = "other-experiment"
    split_arms(frame, config)  # does not raise


class TestReadTable:
    def test_csv_tsv_gzip(self, tmp_path: Path) -> None:
        frame = make_frame(50)
        frame.to_csv(tmp_path / "d.csv", index=False)
        frame.to_csv(tmp_path / "d.tsv", sep="\t", index=False)
        frame.to_csv(tmp_path / "d.csv.gz", index=False)
        for name in ("d.csv", "d.tsv", "d.csv.gz"):
            loaded = read_table(tmp_path / name)
            pd.testing.assert_frame_equal(loaded, frame, check_dtype=False)

    def test_parquet(self, tmp_path: Path) -> None:
        pytest.importorskip("pyarrow")
        frame = make_frame(50)
        frame.to_parquet(tmp_path / "d.parquet")
        pd.testing.assert_frame_equal(read_table(tmp_path / "d.parquet"), frame)

    def test_errors(self, tmp_path: Path) -> None:
        with pytest.raises(DataError, match="not found"):
            read_table(tmp_path / "nope.csv")
        (tmp_path / "d.xlsx").write_text("x")
        with pytest.raises(DataError, match="unsupported"):
            read_table(tmp_path / "d.xlsx")
        (tmp_path / "empty.csv").write_text("")
        with pytest.raises(DataError, match=r"cannot read.*No columns"):
            read_table(tmp_path / "empty.csv")


def test_float_encoded_integer_labels_match() -> None:
    # Regression: an int label column with a missing value is read as 0.0/1.0.
    config = make_config(experiment={"control": 0, "treatment": 1, "allocation": None})
    frame = make_frame(100)
    frame["variant"] = np.where(frame["variant"] == "A", 0.0, 1.0)
    frame.loc[0, "variant"] = np.nan
    arms = split_arms(frame, config)
    assert len(arms.control) + len(arms.treatment) == 99
    assert arms.ignored_labels == ("<missing>",)


def test_object_columns_with_numbers_and_missing_values_are_accepted(config: Config) -> None:
    frame = make_frame(10)
    frame["y"] = pd.Series(
        [True, False, None, True, False, True, None, False, True, True], dtype=object
    )
    arms = split_arms(frame, config)
    values = pd.concat([arms.control["y"], arms.treatment["y"]])
    assert values.isna().sum() == 2
    assert set(values.dropna()) == {0.0, 1.0}


def test_header_only_file_is_handled(tmp_path: Path, config: Config) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("unit,variant,ts,y,latency\n")
    arms = split_arms(read_table(path), config)
    assert len(arms.control) == len(arms.treatment) == 0


def test_duplicate_message_shows_plain_values(config: Config) -> None:
    frame = make_frame(10)
    frame.loc[5, "unit"] = 0
    with pytest.raises(DataError, match=r"e\.g\. 0\)"):
        split_arms(frame, config)
