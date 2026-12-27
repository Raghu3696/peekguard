from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from peekguard import __version__
from peekguard.cli import main

from .conftest import make_frame, make_raw_config


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path]:
    config = tmp_path / "exp.yaml"
    config.write_text(yaml.safe_dump(make_raw_config()))
    data = tmp_path / "data.csv"
    make_frame(20_000, lift=0.1, seed=1).to_csv(data, index=False)
    return config, data


def test_analyze_ship_exit_code(
    files: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    config, data = files
    assert main(["analyze", "-c", str(config), "-d", str(data)]) == 0
    assert "SHIP" in capsys.readouterr().out


def test_analyze_rollback_exit_code(tmp_path: Path, files: tuple[Path, Path]) -> None:
    config, _ = files
    data = tmp_path / "bad.csv"
    make_frame(20_000, latency_lift=0.2, seed=2).to_csv(data, index=False)
    assert main(["analyze", "-c", str(config), "-d", str(data), "-f", "json"]) == 20


def test_output_file(
    tmp_path: Path, files: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    config, data = files
    out = tmp_path / "report.json"
    code = main(["analyze", "-c", str(config), "-d", str(data), "-f", "json", "-o", str(out)])
    assert code == 0
    assert capsys.readouterr().out == ""
    assert json.loads(out.read_text())["decision"] == "ship"


def test_unwritable_output(
    tmp_path: Path, files: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    config, data = files
    out = tmp_path / "missing-dir" / "report.txt"
    assert main(["analyze", "-c", str(config), "-d", str(data), "-o", str(out)]) == 2
    assert "cannot write" in capsys.readouterr().err


def test_replay(files: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    config, data = files
    assert main(["replay", "-c", str(config), "-d", str(data), "--looks", "5"]) == 0
    assert "first terminal decision" in capsys.readouterr().out


def test_validate(files: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    config, data = files
    assert main(["validate", "-c", str(config)]) == 0
    assert "config OK: 2 metric(s)" in capsys.readouterr().out
    assert main(["validate", "-c", str(config), "-d", str(data)]) == 0
    assert "data OK" in capsys.readouterr().out


def test_validate_reports_ignored_rows(
    tmp_path: Path, files: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    config, _ = files
    frame = make_frame(100)
    frame.loc[:2, "variant"] = "C"
    data = tmp_path / "d.csv"
    frame.to_csv(data, index=False)
    assert main(["validate", "-c", str(config), "-d", str(data)]) == 0
    assert "3 other rows ignored" in capsys.readouterr().out


def test_config_error_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("experiment: {}\nanalysis: {}\nmetrics: []\n")
    assert main(["validate", "-c", str(bad)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("peekguard: error:")


def test_data_error_exit_code(
    files: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config, _ = files
    assert main(["analyze", "-c", str(config), "-d", str(tmp_path / "nope.csv")]) == 2
    assert "not found" in capsys.readouterr().err


def test_simulate_text_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["simulate", "--runs", "200", "--looks", "10", "--n-per-arm", "1000"]) == 0
    assert "false-positive rate" in capsys.readouterr().out
    args = [
        "simulate",
        "--runs",
        "200",
        "--looks",
        "10",
        "--n-per-arm",
        "1000",
        "--effect",
        "0.3",
        "-f",
        "json",
    ]
    assert main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["peekguard_rejection_rate"] > 0.9


def test_simulate_invalid_combination(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["simulate", "--looks", "3", "--n-per-arm", "10"]) == 2
    assert "multiple of looks" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [
        ["simulate", "--runs", "0"],
        ["simulate", "--runs", "x"],
        ["simulate", "--alpha", "1.5"],
        ["simulate", "--alpha", "abc"],
        ["analyze"],
        [],
    ],
)
def test_argument_errors(args: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    capsys.readouterr()


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_module_entry_point(files: tuple[Path, Path]) -> None:
    config, data = files
    proc = subprocess.run(
        [sys.executable, "-m", "peekguard", "analyze", "-c", str(config), "-d", str(data)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "SHIP" in proc.stdout


class TestCleanErrorsOnBadInput:
    """Regression tests: malformed inputs must exit 2 with a message, never a traceback."""

    def _run(self, files: tuple[Path, Path], data: Path, capsys: pytest.CaptureFixture[str]) -> str:
        config, _ = files
        assert main(["analyze", "-c", str(config), "-d", str(data)]) == 2
        return capsys.readouterr().err

    def test_not_really_gzip(
        self, tmp_path: Path, files: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
    ) -> None:
        bad = tmp_path / "d.csv.gz"
        bad.write_text("variant,y\nA,1\n")
        assert "cannot read" in self._run(files, bad, capsys)

    def test_truncated_gzip(
        self, tmp_path: Path, files: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
    ) -> None:
        good = tmp_path / "full.csv.gz"
        make_frame(2_000).to_csv(good, index=False)
        bad = tmp_path / "cut.csv.gz"
        bad.write_bytes(good.read_bytes()[:500])
        assert "cannot read" in self._run(files, bad, capsys)

    def test_corrupt_parquet(
        self, tmp_path: Path, files: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
    ) -> None:
        pytest.importorskip("pyarrow")
        bad = tmp_path / "d.parquet"
        bad.write_bytes(b"not parquet at all")
        assert "cannot read" in self._run(files, bad, capsys)

    def test_non_utf8_config(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        bad = tmp_path / "c.yaml"
        bad.write_bytes(b"experiment:\n  name: caf\xe9\n")
        assert main(["validate", "-c", str(bad)]) == 2
        assert "not valid UTF-8" in capsys.readouterr().err

    def test_duplicate_yaml_keys(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        bad = tmp_path / "c.yaml"
        bad.write_text(yaml.safe_dump(make_raw_config()) + "analysis: {alpha: 0.1}\n")
        assert main(["validate", "-c", str(bad)]) == 2
        assert "duplicate key 'analysis'" in capsys.readouterr().err

    def test_extreme_tau(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        for tau in (1e-200, 1e200):
            raw = make_raw_config()
            raw["metrics"][0]["tau"] = tau
            cfg = tmp_path / "c.yaml"
            cfg.write_text(yaml.safe_dump(raw))
            assert main(["validate", "-c", str(cfg)]) == 2
            assert "tau" in capsys.readouterr().err

    def test_validate_catches_unusable_data(
        self, tmp_path: Path, files: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
    ) -> None:
        config, _ = files
        no_ts = tmp_path / "no_ts.csv"
        make_frame(100).drop(columns=["ts"]).to_csv(no_ts, index=False)
        assert main(["validate", "-c", str(config), "-d", str(no_ts)]) == 2
        assert "timestamp column 'ts' not found" in capsys.readouterr().err
        one_arm = tmp_path / "one_arm.csv"
        frame = make_frame(100)
        frame["variant"] = "A"
        frame.to_csv(one_arm, index=False)
        assert main(["validate", "-c", str(config), "-d", str(one_arm)]) == 2
        assert "no rows with the treatment label 'B'" in capsys.readouterr().err
