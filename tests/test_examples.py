"""The shipped examples back the claims made in the README, so test them directly."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from peekguard import Config, Decision, analyze, first_terminal, load_config, read_table, replay

from .conftest import EXAMPLES


@pytest.fixture(scope="module")
def config() -> Config:
    return load_config(EXAMPLES / "canary.yaml")


def test_good_canary_ships(config: Config) -> None:
    result = analyze(read_table(EXAMPLES / "good_canary.csv.gz"), config)
    assert result.decision is Decision.SHIP
    assert not result.warnings


def test_bad_canary_rolls_back_on_latency(config: Config) -> None:
    result = analyze(read_table(EXAMPLES / "bad_canary.csv.gz"), config)
    assert result.decision is Decision.ROLLBACK
    assert result.reasons == ("guardrail 'latency' degraded beyond its tolerance",)


def test_bad_canary_would_have_been_caught_early(config: Config) -> None:
    results = replay(read_table(EXAMPLES / "bad_canary.csv.gz"), config, looks=14)
    terminal = first_terminal(results)
    assert terminal is not None
    assert terminal.decision is Decision.ROLLBACK
    assert terminal.sample_size < 0.15 * terminal.planned_sample_size


def test_generator_reproduces_the_documented_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: Config
) -> None:
    # Byte-for-byte equality would tie the test to one NumPy version's random streams,
    # so check what matters: regenerated data leads to the decisions the README shows.
    spec = importlib.util.spec_from_file_location(
        "generate_demo_data", EXAMPLES / "generate_demo_data.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        monkeypatch.setattr(module, "HERE", tmp_path)
        module.main()
    finally:
        del sys.modules[spec.name]
    good = analyze(read_table(tmp_path / "good_canary.csv.gz"), config)
    bad = analyze(read_table(tmp_path / "bad_canary.csv.gz"), config)
    assert (good.decision, bad.decision) == (Decision.SHIP, Decision.ROLLBACK)
