from __future__ import annotations

import json
import math

import numpy as np
import pytest

from peekguard.analysis import analyze, replay
from peekguard.config import Config
from peekguard.report import format_effect, render, render_replay, result_to_dict
from peekguard.stats.estimators import Scale

from .conftest import make_config, make_frame


@pytest.mark.parametrize(
    ("value", "scale", "expected"),
    [
        (0.0123, Scale.RELATIVE, "+1.23%"),
        (-0.5, Scale.RELATIVE, "-50.00%"),
        (0.04213, Scale.ABSOLUTE, "+0.04213"),
        (-1234.5678, Scale.ABSOLUTE, "-1235"),
        (math.inf, Scale.ABSOLUTE, "+inf"),
        (-math.inf, Scale.RELATIVE, "-inf"),
        (math.nan, Scale.RELATIVE, "n/a"),
    ],
)
def test_format_effect(value: float, scale: Scale, expected: str) -> None:
    assert format_effect(value, scale) == expected


def test_text_report(config: Config) -> None:
    text = render(analyze(make_frame(20_000, lift=0.1, seed=1), config), "text")
    assert "decision   SHIP (exit code 0)" in text
    assert "always-valid CI (97.5%)" in text
    assert "PASS (tol 5.00%)" in text
    assert "notes" not in text  # empty columns are dropped


def test_markdown_report_with_warnings(config: Config) -> None:
    frame = make_frame(2_000, seed=2)
    frame.loc[:4, "variant"] = "C|D"
    md = render(analyze(frame, config), "markdown")
    assert md.startswith("### peekguard: unit-test")
    assert "| metric | role |" in md
    assert "**Warnings**" in md
    assert "C\\|D" in md  # pipes are escaped so the table is not broken


def test_json_report_is_strict_json(config: Config) -> None:
    frame = make_frame(2_000, seed=3)
    frame["latency"] = 0.0  # degenerate -> infinite interval -> must become null
    payload = json.loads(render(analyze(frame, config), "json"))
    lat = payload["metrics"][1]
    assert lat["interval"] == {"lower": None, "upper": None}
    assert lat["standard_error"] is None
    assert payload["decision"] in {"continue", "inconclusive"}
    assert payload["srm"]["mismatch"] is False


def test_result_to_dict_includes_cuped_fields() -> None:
    metric = {
        "name": "m",
        "role": "primary",
        "column": "y",
        "covariate": "x",
        "direction": "increase",
        "scale": "absolute",
    }
    config = make_config(metrics=[metric])
    frame = make_frame(2_000, seed=4)
    noise = np.random.default_rng(0).normal(0.0, 0.3, len(frame))
    frame["x"] = frame["y"] + noise
    data = result_to_dict(analyze(frame, config))
    # corr(y, x)^2 = 1 / (1 + 0.3^2) ~= 0.917
    assert data["metrics"][0]["variance_reduction"] == pytest.approx(0.917, abs=0.03)
    text = render(analyze(frame, config))
    assert "CUPED variance -" in text


def test_unknown_format(config: Config) -> None:
    result = analyze(make_frame(500), config)
    with pytest.raises(ValueError, match="unknown format"):
        render(result, "html")
    with pytest.raises(ValueError, match="unknown format"):
        render_replay([result], "html")
    with pytest.raises(ValueError, match="no results"):
        render_replay([], "text")


def test_replay_renderers(config: Config) -> None:
    results = replay(make_frame(10_000, lift=0.3, seed=5), config, looks=5)
    text = render_replay(results, "text")
    assert "first terminal decision: SHIP" in text
    md = render_replay(results, "markdown")
    assert md.startswith("### peekguard replay")
    payload = json.loads(render_replay(results, "json"))
    assert payload["first_terminal_look"] is not None
    assert len(payload["looks"]) == 5


def test_replay_without_terminal_decision(config: Config) -> None:
    results = replay(make_frame(2_000, seed=6), config, looks=2)
    assert "no terminal decision" in render_replay(results)
    assert json.loads(render_replay(results, "json"))["first_terminal_look"] is None


def test_cuped_note_shows_increase_when_covariate_is_useless() -> None:
    metric = {
        "name": "m",
        "role": "primary",
        "column": "y",
        "covariate": "x",
        "direction": "increase",
        "scale": "absolute",
    }
    config = make_config(metrics=[metric])
    seen_increase = False
    for seed in range(40):
        frame = make_frame(300, seed=seed)
        frame["x"] = np.random.default_rng(seed + 100).normal(size=len(frame))
        result = analyze(frame, config)
        note = render(result)
        assert "--" not in note.split("CUPED variance")[1][:3]
        reduction = result.metrics[0].effect.variance_reduction
        if reduction is not None and reduction < 0:
            assert "CUPED variance +" in note
            seen_increase = True
    assert seen_increase
