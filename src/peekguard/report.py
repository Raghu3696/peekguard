"""Rendering analysis results as terminal text, Markdown or JSON."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

from peekguard._version import __version__
from peekguard.analysis import AnalysisResult, MetricResult, first_terminal
from peekguard.config import MetricRole
from peekguard.stats.estimators import Scale

__all__ = [
    "format_effect",
    "render",
    "render_replay",
    "result_to_dict",
]

FORMATS = ("text", "markdown", "json")


def format_effect(value: float, scale: Scale) -> str:
    """Format an effect (or bound) for humans: ``+1.23%`` or ``+0.0421``."""
    if math.isnan(value):
        return "n/a"
    if math.isinf(value):
        return "+inf" if value > 0 else "-inf"
    if scale is Scale.RELATIVE:
        return f"{value * 100:+.2f}%"
    return f"{value:+.4g}"


def _format_p(p: float) -> str:
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def _level(alpha: float) -> str:
    return f"{(1 - alpha) * 100:.3g}%"


def _verdict(result: MetricResult) -> str:
    text = result.verdict.value.upper()
    if result.metric.role is MetricRole.GUARDRAIL:
        text += f" (tol {format_effect(result.metric.tolerance, result.metric.scale)[1:]})"
    return text


def _notes(result: MetricResult) -> str:
    notes: list[str] = []
    if result.effect.degenerate_reason:
        notes.append(result.effect.degenerate_reason)
    if result.effect.variance_reduction is not None:
        change = -result.effect.variance_reduction * 100
        notes.append(f"CUPED variance {'-' if change < 0 else '+'}{abs(change):.0f}%")
    return "; ".join(notes)


def _rows(result: AnalysisResult) -> tuple[list[str], list[list[str]]]:
    alpha = result.metrics[0].alpha
    header = [
        "metric",
        "role",
        "effect",
        f"always-valid CI ({_level(alpha)})",
        "p-value",
        "verdict",
        "notes",
    ]
    rows = []
    for m in result.metrics:
        scale = m.metric.scale
        interval = (
            f"[{format_effect(m.interval.lower, scale)}, {format_effect(m.interval.upper, scale)}]"
        )
        rows.append(
            [
                m.metric.name,
                m.metric.role.value,
                format_effect(m.effect.estimate, scale),
                interval,
                _format_p(m.p_value),
                _verdict(m),
                _notes(m),
            ]
        )
    return header, rows


def _sample_line(result: AnalysisResult) -> str:
    observed = result.srm.observed
    arms = " / ".join(f"{name} {count:,}" for name, count in observed.items())
    return f"{result.sample_size:,} of {result.planned_sample_size:,} planned units ({arms})"


def _srm_line(result: AnalysisResult) -> str:
    status = "MISMATCH" if result.srm.mismatch else "ok"
    return f"{status} (p = {result.srm.p_value:.3g}, threshold {result.srm.alpha:g})"


def _table_text(header: list[str], rows: list[list[str]]) -> list[str]:
    """Left-aligned plain-text table; columns that are empty in every row are dropped."""
    keep = [i for i in range(len(header)) if any(row[i] for row in rows)]
    header = [header[i] for i in keep]
    rows = [[row[i] for i in keep] for row in rows]
    widths = [max(len(header[i]), *(len(row[i]) for row in rows)) for i in range(len(header))]

    def line(cells: list[str]) -> str:
        padded = (cell.ljust(width) for cell, width in zip(cells, widths, strict=True))
        return "  ".join(padded).rstrip()

    return [line(header), line(["-" * w for w in widths]), *(line(row) for row in rows)]


def render_text(result: AnalysisResult) -> str:
    """Plain-text report for terminals and CI logs."""
    title = f"peekguard {__version__} | {result.experiment}"
    if result.look is not None:
        title += f" | look {result.look}"
    lines = [
        title,
        "",
        f"decision   {result.decision.value.upper()} (exit code {result.exit_code})",
        *(f"reason     {reason}" for reason in result.reasons),
        f"sample     {_sample_line(result)}",
        f"SRM check  {_srm_line(result)}",
        "",
        *_table_text(*_rows(result)),
    ]
    if result.warnings:
        lines += ["", "warnings", *(f"  - {w}" for w in result.warnings)]
    return "\n".join(lines) + "\n"


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|")


def render_markdown(result: AnalysisResult) -> str:
    """Markdown report, suitable for ``$GITHUB_STEP_SUMMARY`` or a PR comment."""
    header, rows = _rows(result)
    lines = [
        f"### peekguard: {_md_escape(result.experiment)} - **{result.decision.value.upper()}**",
        "",
        *(f"- {_md_escape(reason)}" for reason in result.reasons),
        f"- Sample: {_sample_line(result)}",
        f"- SRM check: {_srm_line(result)}",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
        *("| " + " | ".join(_md_escape(c) for c in row) + " |" for row in rows),
    ]
    if result.warnings:
        lines += ["", "**Warnings**", "", *(f"- {_md_escape(w)}" for w in result.warnings)]
    lines += ["", f"<sub>peekguard {__version__} - always-valid sequential inference</sub>"]
    return "\n".join(lines) + "\n"


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def result_to_dict(result: AnalysisResult) -> dict[str, Any]:
    """JSON-serialisable representation; non-finite numbers become ``null``."""
    metrics = []
    for m in result.metrics:
        metrics.append(
            {
                "name": m.metric.name,
                "role": m.metric.role.value,
                "type": m.metric.type.value,
                "direction": m.metric.direction.value,
                "scale": m.metric.scale.value,
                "tolerance": m.metric.tolerance,
                "estimate": _finite(m.effect.estimate),
                "standard_error": _finite(math.sqrt(m.effect.variance))
                if math.isfinite(m.effect.variance)
                else None,
                "interval": {
                    "lower": _finite(m.interval.lower),
                    "upper": _finite(m.interval.upper),
                },
                "confidence_level": 1 - m.alpha,
                "p_value": m.p_value,
                "verdict": m.verdict.value,
                "tau2": _finite(m.tau2),
                "control": {"n": m.effect.control.n, "value": _finite(m.effect.control.mean)},
                "treatment": {"n": m.effect.treatment.n, "value": _finite(m.effect.treatment.mean)},
                "cuped_theta": m.effect.cuped_theta,
                "variance_reduction": m.effect.variance_reduction,
                "degenerate_reason": m.effect.degenerate_reason,
                "dropped_rows": m.dropped,
            }
        )
    return {
        "peekguard_version": __version__,
        "experiment": result.experiment,
        "look": result.look,
        "decision": result.decision.value,
        "exit_code": result.exit_code,
        "reasons": list(result.reasons),
        "sample_size": result.sample_size,
        "planned_sample_size": result.planned_sample_size,
        "min_sample_size": result.min_sample_size,
        "srm": {
            "observed": result.srm.observed,
            "expected_share": result.srm.expected_share,
            "statistic": result.srm.statistic,
            "p_value": result.srm.p_value,
            "alpha": result.srm.alpha,
            "mismatch": result.srm.mismatch,
        },
        "metrics": metrics,
        "warnings": list(result.warnings),
    }


def render(result: AnalysisResult, fmt: str = "text") -> str:
    """Render a single analysis in ``text``, ``markdown`` or ``json``."""
    if fmt == "text":
        return render_text(result)
    if fmt == "markdown":
        return render_markdown(result)
    if fmt == "json":
        return json.dumps(result_to_dict(result), indent=2, allow_nan=False) + "\n"
    raise ValueError(f"unknown format {fmt!r}; choose from {', '.join(FORMATS)}")


def _replay_rows(results: Sequence[AnalysisResult]) -> tuple[list[str], list[list[str]]]:
    names = [m.metric.name for m in results[0].metrics]
    header = ["look", "units", "decision", *names]
    rows = [
        [
            str(r.look),
            f"{r.sample_size:,}",
            r.decision.value.upper(),
            *(m.verdict.value for m in r.metrics),
        ]
        for r in results
    ]
    return header, rows


def _replay_summary(results: Sequence[AnalysisResult]) -> str:
    terminal = first_terminal(list(results))
    if terminal is None:
        last = results[-1]
        return f"no terminal decision; final state {last.decision.value.upper()}"
    return (
        f"first terminal decision: {terminal.decision.value.upper()} at look {terminal.look} "
        f"after {terminal.sample_size:,} units "
        f"({terminal.sample_size / terminal.planned_sample_size:.0%} of the planned sample)"
    )


def render_replay(results: Sequence[AnalysisResult], fmt: str = "text") -> str:
    """Render the trajectory of decisions produced by :func:`peekguard.analysis.replay`."""
    if not results:
        raise ValueError("no results to render")
    if fmt == "json":
        terminal = first_terminal(list(results))
        payload = {
            "peekguard_version": __version__,
            "experiment": results[0].experiment,
            "first_terminal_look": terminal.look if terminal else None,
            "looks": [result_to_dict(r) for r in results],
        }
        return json.dumps(payload, indent=2, allow_nan=False) + "\n"
    header, rows = _replay_rows(results)
    summary = _replay_summary(results)
    if fmt == "text":
        lines = [f"peekguard {__version__} | replay of {results[0].experiment}", ""]
        lines += _table_text(header, rows)
        return "\n".join([*lines, "", summary]) + "\n"
    if fmt == "markdown":
        lines = [
            f"### peekguard replay: {_md_escape(results[0].experiment)}",
            "",
            "| " + " | ".join(map(_md_escape, header)) + " |",
            "|" + "|".join(["---"] * len(header)) + "|",
            *("| " + " | ".join(row) + " |" for row in rows),
            "",
            summary,
        ]
        return "\n".join(lines) + "\n"
    raise ValueError(f"unknown format {fmt!r}; choose from {', '.join(FORMATS)}")
