"""Command-line interface.

Exit codes are part of the public contract so CI pipelines can branch on them:

====  ==============  =====================================================
code  meaning         typical pipeline action
====  ==============  =====================================================
0     SHIP            promote the canary / roll out to everyone
10    CONTINUE        keep collecting data; run again later
20    ROLLBACK        a primary metric lost or a guardrail failed
30    INCONCLUSIVE    planned sample reached without a decisive result
40    INVALID         sample ratio mismatch; the data cannot be trusted
2     usage error     bad arguments, configuration or data
1     internal error  unexpected failure (please report it)
====  ==============  =====================================================
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from peekguard._version import __version__
from peekguard.analysis import analyze, replay
from peekguard.config import load_config
from peekguard.data import read_table, split_arms
from peekguard.errors import DataError, PeekguardError
from peekguard.report import FORMATS, render, render_replay
from peekguard.simulate import simulate_peeking

__all__ = ["main"]

EXIT_USAGE = 2


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value}")
    return value


def _probability(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from None
    if not 0.0 < value < 1.0:
        raise argparse.ArgumentTypeError(f"expected a value in (0, 1), got {value}")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="peekguard",
        description=(
            "Statistically rigorous release gates: analyse an A/B test or canary as often "
            "as you like and still trust the verdict."
        ),
        epilog="Exit codes: 0 ship, 10 continue, 20 rollback, 30 inconclusive, 40 invalid, "
        "2 usage error.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add_io(p: argparse.ArgumentParser) -> None:
        p.add_argument("-c", "--config", required=True, type=Path, help="YAML config file")
        p.add_argument(
            "-d", "--data", required=True, type=Path, help="CSV/TSV/Parquet, one row per unit"
        )
        p.add_argument("-f", "--format", choices=FORMATS, default="text", help="report format")
        p.add_argument("-o", "--output", type=Path, help="write the report here, not stdout")

    analyze_p = sub.add_parser(
        "analyze", help="analyse the data collected so far and return a decision"
    )
    add_io(analyze_p)

    replay_p = sub.add_parser(
        "replay", help="replay the experiment over time to see when it would have stopped"
    )
    add_io(replay_p)
    replay_p.add_argument("--looks", type=_positive_int, default=20, help="number of looks")

    validate_p = sub.add_parser("validate", help="check a config (and optionally data) for errors")
    validate_p.add_argument("-c", "--config", required=True, type=Path, help="YAML config file")
    validate_p.add_argument("-d", "--data", type=Path, help="optional data file to check")

    sim_p = sub.add_parser(
        "simulate", help="show how peeking inflates false positives and how peekguard avoids it"
    )
    sim_p.add_argument("--runs", type=_positive_int, default=2000)
    sim_p.add_argument("--looks", type=_positive_int, default=50)
    sim_p.add_argument("--n-per-arm", type=_positive_int, default=10_000)
    sim_p.add_argument("--alpha", type=_probability, default=0.05)
    sim_p.add_argument(
        "--effect", type=float, default=0.0, help="true effect in standard deviations"
    )
    sim_p.add_argument("--seed", type=int, default=0)
    sim_p.add_argument("-f", "--format", choices=("text", "json"), default="text")
    return parser


def _emit(text: str, output: Path | None) -> None:
    if output is None:
        sys.stdout.write(text)
        return
    try:
        output.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise PeekguardError(f"cannot write {str(output)!r}: {exc.strerror}") from exc


def _cmd_analyze(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    result = analyze(read_table(args.data), config)
    _emit(render(result, args.format), args.output)
    return result.exit_code


def _cmd_replay(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    results = replay(read_table(args.data), config, looks=args.looks)
    _emit(render_replay(results, args.format), args.output)
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    message = (
        f"config OK: {len(config.metrics)} metric(s), alpha per metric {config.metric_alpha:.4g}"
    )
    if args.data is not None:
        data = read_table(args.data)
        arms = split_arms(data, config)
        exp = config.experiment
        if exp.timestamp_column is not None and exp.timestamp_column not in data.columns:
            raise DataError(f"timestamp column {exp.timestamp_column!r} not found in data")
        for role, label, frame in (
            ("control", exp.control, arms.control),
            ("treatment", exp.treatment, arms.treatment),
        ):
            if len(frame) == 0:
                raise DataError(
                    f"no rows with the {role} label {label!r} in column {exp.variant_column!r}"
                )
        message += (
            f"\ndata OK: {len(arms.control):,} control and {len(arms.treatment):,} treatment rows"
        )
        if arms.ignored_rows:
            message += f" ({arms.ignored_rows:,} other rows ignored)"
    sys.stdout.write(message + "\n")
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    try:
        result = simulate_peeking(
            runs=args.runs,
            looks=args.looks,
            n_per_arm=args.n_per_arm,
            alpha=args.alpha,
            effect=args.effect,
            seed=args.seed,
        )
    except ValueError as exc:
        raise PeekguardError(str(exc)) from exc
    if args.format == "json":
        sys.stdout.write(json.dumps(result.to_dict(), indent=2) + "\n")
        return 0
    kind = "false-positive rate" if result.effect == 0 else "power"
    stop = (
        f"{result.average_stopping_fraction:.0%} of the planned sample"
        if result.average_stopping_fraction is not None
        else "n/a"
    )
    lines = [
        f"{result.runs:,} simulated experiments, {result.looks} looks each, "
        f"{result.n_per_arm:,} units per arm, alpha = {result.alpha:g}, "
        f"true effect = {result.effect:g} sd",
        "",
        f"{'procedure':<38}{kind}",
        f"{'fixed-horizon z-test, analysed once':<38}{result.fixed_once_rejection_rate:.1%}",
        f"{'fixed-horizon z-test, peeking':<38}{result.fixed_peeking_rejection_rate:.1%}",
        f"{'peekguard (always valid), peeking':<38}{result.peekguard_rejection_rate:.1%}",
        "",
        f"peekguard stopped on average after {stop} when it rejected.",
    ]
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


_COMMANDS = {
    "analyze": _cmd_analyze,
    "replay": _cmd_replay,
    "validate": _cmd_validate,
    "simulate": _cmd_simulate,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``peekguard`` command; returns the process exit code."""
    args = _build_parser().parse_args(argv)
    try:
        return _COMMANDS[args.command](args)
    except PeekguardError as exc:
        sys.stderr.write(f"peekguard: error: {exc}\n")
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
