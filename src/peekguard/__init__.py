"""peekguard: statistically rigorous release gates for ML model and feature rollouts.

Analyse a canary or A/B test as often as you like - every interval and p-value is
*always valid*, so continuous monitoring does not inflate false positives.

Example::

    from peekguard import analyze, load_config, read_table

    result = analyze(read_table("data.csv"), load_config("experiment.yaml"))
    print(result.decision, result.reasons)
"""

from peekguard._version import __version__
from peekguard.analysis import AnalysisResult, MetricResult, analyze, first_terminal, replay
from peekguard.config import Config, load_config, parse_config
from peekguard.data import read_table
from peekguard.decision import Decision, MetricVerdict
from peekguard.errors import ConfigError, DataError, PeekguardError

__all__ = [
    "AnalysisResult",
    "Config",
    "ConfigError",
    "DataError",
    "Decision",
    "MetricResult",
    "MetricVerdict",
    "PeekguardError",
    "__version__",
    "analyze",
    "first_terminal",
    "load_config",
    "parse_config",
    "read_table",
    "replay",
]
