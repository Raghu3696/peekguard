"""Exception hierarchy used throughout peekguard."""

from __future__ import annotations


class PeekguardError(Exception):
    """Base class for all errors raised deliberately by peekguard."""


class ConfigError(PeekguardError):
    """The experiment configuration is malformed or inconsistent."""


class DataError(PeekguardError):
    """The experiment data cannot be analysed with the given configuration."""
