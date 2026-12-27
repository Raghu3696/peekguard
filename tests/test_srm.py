from __future__ import annotations

import pytest

from peekguard.stats.srm import sample_ratio_mismatch


def test_balanced_split_passes() -> None:
    result = sample_ratio_mismatch({"A": 5000, "B": 5030}, {"A": 0.5, "B": 0.5})
    assert not result.mismatch
    assert result.p_value > 0.5


def test_skewed_split_is_flagged() -> None:
    result = sample_ratio_mismatch({"A": 5000, "B": 5400}, {"A": 1, "B": 1})
    assert result.mismatch
    assert result.p_value < 1e-3


def test_unequal_allocation_is_respected() -> None:
    result = sample_ratio_mismatch({"A": 9000, "B": 1000}, {"A": 0.9, "B": 0.1})
    assert not result.mismatch
    assert result.expected_share == {"A": 0.9, "B": 0.1}
    assert result.statistic == pytest.approx(0.0)


def test_empty_counts() -> None:
    result = sample_ratio_mismatch({"A": 0, "B": 0}, {"A": 0.5, "B": 0.5})
    assert result.p_value == 1.0
    assert not result.mismatch


@pytest.mark.parametrize(
    ("counts", "shares", "alpha", "match"),
    [
        ({"A": 1, "B": 1}, {"A": 0.5, "C": 0.5}, 0.001, "same variants"),
        ({"A": 1}, {"A": 1.0}, 0.001, "two variants"),
        ({"A": -1, "B": 1}, {"A": 0.5, "B": 0.5}, 0.001, "non-negative"),
        ({"A": True, "B": 1}, {"A": 0.5, "B": 0.5}, 0.001, "non-negative"),
        ({"A": 1, "B": 1}, {"A": 0.0, "B": 1.0}, 0.001, "positive"),
        ({"A": 1, "B": 1}, {"A": 0.5, "B": 0.5}, 1.5, "alpha"),
    ],
)
def test_validation(
    counts: dict[str, int], shares: dict[str, float], alpha: float, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        sample_ratio_mismatch(counts, shares, alpha=alpha)
