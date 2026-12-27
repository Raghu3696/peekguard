"""Draw docs/peeking.png: false-positive rate vs. number of looks (simulated A/A tests).

Usage::

    pip install matplotlib
    python examples/plot_peeking.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

from peekguard.simulate import simulate_peeking

OUT = Path(__file__).resolve().parents[1] / "docs" / "peeking.png"
LOOKS = (1, 2, 5, 10, 20, 50, 100)
RUNS = 4000
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> None:
    """Simulate and save the figure."""
    naive, guarded = [], []
    for looks in LOOKS:
        result = simulate_peeking(runs=RUNS, looks=looks, n_per_arm=20_000, seed=looks)
        naive.append(result.fixed_peeking_rejection_rate * 100)
        guarded.append(result.peekguard_rejection_rate * 100)

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    fig.patch.set_facecolor("white")
    ax.axhline(5, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(12, 5.7, "5% target (alpha)", color=MUTED, fontsize=9)

    ax.plot(LOOKS, naive, color=ORANGE, linewidth=2, marker="s", markersize=6)
    ax.plot(LOOKS, guarded, color=BLUE, linewidth=2, marker="o", markersize=6)
    ax.annotate(
        f"z-test, checked at every look: {naive[-1]:.0f}%",
        (LOOKS[-1], naive[-1]),
        xytext=(-8, 10),
        textcoords="offset points",
        ha="right",
        va="bottom",
        color=TEXT,
        fontsize=9,
    )
    ax.annotate(
        f"peekguard, checked at every look: {guarded[-1]:.1f}%",
        (LOOKS[-1], guarded[-1]),
        xytext=(-10, 4),
        textcoords="offset points",
        ha="right",
        va="bottom",
        color=TEXT,
        fontsize=9,
    )

    ax.set_xscale("log")
    ax.set_xticks(LOOKS, [str(n) for n in LOOKS])
    ax.minorticks_off()
    ax.set_ylim(0, max(naive) * 1.25)
    ax.set_xlabel("Number of times the experiment is checked", color=TEXT)
    ax.set_ylabel("False-positive rate (%)", color=TEXT)
    ax.set_title(
        f"Peeking at an A/A test: {RUNS:,} simulated experiments per point",
        loc="left",
        color=TEXT,
        fontsize=11,
    )
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)

    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print(f"wrote {OUT}")
    for looks, n, g in zip(LOOKS, naive, guarded, strict=True):
        print(f"looks={looks:>3}  naive={n:5.1f}%  peekguard={g:4.1f}%")


if __name__ == "__main__":
    main()
