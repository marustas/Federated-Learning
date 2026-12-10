"""Case-study plots (matplotlib, Agg backend, byte-stable PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # before pyplot is imported (T-16)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from mmfl.results import (  # noqa: E402
    STRATEGY_NAMES,
    STRATEGY_ORDER,
    CaseStudyResult,
    RoundRecord,
    final_records,
)

# Colour = input type (colour-blind safe palette), line style = strategy.
_INPUTS = (
    ("acc_both", "Both inputs", "#0072B2"),
    ("acc_only_a", "Only A", "#D55E00"),
    ("acc_only_b", "Only B", "#009E73"),
)
_LINESTYLES = {"fedavg": "-", "modality_aware": "--"}
_DPI = 100


def build_figure(result: CaseStudyResult) -> Figure:
    """Build the figure for a case study; the caller owns and closes it."""
    if result.plot_kind not in ("per_round", "sweep"):
        raise ValueError(f"unknown plot_kind {result.plot_kind!r}; expected 'per_round' or 'sweep'")
    if result.plot_kind == "per_round" and len(result.settings) != 1:
        raise ValueError("a per_round plot needs exactly one setting")

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    if result.plot_kind == "per_round":
        _draw_per_round(ax, result)
    else:
        _draw_sweep(ax, result)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.set_title(result.title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    return fig


def _draw_per_round(ax, result: CaseStudyResult) -> None:
    setting = result.settings[0]
    for strategy in STRATEGY_ORDER:
        rows = sorted(
            (r for r in result.records if r.setting == setting and r.strategy == strategy),
            key=lambda r: r.round,
        )
        for attr, label, colour in _INPUTS:
            ax.plot(
                [r.round for r in rows],
                [getattr(r, attr) for r in rows],
                color=colour,
                linestyle=_LINESTYLES[strategy],
                linewidth=2,
                label=f"{label}, {STRATEGY_NAMES[strategy]}",
            )
    ax.set_xlabel("Round")


def _draw_sweep(ax, result: CaseStudyResult) -> None:
    finals = final_records(result)
    positions = list(range(len(result.settings)))
    for strategy in STRATEGY_ORDER:
        rows: list[RoundRecord] = [r for r in finals if r.strategy == strategy]
        for attr, label, colour in _INPUTS:
            ax.plot(
                positions,
                [getattr(r, attr) for r in rows],
                color=colour,
                linestyle=_LINESTYLES[strategy],
                marker="o",
                linewidth=2,
                label=f"{label}, {STRATEGY_NAMES[strategy]}",
            )
    ax.set_xticks(positions, labels=list(result.settings))
    ax.set_xlabel("Setting")


def plot_case_study(result: CaseStudyResult, path: Path) -> None:
    fig = build_figure(result)
    try:
        fig.savefig(path, format="png", dpi=_DPI, bbox_inches="tight", metadata={"Software": None})
    finally:
        plt.close(fig)
