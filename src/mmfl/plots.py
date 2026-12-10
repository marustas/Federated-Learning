"""Case-study plots (matplotlib, Agg backend, byte-stable PNG)."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import matplotlib

matplotlib.use("Agg")  # before pyplot is imported (T-16)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from mmfl.results import (  # noqa: E402
    STRATEGY_NAMES,
    STRATEGY_ORDER,
    CaseStudyResult,
    final_stats,
    metric_by_round,
)

# Colour = input type (colour-blind safe palette), line style = strategy.
_INPUTS = (
    ("acc_both", "Both inputs", "#0072B2"),
    ("acc_only_a", "Only A", "#D55E00"),
    ("acc_only_b", "Only B", "#009E73"),
)
_LINESTYLES = MappingProxyType({"fedavg": "-", "modality_aware": "--"})
_DPI = 100
_BAND_ALPHA = 0.15  # T-35
_CAPSIZE = 3  # T-35
_DODGE = 0.08  # T-35: FedAvg at x - 0.08, modality-aware at x + 0.08


def build_figure(result: CaseStudyResult) -> Figure:
    """Build the figure for a case study; the caller owns and closes it."""
    if result.plot_kind not in ("per_round", "sweep"):
        raise ValueError(f"unknown plot_kind {result.plot_kind!r}; expected 'per_round' or 'sweep'")
    if result.plot_kind == "per_round" and len(result.settings) != 1:
        raise ValueError("a per_round plot needs exactly one setting")

    headline = f"{result.title}: mean ± std over {len(result.seeds)} seeds"
    if result.plot_kind == "per_round":
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0), sharey=True)
        for ax, strategy in zip(axes, STRATEGY_ORDER):
            _draw_per_round(ax, result, strategy)
        fig.suptitle(headline)
    else:
        fig, ax = plt.subplots(figsize=(7.5, 5.0))
        _draw_sweep(ax, result)
        ax.set_title(headline)
        axes = [ax]
    axes[0].set_ylabel("Accuracy")
    for ax in axes:
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    return fig


def _draw_per_round(ax, result: CaseStudyResult, strategy: str) -> None:
    """Mean over seeds per round as a line with a +-1 std band, one colour per input type."""
    setting = result.settings[0]
    ax.set_title(STRATEGY_NAMES[strategy])
    for metric, label, colour in _INPUTS:
        means, stds = metric_by_round(result, setting, strategy, metric)
        rounds = list(range(1, len(means) + 1))
        ax.plot(rounds, means, color=colour, linestyle=_LINESTYLES[strategy], linewidth=2, label=label)
        ax.fill_between(
            rounds,
            [m - d for m, d in zip(means, stds)],
            [m + d for m, d in zip(means, stds)],
            color=colour,
            alpha=_BAND_ALPHA,
            linewidth=0,
        )
    ax.set_xlabel("Round")


def _draw_sweep(ax, result: CaseStudyResult) -> None:
    """Round-30 mean with +-1 std error bars per setting, strategies dodged side by side."""
    stats = final_stats(result)
    positions = list(range(len(result.settings)))
    for strategy, offset in zip(STRATEGY_ORDER, (-_DODGE, _DODGE)):
        rows = [r for r in stats if r.strategy == strategy]
        for metric, label, colour in _INPUTS:
            ax.errorbar(
                [p + offset for p in positions],
                [getattr(r, f"{metric}_mean") for r in rows],
                yerr=[getattr(r, f"{metric}_std") for r in rows],
                color=colour,
                linestyle=_LINESTYLES[strategy],
                linewidth=2,
                marker="o",
                capsize=_CAPSIZE,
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
