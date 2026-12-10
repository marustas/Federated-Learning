"""Markdown report and the single entry point that writes every output file."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from mmfl.plots import plot_case_study
from mmfl.results import (
    STRATEGY_NAMES,
    CaseStudyResult,
    final_records,
    write_csv,
    write_finding,
)

if TYPE_CHECKING:  # typing only: reporting never imports fl-core at runtime
    from mmfl.simulation import TrainConfig

_KEY_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
_TABLE_HEADER = ("Setting", "Strategy", "Acc both", "Acc only A", "Acc only B")


def _results_table(result: CaseStudyResult) -> str:
    lines = [
        "| " + " | ".join(_TABLE_HEADER) + " |",
        "|" + "|".join("---" for _ in _TABLE_HEADER) + "|",
    ]
    for r in final_records(result):
        cells = (
            r.setting,
            STRATEGY_NAMES[r.strategy],
            f"{r.acc_both:.3f}",
            f"{r.acc_only_a:.3f}",
            f"{r.acc_only_b:.3f}",
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _header(seed: int, cfg: TrainConfig) -> str:
    return "\n".join(
        [
            "# Multimodal FL case studies",
            "",
            f"- Seed: {seed}",
            f"- Rounds: {cfg.rounds}",
            f"- Local steps per round: {cfg.local_steps}",
            f"- Learning rate: {cfg.learning_rate:g}",
            "- Model: late fusion. Each modality has its own linear head (A and B); a "
            "prediction sums the logits of the heads it has inputs for, so a single-modality "
            "input is predicted from that modality's head alone.",
            "- FedAvg: a missing modality is fed as zeros and every parameter is averaged "
            "over all participating clients, weighted by sample count.",
            "- Modality-aware: each modality's head is averaged only over the clients that "
            "hold that modality, weighted by sample count.",
            "- Both strategies are trained on the same data and scored on the same held-out "
            "test set; the tables show the last round.",
            "- Acc both: test inputs with both modalities. Acc only A and Acc only B: test "
            "inputs reduced to one modality.",
        ]
    )


def _section(index: int, result: CaseStudyResult) -> str:
    return "\n\n".join(
        [
            f"## {index}. {result.title}",
            "### Setup",
            result.setup.strip(),
            "### Plot",
            f"![{result.title}]({result.key}.png)",
            "### Results",
            _results_table(result),
            "### Finding",
            write_finding(result),
        ]
    )


def render_report(results: Sequence[CaseStudyResult], seed: int, cfg: TrainConfig) -> str:
    """Render report.md; contains nothing that varies between runs of the same seed (T-14)."""
    blocks = [_header(seed, cfg)]
    blocks.extend(_section(i, result) for i, result in enumerate(results, start=1))
    return "\n\n".join(blocks) + "\n"


def _validate_keys(results: Sequence[CaseStudyResult]) -> None:
    if not results:
        raise ValueError("no case studies to write")
    seen: set[str] = set()
    for result in results:
        if not _KEY_PATTERN.fullmatch(result.key):
            raise ValueError(f"case study key {result.key!r} is not a safe file stem")
        if result.key in seen:
            raise ValueError(f"duplicate case study key {result.key!r}")
        seen.add(result.key)


def write_outputs(
    results: Sequence[CaseStudyResult], out_dir: Path, seed: int, cfg: TrainConfig
) -> None:
    """Write report.md plus <key>.csv and <key>.png per case study; overwrites (T-15)."""
    _validate_keys(results)
    report = render_report(results, seed, cfg)  # fails before any file is written
    out_dir.mkdir(parents=True, exist_ok=True)
    for result in results:
        write_csv(result, out_dir / f"{result.key}.csv")
        plot_case_study(result, out_dir / f"{result.key}.png")
    (out_dir / "report.md").write_bytes(report.encode("utf-8"))
