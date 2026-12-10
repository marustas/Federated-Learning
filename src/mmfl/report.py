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
    final_stats,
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
    for r in final_stats(result):
        cells = (
            r.setting,
            STRATEGY_NAMES[r.strategy],
            f"{r.acc_both_mean:.3f} ± {r.acc_both_std:.3f}",
            f"{r.acc_only_a_mean:.3f} ± {r.acc_only_a_std:.3f}",
            f"{r.acc_only_b_mean:.3f} ± {r.acc_only_b_std:.3f}",
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _header(seeds: Sequence[int], cfg: TrainConfig) -> str:
    batch = "full batch" if cfg.batch_size is None else str(cfg.batch_size)
    return "\n".join(
        [
            "# Multimodal FL case studies",
            "",
            f"- Seeds: {', '.join(str(s) for s in seeds)}",
            f"- Rounds: {cfg.rounds}",
            f"- Local steps per round: {cfg.local_steps}",
            f"- Batch size: {batch}",
            f"- Learning rate: {cfg.learning_rate:g}",
            "- Every case study, setting and strategy is run on each seed with the same "
            "settings; the tables show round "
            f"{cfg.rounds} as mean ± std over the seeds (the plots show the same).",
            "- Model: late fusion. Each modality has its own linear head (A and B); a "
            "prediction sums the logits of the heads it has inputs for, so a single-modality "
            "input is predicted from that modality's head alone.",
            "- FedAvg: a missing modality is fed as zeros and every parameter is averaged "
            "over all participating clients, weighted by sample count.",
            "- Modality-aware: each modality's head is averaged only over the clients that "
            "hold that modality, weighted by sample count.",
            "- Both strategies are trained on the same data and scored on the same held-out "
            "test set.",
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


def _common_seeds(results: Sequence[CaseStudyResult], seed: int) -> tuple[int, ...]:
    """The seeds every case study ran on; they must match and start at ``seed`` (T-17)."""
    if not results:
        raise ValueError("no case studies to report")
    seeds = results[0].seeds
    for result in results:
        if result.seeds != seeds:
            raise ValueError(
                f"case study {result.key!r} ran on seeds {result.seeds!r}, "
                f"but {results[0].key!r} on {seeds!r}: the seeds must be the same"
            )
    if not seeds or seeds[0] != seed:
        raise ValueError(f"seeds {seeds!r} do not start at seed {seed}")
    return seeds


def render_report(results: Sequence[CaseStudyResult], seed: int, cfg: TrainConfig) -> str:
    """Render report.md; contains nothing that varies between runs of the same seed (T-14)."""
    seeds = _common_seeds(results, seed)
    blocks = [_header(seeds, cfg)]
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
