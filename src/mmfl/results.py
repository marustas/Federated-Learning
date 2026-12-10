"""Result DTOs, per-round CSV output and the generated finding.

Standard library only: reporting never imports fl-core. Case-study modules build
``CaseStudyResult`` objects; ``mmfl.plots`` and ``mmfl.report`` turn them into files.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

CSV_COLUMNS = (
    "case_study",
    "setting",
    "strategy",
    "round",
    "acc_both",
    "acc_only_a",
    "acc_only_b",
    "train_loss",
)

STRATEGY_ORDER = ("fedavg", "modality_aware")
STRATEGY_NAMES = {"fedavg": "FedAvg", "modality_aware": "Modality-aware"}

_TIE_THRESHOLD = 0.01  # T-19: smaller accuracy gaps are reported as "about the same"


@dataclass(frozen=True)
class RoundRecord:
    case_study: str
    setting: str
    strategy: str
    round: int
    acc_both: float
    acc_only_a: float
    acc_only_b: float
    train_loss: float


@dataclass(frozen=True)
class CaseStudyResult:
    key: str
    title: str
    setup: str
    settings: tuple[str, ...]
    plot_kind: str
    records: tuple[RoundRecord, ...]


def write_csv(result: CaseStudyResult, path: Path) -> None:
    """Write one row per record, in record order, byte-stable (T-14)."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for r in result.records:
            writer.writerow(
                (
                    r.case_study,
                    r.setting,
                    r.strategy,
                    f"{r.round:d}",
                    f"{r.acc_both:.6f}",
                    f"{r.acc_only_a:.6f}",
                    f"{r.acc_only_b:.6f}",
                    f"{r.train_loss:.6f}",
                )
            )


def final_records(result: CaseStudyResult) -> list[RoundRecord]:
    """Last-round records, one per setting and strategy: settings order, FedAvg first."""
    if not result.records:
        raise ValueError(f"case study {result.key!r} has no records")
    last_round = max(r.round for r in result.records)
    by_cell: dict[tuple[str, str], RoundRecord] = {}
    for r in result.records:
        if r.round != last_round:
            continue
        if r.setting not in result.settings:
            raise ValueError(
                f"record setting {r.setting!r} is not in settings {result.settings!r}"
            )
        if r.strategy not in STRATEGY_ORDER:
            raise ValueError(f"unknown strategy {r.strategy!r}")
        by_cell[(r.setting, r.strategy)] = r
    ordered: list[RoundRecord] = []
    for setting in result.settings:
        for strategy in STRATEGY_ORDER:
            record = by_cell.get((setting, strategy))
            if record is None:
                raise ValueError(
                    f"case study {result.key!r} has no round-{last_round} record for "
                    f"setting {setting!r}, strategy {strategy!r}"
                )
            ordered.append(record)
    return ordered


def _same(a: float, b: float) -> bool:
    return round(abs(a - b), 9) < _TIE_THRESHOLD


def _differs(a: float, b: float) -> bool:
    return not _same(a, b)


def _fused_vs_best_single(record: RoundRecord) -> str:
    best = max(record.acc_only_a, record.acc_only_b)
    best_name = "only A" if record.acc_only_a >= record.acc_only_b else "only B"
    if _same(record.acc_both, best):
        relation = "about level with"
    else:
        gap = abs(record.acc_both - best)
        relation = f"{gap:.3f} {'above' if record.acc_both > best else 'below'}"
    return (
        f"{STRATEGY_NAMES[record.strategy]} scores {record.acc_both:.3f} with both "
        f"modalities, {relation} its best single modality ({best:.3f}, {best_name})"
    )


def _change(first: float, last: float) -> str:
    if _same(first, last):
        return "stays about the same"
    return "rises" if last > first else "falls"


def _leader_sentence(fed: float, mod: float, metric: str, prefix: str) -> str:
    fed_name, mod_name = STRATEGY_NAMES["fedavg"], STRATEGY_NAMES["modality_aware"]
    if _same(fed, mod):
        body = f"{fed_name} and {mod_name} score about the same on {metric} ({fed:.3f} vs {mod:.3f})"
    elif fed > mod:
        body = f"{fed_name} is ahead of {mod_name} on {metric} ({fed:.3f} vs {mod:.3f})"
    else:
        body = f"{mod_name} is ahead of {fed_name} on {metric} ({mod:.3f} vs {fed:.3f})"
    return prefix + body


def _single_modality_clauses(fed: RoundRecord, mod: RoundRecord) -> list[str]:
    clauses = []
    for label, f, m in (
        ("only A", fed.acc_only_a, mod.acc_only_a),
        ("only B", fed.acc_only_b, mod.acc_only_b),
    ):
        if _differs(f, m):
            if f > m:
                clauses.append(f"{STRATEGY_NAMES['fedavg']} is ahead on {label} ({f:.3f} vs {m:.3f})")
            else:
                clauses.append(
                    f"{STRATEGY_NAMES['modality_aware']} is ahead on {label} ({m:.3f} vs {f:.3f})"
                )
    return clauses


def write_finding(result: CaseStudyResult) -> str:
    """Generate the 2-3 sentence finding from round-30 numbers only (T-19)."""
    finals = final_records(result)
    by_cell = {(r.setting, r.strategy): r for r in finals}
    if result.plot_kind == "sweep" and len(result.settings) < 2:
        raise ValueError("a sweep needs at least two settings to describe a change")

    sentences: list[str] = []
    if result.plot_kind == "sweep":
        first, last = result.settings[0], result.settings[-1]
        parts = []
        for strategy in STRATEGY_ORDER:
            a = by_cell[(first, strategy)].acc_both
            b = by_cell[(last, strategy)].acc_both
            parts.append(
                f"{_change(a, b)} for {STRATEGY_NAMES[strategy]} ({a:.3f} to {b:.3f})"
            )
        sentences.append(
            f"From the {first} to the {last} setting, acc both {parts[0]} and {parts[1]}"
        )
        compare_at = last
        prefix = f"At the {last} setting, "
    else:
        round_no = finals[0].round
        compare_at = result.settings[0]
        fed = by_cell[(compare_at, "fedavg")]
        mod = by_cell[(compare_at, "modality_aware")]
        sentences.append(
            f"At round {round_no}, {_fused_vs_best_single(fed)}; "
            f"{_fused_vs_best_single(mod)}"
        )
        prefix = ""

    fed = by_cell[(compare_at, "fedavg")]
    mod = by_cell[(compare_at, "modality_aware")]
    sentences.append(_leader_sentence(fed.acc_both, mod.acc_both, "acc both", prefix))
    clauses = _single_modality_clauses(fed, mod)
    if clauses:
        sentences.append(prefix + " and ".join(clauses))
    return ". ".join(sentences) + "."
