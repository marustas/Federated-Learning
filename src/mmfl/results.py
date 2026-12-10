"""Result DTOs, per-round CSV output and the generated finding.

Standard library only: reporting never imports fl-core. Case-study modules build
``CaseStudyResult`` objects; ``mmfl.plots`` and ``mmfl.report`` turn them into files.
"""

from __future__ import annotations

import csv
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

CSV_COLUMNS = (
    "case_study",
    "setting",
    "strategy",
    "seed",
    "round",
    "acc_both",
    "acc_only_a",
    "acc_only_b",
    "train_loss",
)

STRATEGY_ORDER = ("fedavg", "modality_aware")
STRATEGY_NAMES = MappingProxyType({"fedavg": "FedAvg", "modality_aware": "Modality-aware"})

_TIE_THRESHOLD = 0.01  # T-19: smaller accuracy gaps are reported as "about the same"


@dataclass(frozen=True)
class RoundRecord:
    case_study: str
    setting: str
    strategy: str
    seed: int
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
    seeds: tuple[int, ...]
    records: tuple[RoundRecord, ...]


@dataclass(frozen=True)
class FinalStats:
    """Round-30 mean and sample std over the seeds for one setting and strategy (T-32)."""

    setting: str
    strategy: str
    n_seeds: int
    acc_both_mean: float
    acc_only_a_mean: float
    acc_only_b_mean: float
    acc_both_std: float
    acc_only_a_std: float
    acc_only_b_std: float


@dataclass(frozen=True)
class PairedGap:
    """modality_aware - fedavg on a metric at round 30, paired by seed (T-33)."""

    setting: str
    metric: str
    mean_gap: float
    se: float
    leader: str | None  # "fedavg" / "modality_aware" when |mean_gap| > 2 x se, else None


METRICS = ("acc_both", "acc_only_a", "acc_only_b")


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
                    f"{r.seed:d}",
                    f"{r.round:d}",
                    f"{r.acc_both:.6f}",
                    f"{r.acc_only_a:.6f}",
                    f"{r.acc_only_b:.6f}",
                    f"{r.train_loss:.6f}",
                )
            )


def _index(result: CaseStudyResult) -> dict[tuple[str, str, int, int], RoundRecord]:
    """Records keyed by (setting, strategy, seed, round); every setting x strategy x seed of
    ``result.seeds`` must have the same rounds 1..last, else ValueError (T-32)."""
    if not result.records:
        raise ValueError(f"case study {result.key!r} has no records")
    if not result.seeds:
        raise ValueError(f"case study {result.key!r} has no seeds")
    index: dict[tuple[str, str, int, int], RoundRecord] = {}
    for r in result.records:
        if r.setting not in result.settings:
            raise ValueError(
                f"record setting {r.setting!r} is not in settings {result.settings!r}"
            )
        if r.strategy not in STRATEGY_ORDER:
            raise ValueError(f"unknown strategy {r.strategy!r}")
        if r.seed not in result.seeds:
            raise ValueError(f"record seed {r.seed} is not in seeds {result.seeds!r}")
        index[(r.setting, r.strategy, r.seed, r.round)] = r
    last_round = max(r.round for r in result.records)
    for setting in result.settings:
        for strategy in STRATEGY_ORDER:
            for seed in result.seeds:
                for rnd in range(1, last_round + 1):
                    if (setting, strategy, seed, rnd) not in index:
                        raise ValueError(
                            f"case study {result.key!r} has no record for setting {setting!r}, "
                            f"strategy {strategy!r}, seed {seed}, round {rnd}"
                        )
    return index


def _last_round(result: CaseStudyResult) -> int:
    return max(r.round for r in result.records)


def final_records(result: CaseStudyResult) -> list[RoundRecord]:
    """Last-round records, one per setting, strategy and seed: settings order, FedAvg first,
    seeds in ``result.seeds`` order."""
    index = _index(result)
    last = _last_round(result)
    return [
        index[(setting, strategy, seed, last)]
        for setting in result.settings
        for strategy in STRATEGY_ORDER
        for seed in result.seeds
    ]


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    """fmean and sample std (n - 1); std is 0.0 for one value (T-32)."""
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def metric_by_round(
    result: CaseStudyResult, setting: str, strategy: str, metric: str
) -> tuple[list[float], list[float]]:
    """Per round 1..last: mean and sample std over the seeds of one metric (T-32, plots)."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS!r}")
    index = _index(result)
    if setting not in result.settings:
        raise ValueError(f"unknown setting {setting!r}; expected one of {result.settings!r}")
    means, stds = [], []
    for rnd in range(1, _last_round(result) + 1):
        mean, std = _mean_std(
            [getattr(index[(setting, strategy, seed, rnd)], metric) for seed in result.seeds]
        )
        means.append(mean)
        stds.append(std)
    return means, stds


def final_stats(result: CaseStudyResult) -> list[FinalStats]:
    """One FinalStats per setting x strategy: settings order, FedAvg first (T-32)."""
    finals = final_records(result)
    n = len(result.seeds)
    stats: list[FinalStats] = []
    for i in range(0, len(finals), n):
        group = finals[i : i + n]
        mean_std = {m: _mean_std([getattr(r, m) for r in group]) for m in METRICS}
        stats.append(
            FinalStats(
                setting=group[0].setting,
                strategy=group[0].strategy,
                n_seeds=n,
                acc_both_mean=mean_std["acc_both"][0],
                acc_only_a_mean=mean_std["acc_only_a"][0],
                acc_only_b_mean=mean_std["acc_only_b"][0],
                acc_both_std=mean_std["acc_both"][1],
                acc_only_a_std=mean_std["acc_only_a"][1],
                acc_only_b_std=mean_std["acc_only_b"][1],
            )
        )
    return stats


def paired_gap(result: CaseStudyResult, setting: str, metric: str) -> PairedGap:
    """Paired-by-seed gap modality_aware - fedavg at round 30 and its verdict (T-33)."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS!r}")
    if setting not in result.settings:
        raise ValueError(f"unknown setting {setting!r}; expected one of {result.settings!r}")
    finals = final_records(result)
    by_cell = {(r.setting, r.strategy, r.seed): r for r in finals}
    gaps = [
        getattr(by_cell[(setting, "modality_aware", seed)], metric)
        - getattr(by_cell[(setting, "fedavg", seed)], metric)
        for seed in result.seeds
    ]
    mean_gap, std = _mean_std(gaps)
    se = std / math.sqrt(len(gaps))
    leader = None
    if len(gaps) > 1 and round(abs(mean_gap) - 2 * se, 9) > 0:
        leader = "modality_aware" if mean_gap > 0 else "fedavg"
    return PairedGap(setting=setting, metric=metric, mean_gap=mean_gap, se=se, leader=leader)


def _same(a: float, b: float) -> bool:
    return round(abs(a - b), 9) < _TIE_THRESHOLD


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
        if _same(f, m):
            continue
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
    sweep = result.plot_kind == "sweep"
    if sweep and len(result.settings) < 2:
        raise ValueError("a sweep needs at least two settings to describe a change")

    first, last = result.settings[0], result.settings[-1]
    compare_at = last if sweep else first
    fed = by_cell[(compare_at, "fedavg")]
    mod = by_cell[(compare_at, "modality_aware")]
    sentences: list[str] = []
    if sweep:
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
        prefix = f"At the {last} setting, "
    else:
        sentences.append(
            f"At round {finals[0].round}, {_fused_vs_best_single(fed)}; "
            f"{_fused_vs_best_single(mod)}"
        )
        prefix = ""

    sentences.append(_leader_sentence(fed.acc_both, mod.acc_both, "acc both", prefix))
    clauses = _single_modality_clauses(fed, mod)
    if clauses:
        sentences.append(prefix + " and ".join(clauses))
    return ". ".join(sentences) + "."
