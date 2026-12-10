"""The three case studies and the single entry point that runs them and writes the report."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mmfl.clients import (
    CLIENT_MIX,
    ClientData,
    add_modality_noise,
    build_clients,
    partition_dirichlet,
    partition_iid,
)
from mmfl.data import DataConfig, Dataset, make_dataset
from mmfl.report import write_outputs
from mmfl.results import CaseStudyResult, RoundRecord
from mmfl.simulation import TrainConfig, TrainingHistory, run_federated
from mmfl.strategies import STRATEGIES

N_CLIENTS = len(CLIENT_MIX)
NOISE_FACTOR = 3.0
# (setting name, Dirichlet alpha, alpha as written in the report), T-22
SKEW_LEVELS = (
    ("IID", 100.0, "100"),
    ("mild", 1.0, "1.0"),
    ("strong", 0.3, "0.3"),
    ("extreme", 0.1, "0.1"),
)
# (setting name, share of B-holders with a noisy modality in percent), T-23
NOISE_LEVELS = (("0%", 0), ("25%", 25), ("50%", 50), ("75%", 75))


SEED_COUNT = 5


def seeds_for(seed: int) -> tuple[int, ...]:
    """The five seeds a run covers: S, S+1, ..., S+4 (T-29)."""
    return tuple(range(seed, seed + SEED_COUNT))


def _dataset(seed: int) -> Dataset:
    """The seed's one base dataset (T-20): same seed, same arrays, whichever study asks."""
    return make_dataset(DataConfig(), np.random.default_rng([seed, 0]))


def _iid_clients(dataset: Dataset, seed: int) -> list[ClientData]:
    parts = partition_iid(len(dataset.y_train), N_CLIENTS, np.random.default_rng([seed, 1]))
    return build_clients(dataset, parts)


def _records(
    key: str, setting: str, strategy: str, seed: int, history: TrainingHistory
) -> list[RoundRecord]:
    return [
        RoundRecord(
            key,
            setting,
            strategy,
            seed,
            r + 1,
            float(history.acc_both[r]),
            float(history.acc_only_a[r]),
            float(history.acc_only_b[r]),
            float(history.train_loss[r]),
        )
        for r in range(len(history.acc_both))
    ]


@dataclass(frozen=True)
class _SeedData:
    """One seed's base dataset and the client list of every setting (T-20, T-29)."""

    seed: int
    dataset: Dataset
    clients: dict[str, list[ClientData]]


def _run_settings(
    key: str, settings: Sequence[str], data: Sequence[_SeedData], cfg: TrainConfig
) -> tuple[RoundRecord, ...]:
    """Records ordered settings x strategies x seeds x rounds (T-29). Both strategies of a
    setting and seed get the very same client list, dataset and batch draws (T-20, T-30)."""
    records: list[RoundRecord] = []
    for setting in settings:
        for strategy in STRATEGIES:
            for d in data:
                history = run_federated(d.clients[setting], d.dataset, strategy, cfg, seed=d.seed)
                records.extend(_records(key, setting, strategy, d.seed, history))
    return tuple(records)


def _check_seeds(seeds: Sequence[int]) -> tuple[int, ...]:
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("seeds must not be empty")
    return seeds


def _size_range(data: Sequence[_SeedData], setting: str) -> str:
    sizes = [len(c.y) for d in data for c in d.clients[setting]]
    return f"{min(sizes)}–{max(sizes)}"


def _common_setup(dataset: Dataset, cfg: TrainConfig) -> list[str]:
    n_both = sum(1 for a, b in CLIENT_MIX if a and b)
    n_a = sum(1 for a, b in CLIENT_MIX if a and not b)
    n_b = sum(1 for a, b in CLIENT_MIX if b and not a)
    return [
        f"- Clients: {N_CLIENTS} clients ({n_both} hold both modalities, {n_a} only A, {n_b} only B)",
        f"- Data: {dataset.n_classes} classes; {len(dataset.y_train)} train samples in total "
        f"(about {len(dataset.y_train) // N_CLIENTS} per client); "
        f"{len(dataset.y_test)} test samples, shared by every setting and strategy",
        f"- Training: {cfg.rounds} rounds",
    ]


def run_missing_modalities(seeds: Sequence[int], cfg: TrainConfig) -> CaseStudyResult:
    """Case study 1: IID labels, the 4/3/3 modality mix, no noise (T-21)."""
    key = "missing_modalities"
    seeds = _check_seeds(seeds)
    data = []
    for s in seeds:
        ds = _dataset(s)
        data.append(_SeedData(s, ds, {"baseline": _iid_clients(ds, s)}))
    setup = "\n".join(
        _common_setup(data[0].dataset, cfg)
        + [
            f"- Train samples per client: {_size_range(data, 'baseline')} "
            "(min–max over all seeds), IID labels",
            "- Varied: which modalities a client holds; every test input is scored with both "
            "modalities, only A and only B",
        ]
    )
    return CaseStudyResult(
        key,
        "Missing modalities",
        setup,
        ("baseline",),
        "per_round",
        seeds,
        _run_settings(key, ("baseline",), data, cfg),
    )


def run_non_iid(seeds: Sequence[int], cfg: TrainConfig) -> CaseStudyResult:
    """Case study 2: label skew from IID to extreme, partition i from rng [s, 2, i] (T-22)."""
    key = "non_iid_labels"
    seeds = _check_seeds(seeds)
    data = []
    for s in seeds:
        ds = _dataset(s)
        clients = {
            name: build_clients(
                ds,
                partition_dirichlet(ds.y_train, N_CLIENTS, alpha, np.random.default_rng([s, 2, i])),
            )
            for i, (name, alpha, _) in enumerate(SKEW_LEVELS)
        }
        data.append(_SeedData(s, ds, clients))
    levels = []
    for name, _, alpha_text in SKEW_LEVELS:
        empty = sum(1 for d in data for c in d.clients[name] if len(c.y) == 0)
        levels.append(
            f"  - {name}: Dirichlet α = {alpha_text}; clients hold {_size_range(data, name)} "
            "train samples (min–max over all seeds)"
            + (f"; {empty} empty (counted over all seeds)" if empty else "")
        )
    setup = "\n".join(
        _common_setup(data[0].dataset, cfg)
        + [
            "- Varied: label skew, from IID to extreme, as a Dirichlet α per setting "
            "(smaller α means stronger skew); clients with no samples sit out the round",
            *levels,
        ]
    )
    settings = tuple(level[0] for level in SKEW_LEVELS)
    return CaseStudyResult(
        key, "Non-IID labels", setup, settings, "sweep", seeds, _run_settings(key, settings, data, cfg)
    )


def noisy_client_ids(seed: int, k: int) -> list[int]:
    """First k of a seeded permutation of the B-holders, so the sets nest as k grows (T-23)."""
    b_holders = [i for i, (_, has_b) in enumerate(CLIENT_MIX) if has_b]
    order = np.random.default_rng([seed, 4]).permutation(len(b_holders))
    return [b_holders[j] for j in order[:k]]


def _count_noisy(share_percent: int, n_holders: int) -> int:
    """Share of the B-holders, rounded half up (integer maths, no float surprises)."""
    return (share_percent * n_holders * 2 + 100) // 200


def run_noisy_modality(seeds: Sequence[int], cfg: TrainConfig) -> CaseStudyResult:
    """Case study 3: modality B gets 3x-signal-std noise on 0/25/50/75 % of the B-holders (T-23)."""
    key = "noisy_modality"
    seeds = _check_seeds(seeds)
    data = []
    n_holders = sum(1 for _, has_b in CLIENT_MIX if has_b)
    for s in seeds:
        ds = _dataset(s)
        base = _iid_clients(ds, s)
        signal_std = ds.x_b_train.std(axis=0)
        clients = {
            name: add_modality_noise(
                base,
                noisy_client_ids(s, _count_noisy(pct, n_holders)),
                NOISE_FACTOR,
                signal_std,
                s,
            )
            for name, pct in NOISE_LEVELS
        }
        data.append(_SeedData(s, ds, clients))
    levels = [
        f"  - {name}: {_count_noisy(pct, n_holders)} of {n_holders} clients holding B "
        "have the noisy modality"
        for name, pct in NOISE_LEVELS
    ]
    setup = "\n".join(
        _common_setup(data[0].dataset, cfg)
        + [
            f"- Train samples per client: {_size_range(data, '0%')} "
            "(min–max over all seeds), IID labels",
            f"- Noise: Gaussian noise on modality B with std = {NOISE_FACTOR:g}× its signal std "
            "(per-feature std of the clean modality B training features); the noisy clients "
            "are nested, each larger share contains the smaller ones; which clients are noisy "
            "varies with the seed",
            "- Varied: share of the clients holding B that have the noisy modality "
            "(count rounded half up)",
            *levels,
        ]
    )
    settings = tuple(n for n, _ in NOISE_LEVELS)
    return CaseStudyResult(
        key, "Noisy modality", setup, settings, "sweep", seeds, _run_settings(key, settings, data, cfg)
    )


def run_all(seed: int, out_dir: Path) -> list[CaseStudyResult]:
    """Run the three case studies on seeds S..S+4 and write CSVs, plots and report.md into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)  # fail on a bad out_dir before training
    cfg = TrainConfig()
    seeds = seeds_for(seed)
    results = [
        run_missing_modalities(seeds, cfg),
        run_non_iid(seeds, cfg),
        run_noisy_modality(seeds, cfg),
    ]
    write_outputs(results, out_dir, seed, cfg)
    return results
