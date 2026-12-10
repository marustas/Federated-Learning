"""The three case studies and the single entry point that runs them and writes the report."""

from __future__ import annotations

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


def _dataset(seed: int) -> Dataset:
    """The run's one base dataset (T-20): same seed, same arrays, whichever study asks."""
    return make_dataset(DataConfig(), np.random.default_rng([seed, 0]))


def _iid_clients(dataset: Dataset, seed: int) -> list[ClientData]:
    parts = partition_iid(len(dataset.y_train), N_CLIENTS, np.random.default_rng([seed, 1]))
    return build_clients(dataset, parts)


def _records(
    key: str, setting: str, strategy: str, history: TrainingHistory
) -> list[RoundRecord]:
    return [
        RoundRecord(
            key,
            setting,
            strategy,
            r + 1,
            float(history.acc_both[r]),
            float(history.acc_only_a[r]),
            float(history.acc_only_b[r]),
            float(history.train_loss[r]),
        )
        for r in range(len(history.acc_both))
    ]


def _run_both_strategies(
    key: str, setting: str, clients: list[ClientData], dataset: Dataset, cfg: TrainConfig
) -> list[RoundRecord]:
    """Both strategies get the very same client list and dataset (T-20)."""
    records: list[RoundRecord] = []
    for strategy in STRATEGIES:
        records.extend(_records(key, setting, strategy, run_federated(clients, dataset, strategy, cfg)))
    return records


def _size_range(clients: list[ClientData]) -> str:
    sizes = [len(c.y) for c in clients]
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


def run_missing_modalities(seed: int, cfg: TrainConfig) -> CaseStudyResult:
    """Case study 1: IID labels, the 4/3/3 modality mix, no noise (T-21)."""
    key = "missing_modalities"
    dataset = _dataset(seed)
    clients = _iid_clients(dataset, seed)
    setup = "\n".join(
        _common_setup(dataset, cfg)
        + [
            f"- Train samples per client: {_size_range(clients)} (min–max), IID labels",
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
        tuple(_run_both_strategies(key, "baseline", clients, dataset, cfg)),
    )


def run_non_iid(seed: int, cfg: TrainConfig) -> CaseStudyResult:
    """Case study 2: label skew from IID to extreme, partition i from rng [seed, 2, i] (T-22)."""
    key = "non_iid_labels"
    dataset = _dataset(seed)
    records: list[RoundRecord] = []
    levels: list[str] = []
    for i, (name, alpha, alpha_text) in enumerate(SKEW_LEVELS):
        parts = partition_dirichlet(
            dataset.y_train, N_CLIENTS, alpha, np.random.default_rng([seed, 2, i])
        )
        clients = build_clients(dataset, parts)
        empty = sum(1 for c in clients if len(c.y) == 0)
        levels.append(
            f"  - {name}: Dirichlet α = {alpha_text}; clients hold {_size_range(clients)} "
            f"train samples (min–max)" + (f"; {empty} empty" if empty else "")
        )
        records.extend(_run_both_strategies(key, name, clients, dataset, cfg))
    setup = "\n".join(
        _common_setup(dataset, cfg)
        + [
            "- Varied: label skew, from IID to extreme, as a Dirichlet α per setting "
            "(smaller α means stronger skew); clients with no samples sit out the round",
            *levels,
        ]
    )
    return CaseStudyResult(
        key, "Non-IID labels", setup, tuple(level[0] for level in SKEW_LEVELS), "sweep", tuple(records)
    )


def noisy_client_ids(seed: int, k: int) -> list[int]:
    """First k of a seeded permutation of the B-holders, so the sets nest as k grows (T-23)."""
    b_holders = [i for i, (_, has_b) in enumerate(CLIENT_MIX) if has_b]
    order = np.random.default_rng([seed, 4]).permutation(len(b_holders))
    return [b_holders[j] for j in order[:k]]


def _count_noisy(share_percent: int, n_holders: int) -> int:
    """Share of the B-holders, rounded half up (integer maths, no float surprises)."""
    return (share_percent * n_holders * 2 + 100) // 200


def run_noisy_modality(seed: int, cfg: TrainConfig) -> CaseStudyResult:
    """Case study 3: modality B gets 3x-signal-std noise on 0/25/50/75 % of the B-holders (T-23)."""
    key = "noisy_modality"
    dataset = _dataset(seed)
    base = _iid_clients(dataset, seed)
    signal_std = dataset.x_b_train.std(axis=0)
    n_holders = sum(1 for c in base if c.has_b)
    records: list[RoundRecord] = []
    levels: list[str] = []
    for name, pct in NOISE_LEVELS:
        k = _count_noisy(pct, n_holders)
        clients = add_modality_noise(base, noisy_client_ids(seed, k), NOISE_FACTOR, signal_std, seed)
        levels.append(f"  - {name}: {k} of {n_holders} clients holding B have the noisy modality")
        records.extend(_run_both_strategies(key, name, clients, dataset, cfg))
    setup = "\n".join(
        _common_setup(dataset, cfg)
        + [
            f"- Train samples per client: {_size_range(base)} (min–max), IID labels",
            f"- Noise: Gaussian noise on modality B with std = {NOISE_FACTOR:g}× its signal std "
            "(per-feature std of the clean modality B training features); the noisy clients "
            "are nested, each larger share contains the smaller ones",
            "- Varied: share of the clients holding B that have the noisy modality "
            "(count rounded half up)",
            *levels,
        ]
    )
    return CaseStudyResult(
        key, "Noisy modality", setup, tuple(n for n, _ in NOISE_LEVELS), "sweep", tuple(records)
    )


def run_all(seed: int, out_dir: Path) -> list[CaseStudyResult]:
    """Run the three case studies and write CSVs, plots and report.md into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)  # fail on a bad out_dir before training
    cfg = TrainConfig()
    results = [
        run_missing_modalities(seed, cfg),
        run_non_iid(seed, cfg),
        run_noisy_modality(seed, cfg),
    ]
    write_outputs(results, out_dir, seed, cfg)
    return results
