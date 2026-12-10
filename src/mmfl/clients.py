"""Client partitioning, modality mix and modality noise."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from mmfl.data import Dataset

# clients 0-3 hold both modalities, 4-6 only A, 7-9 only B: (has_a, has_b)
CLIENT_MIX: tuple[tuple[bool, bool], ...] = (
    ((True, True),) * 4 + ((True, False),) * 3 + ((False, True),) * 3
)


@dataclass(frozen=True, eq=False)
class ClientData:
    client_id: int
    has_a: bool
    has_b: bool
    x_a: np.ndarray  # all zeros when has_a is False
    x_b: np.ndarray  # all zeros when has_b is False
    y: np.ndarray


def partition_iid(n_samples: int, n_clients: int, rng: np.random.Generator) -> list[np.ndarray]:
    if n_clients < 1:
        raise ValueError("n_clients must be >= 1")
    if n_samples < 0:
        raise ValueError("n_samples must be >= 0")
    perm = rng.permutation(n_samples).astype(np.int64)
    return list(np.array_split(perm, n_clients))


def partition_dirichlet(
    y: np.ndarray, n_clients: int, alpha: float, rng: np.random.Generator
) -> list[np.ndarray]:
    if n_clients < 1:
        raise ValueError("n_clients must be >= 1")
    if not alpha > 0:
        raise ValueError("alpha must be > 0")
    per_client: list[list[np.ndarray]] = [[] for _ in range(n_clients)]
    for c in np.unique(y):
        idx = np.flatnonzero(y == c).astype(np.int64)
        rng.shuffle(idx)
        shares = rng.dirichlet(np.full(n_clients, alpha))
        cuts = np.floor(np.cumsum(shares)[:-1] * len(idx)).astype(np.int64)
        for k, chunk in enumerate(np.split(idx, cuts)):
            per_client[k].append(chunk)
    return [
        np.concatenate(chunks).astype(np.int64) if chunks else np.empty(0, dtype=np.int64)
        for chunks in per_client
    ]


def build_clients(
    dataset: Dataset,
    parts: list[np.ndarray],
    mix: tuple[tuple[bool, bool], ...] = CLIENT_MIX,
) -> list[ClientData]:
    if len(parts) != len(mix):
        raise ValueError(f"got {len(parts)} partitions for {len(mix)} clients in the mix")
    clients = []
    for k, (idx, (has_a, has_b)) in enumerate(zip(parts, mix)):
        x_a = dataset.x_a_train[idx] if has_a else np.zeros((len(idx), dataset.x_a_train.shape[1]))
        x_b = dataset.x_b_train[idx] if has_b else np.zeros((len(idx), dataset.x_b_train.shape[1]))
        clients.append(ClientData(k, has_a, has_b, x_a, x_b, dataset.y_train[idx].astype(np.int64)))
    return clients


def add_modality_noise(
    clients: list[ClientData],
    noisy_ids: Sequence[int],
    factor: float,
    signal_std: np.ndarray,
    seed: int,
) -> list[ClientData]:
    """Return new clients; modality B of the listed clients gets N(0, (factor*signal_std)^2) noise."""
    by_id = {c.client_id: c for c in clients}
    for k in noisy_ids:
        if k not in by_id:
            raise ValueError(f"unknown client id {k}")
        if not by_id[k].has_b:
            raise ValueError(f"client {k} does not hold modality B")
    noisy = set(noisy_ids)
    out = []
    for c in clients:
        if c.client_id in noisy:
            rng = np.random.default_rng([seed, 3, c.client_id])
            noise = rng.standard_normal(c.x_b.shape) * (factor * np.asarray(signal_std))
            c = replace(c, x_b=c.x_b + noise)
        out.append(c)
    return out
