"""Local training and aggregation: FedAvg and modality-aware averaging."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from mmfl.clients import ClientData
from mmfl.model import LateFusionModel

if TYPE_CHECKING:  # simulation imports this module, so only needed for type hints
    from mmfl.simulation import TrainConfig

STRATEGIES: tuple[str, ...] = ("fedavg", "modality_aware")

_HEADS = ("a", "b")


@dataclass(frozen=True, eq=False)
class LocalResult:
    model: LateFusionModel
    n_samples: int
    loss: float  # cross-entropy of `model` on the client's data, active heads only
    heads: frozenset[str]


def _check_strategy(strategy: str) -> None:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")


def _active_heads(client: ClientData, strategy: str) -> frozenset[str]:
    if strategy == "fedavg":
        return frozenset(_HEADS)  # absent modality is fed as zeros
    return frozenset(h for h, present in zip(_HEADS, (client.has_a, client.has_b)) if present)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = np.exp(logits - logits.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def _logits(model: LateFusionModel, client: ClientData, heads: frozenset[str]) -> np.ndarray:
    logits = np.zeros((len(client.y), model.b_a.shape[0]))
    if "a" in heads:
        logits += client.x_a @ model.w_a + model.b_a
    if "b" in heads:
        logits += client.x_b @ model.w_b + model.b_b
    return logits


def _cross_entropy(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(probs[np.arange(len(y)), y]).mean())


def local_update(
    model: LateFusionModel, client: ClientData, strategy: str, cfg: TrainConfig
) -> LocalResult:
    """Full-batch gradient descent from `model`, updating only the active heads."""
    _check_strategy(strategy)
    heads = _active_heads(client, strategy)
    n = len(client.y)
    if n == 0 or not heads:
        return LocalResult(model, n, 0.0, heads)
    w_a, b_a, w_b, b_b = model.w_a, model.b_a, model.w_b, model.b_b
    onehot = np.eye(b_a.shape[0])[client.y]
    for _ in range(cfg.local_steps):
        current = LateFusionModel(w_a, b_a, w_b, b_b)
        grad = (_softmax(_logits(current, client, heads)) - onehot) / n
        if "a" in heads:
            w_a = w_a - cfg.learning_rate * (client.x_a.T @ grad)
            b_a = b_a - cfg.learning_rate * grad.sum(axis=0)
        if "b" in heads:
            w_b = w_b - cfg.learning_rate * (client.x_b.T @ grad)
            b_b = b_b - cfg.learning_rate * grad.sum(axis=0)
    local = LateFusionModel(w_a, b_a, w_b, b_b)
    loss = _cross_entropy(_softmax(_logits(local, client, heads)), client.y)
    return LocalResult(local, n, loss, heads)


def _weighted_mean(arrays: Sequence[np.ndarray], weights: np.ndarray) -> np.ndarray:
    return sum(w * a for w, a in zip(weights / weights.sum(), arrays))


def aggregate(
    results: Sequence[LocalResult], strategy: str, previous: LateFusionModel
) -> LateFusionModel:
    """Sample-weighted average. fedavg: all parameters over all participants;
    modality_aware: each head over the participants holding it, else the previous value."""
    _check_strategy(strategy)
    participants = [r for r in results if r.n_samples > 0]
    params: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for head in _HEADS:
        holders = [
            r for r in participants if strategy == "fedavg" or head in r.heads
        ]
        w_name, b_name = f"w_{head}", f"b_{head}"
        if not holders:
            params[head] = (getattr(previous, w_name), getattr(previous, b_name))
            continue
        weights = np.array([r.n_samples for r in holders], dtype=np.float64)
        params[head] = (
            _weighted_mean([getattr(r.model, w_name) for r in holders], weights),
            _weighted_mean([getattr(r.model, b_name) for r in holders], weights),
        )
    return LateFusionModel(params["a"][0], params["a"][1], params["b"][0], params["b"][1])
