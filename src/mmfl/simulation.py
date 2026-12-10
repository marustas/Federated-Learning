"""Federated simulation loop: all clients run in one process, round by round."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mmfl.clients import ClientData
from mmfl.data import Dataset
from mmfl.model import init_model, predict
from mmfl.strategies import STRATEGIES, aggregate, local_update


@dataclass(frozen=True)
class TrainConfig:
    rounds: int = 30
    local_steps: int = 5
    learning_rate: float = 0.1

    def __post_init__(self) -> None:
        if self.rounds < 1:
            raise ValueError("rounds must be >= 1")
        if self.local_steps < 1:
            raise ValueError("local_steps must be >= 1")
        if not self.learning_rate > 0:
            raise ValueError("learning_rate must be > 0")


@dataclass(frozen=True, eq=False)
class TrainingHistory:
    """One entry per round; index 0 is round 1 (rounds are 1..cfg.rounds, no round 0)."""

    acc_both: np.ndarray
    acc_only_a: np.ndarray
    acc_only_b: np.ndarray
    train_loss: np.ndarray


def run_federated(
    clients: list[ClientData], dataset: Dataset, strategy: str, cfg: TrainConfig
) -> TrainingHistory:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")
    participants = [c for c in clients if len(c.y) > 0]
    if not participants:
        raise ValueError("no client holds any training samples")
    model = init_model(
        dataset.x_a_train.shape[1], dataset.x_b_train.shape[1], dataset.n_classes
    )
    weights = np.array([len(c.y) for c in participants], dtype=np.float64)
    weights /= weights.sum()
    acc_both, acc_a, acc_b, loss = (np.zeros(cfg.rounds) for _ in range(4))
    y = dataset.y_test
    for r in range(cfg.rounds):
        results = [local_update(model, c, strategy, cfg) for c in participants]
        model = aggregate(results, strategy, model)
        loss[r] = float(np.dot(weights, [res.loss for res in results]))
        acc_both[r] = np.mean(predict(model, dataset.x_a_test, dataset.x_b_test) == y)
        acc_a[r] = np.mean(predict(model, dataset.x_a_test, None) == y)
        acc_b[r] = np.mean(predict(model, None, dataset.x_b_test) == y)
    return TrainingHistory(acc_both, acc_a, acc_b, loss)
