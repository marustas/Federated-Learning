"""Federated simulation loop: all clients run in one process, round by round."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mmfl.clients import ClientData
from mmfl.data import Dataset
from mmfl.model import init_model, predict
from mmfl.strategies import _check_strategy, aggregate, local_update


@dataclass(frozen=True)
class TrainConfig:
    rounds: int = 30
    local_steps: int = 1
    learning_rate: float = 0.1
    batch_size: int | None = 2  # None = full batch (T-30)

    def __post_init__(self) -> None:
        if self.rounds < 1:
            raise ValueError("rounds must be >= 1")
        if self.local_steps < 1:
            raise ValueError("local_steps must be >= 1")
        if not self.learning_rate > 0:
            raise ValueError("learning_rate must be > 0")
        if self.batch_size is not None and self.batch_size < 1:
            raise ValueError("batch_size must be >= 1 or None")


@dataclass(frozen=True, eq=False)
class TrainingHistory:
    """One entry per round; index 0 is round 1 (rounds are 1..cfg.rounds, no round 0)."""

    acc_both: np.ndarray
    acc_only_a: np.ndarray
    acc_only_b: np.ndarray
    train_loss: np.ndarray


def run_federated(
    clients: list[ClientData], dataset: Dataset, strategy: str, cfg: TrainConfig, *, seed: int
) -> TrainingHistory:
    """Train `strategy` for cfg.rounds. Client k draws its batches from `default_rng([seed, 5, k])`
    (T-30): the draws never depend on the model or strategy, so strategies see identical batches."""
    _check_strategy(strategy)
    participants = [c for c in clients if len(c.y) > 0]
    if not participants:
        raise ValueError("no client holds any training samples")
    model = init_model(
        dataset.x_a_train.shape[1], dataset.x_b_train.shape[1], dataset.n_classes
    )
    rngs = [np.random.default_rng([seed, 5, c.client_id]) for c in participants]
    weights = np.array([len(c.y) for c in participants], dtype=np.float64)
    weights /= weights.sum()
    acc_both, acc_a, acc_b, loss = (np.zeros(cfg.rounds) for _ in range(4))
    y = dataset.y_test
    for r in range(cfg.rounds):
        results = [local_update(model, c, strategy, cfg, g) for c, g in zip(participants, rngs)]
        model = aggregate(results, strategy, model)
        loss[r] = float(np.dot(weights, [res.loss for res in results]))
        acc_both[r] = np.mean(predict(model, dataset.x_a_test, dataset.x_b_test) == y)
        acc_a[r] = np.mean(predict(model, dataset.x_a_test, None) == y)
        acc_b[r] = np.mean(predict(model, None, dataset.x_b_test) == y)
    return TrainingHistory(acc_both, acc_a, acc_b, loss)
