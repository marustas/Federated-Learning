"""Federated simulation loop (stub, filled in by the next cycle)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainConfig:
    rounds: int = 30
    local_steps: int = 5
    learning_rate: float = 0.1
