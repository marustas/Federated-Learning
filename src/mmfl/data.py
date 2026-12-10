"""Synthetic two-modality dataset with a shared held-out test set."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DataConfig:
    n_classes: int = 5
    dim_a: int = 32  # "image-like"
    dim_b: int = 8  # "sensor-like"
    separation: float = 2.0
    noise_std: float = 1.0
    train_per_class: int = 400
    test_per_class: int = 200
    tie_a: tuple[int, int] = (3, 4)  # classes modality A cannot tell apart
    tie_b: tuple[int, int] = (0, 1)  # classes modality B cannot tell apart

    def __post_init__(self) -> None:
        if self.n_classes < 2:
            raise ValueError("n_classes must be >= 2")
        if self.dim_a < 1 or self.dim_b < 1:
            raise ValueError("dim_a and dim_b must be >= 1")
        if self.separation <= 0:
            raise ValueError("separation must be > 0")
        if self.noise_std < 0:
            raise ValueError("noise_std must be >= 0")
        if self.train_per_class < 1 or self.test_per_class < 1:
            raise ValueError("train_per_class and test_per_class must be >= 1")
        for name, tie in (("tie_a", self.tie_a), ("tie_b", self.tie_b)):
            if len(tie) != 2 or any(not 0 <= c < self.n_classes for c in tie):
                raise ValueError(f"{name} must name two classes in [0, n_classes)")


@dataclass(frozen=True, eq=False)
class Dataset:
    x_a_train: np.ndarray
    x_b_train: np.ndarray
    y_train: np.ndarray
    x_a_test: np.ndarray
    x_b_test: np.ndarray
    y_test: np.ndarray
    n_classes: int


def _prototypes(
    rng: np.random.Generator, n_classes: int, dim: int, separation: float, tie: tuple[int, int]
) -> np.ndarray:
    proto = rng.standard_normal((n_classes, dim))
    proto = proto / np.linalg.norm(proto, axis=1, keepdims=True) * separation
    proto[tie[1]] = proto[tie[0]]
    return proto


def make_dataset(cfg: DataConfig, rng: np.random.Generator) -> Dataset:
    proto_a = _prototypes(rng, cfg.n_classes, cfg.dim_a, cfg.separation, cfg.tie_a)
    proto_b = _prototypes(rng, cfg.n_classes, cfg.dim_b, cfg.separation, cfg.tie_b)

    def sample(per_class: int, shuffle: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = np.repeat(np.arange(cfg.n_classes, dtype=np.int64), per_class)
        if shuffle:
            y = rng.permutation(y)
        x_a = proto_a[y] + cfg.noise_std * rng.standard_normal((len(y), cfg.dim_a))
        x_b = proto_b[y] + cfg.noise_std * rng.standard_normal((len(y), cfg.dim_b))
        return x_a, x_b, y

    x_a_train, x_b_train, y_train = sample(cfg.train_per_class, shuffle=True)
    x_a_test, x_b_test, y_test = sample(cfg.test_per_class, shuffle=False)
    return Dataset(x_a_train, x_b_train, y_train, x_a_test, x_b_test, y_test, cfg.n_classes)
