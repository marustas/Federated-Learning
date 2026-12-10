"""Late-fusion linear model: one softmax head per modality, logits summed."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class LateFusionModel:
    w_a: np.ndarray  # (dim_a, K)
    b_a: np.ndarray  # (K,)
    w_b: np.ndarray  # (dim_b, K)
    b_b: np.ndarray  # (K,)


def init_model(dim_a: int, dim_b: int, n_classes: int) -> LateFusionModel:
    return LateFusionModel(
        np.zeros((dim_a, n_classes)),
        np.zeros(n_classes),
        np.zeros((dim_b, n_classes)),
        np.zeros(n_classes),
    )


def predict(model: LateFusionModel, x_a: np.ndarray | None, x_b: np.ndarray | None) -> np.ndarray:
    """Argmax of the summed logits of the heads whose input is not None."""
    if x_a is None and x_b is None:
        raise ValueError("predict needs at least one modality")
    logits = 0.0
    if x_a is not None:
        logits = logits + x_a @ model.w_a + model.b_a
    if x_b is not None:
        logits = logits + x_b @ model.w_b + model.b_b
    return np.argmax(logits, axis=1).astype(np.int64)
