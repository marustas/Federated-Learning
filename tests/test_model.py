import numpy as np
import pytest

from mmfl.model import LateFusionModel, init_model, predict


def test_init_model_is_all_zeros_with_head_shapes():
    m = init_model(32, 8, 5)
    assert isinstance(m, LateFusionModel)
    assert m.w_a.shape == (32, 5) and m.b_a.shape == (5,)
    assert m.w_b.shape == (8, 5) and m.b_b.shape == (5,)
    for arr in (m.w_a, m.b_a, m.w_b, m.b_b):
        assert not arr.any()


def _model():
    # head A votes class 0 for x_a[0] > 0, head B votes class 1 for x_b[0] > 0
    w_a = np.zeros((2, 3)); w_a[0, 0] = 1.0
    w_b = np.zeros((1, 3)); w_b[0, 1] = 1.0
    return LateFusionModel(w_a, np.zeros(3), w_b, np.array([0.0, 0.0, 0.5]))


def test_predict_sums_logits_of_non_none_inputs():
    m = _model()
    x_a = np.array([[2.0, 0.0], [0.0, 0.0]])
    x_b = np.array([[1.0], [0.0]])
    out = predict(m, x_a, x_b)
    assert out.dtype == np.int64
    np.testing.assert_array_equal(out, [0, 2])  # row 0: A=2 beats B=1; row 1: only b_b bias 0.5


def test_single_modality_input_never_gets_other_heads_bias():
    m = _model()
    x_a = np.array([[-1.0, 0.0]])
    # A alone: logits [-1, 0, 0] -> argmax ties resolve to 1 (not 2 which has B's bias 0.5)
    np.testing.assert_array_equal(predict(m, x_a, None), [1])
    # B alone: logits [0, 1, .5] -> class 1
    np.testing.assert_array_equal(predict(m, None, np.array([[1.0]])), [1])
    np.testing.assert_array_equal(predict(m, None, np.array([[-1.0]])), [2])  # B alone: logits [0, -1, .5]


def test_predict_requires_at_least_one_input():
    with pytest.raises(ValueError):
        predict(_model(), None, None)
