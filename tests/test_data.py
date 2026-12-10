import numpy as np
import pytest

from mmfl.data import DataConfig, Dataset, make_dataset


def _make(seed=0, **kw):
    return make_dataset(DataConfig(**kw), np.random.default_rng(seed))


def test_default_shapes_and_balance():
    cfg = DataConfig()
    ds = make_dataset(cfg, np.random.default_rng(0))
    assert isinstance(ds, Dataset)
    assert ds.n_classes == 5
    assert ds.x_a_train.shape == (2000, 32)
    assert ds.x_b_train.shape == (2000, 8)
    assert ds.x_a_test.shape == (1000, 32)
    assert ds.x_b_test.shape == (1000, 8)
    assert ds.y_train.dtype == np.int64 and ds.y_test.dtype == np.int64
    np.testing.assert_array_equal(np.bincount(ds.y_train), [400] * 5)
    np.testing.assert_array_equal(np.bincount(ds.y_test), [200] * 5)
    assert not np.array_equal(ds.y_train, np.sort(ds.y_train))  # shuffled


def test_same_generator_seed_gives_identical_arrays_regardless_of_global_state():
    np.random.seed(1)
    d1 = _make(7)
    np.random.seed(2)
    d2 = _make(7)
    for name in ("x_a_train", "x_b_train", "y_train", "x_a_test", "x_b_test", "y_test"):
        np.testing.assert_array_equal(getattr(d1, name), getattr(d2, name))
    d3 = _make(8)
    assert not np.array_equal(d1.x_a_train, d3.x_a_train)


def _class_means(x, y, k):
    return np.stack([x[y == c].mean(axis=0) for c in range(k)])


def test_tied_classes_share_a_prototype_per_modality():
    # many samples so class means approximate the prototypes
    ds = _make(3, train_per_class=4000, test_per_class=10)
    ma = _class_means(ds.x_a_train, ds.y_train, 5)
    mb = _class_means(ds.x_b_train, ds.y_train, 5)
    # A cannot tell 3 and 4 apart, but separates 3 from 0
    assert np.linalg.norm(ma[3] - ma[4]) < 0.15
    assert np.linalg.norm(ma[3] - ma[0]) > 1.0
    # B cannot tell 0 and 1 apart, but separates 0 from 3
    assert np.linalg.norm(mb[0] - mb[1]) < 0.15
    assert np.linalg.norm(mb[0] - mb[3]) > 1.0
    # prototype norm = separation (untied classes)
    np.testing.assert_allclose(np.linalg.norm(ma[2]), 2.0, atol=0.1)


def test_test_set_is_independent_of_train_set():
    ds = _make(0)
    assert not np.array_equal(ds.x_a_train[:1000], ds.x_a_test)


@pytest.mark.parametrize(
    "kw",
    [
        {"n_classes": 1},
        {"tie_a": (3, 9)},
        {"tie_b": (-1, 1)},
        {"train_per_class": 0},
        {"noise_std": -1.0},
        {"dim_a": 0},
    ],
)
def test_invalid_config_raises_value_error(kw):
    with pytest.raises(ValueError):
        DataConfig(**kw)
