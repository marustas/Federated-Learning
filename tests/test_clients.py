import numpy as np
import pytest

from mmfl.clients import (
    CLIENT_MIX,
    ClientData,
    add_modality_noise,
    build_clients,
    partition_dirichlet,
    partition_iid,
)
from mmfl.data import DataConfig, make_dataset


@pytest.fixture(scope="module")
def ds():
    return make_dataset(DataConfig(), np.random.default_rng(0))


def test_client_mix_is_4_both_3_only_a_3_only_b():
    assert CLIENT_MIX == ((True, True),) * 4 + ((True, False),) * 3 + ((False, True),) * 3


def test_partition_iid_covers_every_index_once_with_near_equal_sizes():
    parts = partition_iid(2003, 10, np.random.default_rng(1))
    assert len(parts) == 10
    sizes = [len(p) for p in parts]
    assert max(sizes) - min(sizes) <= 1
    assert all(p.dtype == np.int64 for p in parts)
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(2003))


def test_partition_iid_is_seeded():
    a = partition_iid(100, 10, np.random.default_rng(5))
    b = partition_iid(100, 10, np.random.default_rng(5))
    c = partition_iid(100, 10, np.random.default_rng(6))
    for pa, pb in zip(a, b):
        np.testing.assert_array_equal(pa, pb)
    assert any(not np.array_equal(pa, pc) for pa, pc in zip(a, c))


def test_partition_dirichlet_assigns_every_index_exactly_once(ds):
    for alpha in (100.0, 1.0, 0.3, 0.1):
        parts = partition_dirichlet(ds.y_train, 10, alpha, np.random.default_rng(2))
        assert len(parts) == 10
        np.testing.assert_array_equal(
            np.sort(np.concatenate(parts)), np.arange(len(ds.y_train))
        )


def test_partition_dirichlet_skew_grows_as_alpha_shrinks(ds):
    def dominant_share(alpha):
        parts = partition_dirichlet(ds.y_train, 10, alpha, np.random.default_rng(3))
        shares = [
            np.bincount(ds.y_train[p], minlength=5).max() / len(p) for p in parts if len(p)
        ]
        return float(np.mean(shares))

    assert dominant_share(100.0) < 0.35  # near IID: ~1/5 per class
    assert dominant_share(0.1) > 0.55  # extreme skew
    assert dominant_share(100.0) < dominant_share(1.0) < dominant_share(0.1)


def test_partition_dirichlet_allows_empty_clients():
    y = np.array([0, 1] * 5, dtype=np.int64)
    parts = partition_dirichlet(y, 10, 0.05, np.random.default_rng(0))
    assert any(len(p) == 0 for p in parts)
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(10))


def test_partition_dirichlet_rejects_bad_alpha(ds):
    with pytest.raises(ValueError):
        partition_dirichlet(ds.y_train, 10, 0.0, np.random.default_rng(0))


def test_build_clients_follows_mix_and_zero_fills_absent_modalities(ds):
    parts = partition_iid(len(ds.y_train), 10, np.random.default_rng(1))
    clients = build_clients(ds, parts)
    assert [(c.has_a, c.has_b) for c in clients] == list(CLIENT_MIX)
    assert [c.client_id for c in clients] == list(range(10))
    for c, idx in zip(clients, parts):
        assert isinstance(c, ClientData)
        assert c.x_a.shape == (len(idx), 32) and c.x_b.shape == (len(idx), 8)
        np.testing.assert_array_equal(c.y, ds.y_train[idx])
        if c.has_a:
            np.testing.assert_array_equal(c.x_a, ds.x_a_train[idx])
        else:
            assert not c.x_a.any()
        if c.has_b:
            np.testing.assert_array_equal(c.x_b, ds.x_b_train[idx])
        else:
            assert not c.x_b.any()


def test_build_clients_rejects_part_count_mismatch(ds):
    with pytest.raises(ValueError):
        build_clients(ds, [np.arange(5)] * 3)


def _clients(ds):
    return build_clients(ds, partition_iid(len(ds.y_train), 10, np.random.default_rng(1)))


def test_add_modality_noise_touches_only_listed_clients_x_b(ds):
    clients = _clients(ds)
    std = ds.x_b_train.std(axis=0)
    noisy = add_modality_noise(clients, [7, 9], 3.0, std, seed=42)
    assert len(noisy) == 10
    for before, after in zip(clients, noisy):
        np.testing.assert_array_equal(before.x_a, after.x_a)
        np.testing.assert_array_equal(before.y, after.y)
        if after.client_id in (7, 9):
            assert not np.array_equal(before.x_b, after.x_b)
        else:
            np.testing.assert_array_equal(before.x_b, after.x_b)
    # inputs are not mutated
    np.testing.assert_array_equal(clients[7].x_b, ds.x_b_train[
        partition_iid(len(ds.y_train), 10, np.random.default_rng(1))[7]])


def test_add_modality_noise_std_is_factor_times_signal_std(ds):
    parts = [np.arange(0, 2000)] + [np.arange(0, 0)] * 9
    mix = ((False, True),) + ((True, True),) * 9
    clients = build_clients(ds, parts, mix=mix)
    std = ds.x_b_train.std(axis=0)
    noisy = add_modality_noise(clients, [0], 3.0, std, seed=1)
    delta = noisy[0].x_b - clients[0].x_b
    np.testing.assert_allclose(delta.std(axis=0), 3.0 * std, rtol=0.1)
    np.testing.assert_allclose(delta.mean(axis=0), 0.0, atol=0.4)


def test_add_modality_noise_is_per_client_seeded_and_setting_independent(ds):
    clients = _clients(ds)
    std = ds.x_b_train.std(axis=0)
    one = add_modality_noise(clients, [8], 3.0, std, seed=42)
    two = add_modality_noise(clients, [7, 8, 9], 3.0, std, seed=42)
    np.testing.assert_array_equal(one[8].x_b, two[8].x_b)  # same noise in every setting
    other = add_modality_noise(clients, [8], 3.0, std, seed=43)
    assert not np.array_equal(one[8].x_b, other[8].x_b)


def test_add_modality_noise_rejects_clients_without_b_and_unknown_ids(ds):
    clients = _clients(ds)
    std = ds.x_b_train.std(axis=0)
    with pytest.raises(ValueError):
        add_modality_noise(clients, [4], 3.0, std, seed=0)  # only-A client
    with pytest.raises(ValueError):
        add_modality_noise(clients, [10], 3.0, std, seed=0)
