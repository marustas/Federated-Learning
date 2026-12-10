import numpy as np
import pytest

from mmfl.clients import ClientData
from mmfl.model import LateFusionModel, init_model
from mmfl.simulation import TrainConfig
from mmfl.strategies import STRATEGIES, LocalResult, aggregate, local_update

K, DA, DB = 3, 4, 2


def _client(cid, has_a, has_b, n=12, seed=0):
    rng = np.random.default_rng([seed, cid])
    y = (np.arange(n) % K).astype(np.int64)
    x_a = rng.standard_normal((n, DA)) if has_a else np.zeros((n, DA))
    x_b = rng.standard_normal((n, DB)) if has_b else np.zeros((n, DB))
    return ClientData(cid, has_a, has_b, x_a, x_b, y)


def _ce(model, client, heads):
    logits = np.zeros((len(client.y), K))
    if "a" in heads:
        logits += client.x_a @ model.w_a + model.b_a
    if "b" in heads:
        logits += client.x_b @ model.w_b + model.b_b
    logits -= logits.max(axis=1, keepdims=True)
    logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    return float(-logp[np.arange(len(client.y)), client.y].mean())


def _rng(seed=0):
    return np.random.default_rng(seed)


def test_strategies_constant():
    assert STRATEGIES == ("fedavg", "modality_aware")


def test_one_step_from_zero_model_matches_hand_computed_gradient():
    c = _client(0, True, True)
    cfg = TrainConfig(local_steps=1, learning_rate=0.1, batch_size=None)  # full batch
    res = local_update(init_model(DA, DB, K), c, "fedavg", cfg)
    onehot = np.eye(K)[c.y]
    g = (np.full((len(c.y), K), 1 / K) - onehot) / len(c.y)
    np.testing.assert_allclose(res.model.b_a, -0.1 * g.sum(axis=0), atol=1e-12)
    np.testing.assert_allclose(res.model.w_a, -0.1 * c.x_a.T @ g, atol=1e-12)
    np.testing.assert_allclose(res.model.w_b, -0.1 * c.x_b.T @ g, atol=1e-12)
    assert res.n_samples == 12
    assert res.heads == frozenset({"a", "b"})
    assert res.loss == pytest.approx(_ce(res.model, c, {"a", "b"}))


def _batch_gradient_step(c, idx, lr, model):
    """Hand-computed full-softmax gradient of one mini-batch step, both heads active."""
    logits = c.x_a[idx] @ model.w_a + model.b_a + c.x_b[idx] @ model.w_b + model.b_b
    z = np.exp(logits - logits.max(axis=1, keepdims=True))
    g = (z / z.sum(axis=1, keepdims=True) - np.eye(K)[c.y[idx]]) / len(idx)
    return LateFusionModel(
        model.w_a - lr * c.x_a[idx].T @ g, model.b_a - lr * g.sum(axis=0),
        model.w_b - lr * c.x_b[idx].T @ g, model.b_b - lr * g.sum(axis=0),
    )


def test_minibatch_step_uses_rng_choice_of_batch_size_distinct_indices():  # T-30
    c = _client(0, True, True)
    cfg = TrainConfig(local_steps=2, learning_rate=0.1, batch_size=2)
    res = local_update(init_model(DA, DB, K), c, "fedavg", cfg, _rng(7))
    ref_rng = _rng(7)
    model = init_model(DA, DB, K)
    for _ in range(2):  # one draw per local step, from the same generator
        idx = ref_rng.choice(len(c.y), 2, replace=False)
        model = _batch_gradient_step(c, idx, 0.1, model)
    for name in ("w_a", "b_a", "w_b", "b_b"):
        np.testing.assert_allclose(getattr(res.model, name), getattr(model, name), atol=1e-12)


def test_loss_and_n_samples_refer_to_full_client_data_not_the_batch():  # T-09, T-08
    c = _client(0, True, True)
    res = local_update(init_model(DA, DB, K), c, "fedavg", TrainConfig(batch_size=2), _rng(3))
    assert res.n_samples == 12
    assert res.loss == pytest.approx(_ce(res.model, c, {"a", "b"}))


def test_batch_size_none_is_full_batch_and_needs_no_rng():
    c = _client(0, True, True)
    cfg = TrainConfig(batch_size=None, local_steps=3)
    a = local_update(init_model(DA, DB, K), c, "fedavg", cfg)
    b = local_update(init_model(DA, DB, K), c, "fedavg", cfg, _rng(1))
    np.testing.assert_array_equal(a.model.w_a, b.model.w_a)


def test_batch_size_set_without_rng_is_rejected():
    with pytest.raises(ValueError):
        local_update(init_model(DA, DB, K), _client(0, True, True), "fedavg", TrainConfig())


def test_client_smaller_than_batch_trains_on_all_its_samples():
    c = _client(0, True, True, n=3)
    big = local_update(init_model(DA, DB, K), c, "fedavg", TrainConfig(batch_size=10), _rng(2))
    full = local_update(init_model(DA, DB, K), c, "fedavg", TrainConfig(batch_size=None))
    np.testing.assert_allclose(big.model.w_a, full.model.w_a, atol=1e-12)


def test_same_batch_draws_give_same_result_for_both_strategies_on_a_both_holder():
    c = _client(0, True, True)
    f = local_update(init_model(DA, DB, K), c, "fedavg", TrainConfig(), _rng(5))
    m = local_update(init_model(DA, DB, K), c, "modality_aware", TrainConfig(), _rng(5))
    np.testing.assert_array_equal(f.model.w_a, m.model.w_a)
    np.testing.assert_array_equal(f.model.b_b, m.model.b_b)


def test_different_rng_gives_different_minibatch_update():
    c = _client(0, True, True)
    a = local_update(init_model(DA, DB, K), c, "fedavg", TrainConfig(), _rng(1))
    b = local_update(init_model(DA, DB, K), c, "fedavg", TrainConfig(), _rng(2))
    assert not np.array_equal(a.model.w_a, b.model.w_a)


def test_fedavg_trains_absent_head_bias_on_zero_input_but_not_its_weights():
    c = _client(4, True, False)  # only A
    res = local_update(init_model(DA, DB, K), c, "fedavg", TrainConfig(), _rng())
    assert res.heads == frozenset({"a", "b"})
    assert res.model.b_b.any()  # bias of the absent head moves (T-05)
    assert not res.model.w_b.any()  # zero input -> zero weight gradient


def test_modality_aware_updates_only_present_heads_and_ignores_absent_one():
    start = init_model(DA, DB, K)
    c = _client(4, True, False)
    res = local_update(start, c, "modality_aware", TrainConfig(), _rng())
    assert res.heads == frozenset({"a"})
    np.testing.assert_array_equal(res.model.w_b, start.w_b)
    np.testing.assert_array_equal(res.model.b_b, start.b_b)
    assert res.model.w_a.any() and res.model.b_a.any()
    assert res.loss == pytest.approx(_ce(res.model, c, {"a"}))
    both = local_update(start, _client(0, True, True), "modality_aware", TrainConfig(), _rng())
    assert both.heads == frozenset({"a", "b"})


def test_local_update_is_deterministic_does_not_mutate_input_and_reduces_loss():
    start = init_model(DA, DB, K)
    c = _client(0, True, True)
    r1 = local_update(start, c, "fedavg", TrainConfig(), _rng())
    r2 = local_update(start, c, "fedavg", TrainConfig(), _rng())
    np.testing.assert_array_equal(r1.model.w_a, r2.model.w_a)
    assert not start.w_a.any() and not start.b_a.any()
    assert r1.loss < np.log(K)
    more = local_update(start, c, "fedavg", TrainConfig(local_steps=50), _rng())
    assert more.loss < r1.loss


def test_local_update_on_empty_client_returns_model_unchanged():
    c = ClientData(0, True, True, np.zeros((0, DA)), np.zeros((0, DB)), np.zeros(0, dtype=np.int64))
    start = init_model(DA, DB, K)
    res = local_update(start, c, "fedavg", TrainConfig(), _rng())
    assert res.n_samples == 0
    np.testing.assert_array_equal(res.model.w_a, start.w_a)


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError):
        local_update(init_model(DA, DB, K), _client(0, True, True), "nope", TrainConfig(), _rng())
    with pytest.raises(ValueError):
        aggregate([], "nope", init_model(DA, DB, K))


def _const_model(v_a, v_b):
    return LateFusionModel(
        np.full((DA, K), v_a), np.full(K, v_a), np.full((DB, K), v_b), np.full(K, v_b)
    )


def _res(v_a, v_b, n, heads, loss=0.0):
    return LocalResult(_const_model(v_a, v_b), n, loss, frozenset(heads))


def test_fedavg_averages_every_parameter_over_all_participants_sample_weighted():
    results = [_res(1.0, 1.0, 10, "ab"), _res(4.0, 0.0, 30, "ab")]  # second lacks B: B stale 0
    out = aggregate(results, "fedavg", _const_model(9.0, 9.0))
    np.testing.assert_allclose(out.w_a, 0.25 * 1 + 0.75 * 4)
    np.testing.assert_allclose(out.b_a, 3.25)
    np.testing.assert_allclose(out.w_b, 0.25 * 1 + 0.75 * 0)  # diluted by stale copy
    np.testing.assert_allclose(out.b_b, 0.25)


def test_modality_aware_averages_each_head_over_holders_only():
    results = [
        _res(1.0, 7.0, 10, "ab"),
        _res(4.0, 0.0, 30, "a"),  # B part is stale, must be ignored
        _res(0.0, 5.0, 10, "b"),  # A part is stale, must be ignored
    ]
    out = aggregate(results, "modality_aware", _const_model(9.0, 9.0))
    np.testing.assert_allclose(out.w_a, (10 * 1 + 30 * 4) / 40)
    np.testing.assert_allclose(out.b_a, (10 * 1 + 30 * 4) / 40)
    np.testing.assert_allclose(out.w_b, (10 * 7 + 10 * 5) / 20)
    np.testing.assert_allclose(out.b_b, 6.0)


def test_modality_aware_head_without_holders_keeps_previous_value():
    out = aggregate([_res(2.0, 0.0, 5, "a")], "modality_aware", _const_model(9.0, 3.0))
    np.testing.assert_allclose(out.w_a, 2.0)
    np.testing.assert_array_equal(out.w_b, np.full((DB, K), 3.0))
    np.testing.assert_array_equal(out.b_b, np.full(K, 3.0))


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_zero_sample_clients_do_not_participate(strategy):
    results = [_res(1.0, 1.0, 10, "ab"), _res(100.0, 100.0, 0, "ab")]
    out = aggregate(results, strategy, _const_model(9.0, 9.0))
    np.testing.assert_allclose(out.w_a, 1.0)
    np.testing.assert_allclose(out.w_b, 1.0)
    # nobody participates -> previous model
    none = aggregate([_res(1.0, 1.0, 0, "ab")], strategy, _const_model(9.0, 9.0))
    np.testing.assert_array_equal(none.w_a, np.full((DA, K), 9.0))
