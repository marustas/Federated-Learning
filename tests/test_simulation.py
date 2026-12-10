import ast
import sys
from pathlib import Path

import numpy as np
import pytest

import mmfl
from mmfl.clients import add_modality_noise, build_clients, partition_iid
from mmfl.data import DataConfig, make_dataset
from mmfl.model import init_model, predict
from mmfl.simulation import TrainConfig, TrainingHistory, run_federated
from mmfl.strategies import STRATEGIES, aggregate, local_update


@pytest.fixture(scope="module")
def setup():
    ds = make_dataset(DataConfig(), np.random.default_rng([42, 0]))
    parts = partition_iid(len(ds.y_train), 10, np.random.default_rng([42, 1]))
    return ds, build_clients(ds, parts)


def test_train_config_defaults_and_validation():
    cfg = TrainConfig()
    # T-30
    assert (cfg.rounds, cfg.local_steps, cfg.learning_rate, cfg.batch_size) == (30, 1, 0.1, 2)
    for kw in ({"rounds": 0}, {"local_steps": 0}, {"learning_rate": 0.0}, {"batch_size": 0}):
        with pytest.raises(ValueError):
            TrainConfig(**kw)
    assert TrainConfig(batch_size=None).batch_size is None  # full batch


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_history_has_one_entry_per_round_in_valid_ranges(setup, strategy):
    ds, clients = setup
    h = run_federated(clients, ds, strategy, TrainConfig(rounds=30), seed=42)
    assert isinstance(h, TrainingHistory)
    for arr in (h.acc_both, h.acc_only_a, h.acc_only_b, h.train_loss):
        assert arr.shape == (30,)  # rounds 1..30, no round 0 (T-28)
        assert np.isfinite(arr).all()
    for arr in (h.acc_both, h.acc_only_a, h.acc_only_b):
        assert ((arr >= 0) & (arr <= 1)).all()
    assert h.train_loss[-1] < h.train_loss[0] < np.log(5) + 0.1


def test_run_federated_requires_the_seed_keyword(setup):
    ds, clients = setup
    with pytest.raises(TypeError):
        run_federated(clients, ds, "fedavg", TrainConfig(rounds=1))
    with pytest.raises(TypeError):
        run_federated(clients, ds, "fedavg", TrainConfig(rounds=1), 42)


def test_seed_changes_the_batches_and_so_the_history(setup):
    ds, clients = setup
    a = run_federated(clients, ds, "fedavg", TrainConfig(rounds=5), seed=1)
    b = run_federated(clients, ds, "fedavg", TrainConfig(rounds=5), seed=2)
    assert not np.array_equal(a.train_loss, b.train_loss)


def test_seed_is_ignored_for_full_batch(setup):
    ds, clients = setup
    cfg = TrainConfig(rounds=3, batch_size=None)
    a = run_federated(clients, ds, "fedavg", cfg, seed=1)
    b = run_federated(clients, ds, "fedavg", cfg, seed=2)
    np.testing.assert_array_equal(a.acc_both, b.acc_both)


def test_each_client_draws_batches_from_its_own_generator_keyed_seed_5_client(setup):
    # T-30: default_rng([s, 5, k]) per participating client, created once per call
    ds, clients = setup
    one = [c for c in clients if c.client_id == 3]
    cfg = TrainConfig(rounds=1)
    h = run_federated(one, ds, "fedavg", cfg, seed=11)
    init = init_model(ds.x_a_train.shape[1], ds.x_b_train.shape[1], ds.n_classes)
    local = local_update(init, one[0], "fedavg", cfg, np.random.default_rng([11, 5, 3]))
    model = aggregate([local], "fedavg", init)
    assert h.acc_both[0] == np.mean(predict(model, ds.x_a_test, ds.x_b_test) == ds.y_test)
    assert h.train_loss[0] == local.loss


def test_both_strategies_see_identical_batches(setup):
    # on clients that all hold both modalities the strategies are the same algorithm,
    # so identical histories prove the batch draws do not depend on the strategy (T-30)
    ds, _ = setup
    parts = partition_iid(len(ds.y_train), 4, np.random.default_rng(0))
    clients = build_clients(ds, parts, mix=((True, True),) * 4)
    f = run_federated(clients, ds, "fedavg", TrainConfig(rounds=5), seed=9)
    m = run_federated(clients, ds, "modality_aware", TrainConfig(rounds=5), seed=9)
    np.testing.assert_array_equal(f.acc_both, m.acc_both)
    np.testing.assert_array_equal(f.train_loss, m.train_loss)


def test_history_length_follows_cfg_rounds(setup):
    ds, clients = setup
    h = run_federated(clients, ds, "fedavg", TrainConfig(rounds=3), seed=42)
    assert h.acc_both.shape == (3,)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_same_inputs_give_identical_history(setup, strategy):
    ds, clients = setup
    h1 = run_federated(clients, ds, strategy, TrainConfig(), seed=42)
    h2 = run_federated(clients, ds, strategy, TrainConfig(), seed=42)
    for name in ("acc_both", "acc_only_a", "acc_only_b", "train_loss"):
        np.testing.assert_array_equal(getattr(h1, name), getattr(h2, name))


def test_calibration_fused_beats_single_modality_iid_fedavg(setup):
    # T-04: seed 42, defaults, IID missing-modalities setting
    ds, clients = setup
    h = run_federated(clients, ds, "fedavg", TrainConfig(), seed=42)
    best_single = max(h.acc_only_a[-1], h.acc_only_b[-1])
    assert h.acc_both[-1] >= best_single + 0.10
    assert h.acc_only_a[-1] <= 0.80 and h.acc_only_b[-1] <= 0.80


def test_both_strategies_train_on_the_same_clients_unchanged(setup):
    ds, clients = setup
    before = [(c.x_a.copy(), c.x_b.copy(), c.y.copy()) for c in clients]
    for s in STRATEGIES:
        run_federated(clients, ds, s, TrainConfig(rounds=2), seed=42)
    for c, (xa, xb, y) in zip(clients, before):
        np.testing.assert_array_equal(c.x_a, xa)
        np.testing.assert_array_equal(c.x_b, xb)
        np.testing.assert_array_equal(c.y, y)


def test_empty_clients_sit_out_and_all_empty_is_rejected(setup):
    ds, _ = setup
    parts = [np.arange(len(ds.y_train))] + [np.empty(0, dtype=np.int64)] * 9
    clients = build_clients(ds, parts)
    h = run_federated(clients, ds, "modality_aware", TrainConfig(rounds=2), seed=42)
    assert np.isfinite(h.train_loss).all()
    empty = build_clients(ds, [np.empty(0, dtype=np.int64)] * 10)
    with pytest.raises(ValueError):
        run_federated(empty, ds, "fedavg", TrainConfig(rounds=1), seed=42)


def test_unknown_strategy_is_rejected(setup):
    ds, clients = setup
    with pytest.raises(ValueError):
        run_federated(clients, ds, "nope", TrainConfig(rounds=1), seed=42)


def test_run_federated_accepts_noisy_clients(setup):
    ds, clients = setup
    noisy = add_modality_noise(clients, [7, 8, 9], 3.0, ds.x_b_train.std(axis=0), seed=42)
    h = run_federated(noisy, ds, "fedavg", TrainConfig(rounds=2), seed=42)
    assert h.acc_both.shape == (2,)


def test_no_global_numpy_random_state_is_used(setup):
    ds, clients = setup
    np.random.seed(1)
    a = run_federated(clients, ds, "fedavg", TrainConfig(rounds=2), seed=42)
    np.random.seed(2)
    b = run_federated(clients, ds, "fedavg", TrainConfig(rounds=2), seed=42)
    np.testing.assert_array_equal(a.acc_both, b.acc_both)
    for path in sorted(Path(mmfl.__file__).parent.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "random"
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id in ("np", "numpy")
            ):
                assert node.attr in ("default_rng", "Generator"), f"{path.name}: np.random.{node.attr}"


# T-13 / AC-10: runtime imports are stdlib + numpy + matplotlib only; no concurrency or network
_FORBIDDEN = {
    "threading", "_thread", "subprocess", "multiprocessing", "concurrent", "asyncio",
    "socket", "ssl", "select", "selectors", "urllib", "http", "ftplib", "smtplib",
    "xmlrpc", "socketserver", "webbrowser", "ctypes", "pickle", "shelve",
}
_THIRD_PARTY_OK = {"numpy", "matplotlib", "mmfl"}


def _imported_top_level_modules(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_every_mmfl_module_imports_only_stdlib_numpy_matplotlib():
    modules = sorted(Path(mmfl.__file__).parent.glob("*.py"))
    assert {"data.py", "clients.py", "model.py", "strategies.py", "simulation.py"} <= {
        p.name for p in modules
    }
    for path in modules:
        for name in _imported_top_level_modules(path):
            assert name not in _FORBIDDEN, f"{path.name} imports forbidden module {name}"
            assert name in sys.stdlib_module_names or name in _THIRD_PARTY_OK, (
                f"{path.name} imports non-allowed module {name}"
            )
