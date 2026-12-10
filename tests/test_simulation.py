import ast
import sys
from pathlib import Path

import numpy as np
import pytest

import mmfl
from mmfl.clients import add_modality_noise, build_clients, partition_iid
from mmfl.data import DataConfig, make_dataset
from mmfl.simulation import TrainConfig, TrainingHistory, run_federated
from mmfl.strategies import STRATEGIES


@pytest.fixture(scope="module")
def setup():
    ds = make_dataset(DataConfig(), np.random.default_rng([42, 0]))
    parts = partition_iid(len(ds.y_train), 10, np.random.default_rng([42, 1]))
    return ds, build_clients(ds, parts)


def test_train_config_defaults_and_validation():
    cfg = TrainConfig()
    assert (cfg.rounds, cfg.local_steps, cfg.learning_rate) == (30, 5, 0.1)
    for kw in ({"rounds": 0}, {"local_steps": 0}, {"learning_rate": 0.0}):
        with pytest.raises(ValueError):
            TrainConfig(**kw)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_history_has_one_entry_per_round_in_valid_ranges(setup, strategy):
    ds, clients = setup
    h = run_federated(clients, ds, strategy, TrainConfig(rounds=30))
    assert isinstance(h, TrainingHistory)
    for arr in (h.acc_both, h.acc_only_a, h.acc_only_b, h.train_loss):
        assert arr.shape == (30,)  # rounds 1..30, no round 0 (T-28)
        assert np.isfinite(arr).all()
    for arr in (h.acc_both, h.acc_only_a, h.acc_only_b):
        assert ((arr >= 0) & (arr <= 1)).all()
    assert h.train_loss[-1] < h.train_loss[0] < np.log(5) + 0.1


def test_history_length_follows_cfg_rounds(setup):
    ds, clients = setup
    h = run_federated(clients, ds, "fedavg", TrainConfig(rounds=3))
    assert h.acc_both.shape == (3,)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_same_inputs_give_identical_history(setup, strategy):
    ds, clients = setup
    h1 = run_federated(clients, ds, strategy, TrainConfig())
    h2 = run_federated(clients, ds, strategy, TrainConfig())
    for name in ("acc_both", "acc_only_a", "acc_only_b", "train_loss"):
        np.testing.assert_array_equal(getattr(h1, name), getattr(h2, name))


def test_calibration_fused_beats_single_modality_iid_fedavg(setup):
    # T-04: seed 42, defaults, IID missing-modalities setting
    ds, clients = setup
    h = run_federated(clients, ds, "fedavg", TrainConfig())
    best_single = max(h.acc_only_a[-1], h.acc_only_b[-1])
    assert h.acc_both[-1] >= best_single + 0.10
    assert h.acc_only_a[-1] <= 0.80 and h.acc_only_b[-1] <= 0.80


def test_both_strategies_train_on_the_same_clients_unchanged(setup):
    ds, clients = setup
    before = [(c.x_a.copy(), c.x_b.copy(), c.y.copy()) for c in clients]
    for s in STRATEGIES:
        run_federated(clients, ds, s, TrainConfig(rounds=2))
    for c, (xa, xb, y) in zip(clients, before):
        np.testing.assert_array_equal(c.x_a, xa)
        np.testing.assert_array_equal(c.x_b, xb)
        np.testing.assert_array_equal(c.y, y)


def test_empty_clients_sit_out_and_all_empty_is_rejected(setup):
    ds, _ = setup
    parts = [np.arange(len(ds.y_train))] + [np.empty(0, dtype=np.int64)] * 9
    clients = build_clients(ds, parts)
    h = run_federated(clients, ds, "modality_aware", TrainConfig(rounds=2))
    assert np.isfinite(h.train_loss).all()
    empty = build_clients(ds, [np.empty(0, dtype=np.int64)] * 10)
    with pytest.raises(ValueError):
        run_federated(empty, ds, "fedavg", TrainConfig(rounds=1))


def test_unknown_strategy_is_rejected(setup):
    ds, clients = setup
    with pytest.raises(ValueError):
        run_federated(clients, ds, "nope", TrainConfig(rounds=1))


def test_run_federated_accepts_noisy_clients(setup):
    ds, clients = setup
    noisy = add_modality_noise(clients, [7, 8, 9], 3.0, ds.x_b_train.std(axis=0), seed=42)
    h = run_federated(noisy, ds, "fedavg", TrainConfig(rounds=2))
    assert h.acc_both.shape == (2,)


def test_no_global_numpy_random_state_is_used(setup):
    ds, clients = setup
    np.random.seed(1)
    a = run_federated(clients, ds, "fedavg", TrainConfig(rounds=2))
    np.random.seed(2)
    b = run_federated(clients, ds, "fedavg", TrainConfig(rounds=2))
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
