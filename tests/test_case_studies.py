import re
import time

import pytest

from mmfl.case_studies import (
    run_all,
    run_missing_modalities,
    run_noisy_modality,
    run_non_iid,
    seeds_for,
)
from mmfl.results import CaseStudyResult
from mmfl.simulation import TrainConfig
from mmfl.strategies import STRATEGIES

SEED = 42
SEEDS = seeds_for(SEED)


@pytest.fixture(scope="module")
def missing():
    return run_missing_modalities(SEEDS, TrainConfig())


@pytest.fixture(scope="module")
def non_iid():
    return run_non_iid(SEEDS, TrainConfig())


@pytest.fixture(scope="module")
def noisy():
    return run_noisy_modality(SEEDS, TrainConfig())


def _cells(result):
    return {(r.setting, r.strategy) for r in result.records}


def _final(result, setting, strategy, seed=SEED):
    (rec,) = [
        r for r in result.records
        if r.setting == setting and r.strategy == strategy and r.round == 30 and r.seed == seed
    ]
    return rec


def _assert_records_in_order(result, settings, seeds=SEEDS, rounds=30):
    # AC-08 / T-28 / T-29: settings x strategies x seeds x rounds 1..30, in that order
    expected = [
        (s, st, sd, r)
        for s in settings for st in STRATEGIES for sd in seeds for r in range(1, rounds + 1)
    ]
    assert [(r.setting, r.strategy, r.seed, r.round) for r in result.records] == expected
    assert {r.case_study for r in result.records} == {result.key}
    assert result.seeds == tuple(seeds)


# ---- AC-11 / T-29: seeds -----------------------------------------------------------------

def test_seeds_for_gives_five_consecutive_seeds_from_the_base():
    assert seeds_for(42) == (42, 43, 44, 45, 46)
    assert seeds_for(0) == (0, 1, 2, 3, 4)
    assert isinstance(seeds_for(7), tuple)


@pytest.mark.parametrize("run", [run_missing_modalities, run_non_iid, run_noisy_modality])
def test_a_seed_gives_the_same_records_alone_or_inside_a_longer_seed_list(run):
    # T-29: seed s keys data, partitions, noise and batches by s only, so seed 43's rows
    # are the same whichever other seeds run beside it
    cfg = TrainConfig(rounds=3)
    alone = run((43,), cfg)
    together = run((42, 43, 44), cfg)
    mine = tuple(r for r in together.records if r.seed == 43)
    assert mine == alone.records


@pytest.mark.parametrize("run", [run_missing_modalities, run_non_iid, run_noisy_modality])
def test_empty_seed_list_is_rejected(run):
    with pytest.raises(ValueError):
        run((), TrainConfig(rounds=1))


# ---- AC-04 / T-21: missing modalities ----------------------------------------------------

def test_missing_modalities_shape_and_identity(missing):
    assert isinstance(missing, CaseStudyResult)
    assert missing.key == "missing_modalities"
    assert missing.title == "Missing modalities"
    assert missing.settings == ("baseline",)
    assert missing.plot_kind == "per_round"
    _assert_records_in_order(missing, ("baseline",))


def test_missing_modalities_accuracies_are_valid_and_fused_beats_single(missing):
    for r in missing.records:
        for v in (r.acc_both, r.acc_only_a, r.acc_only_b):
            assert 0.0 <= v <= 1.0
        assert r.train_loss == r.train_loss  # not NaN
    fed = _final(missing, "baseline", "fedavg")
    assert fed.acc_both >= max(fed.acc_only_a, fed.acc_only_b) + 0.10  # T-04 calibration holds


def test_missing_modalities_setup_states_mix_sizes_and_test_set(missing):
    s = missing.setup
    assert "10 clients" in s
    assert "4 hold both" in s and "3 only A" in s and "3 only B" in s
    assert "5 classes" in s
    assert re.search(r"Train samples per client[^\n]*\d+–\d+", s)  # min-max
    assert "1000 test samples" in s
    assert "30 rounds" in s


def test_setup_ranges_are_labelled_as_min_max_over_all_seeds(missing, non_iid, noisy):
    assert "(min–max over all seeds)" in missing.setup
    assert len(re.findall(r"train samples \(min–max over all seeds\)", non_iid.setup)) == 4
    assert "(min–max over all seeds)" in noisy.setup


# ---- AC-05 / T-22: non-IID ---------------------------------------------------------------

def test_non_iid_settings_are_named_and_complete(non_iid):
    assert non_iid.key == "non_iid_labels"
    assert non_iid.title == "Non-IID labels"
    assert non_iid.settings == ("IID", "mild", "strong", "extreme")
    assert non_iid.plot_kind == "sweep"
    _assert_records_in_order(non_iid, non_iid.settings)


def test_non_iid_setup_names_alphas_and_client_size_ranges(non_iid):
    s = non_iid.setup
    for name, alpha in (("IID", "100"), ("mild", "1.0"), ("strong", "0.3"), ("extreme", "0.1")):
        assert re.search(rf"{name}[^\n]*α = {re.escape(alpha)}", s), (name, s)
    # min-max client size per setting (open point 4)
    assert len(re.findall(r"clients hold \d+–\d+ train samples", s)) == 4


def test_non_iid_skew_changes_data_but_not_dataset(non_iid):
    # the label skew is real: extreme-skew client sizes are far wider than IID
    ranges = re.findall(r"clients hold (\d+)–(\d+) train samples", non_iid.setup)
    spans = [int(hi) - int(lo) for lo, hi in ranges]
    assert spans[0] < 50 and spans[3] > 300


# ---- AC-06 / T-23: noisy modality --------------------------------------------------------

def test_noisy_settings_and_records(noisy):
    assert noisy.key == "noisy_modality"
    assert noisy.title == "Noisy modality"
    assert noisy.settings == ("0%", "25%", "50%", "75%")
    assert noisy.plot_kind == "sweep"
    _assert_records_in_order(noisy, noisy.settings)


def test_noisy_setup_states_factor_and_client_counts(noisy):
    s = noisy.setup
    assert "3×" in s and "signal std" in s
    assert "varies with the seed" in s  # T-23: which clients are noisy changes per seed
    for setting, k in (("0%", 0), ("25%", 2), ("50%", 4), ("75%", 5)):
        assert re.search(rf"{re.escape(setting)}[^\n]*{k} of 7", s), (setting, s)


def test_noise_at_zero_percent_equals_clean_run_of_missing_modalities(noisy, missing):
    # T-23: 0% uses the same partition as missing modalities and no noise
    for strategy in STRATEGIES:
        a, b = _final(noisy, "0%", strategy), _final(missing, "baseline", strategy)
        assert (a.acc_both, a.acc_only_a, a.acc_only_b) == (b.acc_both, b.acc_only_a, b.acc_only_b)


def test_noise_hurts_modality_b_accuracy(noisy):
    clean = _final(noisy, "0%", "fedavg").acc_only_b
    noisy_end = _final(noisy, "75%", "fedavg").acc_only_b
    assert noisy_end < clean


def test_noisy_set_is_nested_across_settings():
    from mmfl.case_studies import noisy_client_ids

    sets = [noisy_client_ids(SEED, k) for k in (0, 2, 4, 5)]
    assert [len(s) for s in sets] == [0, 2, 4, 5]
    for small, big in zip(sets, sets[1:]):
        assert set(small) <= set(big)
    assert all(k in (0, 1, 2, 3, 7, 8, 9) for k in sets[-1])  # B-holders only
    assert len({tuple(noisy_client_ids(sd, 5)) for sd in range(20)}) > 1  # permutation per seed


# ---- AC-02 determinism, AC-09 time -------------------------------------------------------

def test_same_seed_gives_identical_results():
    cfg = TrainConfig(rounds=3)
    assert run_non_iid(SEEDS, cfg) == run_non_iid(SEEDS, cfg)
    assert run_noisy_modality(SEEDS, cfg) == run_noisy_modality(SEEDS, cfg)


def test_different_seed_gives_different_numbers():
    cfg = TrainConfig(rounds=3)
    assert run_missing_modalities((1,), cfg).records != run_missing_modalities((2,), cfg).records


def test_rounds_follow_cfg():
    r = run_missing_modalities(SEEDS, TrainConfig(rounds=2))
    assert max(rec.round for rec in r.records) == 2


# ---- AC-01 / AC-09: run_all --------------------------------------------------------------

def test_run_all_writes_every_output_and_finishes_in_under_60_seconds(tmp_path):
    out = tmp_path / "nested" / "demo"
    start = time.perf_counter()
    results = run_all(SEED, out)
    elapsed = time.perf_counter() - start
    assert elapsed < 60  # T-25
    assert [r.key for r in results] == ["missing_modalities", "non_iid_labels", "noisy_modality"]
    names = sorted(p.name for p in out.iterdir())
    assert names == sorted(
        ["report.md"] + [f"{k}.{e}" for k in (r.key for r in results) for e in ("csv", "png")]
    )


def test_run_all_csvs_have_one_row_per_study_setting_strategy_seed_round(tmp_path):
    run_all(SEED, tmp_path)
    header = "case_study,setting,strategy,seed,round,acc_both,acc_only_a,acc_only_b,train_loss"
    for stem, lines in (("missing_modalities", 301), ("non_iid_labels", 1201), ("noisy_modality", 1201)):
        rows = (tmp_path / f"{stem}.csv").read_text().splitlines()
        assert rows[0] == header
        assert len(rows) == lines  # T-26: 1 header + settings x 2 strategies x 5 seeds x 30
        assert {int(r.split(",")[3]) for r in rows[1:]} == set(SEEDS)
        assert {int(r.split(",")[4]) for r in rows[1:]} == set(range(1, 31))


def test_run_all_report_lists_the_five_seeds(tmp_path):
    run_all(SEED, tmp_path)
    assert "- Seeds: 42, 43, 44, 45, 46" in (tmp_path / "report.md").read_text()
    run_all(7, tmp_path / "other")
    assert "- Seeds: 7, 8, 9, 10, 11" in (tmp_path / "other" / "report.md").read_text()


def test_run_all_twice_is_byte_identical(tmp_path):
    run_all(SEED, tmp_path / "a")
    run_all(SEED, tmp_path / "b")
    for p in sorted((tmp_path / "a").iterdir()):
        if p.suffix in (".csv", ".md"):
            assert p.read_bytes() == (tmp_path / "b" / p.name).read_bytes(), p.name


def test_report_carries_the_setup_facts(tmp_path):
    run_all(SEED, tmp_path)
    report = (tmp_path / "report.md").read_text()
    for needle in ("IID", "mild", "strong", "extreme", "0.3", "3×", "FedAvg", "Modality-aware"):
        assert needle in report
    assert str(tmp_path) not in report


# ---- AC-11 / T-31: the learning curve rises -----------------------------------------------

def test_learning_curve_rises_over_the_rounds_for_both_strategies(missing):
    # T-31: seeds 42..46, default configs, missing modalities; same settings for both strategies
    for strategy in STRATEGIES:
        def mean_at(rnd):
            vals = [
                r.acc_both for r in missing.records
                if r.strategy == strategy and r.round == rnd
            ]
            assert len(vals) == len(SEEDS)
            return sum(vals) / len(vals)

        assert mean_at(30) >= mean_at(1) + 0.20, strategy
        assert mean_at(30) >= mean_at(10) + 0.02, strategy
