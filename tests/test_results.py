from __future__ import annotations

import dataclasses
import math
import statistics
from pathlib import Path

import pytest

from mmfl.results import (
    CSV_COLUMNS,
    CaseStudyResult,
    RoundRecord,
    FinalStats,
    PairedGap,
    final_records,
    final_stats,
    paired_gap,
    write_csv,
)

ROUNDS = 30
SEEDS = (42, 43, 44, 45, 46)
STRATEGIES = ("fedavg", "modality_aware")
OFFSETS = (-0.02, -0.01, 0.0, 0.01, 0.02)  # per-seed spread around a cell's mean
Triple = tuple[float, float, float]


def make_result(
    finals: dict[tuple[str, str], dict[int, Triple]],
    settings: tuple[str, ...] = ("baseline",),
    plot_kind: str = "per_round",
    key: str = "missing_modalities",
    title: str = "Missing modalities",
    seeds: tuple[int, ...] = SEEDS,
) -> CaseStudyResult:
    """Hand-made multi-seed result: per seed, accuracy climbs linearly to its round-30 triple."""
    records = []
    for setting in settings:
        for strategy in STRATEGIES:
            for seed in seeds:
                both, only_a, only_b = finals[(setting, strategy)][seed]
                for r in range(1, ROUNDS + 1):
                    frac = r / ROUNDS
                    records.append(
                        RoundRecord(
                            case_study=key,
                            setting=setting,
                            strategy=strategy,
                            seed=seed,
                            round=r,
                            acc_both=both * frac,
                            acc_only_a=only_a * frac,
                            acc_only_b=only_b * frac,
                            train_loss=2.0 - frac,
                        )
                    )
    return CaseStudyResult(
        key=key,
        title=title,
        setup="- 10 clients",
        settings=settings,
        plot_kind=plot_kind,
        seeds=seeds,
        records=tuple(records),
    )


def cell(
    both: float,
    only_a: float = 0.6,
    only_b: float = 0.6,
    offsets: tuple[float, ...] = OFFSETS,
    seeds: tuple[int, ...] = SEEDS,
) -> dict[int, Triple]:
    """Per-seed round-30 triples whose means are the given values (offsets sum to 0)."""
    return {s: (both + o, only_a + o, only_b + o) for s, o in zip(seeds, offsets)}


def shifted(base: dict[int, Triple], d_both=0.0, d_a=0.0, d_b=0.0, jitter=(0.0,) * 5) -> dict[int, Triple]:
    """A cell paired with `base`: per-seed gap = d + jitter (jitter sums to 0)."""
    return {
        s: (t[0] + d_both + j, t[1] + d_a + j, t[2] + d_b + j)
        for (s, t), j in zip(base.items(), jitter)
    }


def missing(fed=(0.857, 0.652, 0.677), mod=None, jitter=(0.0,) * 5, d_both=-0.007) -> CaseStudyResult:
    """Missing modalities; modality-aware = FedAvg shifted by d_both on acc both unless `mod` given."""
    fed_cell = cell(*fed)
    mod_cell = cell(*mod) if mod is not None else shifted(fed_cell, d_both, -0.012, -0.007, jitter)
    return make_result({("baseline", "fedavg"): fed_cell, ("baseline", "modality_aware"): mod_cell})


def sweep(first_fed, last_fed, first_mod, last_mod, a=(0.6, 0.6), b=(0.6, 0.6)) -> CaseStudyResult:
    """Two-setting sweep; a/b are (fedavg, modality_aware) only-A / only-B at the last setting."""
    settings = ("IID", "extreme")
    finals = {
        ("IID", "fedavg"): cell(first_fed),
        ("IID", "modality_aware"): cell(first_mod),
        ("extreme", "fedavg"): cell(last_fed, a[0], b[0]),
        ("extreme", "modality_aware"): cell(last_mod, a[1], b[1]),
    }
    return make_result(finals, settings, "sweep", "non_iid_labels", "Non-IID labels")


def test_csv_columns_are_the_contract():  # AC-08
    assert CSV_COLUMNS == (
        "case_study", "setting", "strategy", "seed", "round",
        "acc_both", "acc_only_a", "acc_only_b", "train_loss",
    )


def test_dtos_are_frozen():
    result = missing()
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.records[0].round = 2  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.seeds = (1,)  # type: ignore[misc]


def test_dtos_carry_the_seed():  # AC-08, AC-11
    result = missing()
    assert result.seeds == SEEDS
    assert result.records[0].seed == 42
    assert [f.name for f in dataclasses.fields(RoundRecord)][:5] == [
        "case_study", "setting", "strategy", "seed", "round"
    ]
    assert [f.name for f in dataclasses.fields(CaseStudyResult)][-2:] == ["seeds", "records"]


def test_write_csv_format(tmp_path: Path):  # AC-08, T-14
    fed = cell(0.5, 0.25, 0.125)
    result = make_result(
        {("baseline", "fedavg"): fed, ("baseline", "modality_aware"): cell(0.4, 0.2, 0.1)}
    )
    path = tmp_path / "x.csv"
    write_csv(result, path)
    raw = path.read_bytes()
    assert b"\r" not in raw
    assert raw.endswith(b"\n")
    lines = raw.decode().split("\n")[:-1]
    assert lines[0] == ",".join(CSV_COLUMNS)
    assert len(lines) == 1 + 2 * len(SEEDS) * ROUNDS
    # first record: seed 42 has offset -0.02 -> both 0.48, round 1 = 0.48 / 30
    assert lines[1] == "missing_modalities,baseline,fedavg,42,1,0.016000,0.007667,0.003500,1.966667"
    assert lines[ROUNDS] == "missing_modalities,baseline,fedavg,42,30,0.480000,0.230000,0.105000,1.000000"
    assert lines[ROUNDS + 1].split(",")[2:5] == ["fedavg", "43", "1"]
    assert lines[5 * ROUNDS + 1].split(",")[2:5] == ["modality_aware", "42", "1"]


def test_write_csv_seed_and_round_are_integers(tmp_path: Path):  # T-14
    path = tmp_path / "x.csv"
    write_csv(missing(), path)
    for line in path.read_text().split("\n")[1:-1]:
        cells = line.split(",")
        assert cells[3].isdigit() and cells[4].isdigit()
        assert all(len(c.split(".")[1]) == 6 for c in cells[5:])


def test_write_csv_keeps_records_order(tmp_path: Path):  # T-14
    result = sweep(0.9, 0.7, 0.9, 0.7)
    path = tmp_path / "x.csv"
    write_csv(result, path)
    rows = [line.split(",") for line in path.read_text().split("\n")[1:-1]]
    assert [(r[1], r[2], int(r[3]), int(r[4])) for r in rows] == [
        (rec.setting, rec.strategy, rec.seed, rec.round) for rec in result.records
    ]


def test_write_csv_twice_is_byte_identical(tmp_path: Path):  # AC-02, T-14
    result = sweep(0.9, 0.7, 0.9, 0.7)
    write_csv(result, tmp_path / "a.csv")
    write_csv(result, tmp_path / "b.csv")
    assert (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()


def test_csv_has_rounds_1_to_30_per_setting_strategy_and_seed(tmp_path: Path):  # AC-08, T-28
    result = sweep(0.9, 0.7, 0.9, 0.7)
    path = tmp_path / "x.csv"
    write_csv(result, path)
    rows = [line.split(",") for line in path.read_text().split("\n")[1:-1]]
    assert len(rows) == 2 * 2 * len(SEEDS) * ROUNDS
    for setting in result.settings:
        for strategy in STRATEGIES:
            for seed in SEEDS:
                rounds = [
                    int(r[4]) for r in rows
                    if (r[1], r[2], int(r[3])) == (setting, strategy, seed)
                ]
                assert rounds == list(range(1, 31))


def test_final_records_are_last_round_one_per_setting_strategy_seed():  # T-18, AC-08
    result = sweep(0.9, 0.7, 0.8, 0.6)
    finals = final_records(result)
    assert [(r.setting, r.strategy, r.seed, r.round) for r in finals] == [
        (setting, strategy, seed, 30)
        for setting in ("IID", "extreme")
        for strategy in STRATEGIES
        for seed in SEEDS
    ]
    assert finals[0].acc_both == pytest.approx(0.9 - 0.02)


def test_final_records_follow_the_seeds_order_not_the_records_order():
    result = sweep(0.9, 0.7, 0.8, 0.6)
    shuffled = dataclasses.replace(result, records=tuple(reversed(result.records)))
    assert [(r.setting, r.strategy, r.seed) for r in final_records(shuffled)] == [
        (r.setting, r.strategy, r.seed) for r in final_records(result)
    ]


def test_final_records_reject_missing_strategy():  # AC-03
    result = missing()
    only_fed = dataclasses.replace(
        result, records=tuple(r for r in result.records if r.strategy == "fedavg")
    )
    with pytest.raises(ValueError, match="modality_aware"):
        final_records(only_fed)


def test_final_records_reject_a_missing_seed():  # T-32
    result = missing()
    without_46 = dataclasses.replace(
        result, records=tuple(r for r in result.records if not (r.seed == 46 and r.strategy == "fedavg"))
    )
    with pytest.raises(ValueError, match="seed 46"):
        final_records(without_46)


def test_final_records_reject_a_missing_round():  # T-32
    result = missing()
    holey = dataclasses.replace(
        result,
        records=tuple(
            r for r in result.records
            if not (r.seed == 44 and r.strategy == "modality_aware" and r.round == 17)
        ),
    )
    with pytest.raises(ValueError, match="round"):
        final_records(holey)


def test_final_records_reject_empty_unknown_setting_and_stray_seed():
    result = missing()
    with pytest.raises(ValueError, match="no records"):
        final_records(dataclasses.replace(result, records=()))
    with pytest.raises(ValueError, match="baseline"):
        final_records(dataclasses.replace(result, settings=("other",)))
    with pytest.raises(ValueError, match="seed"):
        final_records(dataclasses.replace(result, seeds=SEEDS[:4]))
    with pytest.raises(ValueError, match="seeds"):
        final_records(dataclasses.replace(result, seeds=()))


# --- seed statistics (T-32) --------------------------------------------------

SD = statistics.stdev(OFFSETS)  # 0.015811...: sample std (n - 1) of the per-seed spread


def test_final_stats_one_per_setting_and_strategy_fedavg_first():  # T-32, T-18
    stats = final_stats(sweep(0.9, 0.7, 0.8, 0.6))
    assert all(isinstance(s, FinalStats) for s in stats)
    assert [(s.setting, s.strategy, s.n_seeds) for s in stats] == [
        ("IID", "fedavg", 5), ("IID", "modality_aware", 5),
        ("extreme", "fedavg", 5), ("extreme", "modality_aware", 5),
    ]


def test_final_stats_mean_and_sample_std_over_the_seeds_at_round_30():  # T-32, AC-07
    stats = final_stats(missing(fed=(0.857, 0.652, 0.677)))
    fed = stats[0]
    assert fed.acc_both_mean == pytest.approx(0.857)
    assert fed.acc_only_a_mean == pytest.approx(0.652)
    assert fed.acc_only_b_mean == pytest.approx(0.677)
    assert fed.acc_both_std == pytest.approx(SD)  # n - 1, not n
    assert fed.acc_both_std != pytest.approx(math.sqrt(sum(o * o for o in OFFSETS) / 5))
    assert fed.acc_only_a_std == pytest.approx(SD)
    assert fed.acc_only_b_std == pytest.approx(SD)


def test_final_stats_use_the_last_round_not_an_earlier_one():  # T-32
    stats = final_stats(missing(fed=(0.9, 0.6, 0.6)))
    assert stats[0].acc_both_mean == pytest.approx(0.9)  # round 1 would be 0.03


def test_final_stats_std_is_zero_for_one_seed():  # T-32
    one = make_result(
        {("baseline", "fedavg"): cell(0.8, seeds=(42,), offsets=(0.0,)),
         ("baseline", "modality_aware"): cell(0.7, seeds=(42,), offsets=(0.0,))},
        seeds=(42,),
    )
    stats = final_stats(one)
    assert [s.n_seeds for s in stats] == [1, 1]
    assert stats[0].acc_both_mean == pytest.approx(0.8) and stats[0].acc_both_std == 0.0


def test_final_stats_use_unrounded_floats():  # T-32
    base = cell(0.5)
    jitter = {s: (t[0] + 1e-7 * i, t[1], t[2]) for i, (s, t) in enumerate(base.items())}
    stats = final_stats(make_result({("baseline", "fedavg"): jitter, ("baseline", "modality_aware"): base}))
    expected = statistics.fmean(t[0] for t in jitter.values())
    assert stats[0].acc_both_mean == expected


def test_final_stats_reject_a_missing_seed_and_round():  # T-32
    result = missing()
    no_seed = dataclasses.replace(result, records=tuple(r for r in result.records if r.seed != 43))
    with pytest.raises(ValueError, match="seed 43"):
        final_stats(no_seed)
    truncated = dataclasses.replace(
        result, records=tuple(r for r in result.records if not (r.seed == 42 and r.round == 30))
    )
    with pytest.raises(ValueError, match="round 30"):
        final_stats(truncated)


# --- paired gap (T-33) -------------------------------------------------------


def paired(d_both: float, jitter=(0.0,) * 5, seeds=SEEDS) -> CaseStudyResult:
    base = cell(0.8, offsets=OFFSETS, seeds=SEEDS)
    return make_result(
        {("baseline", "fedavg"): base,
         ("baseline", "modality_aware"): shifted(base, d_both, 0.0, 0.0, jitter)},
        seeds=seeds,
    )


def test_paired_gap_mean_se_and_leader():  # T-33
    jitter = (0.002, -0.002, 0.001, -0.001, 0.0)
    gap = paired_gap(paired(0.02, jitter), "baseline", "acc_both")
    assert isinstance(gap, PairedGap)
    assert (gap.setting, gap.metric) == ("baseline", "acc_both")
    d = [0.02 + j for j in jitter]
    assert gap.mean_gap == pytest.approx(statistics.fmean(d))
    assert gap.se == pytest.approx(statistics.stdev(d) / math.sqrt(5))
    assert gap.leader == "modality_aware"  # 0.02 vs 2 * 0.0012


def test_paired_gap_leader_is_fedavg_for_a_negative_gap():  # T-33
    gap = paired_gap(paired(-0.02, (0.002, -0.002, 0.001, -0.001, 0.0)), "baseline", "acc_both")
    assert gap.mean_gap == pytest.approx(-0.02) and gap.leader == "fedavg"


def test_paired_gap_is_paired_by_seed_not_by_mean():  # T-33
    # Per-seed gaps swing both ways around +0.004: mean_gap 0.004, se ~0.0079 -> about the same,
    # although the strategy means differ and an unpaired spread (std 0.016) would say the same.
    gap = paired_gap(paired(0.004, (0.012, -0.012, 0.010, -0.010, 0.0)), "baseline", "acc_both")
    assert gap.mean_gap == pytest.approx(0.004)
    assert gap.se == pytest.approx(statistics.stdev([0.016, -0.008, 0.014, -0.006, 0.004]) / math.sqrt(5))
    assert gap.leader is None
    # Tight pairing on the very same mean gap makes it ahead: the SE, not the gap, decides.
    assert paired_gap(paired(0.004, (0.0004, -0.0004, 0.0002, -0.0002, 0.0)), "baseline", "acc_both").leader == "modality_aware"


def test_paired_gap_inside_two_se_is_about_the_same():  # T-33
    # per-seed gaps 0.03, -0.01, 0.03, -0.01, 0.01: mean 0.010, se 0.0089, 2 x se 0.0179 > mean
    gap = paired_gap(paired(0.010, (0.020, -0.020, 0.020, -0.020, 0.0)), "baseline", "acc_both")
    assert gap.mean_gap == pytest.approx(0.010) and gap.se == pytest.approx(0.02 / math.sqrt(5))
    assert gap.leader is None
    assert paired_gap(paired(0.0), "baseline", "acc_both").leader is None  # gap 0, se 0


def test_paired_gap_boundary_two_se_exactly_is_about_the_same():  # T-33
    # two seeds, gaps 0.03 and 0.01: mean 0.02, stdev sqrt(2) x 0.01, se 0.01, so |mean| == 2 x se
    seeds = (42, 43)
    base = {42: (0.8, 0.6, 0.6), 43: (0.8, 0.6, 0.6)}
    mod = {42: (0.83, 0.6, 0.6), 43: (0.81, 0.6, 0.6)}
    result = make_result({("baseline", "fedavg"): base, ("baseline", "modality_aware"): mod}, seeds=seeds)
    gap = paired_gap(result, "baseline", "acc_both")
    assert gap.mean_gap == pytest.approx(0.02) and gap.se == pytest.approx(0.01)
    assert gap.leader is None


def test_paired_gap_with_one_seed_has_no_leader():  # T-33
    one = make_result(
        {("baseline", "fedavg"): cell(0.8, seeds=(42,), offsets=(0.0,)),
         ("baseline", "modality_aware"): cell(0.9, seeds=(42,), offsets=(0.0,))},
        seeds=(42,),
    )
    gap = paired_gap(one, "baseline", "acc_both")
    assert gap.mean_gap == pytest.approx(0.1) and gap.se == 0.0 and gap.leader is None


def test_paired_gap_covers_each_metric_and_rejects_unknown():  # T-33
    result = missing(fed=(0.8, 0.600, 0.650), mod=(0.8, 0.620, 0.620))
    assert paired_gap(result, "baseline", "acc_both").mean_gap == pytest.approx(0.0)
    assert paired_gap(result, "baseline", "acc_only_a").mean_gap == pytest.approx(0.02)
    assert paired_gap(result, "baseline", "acc_only_b").mean_gap == pytest.approx(-0.03)
    assert paired_gap(result, "baseline", "acc_only_a").leader == "modality_aware"
    assert paired_gap(result, "baseline", "acc_only_b").leader == "fedavg"
    with pytest.raises(ValueError, match="metric"):
        paired_gap(result, "baseline", "train_loss")
    with pytest.raises(ValueError, match="setting"):
        paired_gap(result, "nowhere", "acc_both")


def test_paired_gap_uses_round_30_and_reject_missing_seed():  # T-33, T-32
    result = paired(0.02, (0.002, -0.002, 0.001, -0.001, 0.0))
    assert paired_gap(result, "baseline", "acc_both").mean_gap == pytest.approx(0.02)  # not 0.02/30
    holey = dataclasses.replace(result, records=tuple(r for r in result.records if r.seed != 45))
    with pytest.raises(ValueError, match="seed 45"):
        paired_gap(holey, "baseline", "acc_both")
