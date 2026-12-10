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
    write_finding,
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


J = (0.002, -0.002, 0.001, -0.001, 0.0)  # per-seed jitter of the gap (sums to 0)


def pair_cells(fed: Triple, mod: Triple, jitter=J) -> tuple[dict[int, Triple], dict[int, Triple]]:
    """FedAvg cell and a modality-aware cell paired with it: per-seed gap = mean gap + jitter."""
    fed_cell = cell(*fed)
    mod_cell = shifted(fed_cell, mod[0] - fed[0], mod[1] - fed[1], mod[2] - fed[2], jitter)
    return fed_cell, mod_cell


def missing(fed=(0.857, 0.652, 0.677), mod=None, jitter=J) -> CaseStudyResult:
    """Missing modalities; `mod` defaults to FedAvg minus (0.007, 0.012, 0.007)."""
    mod = mod if mod is not None else (fed[0] - 0.007, fed[1] - 0.012, fed[2] - 0.007)
    fed_cell, mod_cell = pair_cells(fed, mod, jitter)
    return make_result({("baseline", "fedavg"): fed_cell, ("baseline", "modality_aware"): mod_cell})


def sweep_of(settings: tuple[str, ...], fed: list[Triple], mod: list[Triple], jitter=J) -> CaseStudyResult:
    """Sweep over `settings`: per setting a FedAvg triple and a paired modality-aware triple."""
    finals = {}
    for setting, f, m in zip(settings, fed, mod):
        finals[(setting, "fedavg")], finals[(setting, "modality_aware")] = pair_cells(f, m, jitter)
    return make_result(finals, settings, "sweep", "non_iid_labels", "Non-IID labels")


def sweep(first_fed, last_fed, first_mod, last_mod, a=(0.6, 0.6), b=(0.6, 0.6)) -> CaseStudyResult:
    """Two-setting sweep; a/b are (fedavg, modality_aware) only-A / only-B at the last setting."""
    return sweep_of(
        ("IID", "extreme"),
        [(first_fed, 0.6, 0.6), (last_fed, a[0], b[0])],
        [(first_mod, 0.6, 0.6), (last_mod, a[1], b[1])],
    )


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


# --- write_finding (T-19, T-33, T-34) ----------------------------------------


def sentences(text: str) -> list[str]:
    return [t for t in text.replace("\n", " ").split(". ") if t]


def std_of(base: float, gap: float = 0.0, jitter=(0.0,) * 5) -> float:
    return statistics.stdev([base + o + gap + j for o, j in zip(OFFSETS, jitter)])


def test_finding_missing_modalities_is_2_to_3_sentences_with_the_numbers():  # AC-07
    text = write_finding(missing())
    assert 2 <= len(sentences(text)) <= 3
    for number in ("0.857", "0.677", "0.850", "0.670"):
        assert number in text
    assert "0.180 above" in text  # FedAvg: 0.857 fused vs 0.677 best single
    assert "0.180 above" in text and "over 5 seeds" in text


def test_finding_names_the_largest_gap_setting_with_std_gap_and_two_se():  # AC-07, T-34
    text = write_finding(missing())
    fed_std, mod_std = std_of(0.857), std_of(0.850, jitter=J)
    se2 = 2 * statistics.stdev([-0.007 + j for j in J]) / math.sqrt(5)
    assert (
        "The largest strategy gap on acc both is at the baseline setting: "
        f"FedAvg is ahead of Modality-aware (0.857 ± {fed_std:.3f} vs 0.850 ± {mod_std:.3f}; "
        f"mean paired gap 0.007 > 2 × SE {se2:.3f} over 5 seeds)"
    ) in text


def test_finding_modality_aware_ahead_names_it_first():  # T-33
    text = write_finding(missing(fed=(0.780, 0.6, 0.6), mod=(0.800, 0.6, 0.6)))
    assert "Modality-aware is ahead of FedAvg (0.800 ± " in text
    assert "FedAvg is ahead" not in text


def test_finding_about_the_same_when_the_gap_does_not_hold_across_seeds():  # OQ-6, T-33
    # mean gap +0.005 but per-seed gaps swing by +-0.02: not more than 2 x SE
    text = write_finding(missing(fed=(0.790, 0.6, 0.6), mod=(0.795, 0.6, 0.6), jitter=(0.02, -0.02, 0.02, -0.02, 0.0)))
    assert "FedAvg and Modality-aware are about the same (0.790 ± " in text
    assert "mean paired gap 0.005 <= 2 × SE " in text
    assert "ahead" not in text


def test_finding_a_one_point_gap_is_ahead_when_it_holds_across_seeds():  # T-33
    text = write_finding(missing(fed=(0.800, 0.6, 0.6), mod=(0.790, 0.6, 0.6)))
    assert "FedAvg is ahead of Modality-aware (0.800 ± " in text
    assert "about the same" not in text


def test_finding_a_sub_threshold_gap_can_still_be_ahead_across_seeds():  # T-19: 0.01 is not used
    text = write_finding(missing(fed=(0.800, 0.6, 0.6), mod=(0.797, 0.6, 0.6), jitter=(0.0004, -0.0004, 0.0002, -0.0002, 0.0)))
    assert "FedAvg is ahead of Modality-aware" in text


def test_finding_missing_modalities_when_fused_is_not_better():  # honest wording
    text = write_finding(missing(fed=(0.60, 0.70, 0.65), mod=(0.700, 0.70, 0.65)))
    assert "0.100 below" in text  # FedAvg: 0.60 fused vs 0.70 best single
    assert "about level with" in text  # Modality-aware: 0.700 vs 0.70
    assert "0.857" not in text


def test_finding_level_with_best_single_uses_the_one_point_threshold():
    text = write_finding(missing(fed=(0.705, 0.70, 0.65), mod=(0.705, 0.70, 0.65)))
    assert text.count("about level with") == 2
    below = write_finding(missing(fed=(0.690, 0.70, 0.65), mod=(0.690, 0.70, 0.65)))
    assert "0.010 below" in below and "about level with" not in below


def test_finding_single_modality_clause_only_for_a_metric_with_a_leader():  # T-19 (3)
    quiet = write_finding(missing(fed=(0.8, 0.600, 0.600), mod=(0.8, 0.605, 0.595), jitter=(0.02, -0.02, 0.02, -0.02, 0.0)))
    assert len(sentences(quiet)) == 2
    loud = write_finding(missing(fed=(0.8, 0.600, 0.600), mod=(0.8, 0.620, 0.600)))
    assert len(sentences(loud)) == 3
    assert "At the baseline setting, Modality-aware is ahead on only A (0.620 ± " in loud
    assert "only B" not in loud


def test_finding_single_modality_clauses_name_both_when_both_have_a_leader():
    text = write_finding(missing(fed=(0.8, 0.600, 0.650), mod=(0.8, 0.620, 0.620)))
    assert "Modality-aware is ahead on only A (0.620 ± " in text
    assert "FedAvg is ahead on only B (0.650 ± " in text
    assert "mean paired gap 0.020 > 2 × SE" in text and "mean paired gap 0.030 > 2 × SE" in text
    assert len(sentences(text)) == 3


def test_finding_sweep_reports_change_per_strategy():  # T-19 (1)
    text = write_finding(sweep(0.900, 0.700, 0.880, 0.720))
    assert 2 <= len(sentences(text)) <= 3
    assert "From the IID to the extreme setting, mean acc both falls for FedAvg (0.900 to 0.700)" in text
    assert "falls for Modality-aware (0.880 to 0.720)" in text


def test_finding_sweep_rise_and_flat():
    text = write_finding(sweep(0.700, 0.800, 0.700, 0.705))
    assert "rises for FedAvg (0.700 to 0.800)" in text
    assert "stays about the same for Modality-aware (0.700 to 0.705)" in text


SETTINGS4 = ("IID", "mild", "strong", "extreme")


def test_finding_sweep_names_the_lowest_setting_when_it_is_in_the_middle():  # T-19 (1)
    fed = [(0.90, 0.6, 0.6), (0.80, 0.6, 0.6), (0.65, 0.6, 0.6), (0.75, 0.6, 0.6)]
    mod = [(0.90, 0.6, 0.6), (0.82, 0.6, 0.6), (0.70, 0.6, 0.6), (0.60, 0.6, 0.6)]
    text = write_finding(sweep_of(SETTINGS4, fed, mod))
    assert "falls for FedAvg (0.900 to 0.750, lowest 0.650 at the strong setting)" in text
    assert "falls for Modality-aware (0.900 to 0.600)" in text  # lowest is the last: not named
    assert text.count("lowest") == 1


def test_finding_sweep_does_not_name_a_lowest_setting_at_either_end():
    fed = [(0.90, 0.6, 0.6), (0.80, 0.6, 0.6), (0.75, 0.6, 0.6), (0.70, 0.6, 0.6)]
    assert "lowest" not in write_finding(sweep_of(SETTINGS4, fed, fed))


def test_finding_picks_the_setting_with_the_largest_gap_not_the_last():  # T-34
    fed = [(0.90, 0.6, 0.6), (0.80, 0.6, 0.6), (0.70, 0.6, 0.6), (0.60, 0.6, 0.6)]
    mod = [(0.901, 0.6, 0.6), (0.80, 0.6, 0.6), (0.75, 0.6, 0.6), (0.605, 0.6, 0.6)]
    text = write_finding(sweep_of(SETTINGS4, fed, mod))
    assert "The largest strategy gap on acc both is at the strong setting: Modality-aware is ahead of FedAvg" in text
    assert "mean paired gap 0.050 > 2 × SE" in text


def test_finding_largest_gap_is_by_absolute_value():  # T-34
    fed = [(0.90, 0.6, 0.6), (0.80, 0.6, 0.6), (0.70, 0.6, 0.6), (0.60, 0.6, 0.6)]
    mod = [(0.91, 0.6, 0.6), (0.80, 0.6, 0.6), (0.70, 0.6, 0.6), (0.54, 0.6, 0.6)]
    text = write_finding(sweep_of(SETTINGS4, fed, mod))
    assert "at the extreme setting: FedAvg is ahead of Modality-aware" in text


def test_finding_largest_gap_ties_go_to_the_earlier_setting():  # T-34
    fed = [(0.90, 0.6, 0.6), (0.80, 0.6, 0.6)]
    mod = [(0.91, 0.6, 0.6), (0.79, 0.6, 0.6)]  # gaps +0.01 and -0.01
    text = write_finding(sweep_of(("IID", "extreme"), fed, mod))
    assert "gap on acc both is at the IID setting: Modality-aware is ahead" in text


def test_finding_single_modality_sentence_is_only_at_the_largest_gap_setting():  # T-19 (3)
    fed = [(0.90, 0.6, 0.6), (0.70, 0.60, 0.6)]
    far = [(0.90, 0.6, 0.6), (0.62, 0.65, 0.6)]  # largest acc-both gap at extreme; only A also differs
    near = [(0.84, 0.6, 0.6), (0.70, 0.65, 0.6)]  # largest acc-both gap at IID; only A differs at extreme
    at_extreme = write_finding(sweep_of(("IID", "extreme"), fed, far))
    assert "gap on acc both is at the extreme setting" in at_extreme
    assert "At the extreme setting, FedAvg is ahead on only A" not in at_extreme
    assert "At the extreme setting, Modality-aware is ahead on only A (0.650 ± " in at_extreme
    at_iid = write_finding(sweep_of(("IID", "extreme"), fed, near))
    assert "gap on acc both is at the IID setting" in at_iid
    assert "only A" not in at_iid and len(sentences(at_iid)) == 2


def test_finding_never_calls_a_winner_the_seed_pairs_do_not_support():  # OQ-6, T-33
    # Means differ by 0.017 (the old 0.01 rule would call FedAvg ahead) but the pairs disagree.
    text = write_finding(
        missing(fed=(0.777, 0.6, 0.6), mod=(0.760, 0.6, 0.6), jitter=(0.05, -0.05, 0.04, -0.04, 0.0))
    )
    assert "ahead" not in text and "about the same" in text


def test_finding_sweep_needs_two_settings():
    one = make_result(
        {("x", "fedavg"): cell(0.5), ("x", "modality_aware"): cell(0.5)},
        settings=("x",), plot_kind="sweep",
    )
    with pytest.raises(ValueError, match="sweep"):
        write_finding(one)


def test_finding_is_deterministic_and_rejects_unpaired_results():
    assert write_finding(missing()) == write_finding(missing())
    result = missing()
    holey = dataclasses.replace(result, records=tuple(r for r in result.records if r.seed != 44))
    with pytest.raises(ValueError, match="seed 44"):
        write_finding(holey)


def test_results_module_imports_only_the_standard_library():  # architecture DTO note, T-13
    import ast
    import sys

    import mmfl.results as module

    tree = ast.parse(Path(module.__file__).read_text())
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            roots.add(node.module.split(".")[0])
    assert roots <= set(sys.stdlib_module_names), roots
