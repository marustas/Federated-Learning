from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from mmfl.results import (
    CSV_COLUMNS,
    CaseStudyResult,
    RoundRecord,
    final_records,
    write_csv,
    write_finding,
)

ROUNDS = 30
STRATEGIES = ("fedavg", "modality_aware")


def make_result(
    finals: dict[tuple[str, str], tuple[float, float, float]],
    settings: tuple[str, ...] = ("baseline",),
    plot_kind: str = "per_round",
    key: str = "missing_modalities",
    title: str = "Missing modalities",
) -> CaseStudyResult:
    """Hand-made result: accuracy climbs linearly to the given round-30 values."""
    records = []
    for setting in settings:
        for strategy in STRATEGIES:
            both, only_a, only_b = finals[(setting, strategy)]
            for r in range(1, ROUNDS + 1):
                frac = r / ROUNDS
                records.append(
                    RoundRecord(
                        case_study=key,
                        setting=setting,
                        strategy=strategy,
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
        records=tuple(records),
    )


def missing(fed=(0.857, 0.652, 0.677), mod=(0.850, 0.640, 0.670)) -> CaseStudyResult:
    return make_result({("baseline", "fedavg"): fed, ("baseline", "modality_aware"): mod})


def sweep(first_fed, last_fed, first_mod, last_mod, a=(0.6, 0.6), b=(0.6, 0.6)) -> CaseStudyResult:
    """Two-setting sweep; a/b are (fedavg, modality_aware) only-A / only-B at the last setting."""
    settings = ("IID", "extreme")
    finals = {
        ("IID", "fedavg"): (first_fed, 0.6, 0.6),
        ("IID", "modality_aware"): (first_mod, 0.6, 0.6),
        ("extreme", "fedavg"): (last_fed, a[0], b[0]),
        ("extreme", "modality_aware"): (last_mod, a[1], b[1]),
    }
    return make_result(finals, settings, "sweep", "non_iid_labels", "Non-IID labels")


def test_csv_columns_are_the_contract():  # AC-08
    assert CSV_COLUMNS == (
        "case_study", "setting", "strategy", "round",
        "acc_both", "acc_only_a", "acc_only_b", "train_loss",
    )


def test_dtos_are_frozen():
    rec = missing().records[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        rec.round = 2  # type: ignore[misc]


def test_write_csv_format(tmp_path: Path):  # AC-08, T-14
    result = make_result(
        {("baseline", "fedavg"): (0.5, 0.25, 0.125), ("baseline", "modality_aware"): (0.4, 0.2, 0.1)}
    )
    path = tmp_path / "x.csv"
    write_csv(result, path)
    raw = path.read_bytes()
    assert b"\r" not in raw
    assert raw.endswith(b"\n")
    lines = raw.decode().split("\n")[:-1]
    assert lines[0] == ",".join(CSV_COLUMNS)
    assert len(lines) == 1 + 2 * ROUNDS
    assert lines[1] == "missing_modalities,baseline,fedavg,1,0.016667,0.008333,0.004167,1.966667"
    assert lines[ROUNDS] == "missing_modalities,baseline,fedavg,30,0.500000,0.250000,0.125000,1.000000"
    assert lines[ROUNDS + 1].split(",")[2] == "modality_aware"


def test_write_csv_keeps_records_order(tmp_path: Path):  # T-14
    result = sweep(0.9, 0.7, 0.9, 0.7)
    path = tmp_path / "x.csv"
    write_csv(result, path)
    rows = [line.split(",") for line in path.read_text().split("\n")[1:-1]]
    assert [(r[1], r[2], int(r[3])) for r in rows] == [
        (rec.setting, rec.strategy, rec.round) for rec in result.records
    ]


def test_write_csv_twice_is_byte_identical(tmp_path: Path):  # AC-02, T-14
    result = sweep(0.9, 0.7, 0.9, 0.7)
    write_csv(result, tmp_path / "a.csv")
    write_csv(result, tmp_path / "b.csv")
    assert (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()


def test_csv_rounds_run_1_to_30_without_round_0(tmp_path: Path):  # AC-08, T-28
    path = tmp_path / "x.csv"
    write_csv(missing(), path)
    rows = [line.split(",") for line in path.read_text().split("\n")[1:-1]]
    fed = [int(r[3]) for r in rows if r[2] == "fedavg"]
    assert fed == list(range(1, 31))


def test_final_records_are_last_round_ordered_by_setting_then_strategy():  # T-18
    result = sweep(0.9, 0.7, 0.8, 0.6)
    finals = final_records(result)
    assert [(r.setting, r.strategy, r.round) for r in finals] == [
        ("IID", "fedavg", 30), ("IID", "modality_aware", 30),
        ("extreme", "fedavg", 30), ("extreme", "modality_aware", 30),
    ]
    assert finals[0].acc_both == pytest.approx(0.9)


def test_final_records_orders_records_given_out_of_order():
    result = sweep(0.9, 0.7, 0.8, 0.6)
    shuffled = dataclasses.replace(result, records=tuple(reversed(result.records)))
    assert [(r.setting, r.strategy) for r in final_records(shuffled)] == [
        ("IID", "fedavg"), ("IID", "modality_aware"),
        ("extreme", "fedavg"), ("extreme", "modality_aware"),
    ]


def test_final_records_rejects_missing_strategy():  # AC-03
    result = missing()
    only_fed = dataclasses.replace(
        result, records=tuple(r for r in result.records if r.strategy == "fedavg")
    )
    with pytest.raises(ValueError, match="modality_aware"):
        final_records(only_fed)


def test_final_records_rejects_empty_and_unknown_setting():
    result = missing()
    with pytest.raises(ValueError, match="no records"):
        final_records(dataclasses.replace(result, records=()))
    bad = dataclasses.replace(result, settings=("other",))
    with pytest.raises(ValueError, match="baseline"):
        final_records(bad)


# --- write_finding (T-19) ---------------------------------------------------


def sentences(text: str) -> list[str]:
    return [s for s in text.replace("\n", " ").split(". ") if s]


def test_finding_missing_modalities_names_numbers_and_is_2_to_3_sentences():  # AC-07
    text = write_finding(missing())
    assert 2 <= len(sentences(text)) <= 3
    for number in ("0.857", "0.677", "0.850", "0.670"):
        assert number in text
    assert "0.180 above" in text  # 0.857 - 0.677


def test_finding_missing_modalities_when_fused_is_not_better():  # honest wording
    text = write_finding(missing(fed=(0.60, 0.70, 0.65), mod=(0.700, 0.70, 0.65)))
    assert "0.100 below" in text  # FedAvg: 0.60 fused vs 0.70 best single
    assert "about level with" in text  # Modality-aware: 0.700 vs 0.70
    assert "0.857" not in text

def test_finding_missing_modalities_level_with_best_single():
    text = write_finding(missing(fed=(0.700, 0.70, 0.65), mod=(0.700, 0.70, 0.65)))
    assert "about level with" in text


def test_finding_fedavg_ahead():
    text = write_finding(missing(fed=(0.800, 0.6, 0.6), mod=(0.780, 0.6, 0.6)))
    assert "FedAvg is ahead of Modality-aware on acc both (0.800 vs 0.780)" in text


def test_finding_modality_aware_ahead():
    text = write_finding(missing(fed=(0.780, 0.6, 0.6), mod=(0.800, 0.6, 0.6)))
    assert "Modality-aware is ahead of FedAvg on acc both (0.800 vs 0.780)" in text


def test_finding_near_tie_claims_no_winner():  # OQ-6
    text = write_finding(missing(fed=(0.790, 0.6, 0.6), mod=(0.795, 0.6, 0.6)))
    assert "about the same" in text
    assert "ahead" not in text


def test_finding_gap_of_exactly_one_point_is_not_a_tie():
    text = write_finding(missing(fed=(0.800, 0.6, 0.6), mod=(0.790, 0.6, 0.6)))
    assert "about the same" not in text
    assert "FedAvg is ahead of Modality-aware on acc both" in text


def test_finding_single_modality_clause_only_when_it_differs_by_a_point():  # T-19 (3)
    quiet = write_finding(missing(fed=(0.8, 0.600, 0.600), mod=(0.8, 0.605, 0.595)))
    assert len(sentences(quiet)) == 2
    loud = write_finding(missing(fed=(0.8, 0.600, 0.600), mod=(0.8, 0.620, 0.600)))
    assert len(sentences(loud)) == 3
    assert "Modality-aware is ahead on only A (0.620 vs 0.600)" in loud
    assert "only B" not in loud


def test_finding_single_modality_clause_names_both_when_both_differ():
    text = write_finding(missing(fed=(0.8, 0.600, 0.650), mod=(0.8, 0.620, 0.620)))
    assert "Modality-aware is ahead on only A (0.620 vs 0.600)" in text
    assert "FedAvg is ahead on only B (0.650 vs 0.620)" in text
    assert len(sentences(text)) == 3


def test_finding_sweep_reports_change_per_strategy_and_compares_last_setting():
    text = write_finding(sweep(0.900, 0.700, 0.880, 0.720))
    assert 2 <= len(sentences(text)) <= 3
    assert "From the IID to the extreme setting" in text
    assert "acc both falls for FedAvg (0.900 to 0.700)" in text
    assert "falls for Modality-aware (0.880 to 0.720)" in text
    assert "At the extreme setting, Modality-aware is ahead of FedAvg on acc both (0.720 vs 0.700)" in text


def test_finding_sweep_rise_and_flat():
    text = write_finding(sweep(0.700, 0.800, 0.700, 0.705))
    assert "rises for FedAvg (0.700 to 0.800)" in text
    assert "stays about the same for Modality-aware (0.700 to 0.705)" in text


def test_finding_sweep_uses_last_setting_for_single_modality_clause():
    text = write_finding(sweep(0.9, 0.7, 0.9, 0.7, a=(0.608, 0.593)))
    assert "At the extreme setting, FedAvg is ahead on only A (0.608 vs 0.593)" in text


def test_finding_sweep_needs_two_settings():
    one = make_result(
        {("x", "fedavg"): (0.5, 0.5, 0.5), ("x", "modality_aware"): (0.5, 0.5, 0.5)},
        settings=("x",), plot_kind="sweep",
    )
    with pytest.raises(ValueError, match="sweep"):
        write_finding(one)


def test_finding_is_deterministic():
    assert write_finding(missing()) == write_finding(missing())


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
