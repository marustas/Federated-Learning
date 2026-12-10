from __future__ import annotations

import csv
import dataclasses
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from mmfl.report import render_report, write_outputs
from mmfl.results import CSV_COLUMNS, CaseStudyResult, RoundRecord

STRATEGIES = ("fedavg", "modality_aware")
CFG = SimpleNamespace(rounds=30, local_steps=5, learning_rate=0.1)
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def make_result(key: str, title: str, settings: tuple[str, ...], plot_kind: str, setup: str) -> CaseStudyResult:
    records = []
    for i, setting in enumerate(settings):
        for j, strategy in enumerate(STRATEGIES):
            for r in range(1, 31):
                base = 0.85 - 0.05 * i - 0.01 * j
                records.append(
                    RoundRecord(key, setting, strategy, r, base * r / 30, (base - 0.2) * r / 30,
                                (base - 0.18) * r / 30, 2.0 - r / 30)
                )
    return CaseStudyResult(key, title, setup, settings, plot_kind, tuple(records))


@pytest.fixture
def results() -> list[CaseStudyResult]:
    return [
        make_result("missing_modalities", "Missing modalities", ("baseline",), "per_round",
                    "- 10 clients: 4 hold both modalities, 3 only A, 3 only B"),
        make_result("non_iid_labels", "Non-IID labels", ("IID", "mild", "strong", "extreme"), "sweep",
                    "- Dirichlet alpha: IID 100, mild 1.0, strong 0.3, extreme 0.1"),
        make_result("noisy_modality", "Noisy modality", ("0%", "25%", "50%", "75%"), "sweep",
                    "- Noise std on modality B: 3x its signal std"),
    ]


def sections(report: str) -> list[str]:
    return re.split(r"(?m)^(?=## )", report)[1:]


# --- render_report: layout (T-17, T-18) -------------------------------------


def test_report_header_has_run_parameters_and_definitions(results):  # AC-03, T-17
    report = render_report(results, 42, CFG)
    assert report.startswith("# Multimodal FL case studies\n")
    head = report.split("\n## ")[0]
    for needle in ("Seed: 42", "Rounds: 30", "Local steps per round: 5", "Learning rate: 0.1"):
        assert needle in head
    assert re.search(r"FedAvg: .*zeros.*averaged over all", head)
    assert re.search(r"Modality-aware: .*only over the clients that hold that modality.*sample", head)
    assert "late fusion" in head.lower()
    assert "head" in head.lower() and "logits" in head.lower()


def test_one_section_per_case_study_in_given_order(results):  # AC-07, T-17
    report = render_report(results, 42, CFG)
    titles = re.findall(r"(?m)^## (.*)$", report)
    assert titles == ["1. Missing modalities", "2. Non-IID labels", "3. Noisy modality"]


def test_each_section_has_setup_plot_results_finding_in_order(results):  # AC-07, T-17
    report = render_report(results, 42, CFG)
    for section, result in zip(sections(report), results):
        subs = re.findall(r"(?m)^### (.*)$", section)
        assert subs == ["Setup", "Plot", "Results", "Finding"]
        assert result.setup in section
        assert f"]({result.key}.png)" in section


def test_results_table_columns_rows_and_numbers(results):  # AC-03, AC-05, AC-06, AC-07, T-18
    report = render_report(results, 42, CFG)
    sweep = sections(report)[1]
    table = [l for l in sweep.split("\n") if l.startswith("|")]
    assert table[0] == "| Setting | Strategy | Acc both | Acc only A | Acc only B |"
    assert re.fullmatch(r"\|(?: ?-+ ?\|){5}", table[1])
    rows = [[c.strip() for c in l.strip("|").split("|")] for l in table[2:]]
    assert [(r[0], r[1]) for r in rows] == [
        (s, n) for s in ("IID", "mild", "strong", "extreme") for n in ("FedAvg", "Modality-aware")
    ]
    assert rows[0][2:] == ["0.850", "0.650", "0.670"]  # IID FedAvg: 0.85, 0.85-0.2, 0.85-0.18
    assert rows[1][2:] == ["0.840", "0.640", "0.660"]
    noisy = [l for l in sections(report)[2].split("\n") if l.startswith("| 75%")]
    assert len(noisy) == 2


def test_missing_modalities_table_shows_each_strategy_three_ways(results):  # AC-04
    section = sections(render_report(results, 42, CFG))[0]
    rows = [l for l in section.split("\n") if l.startswith("| baseline")]
    assert len(rows) == 2
    assert rows[0].startswith("| baseline | FedAvg |") and rows[1].startswith("| baseline | Modality-aware |")


def test_finding_is_embedded_and_matches_the_table(results):  # AC-07
    from mmfl.results import write_finding

    report = render_report(results, 42, CFG)
    for section, result in zip(sections(report), results):
        finding = section.split("### Finding\n")[1].strip()
        assert finding == write_finding(result)


def test_report_has_no_volatile_content(results):  # T-14
    report = render_report(results, 42, CFG)
    assert not re.search(r"\d{4}-\d{2}-\d{2}", report)
    assert "/Users" not in report and "tmp" not in report.lower()
    assert "numpy" not in report.lower() and "matplotlib" not in report.lower()
    assert "\r" not in report
    assert report.endswith("\n") and not report.endswith("\n\n")


def test_report_numbers_use_three_decimals(results):  # T-14
    report = render_report(results, 42, CFG)
    for section in sections(report):
        for line in section.split("\n"):
            if line.startswith("| ") and not line.startswith("| Setting") and not line.startswith("| -"):
                for cell in line.strip("|").split("|")[2:]:
                    assert re.fullmatch(r"\d\.\d{3}", cell.strip())


def test_report_is_deterministic(results):  # AC-02
    assert render_report(results, 42, CFG) == render_report(results, 42, CFG)


def test_report_changes_with_seed(results):
    assert "Seed: 7" in render_report(results, 7, CFG)


# --- write_outputs (T-15) ---------------------------------------------------


def test_write_outputs_creates_report_csvs_and_pngs(tmp_path: Path, results):  # AC-01, T-15
    out = tmp_path / "deep" / "nested" / "demo"
    write_outputs(results, out, 42, CFG)
    assert sorted(p.name for p in out.iterdir()) == sorted(
        ["report.md"]
        + [f"{k}.csv" for k in ("missing_modalities", "non_iid_labels", "noisy_modality")]
        + [f"{k}.png" for k in ("missing_modalities", "non_iid_labels", "noisy_modality")]
    )
    assert (out / "report.md").read_text().startswith("# Multimodal FL case studies")
    for r in results:
        assert (out / f"{r.key}.png").read_bytes().startswith(PNG_MAGIC)


def test_csv_per_case_study_has_30_rounds_per_setting_and_strategy(tmp_path: Path, results):  # AC-08
    write_outputs(results, tmp_path, 42, CFG)
    for result in results:
        with open(tmp_path / f"{result.key}.csv", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert tuple(rows[0].keys()) == CSV_COLUMNS
        assert len(rows) == len(result.settings) * 2 * 30
        for setting in result.settings:
            for strategy in STRATEGIES:
                rounds = [int(r["round"]) for r in rows if r["setting"] == setting and r["strategy"] == strategy]
                assert rounds == list(range(1, 31))


def test_write_outputs_twice_into_two_folders_is_byte_identical(tmp_path: Path, results):  # AC-02
    write_outputs(results, tmp_path / "a", 42, CFG)
    write_outputs(results, tmp_path / "b", 42, CFG)
    names = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert names == sorted(p.name for p in (tmp_path / "b").iterdir())
    for name in names:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name


def test_write_outputs_overwrites_existing_files(tmp_path: Path, results):  # T-15
    (tmp_path / "report.md").write_text("stale")
    (tmp_path / "noisy_modality.csv").write_text("stale")
    write_outputs(results, tmp_path, 42, CFG)
    assert (tmp_path / "report.md").read_text().startswith("# Multimodal")
    assert (tmp_path / "noisy_modality.csv").read_text().startswith("case_study,")


def test_write_outputs_report_has_lf_endings(tmp_path: Path, results):  # T-14
    write_outputs(results, tmp_path, 42, CFG)
    assert b"\r" not in (tmp_path / "report.md").read_bytes()


def test_write_outputs_rejects_duplicate_or_unsafe_keys(tmp_path: Path, results):
    with pytest.raises(ValueError, match="duplicate"):
        write_outputs([results[0], results[0]], tmp_path, 42, CFG)
    bad = dataclasses.replace(results[0], key="../evil")
    with pytest.raises(ValueError, match="key"):
        write_outputs([bad], tmp_path, 42, CFG)
    assert not any(tmp_path.iterdir())


def test_write_outputs_rejects_no_results(tmp_path: Path):
    with pytest.raises(ValueError, match="no case studies"):
        write_outputs([], tmp_path, 42, CFG)


def test_write_outputs_reports_unwritable_out_dir(tmp_path: Path, results):  # T-24 support
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(OSError):
        write_outputs(results, blocker / "sub", 42, CFG)
