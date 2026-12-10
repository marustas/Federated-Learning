from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib
import pytest

from mmfl.plots import build_figure, plot_case_study
from mmfl.results import CaseStudyResult, RoundRecord

STRATEGIES = ("fedavg", "modality_aware")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def make_result(settings: tuple[str, ...], plot_kind: str, key: str = "k") -> CaseStudyResult:
    records = []
    for i, setting in enumerate(settings):
        for j, strategy in enumerate(STRATEGIES):
            for r in range(1, 31):
                base = 0.9 - 0.1 * i - 0.02 * j
                records.append(
                    RoundRecord(key, setting, strategy, r, base * r / 30,
                                (base - 0.2) * r / 30, (base - 0.15) * r / 30, 2.0 - r / 30)
                )
    return CaseStudyResult(key, "Some title", "- setup", settings, plot_kind, tuple(records))


@pytest.fixture
def per_round() -> CaseStudyResult:
    return make_result(("baseline",), "per_round", "missing_modalities")


@pytest.fixture
def sweep() -> CaseStudyResult:
    return make_result(("IID", "mild", "strong", "extreme"), "sweep", "non_iid_labels")


def lines_of(result: CaseStudyResult):
    fig = build_figure(result)
    return fig, fig.axes[0], fig.axes[0].get_lines()


def test_plot_writes_a_png(tmp_path: Path, per_round, sweep):  # AC-07, AC-01
    for result in (per_round, sweep):
        path = tmp_path / f"{result.key}.png"
        plot_case_study(result, path)
        assert path.read_bytes().startswith(PNG_MAGIC)


def test_agg_backend_is_used():  # T-16
    assert matplotlib.get_backend().lower() == "agg"


def test_agg_backend_is_set_before_pyplot_import():  # T-16
    code = (
        "import matplotlib, sys\n"
        "import mmfl.plots\n"
        "assert matplotlib.get_backend().lower() == 'agg', matplotlib.get_backend()\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env={"MPLBACKEND": "pdf", "PATH": ""})


def test_per_round_plot_has_six_lines_over_rounds_1_to_30(per_round):  # T-16, AC-07
    _, ax, lines = lines_of(per_round)
    assert len(lines) == 6
    for line in lines:
        assert list(line.get_xdata()) == list(range(1, 31))
    assert ax.get_xlabel() and ax.get_ylabel()
    assert ax.get_legend() is not None


def test_sweep_plot_has_six_lines_over_categorical_settings(sweep):  # T-16, AC-07
    _, ax, lines = lines_of(sweep)
    assert len(lines) == 6
    for line in lines:
        assert len(line.get_xdata()) == 4
    assert [t.get_text() for t in ax.get_xticklabels()] == ["IID", "mild", "strong", "extreme"]
    assert ax.get_xlabel() and ax.get_ylabel()


def test_sweep_plots_round_30_values(sweep):  # T-16
    _, _, lines = lines_of(sweep)
    both_fed = next(l for l in lines if l.get_label() == "Both inputs, FedAvg")
    assert list(both_fed.get_ydata()) == pytest.approx([0.9, 0.8, 0.7, 0.6])


def test_colour_is_input_type_and_linestyle_is_strategy(per_round):  # T-16
    _, _, lines = lines_of(per_round)
    by_label = {l.get_label(): l for l in lines}
    assert set(by_label) == {
        f"{inp}, {strat}"
        for inp in ("Both inputs", "Only A", "Only B")
        for strat in ("FedAvg", "Modality-aware")
    }
    for inp in ("Both inputs", "Only A", "Only B"):
        assert by_label[f"{inp}, FedAvg"].get_color() == by_label[f"{inp}, Modality-aware"].get_color()
        assert by_label[f"{inp}, FedAvg"].get_linestyle() == "-"
        assert by_label[f"{inp}, Modality-aware"].get_linestyle() == "--"
    colours = {by_label[f"{inp}, FedAvg"].get_color() for inp in ("Both inputs", "Only A", "Only B")}
    assert len(colours) == 3


def test_plot_is_byte_stable_with_no_software_metadata(tmp_path: Path, sweep):  # T-14, T-16
    plot_case_study(sweep, tmp_path / "a.png")
    plot_case_study(sweep, tmp_path / "b.png")
    raw = (tmp_path / "a.png").read_bytes()
    assert raw == (tmp_path / "b.png").read_bytes()
    assert b"Software" not in raw
    assert b"matplotlib" not in raw.lower()


def test_plot_closes_its_figure(tmp_path: Path, per_round):
    import matplotlib.pyplot as plt

    before = len(plt.get_fignums())
    plot_case_study(per_round, tmp_path / "a.png")
    assert len(plt.get_fignums()) == before


def test_plot_rejects_bad_plot_kind_and_multi_setting_per_round(sweep):
    with pytest.raises(ValueError, match="plot_kind"):
        build_figure(CaseStudyResult("k", "t", "s", sweep.settings, "bar", sweep.records))
    with pytest.raises(ValueError, match="per_round"):
        build_figure(CaseStudyResult("k", "t", "s", sweep.settings, "per_round", sweep.records))
