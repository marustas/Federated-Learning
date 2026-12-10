from __future__ import annotations

import statistics
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest

from mmfl.plots import build_figure, plot_case_study
from mmfl.results import CaseStudyResult, RoundRecord

STRATEGIES = ("fedavg", "modality_aware")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
SEEDS = (42, 43, 44, 45, 46)
OFFSETS = (-0.02, -0.01, 0.0, 0.01, 0.02)  # per-seed spread; sample std = SD
SD = statistics.stdev(OFFSETS)
INPUTS = ("Both inputs", "Only A", "Only B")


def make_result(
    settings: tuple[str, ...],
    plot_kind: str,
    key: str = "k",
    seeds: tuple[int, ...] = SEEDS,
    offsets: tuple[float, ...] = OFFSETS,
) -> CaseStudyResult:
    """Round r of seed s is (base + offset_s) * r / 30 for each input type."""
    records = []
    for i, setting in enumerate(settings):
        for j, strategy in enumerate(STRATEGIES):
            for seed, off in zip(seeds, offsets):
                base = 0.9 - 0.1 * i - 0.02 * j
                for r in range(1, 31):
                    f = r / 30
                    records.append(
                        RoundRecord(key, setting, strategy, seed, r, (base + off) * f,
                                    (base - 0.2 + off) * f, (base - 0.15 + off) * f, 2.0 - f)
                    )
    return CaseStudyResult(key, "Some title", "- setup", settings, plot_kind, seeds, tuple(records))


@pytest.fixture
def per_round() -> CaseStudyResult:
    return make_result(("baseline",), "per_round", "missing_modalities")


@pytest.fixture
def sweep() -> CaseStudyResult:
    return make_result(("IID", "mild", "strong", "extreme"), "sweep", "non_iid_labels")


def by_label(ax) -> dict:
    return {line.get_label(): line for line in ax.get_lines() if not line.get_label().startswith("_")}


def sweep_lines(ax) -> dict:
    """Data line of each error-bar series, by legend label."""
    return {c.get_label(): c.lines[0] for c in ax.containers}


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


# --- per_round: two panels, mean line and +-1 std band per input type (T-35) -------------


def test_per_round_has_one_panel_per_strategy_with_a_shared_y_axis(per_round):  # T-35
    fig = build_figure(per_round)
    left, right = fig.axes
    assert (left.get_title(), right.get_title()) == ("FedAvg", "Modality-aware")
    assert left.get_shared_y_axes().joined(left, right)
    for ax in (left, right):
        assert ax.get_ylim() == (0.0, 1.0)
        assert ax.get_xlabel() and ax.get_legend() is not None
    assert left.get_ylabel()
    assert left.get_position().x0 < right.get_position().x0  # FedAvg left


def test_per_round_lines_are_the_mean_over_seeds_per_round(per_round):  # T-35, T-32
    left, right = build_figure(per_round).axes
    for ax, shift in ((left, 0.0), (right, -0.02)):
        lines = by_label(ax)
        assert set(lines) == set(INPUTS)
        for label, drop in zip(INPUTS, (0.0, 0.2, 0.15)):
            line = lines[label]
            assert list(line.get_xdata()) == list(range(1, 31))
            expected = [(0.9 + shift - drop) * r / 30 for r in range(1, 31)]  # offsets average to 0
            assert list(line.get_ydata()) == pytest.approx(expected)
    # the mean rises over the rounds: the curve is not flat from round 1
    y = by_label(left)["Both inputs"].get_ydata()
    assert y[-1] > y[0] + 0.5


def test_per_round_band_is_plus_minus_one_sample_std_with_alpha_015(per_round):  # T-35
    left, _ = build_figure(per_round).axes
    bands = left.collections
    assert len(bands) == 3
    lines = by_label(left)
    for band, label in zip(bands, INPUTS):
        assert band.get_alpha() == pytest.approx(0.15)
        assert band.get_facecolor()[0][:3] == pytest.approx(matplotlib.colors.to_rgb(lines[label].get_color()))
        vertices = band.get_paths()[0].vertices
        at_30 = vertices[vertices[:, 0] == 30][:, 1]
        mean_30 = lines[label].get_ydata()[-1]
        assert min(at_30) == pytest.approx(mean_30 - SD)  # std at round 30 = SD of the offsets
        assert max(at_30) == pytest.approx(mean_30 + SD)
        at_15 = vertices[vertices[:, 0] == 15][:, 1]
        assert max(at_15) - min(at_15) == pytest.approx(2 * SD * 15 / 30)  # per-round std


def test_per_round_colour_is_input_type_and_linestyle_is_strategy(per_round):  # T-16
    left, right = build_figure(per_round).axes
    for label in INPUTS:
        assert by_label(left)[label].get_color() == by_label(right)[label].get_color()
        assert by_label(left)[label].get_linestyle() == "-"
        assert by_label(right)[label].get_linestyle() == "--"
    assert len({by_label(left)[label].get_color() for label in INPUTS}) == 3


def test_title_states_mean_std_and_the_number_of_seeds(per_round, sweep):  # T-35, AC-11
    assert "mean ± std over 5 seeds" in build_figure(per_round).get_suptitle()
    assert "mean ± std over 5 seeds" in build_figure(sweep).axes[0].get_title()
    three = make_result(("baseline",), "per_round", seeds=SEEDS[:3], offsets=OFFSETS[:3])
    assert "mean ± std over 3 seeds" in build_figure(three).get_suptitle()


# --- sweep: one panel, round-30 mean with +-1 std error bars (T-35) ----------------------


def test_sweep_is_one_panel_with_categorical_settings(sweep):  # T-16, AC-07
    fig = build_figure(sweep)
    assert len(fig.axes) == 1
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["IID", "mild", "strong", "extreme"]
    assert ax.get_ylim() == (0.0, 1.0)
    assert ax.get_xlabel() and ax.get_ylabel() and ax.get_legend() is not None


def test_sweep_has_six_error_bar_series_with_round_30_means_and_std(sweep):  # T-35, T-32
    ax = build_figure(sweep).axes[0]
    lines = sweep_lines(ax)
    assert len(ax.containers) == 6 and len(lines) == 6
    both_fed = lines["Both inputs, FedAvg"]
    assert list(both_fed.get_ydata()) == pytest.approx([0.9, 0.8, 0.7, 0.6])  # round 30, not round 1
    container = next(c for c in ax.containers if c.get_label() == "Both inputs, FedAvg")
    segments = container.lines[2][0].get_segments()  # the error bars
    assert len(segments) == 4
    for seg, mean in zip(segments, (0.9, 0.8, 0.7, 0.6)):
        assert [p[1] for p in seg] == pytest.approx([mean - SD, mean + SD])


def test_sweep_error_bars_have_caps_of_size_3(sweep):  # T-35
    ax = build_figure(sweep).axes[0]
    for container in ax.containers:
        caps = container.lines[1]
        assert len(caps) == 2
        assert all(cap.get_markersize() == pytest.approx(6.0) for cap in caps)  # capsize 3 pt


def test_sweep_dodges_the_strategies_so_they_do_not_overlap(sweep):  # T-35
    lines = sweep_lines(build_figure(sweep).axes[0])
    for label in INPUTS:
        fed, mod = lines[f"{label}, FedAvg"], lines[f"{label}, Modality-aware"]
        assert list(fed.get_xdata()) == pytest.approx([i - 0.08 for i in range(4)])
        assert list(mod.get_xdata()) == pytest.approx([i + 0.08 for i in range(4)])


def test_sweep_colour_is_input_type_and_linestyle_is_strategy(sweep):  # T-16
    lines = sweep_lines(build_figure(sweep).axes[0])
    for label in INPUTS:
        assert lines[f"{label}, FedAvg"].get_color() == lines[f"{label}, Modality-aware"].get_color()
        assert lines[f"{label}, FedAvg"].get_linestyle() == "-"
        assert lines[f"{label}, Modality-aware"].get_linestyle() == "--"
    assert len({lines[f"{label}, FedAvg"].get_color() for label in INPUTS}) == 3


def test_one_seed_draws_without_a_spread():  # std 0.0 for a single seed (T-32)
    one = make_result(("IID", "mild"), "sweep", seeds=(42,), offsets=(0.0,))
    ax = build_figure(one).axes[0]
    assert "mean ± std over 1 seeds" in ax.get_title()
    container = next(c for c in ax.containers if c.get_label() == "Both inputs, FedAvg")
    for seg in container.lines[2][0].get_segments():
        assert seg[0][1] == pytest.approx(seg[1][1])


def test_plot_is_byte_stable_with_no_software_metadata(tmp_path: Path, sweep, per_round):  # T-14, T-16
    for result in (sweep, per_round):
        plot_case_study(result, tmp_path / "a.png")
        plot_case_study(result, tmp_path / "b.png")
        raw = (tmp_path / "a.png").read_bytes()
        assert raw == (tmp_path / "b.png").read_bytes()
        assert b"Software" not in raw
        assert b"matplotlib" not in raw.lower()


def test_png_is_100_dpi(tmp_path: Path, sweep):  # T-16
    plot_case_study(sweep, tmp_path / "a.png")
    raw = (tmp_path / "a.png").read_bytes()
    idx = raw.index(b"pHYs")
    ppm = int.from_bytes(raw[idx + 4 : idx + 8], "big")
    assert round(ppm / 39.3701) == 100


def test_plot_closes_its_figure(tmp_path: Path, per_round, sweep):
    import matplotlib.pyplot as plt

    before = len(plt.get_fignums())
    for result in (per_round, sweep):
        plot_case_study(result, tmp_path / "a.png")
    assert len(plt.get_fignums()) == before


def test_plot_rejects_bad_plot_kind_and_multi_setting_per_round(sweep):
    kwargs = dict(seeds=sweep.seeds, records=sweep.records)
    with pytest.raises(ValueError, match="plot_kind"):
        build_figure(CaseStudyResult("k", "t", "s", sweep.settings, "bar", **kwargs))
    with pytest.raises(ValueError, match="per_round"):
        build_figure(CaseStudyResult("k", "t", "s", sweep.settings, "per_round", **kwargs))


def test_plot_rejects_results_whose_seeds_do_not_pair(per_round):  # T-32
    import dataclasses

    holey = dataclasses.replace(per_round, records=tuple(r for r in per_round.records if r.seed != 44))
    with pytest.raises(ValueError, match="seed 44"):
        build_figure(holey)
