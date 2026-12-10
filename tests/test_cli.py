import tomllib
from pathlib import Path

import pytest

import mmfl.cli as cli
from mmfl.cli import main

ROOT = Path(__file__).resolve().parent.parent


def test_pyproject_registers_the_mmfl_console_command():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert data["project"]["scripts"] == {"mmfl": "mmfl.cli:main"}  # T-24, T-27
    assert data["project"]["dependencies"] == ["numpy>=2.1", "matplotlib>=3.9"]


def test_run_all_writes_files_prints_their_paths_and_exits_0(tmp_path, capsys):
    out = tmp_path / "demo"
    assert main(["run-all", "--seed", "42", "--out", str(out)]) == 0
    stdout = capsys.readouterr().out
    for name in (
        "report.md",
        "missing_modalities.csv", "missing_modalities.png",
        "non_iid_labels.csv", "non_iid_labels.png",
        "noisy_modality.csv", "noisy_modality.png",
    ):
        assert (out / name).stat().st_size > 0
        assert str(out / name) in stdout


def test_seed_defaults_to_42(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(cli, "run_all", lambda seed, out: seen.update(seed=seed, out=out) or [])
    assert main(["run-all", "--out", str(tmp_path)]) == 0
    assert seen == {"seed": 42, "out": tmp_path}


@pytest.mark.parametrize(
    "argv",
    [
        ["run-all"],  # --out is required
        ["run-all", "--out", "x", "--seed", "abc"],
        ["run-all", "--out", "x", "--seed", "-1"],
        ["run-all", "--out", ""],  # empty --out would write into the cwd
        ["run-all", "--out", "  "],
        [],  # no subcommand
        ["nonsense"],
    ],
)
def test_invalid_arguments_exit_2_with_usage(argv, capsys):
    assert main(argv) == 2
    assert "usage:" in capsys.readouterr().err


def test_help_exits_0(capsys):
    assert main(["--help"]) == 0
    assert "run-all" in capsys.readouterr().out


def test_unwritable_out_exits_1_with_one_line_error(tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    assert main(["run-all", "--out", str(blocker / "sub")]) == 1
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert "Traceback" not in err
    assert not (blocker / "sub").exists()
