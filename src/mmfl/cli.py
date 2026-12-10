"""Command line entry point: ``mmfl run-all --seed INT --out PATH``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from mmfl.case_studies import run_all


def _seed(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int value: {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"seed must be >= 0, got {value}")
    return value


def _out(text: str) -> Path:
    if not text.strip():
        raise argparse.ArgumentTypeError("output folder must not be empty")
    return Path(text)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mmfl", description="Multimodal federated learning case studies"
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    run = commands.add_parser(
        "run-all", help="run all three case studies and write the CSVs, plots and report.md"
    )
    run.add_argument("--seed", type=_seed, default=42, help="random seed, >= 0 (default: 42)")
    run.add_argument("--out", type=_out, required=True, help="output folder (created if missing)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_:  # argparse exits on --help (0) and on bad arguments (2)
        return exit_.code if isinstance(exit_.code, int) else 2
    try:
        results = run_all(args.seed, args.out)
    except OSError as error:
        print(f"mmfl: cannot write to {args.out}: {error.strerror or error}", file=sys.stderr)
        return 1
    names = ["report.md"]
    for result in results:
        names += [f"{result.key}.csv", f"{result.key}.png"]
    for name in names:
        print(args.out / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
