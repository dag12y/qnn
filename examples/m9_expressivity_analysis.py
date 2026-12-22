"""Analyze the corresponding saved M8 matrix without overwriting its files."""

import argparse
from pathlib import Path
from time import perf_counter

from qnn.experiments.expressivity_plots import render
from qnn.experiments.expressivity_study import protocol, study


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "standard"), default="standard")
    parser.add_argument("--source", type=Path, help="M8 matrix directory for this mode")
    parser.add_argument("--output", type=Path, help="fresh output directory")
    args = parser.parse_args()
    source = args.source or Path("artifacts/m8") / args.mode
    root = args.output or Path("artifacts/m9") / args.mode
    if args.output is None and root.exists():
        index = 2
        while (root.parent / f"{args.mode}-{index}").exists():
            index += 1
        root = root.parent / f"{args.mode}-{index}"
    start = perf_counter()
    report = study(source, root, protocol(args.mode))
    render(root)
    print(report["cost"], f"{perf_counter() - start:.2f}s", root)


if __name__ == "__main__":
    main()
