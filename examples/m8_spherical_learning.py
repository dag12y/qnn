"""Train M8 models sequentially and render only the saved results."""

import argparse
from pathlib import Path
from time import perf_counter

from qnn.experiments.plots import render
from qnn.experiments.spherical_learning import MODELS, TARGETS, Settings, run_matrix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=["smoke", "standard", "long"], default="standard"
    )
    parser.add_argument("--target", nargs="+", choices=TARGETS, default=TARGETS)
    parser.add_argument("--model", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument(
        "--rotations", nargs="+", choices=["RX", "RY", "RZ"], default=Settings.rotations
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    smoke = args.mode == "smoke"
    epochs = {"smoke": 1, "standard": 15, "long": 40}[args.mode]
    settings = Settings(
        samples=args.samples if args.samples is not None else (12 if smoke else 80),
        epochs=args.epochs if args.epochs is not None else epochs,
        seeds=tuple(args.seeds or ((101,) if smoke else Settings.seeds)),
        models=tuple(args.model),
        targets=tuple(args.target),
        rotations=tuple(args.rotations),
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        nodes=6 if smoke else 24,
    )
    folder = (
        "custom" if args.mode == "standard" and settings != Settings() else args.mode
    )
    root = args.output or Path("artifacts/m8") / folder
    start = perf_counter()
    run_matrix(settings, root)
    render(root)
    print(f"Completed in {perf_counter() - start:.2f}s under {root}")


if __name__ == "__main__":
    main()
