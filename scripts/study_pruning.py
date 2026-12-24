"""Compare a search with and without early stopping of weak candidates, on the built-in sample images.

Both arms of a pair use the same seed, so random search tries the same designs in the same order.

    python scripts/study_pruning.py --seeds 1 2 3 4 5
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.nas.runner import run_experiment  # noqa: E402
from backend.app.nas.sample_dataset import sample_zip  # noqa: E402


def one_run(dataset, seed, pruning, args, output):
    started = time.perf_counter()
    result = run_experiment(dataset_path=dataset, input_shape=(3, 32, 32), seed=seed, algorithm="random_search",
                            evaluation_budget=args.budget, epochs=args.epochs, batch_size=16, device=args.device,
                            max_channels=32, max_width=64, max_depth=8, early_pruning=pruning, explain=False,
                            output=output)
    metrics = [row["metrics"] for row in result["evaluations"] if row.get("metrics")]
    return {"validation": max(row["validation_accuracy"] for row in metrics),
            "test": result["final_test_metrics"]["accuracy"], "seconds": time.perf_counter() - started,
            "pruned": result.get("pruned_candidate_count", 0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        with zipfile.ZipFile(sample_zip()) as archive:
            archive.extractall(root / "data")
        dataset = root / "data"
        while not any(path.is_file() for path in dataset.glob("*/*")):
            dataset = next(path for path in dataset.iterdir() if path.is_dir())
        print("| Seed | Pruning | Best validation | Test | Seconds | Stopped early |\n|---|---|---|---|---|---|", flush=True)
        # The first run on a GPU is slower; do one that is not counted so neither arm pays for it.
        one_run(dataset, 0, False, argparse.Namespace(budget=1, epochs=1, device=args.device), root / "warmup")
        rows = {False: [], True: []}
        for seed in args.seeds:
            for pruning in (False, True):
                row = one_run(dataset, seed, pruning, args, root / f"run-{seed}-{int(pruning)}")
                rows[pruning].append(row)
                print(f"| {seed} | {'on' if pruning else 'off'} | {row['validation']:.1%} | {row['test']:.1%} "
                      f"| {row['seconds']:.0f} | {row['pruned']} |", flush=True)
        print()
        for pruning, items in rows.items():
            mean = {key: sum(item[key] for item in items) / len(items) for key in ("validation", "test", "seconds")}
            print(f"Pruning {'on ' if pruning else 'off'}: mean best validation {mean['validation']:.1%}, "
                  f"mean test {mean['test']:.1%}, mean time {mean['seconds']:.0f} s")


if __name__ == "__main__":
    main()
