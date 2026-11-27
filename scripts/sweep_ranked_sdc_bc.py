"""Successive halving over learning rate, batch size and BC training budget."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--map-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New sweep directory")
    parser.add_argument("--learning-rates", type=float, nargs="+",
                        default=(1e-4, 5e-5, 2e-4, 3e-4, 5e-4))
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=(2048, 1024, 512))
    parser.add_argument("--epochs", type=int, nargs=3, default=(12, 40, 160))
    parser.add_argument("--keep", type=int, nargs=2, default=(5, 2))
    parser.add_argument("--patience", type=int, default=24)
    parser.add_argument("--closed-every", type=int, default=20)
    parser.add_argument("--closed-dev-maps", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--swanlab-project", default="IL", help="Use an empty string to disable logging")
    args = parser.parse_args()
    if (not all(math.isfinite(lr) and lr > 0 for lr in args.learning_rates)
            or min(args.batch_sizes) < 1
            or len(set(args.learning_rates)) != len(args.learning_rates)
            or len(set(args.batch_sizes)) != len(args.batch_sizes)):
        parser.error("Learning rates and batch sizes must be positive and unique")
    grid = [(lr, batch) for lr in args.learning_rates for batch in args.batch_sizes]
    a, b, c = args.epochs
    keep_middle, keep_final = args.keep
    if (not 0 < a < b < c or not 1 <= keep_final <= keep_middle <= len(grid)
            or min(args.patience, args.closed_every, args.closed_dev_maps) < 1):
        parser.error("Use increasing positive epoch budgets, decreasing survivor counts and positive intervals")

    args.output.mkdir(parents=True, exist_ok=False)
    trainer = Path(__file__).with_name("train_ranked_sdc_bc.py")
    common = [sys.executable, "-u", str(trainer),
              "--dataset", str(args.dataset.resolve()), "--map-dir", str(args.map_dir.resolve()),
              "--device", args.device, "--seed", str(args.seed),
              "--patience", str(args.patience), "--closed-every", str(args.closed_every),
              "--closed-dev-maps", str(args.closed_dev_maps), "--swanlab-project", args.swanlab_project]
    trials = [{"id": f"{i:02d}-lr{lr:g}-bs{batch}", "lr": lr, "batch_size": batch}
              for i, (lr, batch) in enumerate(grid, 1)]
    results = {"stages": [], "trials": trials}
    result_path = args.output / "sweep_results.json"
    candidates = trials
    for index, budget in enumerate(args.epochs):
        ranking = []
        for trial in candidates:
            path = args.output / trial["id"]
            # A converged trial can still win using its saved best checkpoint.
            previous = trial.get("result")
            if not previous or not previous["early_stopped"]:
                command = common + ["--output", str(path), "--epochs", str(budget),
                                    "--lr", str(trial["lr"]), "--batch-size", str(trial["batch_size"]),
                                    "--run-name", f"{args.output.name}-{trial['id']}", "--dev-only"]
                if previous:
                    command.append("--resume-trial")
                print(f"Stage {index + 1}: {trial['id']}, cumulative epoch budget {budget}", flush=True)
                subprocess.run(command, check=True)
                trial["result"] = json.loads((path / f"stage_{budget:04d}.json").read_text(encoding="utf-8"))
            ranking.append(trial)
        ranking.sort(key=lambda t: (t["result"]["best_dev_nll"],
                                    -t["result"]["dev_closed"]["mean"]["overall"]["score"], t["id"]))
        results["stages"].append({"epoch_budget": budget, "ranking": [
            {**{key: t[key] for key in ("id", "lr", "batch_size")}, **t["result"]} for t in ranking
        ]})
        result_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        survivors = args.keep[index] if index < len(args.keep) else 0
        # Keep optimizer snapshots only for trials that will train again.
        for place, trial in enumerate(ranking):
            if place >= survivors or trial["result"]["early_stopped"]:
                (args.output / trial["id"] / "trial_state.pt").unlink(missing_ok=True)
        candidates = ranking[:survivors]

    winner = ranking[0]
    checkpoint = (args.output / winner["id"] / "best_nll.pt").resolve(strict=True)
    results["winner_checkpoint"] = str(checkpoint)
    result_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Selected on development data: {checkpoint}", flush=True)
    subprocess.run(common + ["--output", str(args.output / "winner_evaluation"),
                             "--batch-size", str(winner["batch_size"]),
                             "--run-name", f"{args.output.name}-winner-eval",
                             "--evaluate-checkpoint", str(checkpoint)], check=True)
    print(f"Sweep results: {result_path}", flush=True)


if __name__ == "__main__":
    main()
