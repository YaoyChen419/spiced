"""Explicitly archive an interrupted pending trial, without inventing final scores."""
import argparse
import json
import math
from pathlib import Path

from .pareto_search import POINTS, protocol_points, save, frontier


def skip(search_dir, trial_dir, reason):
    if not reason.strip():
        raise ValueError("A reason is required")
    root, trial = Path(search_dir), Path(trial_dir)
    lock = root / "search.lock"
    # A running sweep owns this lock. Stop it gracefully before invoking skip.
    with lock.open("x"):
        pass
    try:
        path = root / "state.json"
        state = json.loads(path.read_text())
        points = protocol_points(state["identity"])
        pending = state["pending"]
        if pending is None or pending["index"] != len(state["records"]):
            raise ValueError("No matching pending trial")
        logs = [json.loads(line) for line in (trial / "metrics.jsonl").read_text().splitlines()]
        last_step = max(row["agent_steps"] for row in logs)
        if last_step >= points[-1]:
            raise ValueError("Trial completed its budget; recover its results instead of skipping it")
        requests = sorted(trial.glob("eval_*/request.json"))
        if not requests:
            raise ValueError("Need a saved evaluation request to verify pending trial identity")
        config = json.loads(requests[-1].read_text())["config"]
        name = (f"{state['identity'].get('swanlab_run_name') or 'FastDSAC-pareto'}"
                f"-trial-{pending['index'] + 1:03d}")
        if config["swanlab_run_name"] != name:
            raise ValueError("Directory does not belong to the pending trial")
        from .tools import _space_paths
        paths = _space_paths(state["identity"]["sweep"])
        parameters = config["fastdsac_experiment"]["parameters"]
        for parameter, unit in zip(paths, pending["unit"]):
            node = state["identity"]["sweep"]["fastdsac"][parameter.split(".")[1]]
            low, high = node["min"], node["max"]
            expected = (low * (high / low) ** unit if node["distribution"] == "log_normal"
                        else low + (high - low) * unit)
            if not math.isclose(parameters[parameter], expected, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("Parameters do not match the pending suggestion")
        partial = [{k: v for k, v in row.items() if k.startswith("eval/") or k == "agent_steps"}
                   for row in logs if "eval/requested_agent_steps" in row]
        state["records"].append(dict(index=pending["index"], name=name, unit=pending["unit"],
            status="manually_stopped", reason=reason, parameters=parameters,
            last_agent_steps=last_step, partial_evaluations=partial,
            source=str(trial.resolve()), observation_policy="archive_only_not_fitted_as_final_objectives"))
        state["pending"] = None
        backup = root / f"state.before_skip_{pending['index'] + 1:03d}.json"
        with backup.open("x", encoding="utf-8") as file:
            file.write(path.read_text())
        save(path, state)
        save(root / "pareto.json", frontier(state["records"]))
        print(f"Archived {name} at {last_step} steps; next is trial-{pending['index'] + 2:03d}.")
        print("Partial results are retained, not used as fabricated final objectives.")
    finally:
        lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-dir", required=True)
    parser.add_argument("--trial-dir", required=True)
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    skip(args.search_dir, args.trial_dir, args.reason)
