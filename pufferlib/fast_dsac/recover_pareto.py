"""Re-evaluate a completed pending trial without repeating its training."""
import argparse
import json
import math
from pathlib import Path

from .evaluate import run_evaluation
from .pareto_search import POINTS, protocol_points, objectives, frontier, save


def recover(search_dir, trial_dir):
    root, trial = Path(search_dir), Path(trial_dir)
    lock = root / "search.lock"
    with lock.open("x"):
        pass
    try:
        path = root / "state.json"
        state = json.loads(path.read_text())
        points = protocol_points(state["identity"])
        pending = state["pending"]
        if pending is None or pending["index"] != len(state["records"]):
            raise ValueError("No matching pending trial to recover")
        logs = [json.loads(line) for line in (trial / "metrics.jsonl").read_text().splitlines()]
        if max(row["agent_steps"] for row in logs) < points[-1]:
            raise ValueError("Trial did not complete its configured budget")
        from .tools import _space_paths
        space = state["identity"]["sweep"]
        paths = _space_paths(space)
        expected = {}
        for parameter, unit in zip(paths, pending["unit"]):
            node = space["fastdsac"][parameter.split(".")[1]]
            low, high = node["min"], node["max"]
            expected[parameter] = (low * (high / low) ** unit if node["distribution"] == "log_normal"
                                   else low + (high - low) * unit)
        rows = []
        parameters = None
        for point in points:
            matches = [row for row in logs if row.get("eval/requested_agent_steps") == point]
            if len(matches) != 1:
                raise ValueError(f"Missing or duplicate scheduled evaluation at {point}")
            row = matches[0]
            source = trial / f"eval_{int(row['fastdsac/vector_steps']):012d}" / "request.json"
            request = json.loads(source.read_text())
            parameters = request["config"]["fastdsac_experiment"]["parameters"]
            if any(not math.isclose(parameters[key], value, rel_tol=1e-12, abs_tol=1e-12)
                   for key, value in expected.items()):
                raise ValueError("Checkpoint request does not match pending search parameters")
            config = request["config"]
            if config["swanlab_run_name"] != (
                f"{state['identity'].get('swanlab_run_name') or 'FastDSAC-pareto'}"
                f"-trial-{pending['index'] + 1:03d}"):
                raise ValueError("Checkpoint request belongs to another trial")
            destination = trial / "pareto_recovery" / "author_90_v1" / str(point)
            original_file = source.parent / "result.json"
            original = json.loads(original_file.read_text()) if original_file.exists() else None
            # A completed recovery evaluation can be reused after interruption.
            result_file = destination / "result.json"
            if (original is not None
                    and original.get("standard_statistics_protocol") == "author_90_v1"
                    and original.get("checkpoint") == config["load_model_path"]):
                result = original
                print(f"Reusing saved author-90 evaluation at {point}", flush=True)
            elif result_file.exists():
                result = json.loads(result_file.read_text())
            else:
                if destination.exists():
                    raise ValueError(f"Incomplete recovery directory: {destination}; preserve it and rename it before retrying")
                result = run_evaluation(config["load_model_path"], config, destination,
                                        render=False, standard=True, wosac=False)
            if result.get("standard_statistics_protocol") != "author_90_v1":
                raise ValueError("Recovery result uses a different evaluation protocol")
            rows.append({**result["metrics"], "agent_steps": row["agent_steps"],
                         "eval/requested_agent_steps": point})
            print(f"Re-evaluated {point}: {result['metrics']}", flush=True)
        values, rows = objectives(rows, points=points)
        name = config["swanlab_run_name"]
        state["records"].append(dict(index=pending["index"], name=name,
            unit=pending["unit"], values=values, parameters=parameters, evaluations=rows,
            recovery_source=str(trial.resolve()), statistics_protocol="author_90_v1"))
        state["pending"] = None
        save(path, state)
        save(root / "pareto.json", frontier(state["records"]))
        print("Recovered completed trial; sweep can continue without retraining it.")
    finally:
        lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-dir", required=True)
    parser.add_argument("--trial-dir", required=True)
    args = parser.parse_args()
    recover(args.search_dir, args.trial_dir)
