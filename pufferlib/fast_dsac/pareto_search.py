"""Opt-in final-objective Bayesian search; atomic state and pending-trial replay."""
from copy import deepcopy
import json
import math
import logging
from pathlib import Path

POINTS = [25_000_000, 50_000_000, 75_000_000, 200_000_000]
OBJECTIVES = ["final_sp", "final_hr", "negative_hr_collision"]
LEGACY_OBJECTIVES = ["early_sp", *OBJECTIVES]


def protocol_points(config):
    budget = config.get("train", {}).get("total_timesteps", POINTS[-1])
    if type(budget) is not int or budget <= 0:
        raise ValueError("Agent-step budget must be a positive integer")
    return [p for p in POINTS[:-1] if p < budget] + [budget]


def objectives(logs, *, points=POINTS):
    rows = []
    for point in points:
        matches = [r for r in logs if r.get("eval/requested_agent_steps") == point]
        if point != points[-1]:
            rows.extend({k: v for k, v in r.items() if k.startswith("eval/") or k == "agent_steps"}
                        for r in matches)
            continue
        if len(matches) != 1:
            raise ValueError(f"Expected one scheduled evaluation at {point}")
        row = matches[0]
        if row["agent_steps"] < point:
            raise ValueError("Evaluation precedes requested step")
        for mode in ("hr", "sp"):
            if (row.get(f"eval/{mode}_populated_scenes", 0) <= 0
                    or row.get(f"eval/{mode}_logged_agents", 0) <= 0):
                raise ValueError(f"No valid {mode} evaluation statistics at {point}")
            populated = row[f"eval/{mode}_populated_scenes"]
            slots = row[f"eval/{mode}_scene_slots"]
            if populated < slots:
                logging.getLogger(__name__).warning(
                    "Author 90-step evaluation at %s: %s has statistics for %s/%s scene slots; "
                    "score uses only populated scenes", point, mode, populated, slots)
        rows.append({k: v for k, v in row.items() if k.startswith("eval/") or k == "agent_steps"})
    values = [rows[-1]["eval/sp_score"], rows[-1]["eval/hr_score"],
              -rows[-1]["eval/hr_mean_did_collide"]]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Nonfinite Pareto objective")
    return values, rows


def frontier(records):
    records = [r for r in records if "values" in r]
    return [r for r in records if not any(
        all(a >= b for a, b in zip(other["values"], r["values"]))
        and any(a > b for a, b in zip(other["values"], r["values"]))
        for other in records)]


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def suggest(records, dimensions, seed):
    records = [r for r in records if "values" in r]
    if len(records) < 2:
        raise ValueError("Bayesian selection needs at least two completed trials; too many initial trials were skipped")
    import torch
    from botorch.models import SingleTaskGP
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
    from botorch.utils.multi_objective.box_decompositions.non_dominated import NondominatedPartitioning
    from botorch.sampling.normal import SobolQMCNormalSampler
    from botorch.optim import optimize_acqf
    from botorch.optim.initializers import initialize_q_batch
    from botorch.utils.sampling import draw_sobol_samples

    # Scale each objective separately; never collapse them into a weighted score.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor([r["unit"] for r in records], dtype=torch.double)
        y = torch.tensor([r["values"] for r in records], dtype=torch.double)
        y = (y - y.mean(0)) / y.std(0).clamp_min(1e-6)
        model = SingleTaskGP(x, y)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        ref = y.min(0).values - 0.1
        acquisition = qLogExpectedHypervolumeImprovement(
            model, ref.tolist(), NondominatedPartitioning(ref_point=ref, Y=y),
            sampler=SobolQMCNormalSampler(torch.Size([128]), seed=seed))
        bounds = torch.stack([torch.zeros(dimensions), torch.ones(dimensions)]).double()
        # Avoid the automatic initializer's split keyword call that failed on
        # the server. Keep BoTorch's Sobol sampling and restart selection, without
        # its batching wrapper or any patch to the installed Torch/BoTorch.
        with torch.no_grad():
            raw = draw_sobol_samples(bounds=bounds, n=256, q=1, seed=seed)
            starts, _ = initialize_q_batch(X=raw, acq_vals=acquisition(raw), n=8)
        candidate, _ = optimize_acqf(acquisition, bounds=bounds,
            q=1, num_restarts=8, raw_samples=None, batch_initial_conditions=starts)
        return candidate.detach()[0].tolist()


def sweep(env_name, args, *, train_fn):
    import numpy as np
    from .tools import (suite_configuration, _space_paths, initialize_suite, _read,
                        _write, prepare_trial, _train_trial)
    from .settings import explicit_keys

    try:
        from botorch.models import SingleTaskGP  # noqa: F401
        from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement  # noqa: F401
        from botorch.fit import fit_gpytorch_mll  # noqa: F401
        from botorch.optim import optimize_acqf  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Pareto search requires botorch and its dependencies in the training environment") from exc
    declared = explicit_keys(args)
    if "max_runs" not in declared or "train.total_timesteps" not in declared:
        raise ValueError("Pareto search requires explicit max-runs and train.total-timesteps")
    if type(args["max_runs"]) is not int or args["max_runs"] <= 0:
        raise ValueError("max-runs must be positive")
    template = suite_configuration(args, "sweep")
    points = protocol_points(template)
    if template.get("fastdsac_eval_mode", "stochastic") != "stochastic":
        raise ValueError("Pareto protocol requires stochastic evaluation")
    if not all(template["eval"].get(k) for k in ("human_replay_eval", "self_play_eval")):
        raise ValueError("Pareto protocol requires both HR and SP evaluation")
    if not any(template.get(k) for k in ("swanlab", "wandb", "neptune")):
        raise ValueError("Sweeps require an experiment logger")
    paths = _space_paths(template["sweep"])
    if not paths or any(not p.startswith("fastdsac.") for p in paths):
        raise ValueError("Pareto search requires native FastDSAC parameter paths")
    initialize_suite(template, paths)
    nodes = [template["sweep"]["fastdsac"][p.split(".")[1]] for p in paths]
    for node in nodes:
        if node["distribution"] not in ("uniform", "log_normal") or not node["min"] < node["max"]:
            raise ValueError("Unsupported Pareto search bounds")
        if node["distribution"] == "log_normal" and node["min"] <= 0:
            raise ValueError("Logarithmic search bounds must be positive")
    initial = template.get("fastdsac_sweep_initial_samples", 0)
    if type(initial) is not int or initial < 1 or initial >= template["max_runs"]:
        raise ValueError("Pareto search requires positive initial samples below max-runs")
    template["fastdsac_eval_agent_steps"] = points
    initial_points = template["sweep"].get("initial_points", [])
    initial_units = []
    for point in initial_points:
        if set(point) != set(paths):
            raise ValueError("Initial point must specify exactly the search parameters")
        unit = []
        for path, node in zip(paths, nodes):
            value, low, high = point[path], node["min"], node["max"]
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError("Initial point is outside search bounds")
            unit.append(math.log(value / low) / math.log(high / low)
                        if node["distribution"] == "log_normal" else (value - low) / (high - low))
        initial_units.append(unit)
    # max-runs may grow when resuming; all scientific settings must match.
    identity = deepcopy(template)
    for key in ("max_runs", "fastdsac_pareto_dir"):
        identity.pop(key, None)
    identity = json.loads(json.dumps(identity))
    root = Path(args["fastdsac_pareto_dir"])
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "search.lock"
    with lock.open("x"):
        pass
    try:
        path = root / "state.json"
        state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
            "version": 1, "identity": identity, "objectives": OBJECTIVES, "records": [], "pending": None}
        if state["identity"] != identity:
            raise ValueError("Search directory belongs to a different configuration")
        if state["objectives"] != OBJECTIVES:
            raise ValueError("Run --use-final-objectives SEARCH_DIR to migrate historical objectives first")
        state["selection_policy"] = "adaptive_after_two_completed_v1"
        rng = np.random.default_rng(42)
        strata = np.stack([(rng.permutation(initial) + rng.random(initial)) / initial
                           for _ in paths], axis=1).tolist()
        def coordinate(node, u=None):
            low, high = node["min"], node["max"]
            if u is None:
                value = node["mean"]
                return ((math.log(value / low) / math.log(high / low))
                        if node["distribution"] == "log_normal" else (value - low) / (high - low))
            return (low * (high / low) ** u if node["distribution"] == "log_normal"
                    else low + (high - low) * u)
        while len(state["records"]) < template["max_runs"]:
            index = len(state["records"])
            if state["pending"] is None:
                completed = [r for r in state["records"] if "values" in r]
                if index < len(initial_units) and len(completed) < 2:
                    phase, unit = "bootstrap", initial_units[index]
                elif index == 0:
                    phase, unit = "center", [coordinate(n) for n in nodes]
                elif len(completed) >= 2:
                    phase = "bayesian"
                    unit = suggest(completed, len(paths), 42 + index)
                elif index <= initial:
                    phase, unit = "bootstrap", strata[index - 1]
                else:
                    raise ValueError("Bootstrap pool exhausted before two trials completed")
                state["pending"] = {"index": index, "unit": unit, "phase": phase}
                save(path, state)
            unit = state["pending"]["unit"]
            trial = deepcopy(template)
            trial["fastdsac_search_phase"] = state["pending"].get("phase", "resumed_pending")
            print(f"Trial {index + 1} selection: {trial['fastdsac_search_phase']}", flush=True)
            for parameter, node, u in zip(paths, nodes, unit):
                _write(trial, parameter, coordinate(node, u))
            trial_paths = list(paths)
            for role in ("actor", "critic"):
                start = f"fastdsac.{role}_learning_rate"
                end = start + "_end"
                if start in paths and end not in paths and end not in declared:
                    _write(trial, end, _read(trial, start))
                    trial_paths.append(end)
            prepare_trial(trial, trial_paths, "sweep")
            name = f"{template.get('swanlab_run_name') or 'FastDSAC-pareto'}-trial-{index + 1:03d}"
            trial["swanlab_run_name"] = name
            values, rows = objectives(_train_trial(train_fn, env_name, trial), points=points)
            state["records"].append(dict(index=index, name=name, unit=unit, values=values,
                parameters=trial["fastdsac_experiment"]["parameters"], evaluations=rows,
                selection_phase=trial["fastdsac_search_phase"]))
            state["pending"] = None
            save(path, state)
            save(root / "pareto.json", frontier(state["records"]))
            best = [max(r["values"][j] for r in state["records"] if "values" in r) for j in range(len(OBJECTIVES))]
            print(f"Trial {index + 1}: {dict(zip(OBJECTIVES, values))}")
            print(f"Best per objective so far (may be different trials): {dict(zip(OBJECTIVES, best))}")
        # Regenerate the derived archive if interrupted between the two atomic writes.
        save(root / "pareto.json", frontier(state["records"]))
        return state["records"]
    finally:
        lock.unlink()


def check_suggestion(search_dir):
    """Exercise real Bayesian selection in the installed environment, read-only."""
    import torch
    import botorch
    import warnings
    from .tools import _space_paths

    path = Path(search_dir) / "state.json"
    before = path.read_bytes()
    state = json.loads(before)
    if state.get("objectives") != OBJECTIVES:
        raise ValueError("Run --use-final-objectives SEARCH_DIR before checking the new objective set")
    paths = _space_paths(state["identity"]["sweep"])
    print(f"Installed Torch: {torch.__version__}; BoTorch: {botorch.__version__}", flush=True)
    print(f"Complete observations: {sum('values' in r for r in state['records'])}; "
          f"attempted trials: {len(state['records'])}", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # Match the pufferl CLI.
        unit = suggest(state["records"], len(paths), 42 + len(state["records"]))
    if len(unit) != len(paths) or not all(math.isfinite(u) and 0 <= u <= 1 for u in unit):
        raise ValueError("Candidate is nonfinite or outside search bounds")
    if path.read_bytes() != before:
        raise ValueError("Search state changed during validation; stop concurrent work and retry")
    print(f"Validated normalized candidate: {dict(zip(paths, unit))}", flush=True)
    print("Bayesian selection check passed; search state was not modified.", flush=True)


def use_final_objectives(search_dir):
    root = Path(search_dir)
    lock = root / "search.lock"
    with lock.open("x"):
        pass
    try:
        path = root / "state.json"
        before = path.read_bytes()
        state = json.loads(before)
        if state["objectives"] == OBJECTIVES:
            save(root / "pareto.json", frontier(state["records"]))
            print("Already using final objectives; no changes required.")
            return
        if state["objectives"] != LEGACY_OBJECTIVES or state["pending"] is not None:
            raise ValueError("Migration requires the old four objectives and no pending trial")
        for record in state["records"]:
            if "values" not in record:
                continue
            old = record["values"]
            if len(old) != 4 or not all(math.isfinite(v) for v in old):
                raise ValueError("Invalid historical objective vector")
            final = [r for r in record["evaluations"]
                     if r.get("eval/requested_agent_steps") == POINTS[-1]]
            if len(final) != 1:
                raise ValueError("Missing historical final evaluation")
            row = final[0]
            values = [row["eval/sp_score"], row["eval/hr_score"], -row["eval/hr_mean_did_collide"]]
            if any(not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                   for a, b in zip(values, old[1:])):
                raise ValueError("Stored objectives disagree with historical final metrics")
            record["legacy_four_objectives"] = old
            record["values"] = values
        backup = root / "state.before_final_objectives.json"
        if backup.exists():
            if backup.read_bytes() != before:
                raise ValueError("Existing migration backup differs; preserve it and inspect before retrying")
        else:
            with backup.open("xb") as file:
                file.write(before)
        state["objectives"] = OBJECTIVES
        save(path, state)
        save(root / "pareto.json", frontier(state["records"]))
        print(f"Converted {sum('values' in r for r in state['records'])} complete observations; "
              "removed early SP from fitting; preserved skipped trials and original evaluations.")
    finally:
        lock.unlink()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-suggestion", metavar="SEARCH_DIR")
    mode.add_argument("--use-final-objectives", metavar="SEARCH_DIR")
    args = parser.parse_args()
    if args.check_suggestion:
        check_suggestion(args.check_suggestion)
    else:
        use_final_objectives(args.use_final_objectives)
