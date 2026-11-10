"""SPiCED evaluation lifecycle for native FastDSAC, isolated from training RNGs."""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import torch

from .settings import ARCHITECTURES, RECURRENT_ARCHITECTURES, checkpoint_model_spec, checkpoint_collection_spec, validate_selection, validate_timeout_selection
from .checkpoint import read_checkpoint, resolve_path
from .policy import load_policy
from pufferlib.utils import wosac_log_metrics


def _seed_evaluation(native):
    """Give each protocol its own reproducible stream inside the child process."""
    random.seed(native["seed"])
    np.random.seed(native["seed"])
    torch.manual_seed(native["seed"])
    torch.backends.cudnn.deterministic = native["torch_deterministic"]
    torch.set_float32_matmul_precision("high")


def run_evaluation(checkpoint_path, config, output_dir, render=False, *, standard=True, wosac=None):
    """Run existing platform protocols in a child process; propagate failures."""
    if type(standard) is not bool or (wosac is not None and type(wosac) is not bool):
        raise ValueError("Evaluation protocol selectors must be boolean")
    if config.get("fastdsac_eval_control") == "both":
        root = Path(output_dir).resolve()
        root.mkdir(parents=True, exist_ok=False)
        results = {}
        for control in ("actor-only", "planner"):
            selected = copy.deepcopy(config)
            selected["fastdsac_eval_control"] = control
            results[control] = run_evaluation(checkpoint_path, selected, root / control,
                                               render=render, standard=standard, wosac=wosac)
        combined = copy.deepcopy(results["planner"])
        combined["control_mode"] = "both"
        combined["controls"] = results
        combined["videos"] = results["actor-only"]["videos"] + results["planner"]["videos"]
        for control, result in results.items():
            combined["metrics"].update({(key.replace("eval/", "eval/" + control + "/", 1) if key.startswith("eval/") else control + "/" + key): value
                                          for key, value in result["metrics"].items()})
        (root / "result.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
        return combined
    wosac = config["eval"]["wosac_realism_eval"] if wosac is None else wosac
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    config = copy.deepcopy(config)
    config["agent"] = "fastdsac"
    config["load_model_path"] = str(Path(checkpoint_path).resolve())
    config["load_id"] = None
    config["fastdsac_config"] = None
    config.pop("fastdsac_effective", None)
    for section, key in (("env", "map_dir"), ("env", "ini_file_path"),
                         ("env", "anchor_cpt_path"), ("eval", "map_dir")):
        if config[section].get(key):
            config[section][key] = str(Path(config[section][key]).resolve())
    config["env"].setdefault("ini_file_path", str(root / "pufferlib/config/ocean/drive.ini"))
    request = output_dir / "request.json"
    request.write_text(json.dumps({"config": config, "render": render,
                                   "standard": standard, "wosac": wosac, "root": str(root)}, indent=2), encoding="utf-8")
    result = output_dir / "result.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(root) + os.pathsep + environment.get("PYTHONPATH", "")
    with (output_dir / "evaluation.log").open("w", encoding="utf-8") as log:
        process = subprocess.run([sys.executable, "-m", "pufferlib.fast_dsac.evaluate",
                                  "--request", str(request), "--result", str(result)],
                                 cwd=root, env=environment, stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError(f"FastDSAC evaluation failed; see {output_dir / 'evaluation.log'}")
    return json.loads(result.read_text(encoding="utf-8"))


def _workdir(path, root, render):
    path.mkdir(parents=True, exist_ok=True)
    # The existing renderer loads GLB assets relative to resources/.
    if render and not (path / "resources").exists():
        (path / "resources").symlink_to(Path(root) / "resources", target_is_directory=True)
    os.chdir(path)


def _evaluate(request, output_dir):
    from pufferlib.pufferl import load_env
    from pufferlib.ocean.benchmark.evaluator import Evaluator, WOSACEvaluator

    config = request["config"]
    standard = request.get("standard", True)
    wosac = request.get("wosac", config["eval"]["wosac_realism_eval"])
    checkpoint = read_checkpoint(config["load_model_path"])
    spec = checkpoint_model_spec(checkpoint)
    validate_selection(config.get("fastdsac_network"), spec)
    validate_timeout_selection(config, checkpoint)
    native = checkpoint["args"]
    if standard:
        _seed_evaluation(native)
    config["rnn_name"] = None
    config["train"]["use_rnn"] = spec["architecture"] in RECURRENT_ARCHITECTURES
    config["env"].update(action_type="continuous", uses_memory=False, memory_size=0,
                          capture_transitions=False, capture_world_model=False,
                          capture_planner_state=(config.get("fastdsac_eval_control") == "planner"
                              or (config.get("fastdsac_eval_control") is None and "decision_state" in checkpoint)),
                          reg_mode="None")
    if config["env"]["dynamics_model"] != "delta_local" or config["env"].get("lambda_value", 0) != 0:
        raise ValueError("Native FastDSAC evaluation requires delta_local and lambda_value=0")
    if config["eval"]["backend"] != "PufferEnv":
        raise ValueError("SPiCED per-scene evaluation currently requires the PufferEnv backend")
    # vector.make(PufferEnv) forwards env_kwargs, but does not forward its seed argument.
    config["env"]["seed"] = native["seed"]
    config["vec"]["seed"] = native["seed"]
    config["eval"]["render_human_replay_eval"] &= request["render"]
    config["eval"]["render_self_play_eval"] &= request["render"]
    metrics = {}
    planning = dict(calls=0, corrections=0)
    def record(policy):
        decision = getattr(policy, "decision", None)
        if decision is not None:
            planning["calls"] += decision.calls
            planning["corrections"] += decision.corrections
    if standard:
        evaluator = Evaluator(config)
        for mode, enabled, env_config, attr in (
            ("human_replay", config["eval"]["human_replay_eval"], evaluator.hr_eval_config, "hr_env"),
            ("self_play", config["eval"]["self_play_eval"], evaluator.sp_eval_config, "sp_env"),
        ):
            if not enabled:
                continue
            render = config["eval"]["render_" + mode + "_eval"]
            _workdir(output_dir / mode, request["root"], render)
            env_config["vec"]["seed"] = native["seed"]
            env = load_env("puffer_drive", env_config)
            try:
                setattr(evaluator, attr, env)
                policy = load_policy(config, env)
                evaluator.rollout(policy, mode=mode)
                record(policy)
                if render:
                    env.driver_env.stop_recorder(0)
            finally:
                env.close()
        metrics = evaluator.collect_stats()
    wosac_metrics = None
    if wosac:
        _seed_evaluation(native)
        cfg = copy.deepcopy(config)
        if cfg["eval"]["backend"] != "PufferEnv":
            raise ValueError("SPiCED WOSAC requires the PufferEnv backend")
        cfg["env"]["episode_length"] = WOSACEvaluator.NUM_STEPS
        cfg["env"]["termination_mode"] = 0
        cfg["env"]["map_dir"] = cfg["eval"]["map_dir"]
        for key in ("init_mode", "control_mode", "init_steps", "goal_behavior", "goal_radius"):
            cfg["env"][key] = cfg["eval"]["wosac_" + key]
        cfg["env"]["num_agents"] = cfg["eval"]["wosac_batch_size"] * 10
        cfg["env"]["num_maps"] = cfg["eval"]["wosac_scenario_pool_size"]
        cfg["vec"] = dict(backend="PufferEnv", num_envs=1, seed=native["seed"])
        _workdir(output_dir / "wosac", request["root"], False)
        env = load_env("puffer_drive", cfg)
        try:
            policy = load_policy(config, env)
            frame = WOSACEvaluator(cfg).evaluate(cfg, env, policy)
            record(policy)
            values = frame.mean().to_dict()
            values.update(total_num_agents=frame["num_agents_per_scene"].sum(),
                          total_unique_scenarios=frame.index.unique().shape[0],
                          realism_meta_score_std=frame["realism_meta_score"].std())
            wosac_metrics = {key: float(value) for key, value in values.items()}
            metrics.update(wosac_log_metrics(wosac_metrics))
        finally:
            env.close()
    # Distinguish stochastic samples from mean actions in benchmark exports.
    return {"metrics": metrics, "wosac_metrics": wosac_metrics,
            "protocols": {"standard": standard, "wosac": wosac}, "model_spec": spec, "collection_spec": checkpoint_collection_spec(checkpoint), "control_mode": config.get("fastdsac_eval_control") or ("planner" if "decision_state" in checkpoint else "actor-only"),
            "planning": planning, "policy_mode": config.get("fastdsac_eval_mode", "stochastic"),
            "seed": native["seed"], "environment_reset_seed": 0, "checkpoint": config["load_model_path"],
            "videos": [str(path) for path in sorted(output_dir.glob("*/*.mp4"))]}


def evaluate(env_name, config, vecenv=None, policy=None):
    if env_name != "puffer_drive" or vecenv is not None or policy is not None:
        raise ValueError("FastDSAC CLI evaluation owns an isolated SPiCED environment and checkpoint policy")
    from uuid import uuid4
    destination = Path(config["train"]["data_dir"]) / ("fastdsac_eval_" + uuid4().hex)
    result = run_evaluation(resolve_path(config), config, destination, render=True)
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args()
    result_path = Path(args.result).resolve()
    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    result = _evaluate(request, result_path.parent)
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
