"""SPiCED experiment-suite adapters; no learner or search algorithm replacement."""
from copy import deepcopy
from dataclasses import fields
import math
import json
import random

import numpy as np
import torch
import pufferlib
import pufferlib.sweep

from .config import BaseArgs
from .platform_config import ALIASES, DEFERRED, INACTIVE_NATIVE, explicit_keys
from .replay_config import FIELDS

PLATFORM_TRAIN = {key.split(".")[1] for key in set(ALIASES) | DEFERRED if key.startswith("train.")}
PLATFORM_TRAIN |= {"device", "data_dir", "batch_size", "rollout_horizon", "precision"}
BASE_FIELDS = {"rnn_name", "fastdsac_network", "fastdsac_timeout_bootstrap", "fastdsac_eval_mode", "fastdsac_platform_rounding"}


def suite_configuration(config, kind):
    """Replace only the selected suite space, keeping the native platform schema."""
    result = deepcopy(config)
    path = result.get("fastdsac_experiments_config")
    if path:
        with open(path, encoding="utf-8") as file:
            spaces = json.load(file)
        if (not isinstance(spaces, dict) or set(spaces) - {"sweep", "controlled_exp"}
                or kind not in spaces):
            raise pufferlib.APIUsageError("Experiment JSON requires the selected sweep/controlled_exp space")
        result[kind] = spaces[kind]
    space = result.get(kind)
    if not isinstance(space, dict) or not space:
        raise pufferlib.APIUsageError(f"Missing explicit {kind} space; use --fastdsac-experiments-config")
    if kind == "controlled_exp":
        for section in space.values():
            if not isinstance(section, dict):
                raise pufferlib.APIUsageError("controlled_exp sections must contain parameter dictionaries")
            for parameter in section.values():
                if (not isinstance(parameter, dict) or not isinstance(parameter.get("values"), (list, tuple))
                        or not parameter["values"]):
                    raise pufferlib.APIUsageError("Each controlled_exp parameter requires a nonempty values list")
    return result


def _read(config, path):
    section, name = path.split(".")
    return config[section][name]


def _write(config, path, value):
    section, name = path.split(".")
    config.setdefault(section, {})[name] = value


def initialize_suite(config, paths):
    """Validate declared controls before experiments; make only missing containers."""
    if config.get("fastdsac_load_mode", "weights") != "weights":
        raise pufferlib.APIUsageError("Experiment suites require independent runs; use weights instead of learner resume")
    native = {field.name for field in fields(BaseArgs)} - INACTIVE_NATIVE
    for path in paths:
        parts = path.split(".")
        if len(parts) != 2:
            raise pufferlib.APIUsageError(f"Suite parameters require section.field: {path}")
        section, name = parts
        allowed = ((section == "fastdsac" and name in native)
                   or (section == "fastdsac_per" and name in FIELDS)
                   or (section == "train" and name in PLATFORM_TRAIN)
                   or (section == "policy" and name in ("input_size", "hidden_size"))
                   or (section == "rnn" and name in ("input_size", "hidden_size"))
                   or (section == "base" and name in BASE_FIELDS)
                   or (section == "eval" and name in config["eval"] and name != "wosac_aggregate_results")
                   or (section == "env" and name in config["env"]
                       and name not in ("uses_memory", "memory_size", "capture_transitions", "seed"))
                   or (section == "vec" and name in config["vec"] and name not in ("batch_size", "seed")))
        if not allowed:
            raise pufferlib.APIUsageError(f"Unsupported or ineffective FastDSAC suite control: {path}; use a native/PER field or supported platform alias")
        if not isinstance(config.setdefault(section, {}), dict):
            raise pufferlib.APIUsageError(f"Suite parameter section must be a dictionary: {section}")


def prepare_trial(config, paths, kind):
    """Register every declared parameter, including values equal to defaults."""
    declared = set(config.get("_explicit_config_keys", []))
    parameters = {}
    for path in paths:
        value = _read(config, path)
        if isinstance(value, np.generic):
            value = value.item()
        if (not isinstance(value, (int, float, bool, str, type(None)))
                or (isinstance(value, float) and not math.isfinite(value))
                or (kind == "sweep" and value is None)):
            raise pufferlib.APIUsageError(f"Invalid or missing scalar suite suggestion: {path}")
        _write(config, path, value)
        parameters[path] = value
        key = path.removeprefix("base.") if path.startswith("base.") else path
        if path.startswith("base."):
            config[key] = value
        declared.add(key)
        if ((key == "env.lambda_value" and value != 0)
                or (key == "env.fix_lambdas" and value is not True)
                or (key in ("env.obs_partner_noise_pos", "env.obs_partner_noise_speed") and value != 0)
                or (key == "env.dynamics_model" and value != "delta_local")
                or (key == "env.action_type" and value != "continuous")
                or (key == "env.async_resets" and value is not True)
                or (key == "env.reg_mode" and value not in (None, "None"))
                or (key == "eval.backend" and value != "PufferEnv")):
            raise pufferlib.APIUsageError(f"Suite suggestion violates the current native integration contract: {path}={value}")
    config["_explicit_config_keys"] = sorted(declared)
    explicit_keys(config)
    config["fastdsac_experiment"] = {"suite": kind, "parameters": parameters}


def _space_paths(space, prefix=""):
    result = []
    for name, node in space.items():
        if not prefix and name in ("method", "metric", "goal", "downsample"):
            continue
        path = prefix + name
        if not isinstance(node, dict):
            raise pufferlib.APIUsageError(f"Invalid sweep space: {path}")
        if "distribution" in node:
            result.append(path)
        else:
            result.extend(_space_paths(node, path + "."))
    return result


def _train_trial(train_fn, env_name, trial):
    # The native learner seeds its own RNGs. Keep the searcher's CPU random
    # streams independent of the amount of training or evaluation in a trial.
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        return train_fn(env_name, args=trial)
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])


class CarbsInterface:
    """Translate dotted platform paths to the native Carbs train/env interface."""
    def __init__(self, space, paths, max_cost):
        self.paths = {f"parameter_{index}": path for index, path in enumerate(paths)}
        self.space = {}
        for name, path in self.paths.items():
            node = space
            for part in path.split("."):
                node = node[part]
            self.space[name] = deepcopy(node)
        goal = space["goal"]
        if goal not in ("maximize", "minimize"):
            raise ValueError("sweep.goal must be maximize or minimize")
        self.sign = 1 if goal == "maximize" else -1
        self.searcher = pufferlib.sweep.Carbs(self.space, max_suggestion_cost=max_cost)

    def suggest(self, config):
        translated = {"sweep": {"train": self.space, "env": {}}, "train": {}, "env": {}}
        self.searcher.suggest(translated)
        for name, path in self.paths.items():
            _write(config, path, translated["train"][name])

    def observe(self, config, score, cost):
        return self.searcher.observe(config, self.sign * score, cost)


def sweep(env_name, args, *, train_fn, downsample_fn):
    if not args["wandb"] and not args["neptune"]:
        raise pufferlib.APIUsageError("Sweeps require either wandb or neptune")
    template = suite_configuration(args, "sweep")
    space = template["sweep"]
    paths = _space_paths(space)
    if not paths:
        raise pufferlib.APIUsageError("FastDSAC sweep requires an explicit nonempty search space")
    initialize_suite(template, paths)
    method = space["method"]
    if method not in ("Random", "ParetoGenetic", "Protein", "Carbs"):
        raise pufferlib.APIUsageError("Unknown FastDSAC sweep method")
    points = space["downsample"]
    if type(points) is not int or points < 0:
        raise pufferlib.APIUsageError("sweep.downsample must be a nonnegative integer")
    target = space["metric"]
    search_config = deepcopy(space)
    search_config.pop("method")
    # Match the platform search seed, once; do not restart Random every trial.
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    searcher = (CarbsInterface(space, paths, template["max_suggestion_cost"]) if method == "Carbs"
                else getattr(pufferlib.sweep, method)(search_config))
    for index in range(template["max_runs"]):
        trial = deepcopy(template)
        for path in paths:
            _write(trial, path, None)
        searcher.suggest(trial)
        prepare_trial(trial, paths, "sweep")
        logs = _train_trial(train_fn, env_name, trial)
        rows = [row for row in logs if target in row][-5:]
        if not rows:
            raise pufferlib.APIUsageError(f"Sweep metric was not recorded: {target}; enable its evaluation or choose a recorded metric")
        columns = []
        for field in (target, "uptime", "agent_steps", "fastdsac/vector_steps"):
            values = [row[field] for row in rows]
            if any(not math.isfinite(float(value)) for value in values):
                raise pufferlib.APIUsageError(f"Nonfinite sweep observation: {field}")
            columns.append(downsample_fn(values, points))
        print(f"Run {index + 1} | {target} avg: {np.mean(columns[0]):.4f}")
        for score, cost, agent_step, vector_step in zip(*columns):
            observed = deepcopy(trial)
            # Partial observations keep the units of the selected budget axis.
            if "fastdsac.total_timesteps" in paths:
                observed["fastdsac"]["total_timesteps"] = vector_step
            else:
                observed["train"]["total_timesteps"] = agent_step
            observed["fastdsac_observation"] = {"agent_steps": agent_step, "vector_steps": vector_step}
            searcher.observe(observed, score, cost)
