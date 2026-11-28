"""SPiCED tool adapters for FastDSAC: experiments, profiling and model utilities."""
from copy import deepcopy
from functools import partial
from pathlib import Path
import shutil
import pufferlib
from .settings import ALIASES, DEFERRED, DRIVE_ACTION_DIMS, INACTIVE_NATIVE, explicit_keys, FIELDS
import torch
from dataclasses import fields
import math
import json
import random
import numpy as np
from .config import BaseArgs


def download_checkpoint(config):
    """Read an existing model without initializing or resuming a training run."""
    if bool(config.get("wandb")) == bool(config.get("neptune")):
        raise ValueError("load_id requires exactly one of --wandb or --neptune")
    if config.get("wandb"):
        import wandb

        name = config["load_id"]
        if "/" not in name:
            name = f"{config['wandb_project']}/{name}"
        if ":" not in name:
            name += ":latest"
        artifact = wandb.Api().artifact(name, type="model")
        root = Path(artifact.download()).resolve()
        files = list(root.rglob("*.pt"))
        if len(files) != 1:
            raise ValueError("A FastDSAC model artifact must contain exactly one unified .pt checkpoint")
        return str(files[0])
    from pufferlib.pufferl import NeptuneLogger

    logger = NeptuneLogger(config, config["load_id"], mode="read-only")
    try:
        return logger.download()
    finally:
        logger.neptune.stop()


def export(config, *, path=None, silent=False, vecenv=None, policy=None):
    from .checkpoint import read_checkpoint, resolve_path

    if policy is not None:
        raise pufferlib.APIUsageError("FastDSAC export requires its saved unified checkpoint")
    source = Path(resolve_path(config))
    destination = Path(path) if path is not None else source.with_name(source.stem + "_export.pt")
    if destination.suffix != ".pt":
        raise pufferlib.APIUsageError("FastDSAC exports .pt for FastDSACPolicy/eval; the fixed browser C network cannot consume Gaussian/LSTM .bin weights")
    read_checkpoint(source)
    if destination.resolve() != source.resolve():
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Keep normalization, memory metadata and native tensors byte for byte.
        with destination.open("xb") as output, source.open("rb") as input_file:
            shutil.copyfileobj(input_file, output)
    if not silent:
        print(f"FastDSAC checkpoint export: {destination.resolve()} (Python inference/evaluation)")
    return str(destination.resolve())


def autotune(env_name, config, *, vecenv=None, policy=None):
    if vecenv is not None or policy is not None:
        raise pufferlib.APIUsageError("Autotune owns its temporary environments and uses sampled actions")
    from pufferlib.ocean import env_creator
    from pufferlib import vector
    from .train import _configuration

    native, projected, _, _ = _configuration(env_name, config)
    count = projected["vec"]["num_envs"]
    if type(count) is not int or count <= 0:
        raise ValueError("vec.num_envs must be a positive integer")
    environment = dict(projected["env"], seed=native.seed)
    creator = partial(env_creator(env_name), **environment)
    # Keep the same environment count: optimize backend/workers, never async pools.
    return vector.autotune(creator, batch_size=count, max_envs=count, full_batch=True)


def sanity_config(config, directory, name):
    result = deepcopy(config)
    if result["eval"].get("wosac_realism_eval"):
        raise ValueError("Single sanity maps do not define a WOSAC dataset; disable WOSAC for sanity and evaluate it separately on valid multi-scene data")
    result["eval"].update(map_dir=str(directory), num_eval_maps=1)
    result["wandb_run_name"] = name
    result["fastdsac_sanity"] = {"map": name, "score": "environment/score"}
    return result


class TrainingProfiler:
    def __init__(self, limit):
        if type(limit) is not int or limit <= 0:
            raise pufferlib.APIUsageError("fastdsac_profile_steps must be a positive integer")
        self.limit = limit
        self.iterations = 0
        self.q_updates = 0
        self.profiler = None

    def start(self, device, directory, q_updates):
        self.initial_q_updates = q_updates
        self.q_updates = q_updates
        self.path = directory / "trace.json"
        activities = [torch.profiler.ProfilerActivity.CPU]
        self.sort_by = "self_cpu_time_total"
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
            self.sort_by = "self_cuda_time_total"
        self.profiler = torch.profiler.profile(activities=activities, record_shapes=True)
        self.profiler.start()

    def step(self, q_updates):
        self.q_updates = q_updates
        self.iterations += 1
        self.profiler.step()
        return self.iterations >= self.limit

    def close(self):
        if self.profiler is None:
            return
        profiler, self.profiler = self.profiler, None
        profiler.stop()
        profiler.export_chrome_trace(str(self.path))
        print(profiler.key_averages().table(sort_by=self.sort_by, row_limit=10))
        updates = self.q_updates - self.initial_q_updates
        print(f"FastDSAC profile: {self.iterations} vector iterations, {updates} learner calls; {self.path.resolve()}")
        if updates == 0:
            print("No learner update was captured. Increase --fastdsac-profile-steps to cover warmup and replay readiness.")


def profile(env_name, args, vecenv=None, policy=None):
    from pufferlib.pufferl import NoLogger
    from .train import train

    profiler = TrainingProfiler(args.get("fastdsac_profile_steps", 10))
    try:
        return train(env_name, args, vecenv=vecenv, policy=policy,
                     logger=NoLogger(args), _profiler=profiler)
    finally:
        profiler.close()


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
                or (key == "env.dynamics_model" and value not in DRIVE_ACTION_DIMS)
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
        if not prefix and name in ("method", "metric", "goal", "downsample", "initial_points"):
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
        import pufferlib.sweep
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
    if args.get("fastdsac_pareto_dir"):
        from .pareto_search import sweep as pareto_sweep
        return pareto_sweep(env_name, args, train_fn=train_fn)
    import pufferlib.sweep
    if not any(args.get(name) for name in ("wandb", "neptune", "swanlab")):
        raise pufferlib.APIUsageError("Sweeps require SwanLab, wandb or neptune")
    declared = explicit_keys(args)
    if ("max_runs" not in declared
            or not ({"train.total_timesteps", "fastdsac.total_timesteps"} & declared)):
        raise pufferlib.APIUsageError("Set explicit --max-runs and --train.total-timesteps (or --fastdsac.total-timesteps) before starting a sweep")
    if type(args["max_runs"]) is not int or args["max_runs"] <= 0:
        raise pufferlib.APIUsageError("max_runs must be a positive integer")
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
    initial_count = args.get("fastdsac_sweep_initial_samples", 0)
    if (type(initial_count) is not int or initial_count < 0
            or initial_count >= template["max_runs"]):
        raise pufferlib.APIUsageError("Initial samples must be nonnegative and leave room for the center")
    if initial_count and method != "Protein":
        raise pufferlib.APIUsageError("Stratified initialization is supported only for Protein")
    initial = None
    if initial_count:
        hp = searcher.hyperparameters
        rng = np.random.default_rng(42)
        unit = np.stack([(rng.permutation(initial_count) + rng.random(initial_count)) / initial_count
                         for _ in range(hp.num)], axis=1)
        initial = hp.min_bounds + unit * (hp.max_bounds - hp.min_bounds)
    for index in range(template["max_runs"]):
        trial = deepcopy(template)
        for path in paths:
            _write(trial, path, None)
        if initial is not None and 1 <= index <= initial_count:
            searcher.hyperparameters.to_dict(initial[index - 1], trial)
        else:
            searcher.suggest(trial)
        if initial is not None:
            trial["fastdsac_search_phase"] = ("center" if index == 0 else
                                             "stratified" if index <= initial_count else "protein")
        trial_paths = list(paths)
        # Searching a start rate alone must not silently add LR annealing.
        for role in ("actor", "critic"):
            start = f"fastdsac.{role}_learning_rate"
            end = start + "_end"
            if start in paths and end not in paths and end not in declared:
                _write(trial, end, _read(trial, start))
                trial_paths.append(end)
        prepare_trial(trial, trial_paths, "sweep")
        trial["swanlab_run_name"] = f"{template.get('swanlab_run_name') or 'FastDSAC-sweep'}-trial-{index + 1:03d}"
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
