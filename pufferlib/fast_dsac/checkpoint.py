"""Versioned SPiCED checkpoints; simulator/replay state is deliberately not serialized."""
import copy
from dataclasses import asdict
import os
from pathlib import Path
import random

import numpy as np
import torch

from .settings import ARCHITECTURES, SHARED_ARCHITECTURE, SHARED_ARCHITECTURES, IDM_ARCHITECTURE, checkpoint_model_spec, checkpoint_collection_spec
from .settings import checkpoint_replay_spec

SCHEMA_VERSION = 5

SOURCE = "7c916b430d474ee80df0dc391ddfd1c90c50bbe0"
PLATFORM_SOURCE = "c8ea358305e76615018d7adf1f82a886450f09c5"
MODULES = ("actor", "qnet", "qnet_target", "obs_normalizer",
           "critic_obs_normalizer", "reward_normalizer")
OPTIMIZERS = ("q_optimizer", "actor_optimizer", "alpha_optimizer")
SCHEDULERS = ("q_scheduler", "actor_scheduler", "alpha_scheduler")


def state_names(architecture):
    """Shared memory is saved once, with one optimizer/scheduler state."""
    if architecture in SHARED_ARCHITECTURES:
        return (("shared_model", "target_model", "obs_normalizer", "critic_obs_normalizer", "reward_normalizer"),
                OPTIMIZERS + ("shared_optimizer",), SCHEDULERS + ("shared_scheduler",))
    return MODULES, OPTIMIZERS, SCHEDULERS


def schema_version(architecture):
    return 7 if architecture == IDM_ARCHITECTURE else 6 if architecture == SHARED_ARCHITECTURE else SCHEMA_VERSION


def read_checkpoint(path):
    # Only load trusted local checkpoints: native optimizer/RNG objects need pickle.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or (
        checkpoint.get("algorithm"), checkpoint.get("algorithm_source"), checkpoint.get("platform_source")
    ) != ("fastdsac", SOURCE, PLATFORM_SOURCE):
        raise ValueError("Expected a source-identified FastDSAC SPiCED checkpoint")
    from .idm_loss import regularization_spec
    if checkpoint.get('architecture') == IDM_ARCHITECTURE:
        recorded = checkpoint.get('idm_regularization')
        expected = regularization_spec(recorded)
        configured = checkpoint['full_args'].get('fastdsac_idm_regularization')
        if ((recorded is not None and recorded != expected)
                or (configured is not None and configured != expected)
                or (recorded is not None and configured is None)):
            raise ValueError('IDM regularization checkpoint metadata is inconsistent')
    checkpoint_model_spec(checkpoint)
    checkpoint_collection_spec(checkpoint)
    checkpoint_replay_spec(checkpoint)
    if checkpoint["architecture"] in SHARED_ARCHITECTURES:
        for key, names in zip(("modules", "optimizers", "schedulers"), state_names(checkpoint["architecture"])):
            if not isinstance(checkpoint.get(key), dict) or set(checkpoint[key]) != set(names):
                raise ValueError(f"Shared checkpoint has inconsistent {key}")
    return checkpoint


def observation_layout(env):
    if getattr(env, "observation_schema", None) is not None:
        return {"schema": env.observation_schema, "layout": asdict(env.producer.layout)}
    return {key: getattr(env, key) for key in ("ego_features", "partner_features", "road_features",
                                             "max_partner_objects", "max_road_objects", "uses_memory", "memory_size")}


def validate_spaces(checkpoint, env):
    spec = checkpoint["spaces"]
    obs = env.single_observation_space
    act = env.single_action_space
    if (tuple(obs.shape) != tuple(spec["observation_shape"])
            or tuple(act.shape) != tuple(spec["action_shape"])
            or str(obs.dtype) != spec["observation_dtype"]
            or str(act.dtype) != spec["action_dtype"]
            or not np.array_equal(act.low, spec["action_low"])
            or not np.array_equal(act.high, spec["action_high"])):
        raise ValueError("Checkpoint observation/action contract differs from the environment")
    layout = (observation_layout(env) if checkpoint["architecture"] == IDM_ARCHITECTURE else
              {key: getattr(env, key) for key in checkpoint["spaces"]["observation_layout"]})
    if layout != checkpoint["spaces"]["observation_layout"]:
        raise ValueError("Checkpoint observation feature layout differs from the environment")
    saved_env = checkpoint["full_args"]["env"]
    if env.dynamics_model != saved_env["dynamics_model"]:
        raise ValueError("Checkpoint dynamics model differs from the environment")


def save_checkpoint(path, learner, config, env, next_step, counters, *, collection_progress=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    obs, act = env.single_observation_space, env.single_action_space
    modules, optimizers, schedulers = state_names(learner.model_spec["architecture"])
    state = {
        "anchor": copy.deepcopy(config.get("fastdsac_anchor")),
        "idm_regularization": copy.deepcopy(learner.idm_regularization),
        "algorithm": "fastdsac", "schema_version": schema_version(learner.model_spec["architecture"]),
        "replay_spec": copy.deepcopy(config["fastdsac_replay_spec"]),
        "collection_spec": copy.deepcopy(config["fastdsac_collection_spec"]),
        "collection_progress": copy.deepcopy(collection_progress),
        "architecture": learner.model_spec["architecture"],
        "model_spec": copy.deepcopy(learner.model_spec), "algorithm_source": SOURCE,
        "platform_source": PLATFORM_SOURCE,
        "args": asdict(learner.args), "full_args": copy.deepcopy(config),
        "spaces": {"observation_shape": tuple(obs.shape), "action_shape": tuple(act.shape),
                   "observation_dtype": str(obs.dtype), "action_dtype": str(act.dtype),
                   "action_low": act.low.copy(), "action_high": act.high.copy(),
                   "observation_layout": observation_layout(env)},
        "modules": {name: getattr(learner, name).state_dict() for name in modules},
        "optimizers": {name: getattr(learner, name).state_dict() for name in optimizers},
        "schedulers": {name: getattr(learner, name).state_dict() for name in schedulers},
        "log_alpha": learner.log_alpha.detach(),
        "meanstd": {name: learner.meanstd.get(name) for name in ("mean_std1", "mean_std2")},
        "scaler": learner.scaler.state_dict(),
        "next_step": next_step, "counters": dict(counters),
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(learner.device) if learner.args.cuda else None},
        "restart_contract": "learner state only; new simulator, empty replay and zero collection memory require fresh warmup; collection_progress is descriptive only",
    }
    if learner.model_spec["architecture"] in SHARED_ARCHITECTURES:
        state["shared_trunk_gradient_owner"] = learner.shared_trunk_gradient_owner
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return str(path)


def _to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    return value


def _restore_optimizer_state(optimizer, saved, device):
    state = copy.deepcopy(saved)
    for group, current in zip(state["param_groups"], optimizer.param_groups):
        # Backends belong to this runtime. Keep moments, steps and scheduled LR,
        # but let load_state_dict place step tensors for the selected backend.
        for key in ("fused", "foreach"):
            group[key] = current.get(key)
        for key in ("lr", "initial_lr"):
            if isinstance(group.get(key), torch.Tensor):
                group[key] = group[key].to(device)
    optimizer.load_state_dict(state)


def restore_checkpoint(checkpoint, learner, config, env, mode):
    validate_spaces(checkpoint, env)
    if checkpoint_model_spec(checkpoint) != learner.model_spec:
        raise ValueError("Checkpoint architecture or encoder settings differ from the learner")
    if checkpoint_collection_spec(checkpoint) != config["fastdsac_collection_spec"]:
        raise ValueError("Checkpoint timeout or memory collection settings differ from this run")
    current, saved = asdict(learner.args), checkpoint["args"]
    if mode == 'resume' and learner.model_spec['architecture'] == IDM_ARCHITECTURE:
        from .idm_loss import regularization_spec
        if regularization_spec(checkpoint.get('idm_regularization')) != learner.idm_regularization:
            raise ValueError('Resume requires identical IDM regularization settings; use weights for a new experiment')
    if mode == "resume" and checkpoint.get("anchor") is not None:
        if checkpoint["anchor"] != config.get("fastdsac_anchor"):
            raise ValueError("Resume requires identical BC anchor identity and regularization")
    # Weights initialization may change the run budget, but never the network definition.
    keys = {"actor_hidden_dim", "critic_hidden_dim", "obs_normalization",
            "std_min", "std_max", "log_std_init", "v_min", "v_max"}
    if mode == "resume":
        if (learner.model_spec["architecture"] in SHARED_ARCHITECTURES
                and checkpoint.get("shared_trunk_gradient_owner") != learner.shared_trunk_gradient_owner):
            raise ValueError("Learner resume requires identical shared trunk gradient ownership; use weights for a new experiment")
        if checkpoint_replay_spec(checkpoint) != config["fastdsac_replay_spec"]:
            raise ValueError("Learner resume requires identical PER semantics and settings")
        keys = set(current) - {"cuda", "device_rank", "checkpoint_path", "use_wandb",
                               "project", "exp_name", "eval_interval", "render_interval", "save_interval"}
        if config["env"] != checkpoint["full_args"]["env"]:
            raise ValueError("Learner resume requires the same SPiCED environment configuration")
    keys -= {"anchor_path", "anchor_lambda"}
    mismatches = [key for key in sorted(keys) if current[key] != saved[key]]
    if mismatches:
        raise ValueError(f"Checkpoint configuration differs: {mismatches}")
    modules, optimizers, schedulers = state_names(learner.model_spec["architecture"])
    if mode == "weights":
        for name in modules:
            if name == "reward_normalizer":
                continue
            getattr(learner, name).load_state_dict(checkpoint["modules"][name], strict=True)
        return 0, {}
    if mode != "resume":
        raise ValueError("Load mode must be weights or resume")
    if not 0 <= checkpoint["next_step"] < learner.args.total_timesteps:
        raise ValueError("Checkpoint has no remaining native vector iterations in this budget")
    for name in modules:
        getattr(learner, name).load_state_dict(checkpoint["modules"][name], strict=True)
    with torch.no_grad():
        learner.log_alpha.copy_(checkpoint["log_alpha"].to(learner.device))
    for key, value in checkpoint["meanstd"].items():
        learner.meanstd[key] = _to_device(value, learner.device)
    for name in optimizers:
        optimizer = getattr(learner, name)
        _restore_optimizer_state(optimizer, checkpoint["optimizers"][name], learner.device)
    for name in schedulers:
        getattr(learner, name).load_state_dict(_to_device(checkpoint["schedulers"][name], learner.device))
    learner.scaler.load_state_dict(checkpoint["scaler"])
    random.setstate(checkpoint["rng"]["python"])
    np.random.set_state(checkpoint["rng"]["numpy"])
    torch.set_rng_state(checkpoint["rng"]["torch"])
    if learner.args.cuda and checkpoint["rng"]["cuda"] is not None:
        torch.cuda.set_rng_state(checkpoint["rng"]["cuda"], learner.device)
    return checkpoint["next_step"], dict(checkpoint["counters"])


def resolve_path(config):
    explicit = config.get("load_model_path")
    native = config.get("fastdsac_effective", {}).get("checkpoint_path")
    if not native and config.get("fastdsac_config"):
        import json
        with open(config["fastdsac_config"], encoding="utf-8") as file:
            native = json.load(file).get("checkpoint_path")
    if explicit and native and Path(explicit).resolve() != Path(native).resolve():
        raise ValueError("Conflicting platform and native checkpoint paths")
    path = explicit or native
    if config.get("load_id"):
        if path:
            raise ValueError("Select a local checkpoint or load_id, not both")
        from .tools import download_checkpoint
        path = download_checkpoint(config)
    if path == "latest":
        paths = list(Path(config["train"]["data_dir"]).glob("puffer_drive_fastdsac_*/*.pt"))
        selection = config.get("fastdsac_network")
        if selection is not None:
            paths = [path for path in paths
                     if read_checkpoint(path)["architecture"] == ARCHITECTURES[selection]]
        if not paths:
            raise ValueError("No local FastDSAC checkpoints found for the requested network")
        path = max(paths, key=lambda item: item.stat().st_mtime_ns)
    if not path:
        raise ValueError("FastDSAC loading requires an explicit checkpoint path")
    return str(Path(path).resolve())


def log_checkpoint_artifact(logger, path, model_spec, next_step, counters, *, kind="periodic"):
    """Publish an already saved unified checkpoint using native SPiCED artifact types."""
    if getattr(logger, "swanlab", None) is not None:
        if kind not in ("periodic", "final", "interrupted"):
            raise ValueError("Unknown checkpoint artifact kind")
        logger.checkpoint(path)
        return
    wandb = getattr(logger, "wandb", None)
    if wandb is None:
        return
    if kind not in ("periodic", "final", "interrupted"):
        raise ValueError("Unknown checkpoint artifact kind")
    periodic = kind == "periodic"
    # Use vector steps for unique snapshot names; do not call them PPO epochs.
    name = f"checkpoint-{logger.run_id}-step{next_step:012d}" if periodic else logger.run_id
    artifact = wandb.Artifact(name, type="checkpoint" if periodic else "model", metadata={
        "algorithm": "fastdsac", "schema_version": schema_version(model_spec["architecture"]),
        "global_step": counters["agent_steps"],
        "agent_steps_scope": counters["agent_steps_scope"],
        "vector_steps": next_step, "agent_slots": counters["received"],
        "q_updates": counters["q_updates"], "actor_updates": counters["actor_updates"],
        "snapshot_kind": kind, "architecture": model_spec["architecture"],
        "model_spec": model_spec, "checkpoint_file": Path(path).name,
        "restart_contract": "learner state only; reset simulator, replay and collection memory",
    })
    # The atomic .pt already contains weights, all optimizers, schedulers and RNG.
    # Do not reload/reserialize it or create a second trainer-state payload.
    artifact.add_file(str(path))
    wandb.run.log_artifact(artifact)
