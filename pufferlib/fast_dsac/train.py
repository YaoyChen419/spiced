"""Minimal SPiCED training dispatch for the unchanged native FastDSAC learner.

Evaluation/checkpoint loading is a separate lifecycle task. This native baseline
uses complete vector steps rather than introducing a new async update schedule.
"""
import copy
from dataclasses import asdict, fields
import json
import os
import random

import numpy as np
import torch
from torch.amp import autocast

import pufferlib
from .config import BaseArgs
from .drive_adapter import DriveTransitions
from .learner import build_fastdsac
from .replay_adapter import DriveReplay
from .utils import mark_step


def _configuration(env_name, full_args):
    if env_name != "puffer_drive":
        raise pufferlib.APIUsageError("This adapter is for SPiCED puffer_drive")
    path = full_args.get("fastdsac_config")
    if not path:
        raise pufferlib.APIUsageError("Provide --fastdsac-config with an explicitly reviewed native JSON config")
    with open(path, encoding="utf-8") as file:
        overrides = json.load(file)
    allowed = {field.name for field in fields(BaseArgs)}
    if not isinstance(overrides, dict) or set(overrides) - allowed:
        raise pufferlib.APIUsageError("FastDSAC JSON must contain only native BaseArgs fields")
    if any(key not in overrides for key in ("buffer_size", "total_timesteps", "seed")):
        raise pufferlib.APIUsageError("Explicitly specify replay depth, native vector-iteration budget and seed")
    if any(overrides.get(key) != 0 for key in ("eval_interval", "render_interval", "save_interval")):
        raise pufferlib.APIUsageError("This integration requires explicit zero eval/render/save intervals; lifecycle is pending 1E")
    if overrides.get("use_wandb") is not False:
        raise pufferlib.APIUsageError("This integration requires use_wandb=False; external logging is pending 1E")
    args = BaseArgs(**overrides)
    if args.use_domain_randomization or args.use_push_randomization or args.use_tuned_reward:
        raise pufferlib.APIUsageError("Humanoid/Playground task overrides do not define SPiCED semantics")
    if any(type(getattr(args, key)) is not int or getattr(args, key) <= 0
           for key in ("buffer_size", "total_timesteps", "batch_size", "num_updates", "policy_frequency")):
        raise pufferlib.APIUsageError("Native sizes, update counts and vector-iteration budget must be positive integers")
    if type(args.learning_starts) is not int or args.learning_starts < 0:
        raise pufferlib.APIUsageError("learning_starts must be a nonnegative native vector-iteration count")
    if args.num_steps != 1:
        raise pufferlib.APIUsageError("This integration supports the native one-step baseline only")
    if args.reward_normalization:
        raise pufferlib.APIUsageError("This baseline supports native reward_normalization=False; masked reward statistics need a separate contract")
    if args.checkpoint_path or full_args.get("load_model_path") or full_args.get("load_id"):
        raise pufferlib.APIUsageError("FastDSAC checkpoint loading is pending 1E")
    if full_args.get("wandb") or full_args.get("neptune") or "LOCAL_RANK" in os.environ:
        raise pufferlib.APIUsageError("This integration supports local single-device training; external logger lifecycle is pending 1E")
    config = copy.deepcopy(full_args)
    config["fastdsac_requested"] = asdict(args)
    env = config["env"]
    if env["dynamics_model"] != "delta_local":
        raise pufferlib.APIUsageError("This integration contract uses delta_local")
    if env.get("lambda_value", 0) != 0 or not env.get("fix_lambdas", True):
        raise pufferlib.APIUsageError("The native FastDSAC baseline does not add an anchor loss")
    if config["vec"].get("backend", "Multiprocessing") not in ("Multiprocessing", "Serial"):
        raise pufferlib.APIUsageError("This integration supports Multiprocessing or Serial vectorization")
    # Explicit interface projection, independent of PPO's train hyperparameters.
    config["rnn_name"] = None
    config["train"]["use_rnn"] = False
    env.update(action_type="continuous", uses_memory=False, memory_size=0,
               capture_transitions=True, reg_mode="None")
    config["vec"]["batch_size"] = config["vec"]["num_envs"]
    config["vec"]["seed"] = args.seed
    args.env_name = env_name
    device = torch.device(config["train"]["device"])
    if device.type not in ("cpu", "cuda"):
        raise pufferlib.APIUsageError("This integration supports CPU or CUDA")
    args.cuda = device.type == "cuda"
    args.device_rank = device.index or 0
    return args, config, device


def train(env_name, full_args, vecenv=None, policy=None, logger=None):
    from pufferlib.pufferl import load_env, NoLogger

    if policy is not None:
        raise pufferlib.APIUsageError("The native FastDSAC baseline constructs its own actor and critics")
    args, config, device = _configuration(env_name, full_args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    if args.cuda and not torch.cuda.is_available():
        raise pufferlib.APIUsageError("CUDA was requested but is unavailable")
    owns_env = vecenv is None
    vecenv = vecenv or load_env(env_name, config)
    try:
        transitions = DriveTransitions(vecenv, device)
        args.num_envs = transitions.num_agents
        config["fastdsac_effective"] = asdict(args)
        config["fastdsac_interface"] = {
            "logical_step": "one complete vector return",
            "receive_agents": args.num_envs,
            "batch_size_projection": "vec.batch_size = vec.num_envs",
            "source_vector_batch_size": full_args["vec"].get("batch_size"),
            "effective_vector_batch_size": config["vec"]["batch_size"],
            "reward": "SPiCED clip[-1,1] then native normalization",
            "replay_storage_bytes": args.num_envs * args.buffer_size * (
                4 * (2 * transitions.n_obs + transitions.n_act + 1) + 8 + 8 + 1
            ),
        }
        print(json.dumps({key: config[key] for key in
                          ("fastdsac_requested", "fastdsac_effective", "fastdsac_interface", "env", "vec")}, indent=2))
        learner = build_fastdsac(args, transitions.n_obs, transitions.n_act, device)
        replay = DriveReplay(args.num_envs, args.buffer_size, transitions.n_obs,
                             transitions.n_act, args.gamma, device)
        logger = logger or NoLogger(config)
        observations = transitions.reset(args.seed)
        received = valid_received = sampled = trained = actor_samples = q_updates = actor_updates = 0
        all_logs = []
        for global_step in range(args.total_timesteps):
            mark_step()
            active = torch.as_tensor(np.flatnonzero(transitions.active), device=device)
            actions = torch.zeros((args.num_envs, transitions.n_act), device=device)
            if active.numel():
                with torch.no_grad(), autocast(device_type=learner.amp_device_type,
                                               dtype=learner.amp_dtype, enabled=learner.amp_enabled):
                    norm_obs = learner.normalize_obs(observations[active])
                    proposals, _ = learner.policy(obs=norm_obs)
                    actions[active] = proposals.float()
            data, valid = transitions.step(actions)
            replay.extend(data, valid)
            observations = transitions.observations
            received += args.num_envs
            valid_received += int(valid.sum().item())
            metrics = None
            if global_step > args.learning_starts:
                for update_index in range(args.num_updates):
                    batch = replay.sample(max(1, args.batch_size // args.num_envs))
                    sampled += replay.last_sampled
                    if batch.numel() == 0:
                        continue
                    metrics = learner.update(batch, global_step, update_index, metrics)
                    trained += batch.numel()
                    q_updates += 1
                    if (update_index % args.policy_frequency == 1 if args.num_updates > 1
                            else global_step % args.policy_frequency == 0):
                        actor_updates += 1
                        actor_samples += batch.numel()
            learner.step_schedulers()
            if global_step % 100 == 0 or global_step + 1 == args.total_timesteps:
                logs = {key: value.detach().float().mean().item()
                        for key, value in (metrics.items() if metrics is not None else ())}
                # Update counts are learner calls, not confirmed FP16 scaler-applied steps.
                logs.update(vector_steps=global_step + 1, agent_slots=received,
                            valid_transitions=valid_received, replay_draws=sampled,
                            learned_samples=trained, actor_samples=actor_samples,
                            q_updates=q_updates, actor_updates=actor_updates,
                            alpha_updates=actor_updates,
                            q_sample_utd=trained / max(1, valid_received),
                            actor_sample_utd=actor_samples / max(1, valid_received),
                            proposal_sample_utd=sampled / max(1, received))
                logger.log(logs, step=received)
                all_logs.append(logs)
        # Checkpoint/evaluator/logger-artifact lifecycle is a separate 1E task.
        return all_logs
    finally:
        if owns_env:
            vecenv.close()
