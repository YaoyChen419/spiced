"""Minimal SPiCED training dispatch for the unchanged native FastDSAC learner.

This native baseline uses complete vector steps. Checkpoints and evaluation are
platform lifecycle adapters; the learner and network computations stay upstream.
"""
import copy
from collections import defaultdict
from pathlib import Path
from uuid import uuid4
from dataclasses import asdict, fields
import json
import os
import random

import numpy as np
import torch
from torch.amp import autocast

import pufferlib
from pufferlib.drive_encoder import drive_encoder_config
from .architecture import ARCHITECTURES, model_spec
from .checkpoint import read_checkpoint, resolve_path, restore_checkpoint, save_checkpoint
from .config import BaseArgs
from .evaluate import run_evaluation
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
    args = BaseArgs(**overrides)
    if args.use_domain_randomization or args.use_push_randomization or args.use_tuned_reward:
        raise pufferlib.APIUsageError("Humanoid/Playground task overrides do not define SPiCED semantics")
    if any(type(getattr(args, key)) is not int or getattr(args, key) <= 0
           for key in ("buffer_size", "total_timesteps", "batch_size", "num_updates", "policy_frequency")):
        raise pufferlib.APIUsageError("Native sizes, update counts and vector-iteration budget must be positive integers")
    if type(args.learning_starts) is not int or args.learning_starts < 0:
        raise pufferlib.APIUsageError("learning_starts must be a nonnegative native vector-iteration count")
    if any(type(getattr(args, key)) is not int or getattr(args, key) < 0
           for key in ("eval_interval", "render_interval", "save_interval")):
        raise pufferlib.APIUsageError("Lifecycle intervals must be nonnegative native vector-iteration counts")
    if args.num_steps != 1:
        raise pufferlib.APIUsageError("This integration supports the native one-step baseline only")
    if args.reward_normalization:
        raise pufferlib.APIUsageError("This baseline supports native reward_normalization=False; masked reward statistics need a separate contract")
    if "LOCAL_RANK" in os.environ:
        raise pufferlib.APIUsageError("FastDSAC currently supports single-device training")
    if full_args.get("load_id"):
        raise pufferlib.APIUsageError("Download the artifact first and provide a local checkpoint path")
    if (full_args.get("wandb") or args.use_wandb) and full_args.get("neptune"):
        raise pufferlib.APIUsageError("Select only one external logger")
    network = full_args.get("fastdsac_network") or "native_mlp"
    if network not in ARCHITECTURES:
        raise pufferlib.APIUsageError("FastDSAC network must be native_mlp or drive")
    if network == "drive" and args.obs_normalization is not False:
        raise pufferlib.APIUsageError("Drive requires explicit obs_normalization=False in FastDSAC JSON")
    config = copy.deepcopy(full_args)
    config["fastdsac_network"] = network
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
    from pufferlib.pufferl import load_env, NoLogger, WandbLogger, NeptuneLogger

    if policy is not None:
        raise pufferlib.APIUsageError("The native FastDSAC baseline constructs its own actor and critics")
    args, config, device = _configuration(env_name, full_args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    if args.cuda and not torch.cuda.is_available():
        raise pufferlib.APIUsageError("CUDA was requested but is unavailable")
    checkpoint_path = (resolve_path(config) if args.checkpoint_path or config.get("load_model_path") else None)
    checkpoint = read_checkpoint(checkpoint_path) if checkpoint_path else None
    owns_logger = logger is None
    final_path = None
    owns_env = vecenv is None
    vecenv = vecenv or load_env(env_name, config)
    try:
        transitions = DriveTransitions(vecenv, device)
        args.num_envs = transitions.num_agents
        config["fastdsac_effective"] = asdict(args)
        encoder_config = None
        if config["fastdsac_network"] == "drive":
            encoder_config = drive_encoder_config(vecenv.driver_env,
                input_size=config["policy"]["input_size"], hidden_size=config["policy"]["hidden_size"])
        config["fastdsac_model_spec"] = model_spec(args, transitions.n_obs, encoder_config)
        config["fastdsac_interface"] = {
            "logical_step": "one complete vector return",
            "receive_agents": args.num_envs,
            "batch_size_projection": "vec.batch_size = vec.num_envs",
            "source_vector_batch_size": full_args["vec"].get("batch_size"),
            "effective_vector_batch_size": config["vec"]["batch_size"],
            "checkpoint_restart": "learner state; simulator reset and replay warmup",
            "eval_policy_mode": config.get("fastdsac_eval_mode", "stochastic"),
            "lifecycle_interval_unit": "complete vector iterations; zero disables periodic calls",
            "reward": "SPiCED clip[-1,1] then native normalization",
            "replay_storage_bytes": args.num_envs * args.buffer_size * (
                4 * (2 * transitions.n_obs + transitions.n_act + 1) + 8 + 8 + 1
            ),
        }
        print(json.dumps({key: config[key] for key in
                          ("fastdsac_requested", "fastdsac_effective", "fastdsac_model_spec", "fastdsac_interface", "env", "vec")}, indent=2))
        learner = build_fastdsac(args, transitions.n_obs, transitions.n_act, device,
                                 encoder_config=encoder_config)
        replay = DriveReplay(args.num_envs, args.buffer_size, transitions.n_obs,
                             transitions.n_act, args.gamma, device)
        observations = transitions.reset(args.seed)
        start_step, counters = 0, {}
        if checkpoint is not None:
            start_step, counters = restore_checkpoint(checkpoint, learner, config,
                                                      vecenv.driver_env, config.get("fastdsac_load_mode", "weights"))
            print("FastDSAC load: new simulator and empty replay; fresh collection warmup applies")
        received, valid_received, sampled, trained, actor_samples, q_updates, actor_updates = (
            counters.get(key, 0) for key in ("received", "valid_received", "sampled", "trained",
                                            "actor_samples", "q_updates", "actor_updates"))
        if logger is None:
            logger_type = (WandbLogger if config.get("wandb") or args.use_wandb else
                           NeptuneLogger if config.get("neptune") else NoLogger)
            logger = logger_type(config)
        directory = Path(config["train"]["data_dir"]) / f"puffer_drive_fastdsac_{config['fastdsac_network']}_{logger.run_id}_{uuid4().hex[:8]}"
        directory.mkdir(parents=True, exist_ok=False)
        print(f"FastDSAC artifacts: {directory.resolve()}")
        (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        environment_stats = defaultdict(list)
        all_logs = []
        for collection_step, global_step in enumerate(range(start_step, args.total_timesteps)):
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
            for info in transitions.last_environment_infos:
                for key, value in pufferlib.unroll_nested_dict(info):
                    if np.isscalar(value) and isinstance(value, (int, float, np.number)):
                        environment_stats[key].append(float(value))
            metrics = None
            # A resumed learner cannot sample a missing historical replay pool.
            if global_step > args.learning_starts and collection_step > args.learning_starts:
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
            next_step = global_step + 1
            counters = dict(received=received, valid_received=valid_received, sampled=sampled,
                            trained=trained, actor_samples=actor_samples, q_updates=q_updates,
                            actor_updates=actor_updates)
            done = next_step == args.total_timesteps
            due = lambda interval: interval > 0 and (next_step % interval == 0 or done)
            evaluate_due, render_due = due(args.eval_interval), due(args.render_interval)
            evaluation_logs = {}
            if due(args.save_interval) or evaluate_due or render_due or done:
                final_path = save_checkpoint(directory / f"step_{next_step:012d}.pt", learner,
                                             config, vecenv.driver_env, next_step, counters)
            if evaluate_due or render_due:
                result = run_evaluation(final_path, config, directory / f"eval_{next_step:012d}",
                                        render=render_due)
                mode = result["policy_mode"]
                evaluation_logs = {key if mode == "stochastic" else key.replace("eval/", "eval/mean/", 1): value
                                   for key, value in result["metrics"].items()}
                if hasattr(logger, "wandb"):
                    for index, video in enumerate(result["videos"]):
                        evaluation_logs[f"render/{mode}/{index}"] = logger.wandb.Video(video, format="mp4")
            if global_step % 100 == 0 or done or evaluate_due or render_due:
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
                logs.update({"environment/" + key: float(np.mean(values))
                             for key, values in environment_stats.items()})
                environment_stats.clear()
                logs.update({key: value for key, value in evaluation_logs.items()
                             if isinstance(value, (int, float))})
                logger.log({**logs, **evaluation_logs}, step=received)
                with (directory / "metrics.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps(logs) + "\n")
                all_logs.append(logs)
        return all_logs
    finally:
        try:
            if owns_env:
                vecenv.close()
        finally:
            if owns_logger and logger is not None:
                if final_path is not None:
                    logger.close(final_path)
                elif hasattr(logger, "wandb"):
                    logger.wandb.finish(exit_code=1)
                elif hasattr(logger, "neptune"):
                    logger.neptune.stop()
