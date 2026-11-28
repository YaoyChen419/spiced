"""Minimal SPiCED training dispatch for the unchanged native FastDSAC learner.

Native update clocks count total-agent slot budgets over partial worker returns. Checkpoints and evaluation are
platform lifecycle adapters; the learner and network computations stay upstream.
"""
import copy
from collections import defaultdict
from pathlib import Path
from uuid import uuid4
from dataclasses import asdict, fields
from itertools import count
import json
import os
import random
import time

import numpy as np
import torch
from torch.amp import autocast

import pufferlib
from pufferlib.drive_encoder import drive_encoder_config
from .settings import ARCHITECTURES, RECURRENT_NETWORKS, shared_model_spec, model_spec, collection_spec, checkpoint_collection_spec, validate_selection, validate_timeout_selection, select_network, recurrent_config
from .checkpoint import read_checkpoint, resolve_path, restore_checkpoint, save_checkpoint, log_checkpoint_artifact
from .config import BaseArgs
from .evaluate import run_evaluation
from .collection import DriveTransitions
from .learner import build_fastdsac
from .replay_adapter import DriveReplay
from .settings import configuration as replay_configuration, learning_budget, beta_value
from .settings import DRIVE_ACTION_DIMS, project_native, resolve_vector_units, native_inline
from .utils import mark_step


def _configuration(env_name, full_args):
    if env_name != "puffer_drive":
        raise pufferlib.APIUsageError("This adapter is for SPiCED puffer_drive")
    path = full_args.get("fastdsac_config")
    if path:
        with open(path, encoding="utf-8") as file:
            overrides = json.load(file)
    else:
        overrides = dict(full_args.get("_fastdsac_defaults", {}))
    field_types = {field.name: field.type for field in fields(BaseArgs)}
    allowed = set(field_types)
    if not isinstance(overrides, dict) or set(overrides) - allowed:
        raise pufferlib.APIUsageError("FastDSAC JSON must contain only native BaseArgs fields")
    native_overrides = dict(overrides)
    inline_overrides = native_inline(full_args, field_types)
    overrides.update(inline_overrides)
    overrides, projection = project_native(overrides, full_args)
    required = {"buffer_size", "seed"}
    if "train.total_timesteps" not in projection["values"]:
        required.add("total_timesteps")
    if required - set(overrides):
        raise pufferlib.APIUsageError("Explicitly specify replay depth, native or platform budget, and native or platform seed")
    args = BaseArgs(**overrides)
    if args.use_domain_randomization or args.use_push_randomization or args.use_tuned_reward:
        raise pufferlib.APIUsageError("Humanoid/Playground task overrides do not define SPiCED semantics")
    if any(type(getattr(args, key)) is not int or getattr(args, key) <= 0
           for key in ("buffer_size", "total_timesteps", "batch_size", "num_updates", "policy_frequency")):
        raise pufferlib.APIUsageError("Native sizes, update counts and vector-iteration budget must be positive integers")
    if type(args.alpha_lr_anneal_steps) is not int or args.alpha_lr_anneal_steps < 0:
        raise pufferlib.APIUsageError("alpha_lr_anneal_steps must be a nonnegative agent-step count")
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
    # Explicit platform backend selection supersedes the native W&B default.
    # An explicit --wandb together with --swanlab still fails the mutual guard.
    if full_args.get("swanlab") and not full_args.get("wandb"):
        args.use_wandb = False
    if sum(map(bool, (full_args.get("wandb") or args.use_wandb,
                      full_args.get("neptune"), full_args.get("swanlab")))) > 1:
        raise pufferlib.APIUsageError("Select only one external logger")
    if full_args.get("swanlab") and full_args.get("load_id"):
        raise pufferlib.APIUsageError("SwanLab requires a local --load-model-path; --load-id downloads from W&B")
    checkpoint_path = (resolve_path(full_args) if args.checkpoint_path or full_args.get("load_model_path") or full_args.get("load_id") else None)
    checkpoint = read_checkpoint(checkpoint_path) if checkpoint_path else None
    beta_steps = full_args.get("fastdsac_per_beta_anneal_steps", 0)
    if type(beta_steps) is not int or beta_steps < 0:
        raise ValueError("fastdsac-per-beta-anneal-steps must be a nonnegative integer")
    if checkpoint is not None and full_args.get("fastdsac_load_mode") == "resume":
        if beta_steps != checkpoint["full_args"].get("fastdsac_per_beta_anneal_steps", 0):
            raise ValueError("PER beta horizon differs from checkpoint; start a new run")
    if checkpoint is not None:
        if full_args.get("fastdsac_load_mode", "weights") == "resume":
            saved_projection = checkpoint["full_args"].get("fastdsac_platform_projection", {})
            if projection["ranked_agent_clock"] or saved_projection.get("ranked_agent_clock"):
                if (not projection["ranked_agent_clock"] or not saved_projection.get("ranked_agent_clock")
                        or projection["values"].get("train.total_timesteps") !=
                        saved_projection["values"].get("train.total_timesteps")):
                    raise ValueError("Ranked learner resume requires the same agent-step budget and clock")
        if full_args.get("fastdsac_load_mode", "weights") == "resume" and projection["requires_full_masks"]:
            counts = checkpoint["counters"]
            if counts.get("agent_steps") != counts.get("received"):
                raise ValueError("Platform agent-unit resume requires recorded mask steps equal to received slots; use native units or start a weights experiment")
        validate_timeout_selection(full_args, checkpoint)
    saved_network = (next(key for key, value in ARCHITECTURES.items()
                          if value == checkpoint["architecture"]) if checkpoint is not None else
                     ("native_mlp" if path else full_args.get("_fastdsac_adapter_defaults", {}).get("network", "native_mlp")))
    network = select_network(full_args, saved_network)
    if network not in ARCHITECTURES:
        raise pufferlib.APIUsageError("FastDSAC network must be native_mlp, drive, drive_lstm or drive_lstm_shared")
    if network != "native_mlp" and args.obs_normalization is not False:
        raise pufferlib.APIUsageError("Drive requires explicit obs_normalization=False in FastDSAC JSON")
    if checkpoint is not None:
        validate_selection(network, {"architecture": checkpoint["architecture"]})
    config = copy.deepcopy(full_args)
    if full_args.get("load_id"):
        config["fastdsac_source_artifact"] = full_args["load_id"]
        config["load_model_path"] = checkpoint_path
        config["load_id"] = None
    config["fastdsac_network"] = network
    config["fastdsac_platform_projection"] = projection
    config["fastdsac_replay_spec"] = replay_configuration(config, checkpoint)
    timeout = (checkpoint_collection_spec(checkpoint)["timeout_bootstrap"] if checkpoint is not None
               and full_args.get("fastdsac_timeout_bootstrap") is None else None)
    config["fastdsac_collection_spec"] = collection_spec(
        config, recurrent=network in RECURRENT_NETWORKS, timeout_bootstrap=timeout)
    if checkpoint is not None and config["fastdsac_collection_spec"] != checkpoint_collection_spec(checkpoint):
        raise ValueError("Checkpoint collection settings differ from this run")
    config["fastdsac_timeout_bootstrap"] = config["fastdsac_collection_spec"]["timeout_bootstrap"]
    config["fastdsac_requested"] = asdict(args)
    config["fastdsac_native_overrides"] = native_overrides
    config["fastdsac_parameter_source"] = "external_json" if path else "project_ini"
    config["fastdsac_inline_overrides"] = inline_overrides
    env = config["env"]
    if env["dynamics_model"] not in DRIVE_ACTION_DIMS:
        raise pufferlib.APIUsageError("FastDSAC requires classic or delta_local dynamics")
    if env.get("lambda_value", 0) != 0 or not env.get("fix_lambdas", True):
        raise pufferlib.APIUsageError("The native FastDSAC baseline does not add an anchor loss")
    if config["vec"].get("backend", "Multiprocessing") not in ("Multiprocessing", "Serial"):
        raise pufferlib.APIUsageError("This integration supports Multiprocessing or Serial vectorization")
    # Explicit interface projection, independent of PPO's train hyperparameters.
    config["rnn_name"] = "Recurrent" if network in RECURRENT_NETWORKS else None
    config["train"]["use_rnn"] = network in RECURRENT_NETWORKS
    env.update(action_type="continuous", uses_memory=False, memory_size=0,
               capture_transitions=True, reg_mode="None")
    if args.idm_lambda > 0:
        env["capture_idm_dx"] = True
    if args.mobil_lambda > 0 or env.get("capture_mobil"):
        if (env["dynamics_model"] != "delta_local" or not env.get("mobil_map_dir")
                or not Path(env["mobil_map_dir"]).is_dir()):
            raise ValueError("MOBIL requires delta_local and --env.mobil-map-dir")
        if not any((Path(env["map_dir"]) / f"{sidecar.name.removesuffix('.mobil.npz')}.bin").is_file()
                   for sidecar in Path(env["mobil_map_dir"]).glob("map_*.mobil.npz")):
            raise ValueError("No MOBIL sidecars match --env.map-dir")
        env.update(capture_mobil=True, mobil_safe_braking=args.mobil_safe_braking)
    config["vec"]["seed"] = args.seed
    args.env_name = env_name
    device = torch.device(config["train"]["device"])
    if device.type not in ("cpu", "cuda"):
        raise pufferlib.APIUsageError("This integration supports CPU or CUDA")
    args.cuda = device.type == "cuda"
    args.device_rank = device.index or 0
    return args, config, device, checkpoint


def train(env_name, full_args, vecenv=None, policy=None, logger=None, *, _profiler=None):
    from pufferlib.pufferl import load_env, NoLogger, WandbLogger, NeptuneLogger, SwanLabLogger, Profile

    if policy is not None:
        raise pufferlib.APIUsageError("The native FastDSAC baseline constructs its own actor and critics")
    args, config, device, checkpoint = _configuration(env_name, full_args)
    if _profiler is not None:
        config["fastdsac_profiling"] = {"max_vector_steps": _profiler.limit,
                                        "includes_collection_warmup": True,
                                        "checkpoint_and_evaluation": False,
                                        "algorithm_configuration": "unchanged"}
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    if args.cuda and not torch.cuda.is_available():
        raise pufferlib.APIUsageError("CUDA was requested but is unavailable")
    owns_logger = logger is None
    final_path = None
    artifact_attempted_path = None
    snapshot_metadata = None
    completed = False
    owns_env = vecenv is None
    vecenv = vecenv or load_env(env_name, config)
    try:
        transitions = DriveTransitions(vecenv, device, store_idm_dx=args.idm_lambda > 0,
                                       store_mobil=args.mobil_lambda > 0)
        args.num_envs = transitions.num_agents
        resolve_vector_units(args, config, args.num_envs)
        projection = config["fastdsac_platform_projection"]
        platform_steps = projection["values"] if projection["ranked_agent_clock"] else {}
        agent_budget = platform_steps.get("train.total_timesteps")
        config["fastdsac_effective"] = asdict(args)
        encoder_config = None
        recurrent = config["fastdsac_network"] in RECURRENT_NETWORKS
        shared = config["fastdsac_network"] == "drive_lstm_shared"
        memory_config = config["fastdsac_collection_spec"]
        replay_config = config["fastdsac_replay_spec"]
        use_per = replay_config["prioritized_replay"]
        dense_history = config.get("fastdsac_dense_history", False)
        if dense_history and not (recurrent and use_per and memory_config["timeout_bootstrap"] == "ppo_proxy"):
            raise pufferlib.APIUsageError("Dense history requires a recurrent Drive network, PER and ppo_proxy")
        global_learning_positions = learning_budget(replay_config, args, memory_config)
        if config["fastdsac_network"] != "native_mlp":
            encoder_config = drive_encoder_config(vecenv.driver_env,
                input_size=config["policy"]["input_size"], hidden_size=config["policy"]["hidden_size"])
        rnn_config = recurrent_config(config, encoder_config, checkpoint) if recurrent else None
        config["fastdsac_model_spec"] = (
            shared_model_spec(args, transitions.n_obs, encoder_config, memory_config=rnn_config) if shared else
            model_spec(args, transitions.n_obs, encoder_config, recurrent=recurrent, memory_config=rnn_config))
        config["fastdsac_interface"] = {
            "logical_step": "total-agent received-slot budget; no all-worker ID barrier",
            "receive_agents": transitions.receive_agents,
            "receives_per_logical_step": transitions.receives_per_step,
            "batch_size_projection": "preserve SPiCED vec.batch_size",
            "source_vector_batch_size": full_args["vec"].get("batch_size"),
            "effective_vector_batch_size": config["vec"]["batch_size"],
            "checkpoint_restart": "learner state; simulator reset, zero memory and replay warmup",
            "collection_spec": memory_config,
            "eval_policy_mode": config.get("fastdsac_eval_mode", "stochastic"),
            "lifecycle_interval_unit": projection["period_unit"],
            "beta_progress": "valid received agent steps" if agent_budget is not None else "received agent slots",
            "reward": "SPiCED clip[-1,1] then native normalization",
            "replay_storage_bytes": args.num_envs * args.buffer_size * (
                4 * (2 * transitions.n_obs + transitions.n_act + 1) + 8 + 8 + 1
                + 4 * transitions.store_idm_dx + 64 * transitions.store_mobil
            ),
        }
        if recurrent:
            config["fastdsac_interface"]["replay_storage_bytes"] += (
                args.buffer_size * 25 * (args.num_envs // transitions.agents_per_worker))
        if use_per:
            config["fastdsac_interface"].update(
                per_nominal_learning_positions=global_learning_positions,
                per_nominal_segment_draws=global_learning_positions // replay_config["per_sequence_length"],
                per_metadata_tensor_bytes_upper_bound=args.num_envs * args.buffer_size * (
                    29 + (16 if replay_config["per_alpha"] > 0 else 8)) + args.num_envs * 32 + 4)
        print(json.dumps({key: config[key] for key in
                          ("fastdsac_requested", "fastdsac_effective", "fastdsac_model_spec", "fastdsac_replay_spec", "fastdsac_platform_projection", "fastdsac_interface", "env", "vec")}, indent=2))
        from .anchor import load_anchor
        anchor, anchor_spec = load_anchor(args, vecenv.driver_env, device)
        config["fastdsac_anchor"] = anchor_spec
        learner = build_fastdsac(args, transitions.n_obs, transitions.n_act, device,
                                 encoder_config=encoder_config, recurrent=recurrent, memory_config=rnn_config, shared=shared, anchor=anchor)
        collector = None
        per_kwargs = ({"alpha": replay_config["per_alpha"], "eps": replay_config["per_eps"],
                       "length": replay_config["per_sequence_length"]} if use_per else {})
        if use_per:
            from .prioritized_replay import PrioritizedDriveReplay, PrioritizedRecurrentReplay
        if recurrent:
            from .collection import RecurrentCollector
            from .recurrent_replay import RecurrentReplay
            replay_type = PrioritizedRecurrentReplay if use_per else RecurrentReplay
            replay = replay_type(args.num_envs, args.buffer_size, transitions.n_obs,
                                 transitions.n_act, args.gamma, device,
                                 sequence_length=memory_config["sequence_length"],
                                 timeout_bootstrap=memory_config["timeout_bootstrap"], **per_kwargs)
            collector = RecurrentCollector(transitions, learner.hidden_size, **memory_config)
        else:
            replay_type = PrioritizedDriveReplay if use_per else DriveReplay
            replay = replay_type(args.num_envs, args.buffer_size, transitions.n_obs,
                                 transitions.n_act, args.gamma, device,
                                 **({**per_kwargs, "timeout_bootstrap": memory_config["timeout_bootstrap"]} if use_per else {}))
        if transitions.store_idm_dx:
            replay.enable_idm_dx()
        if transitions.store_mobil:
            replay.enable_mobil()
        replay.partition_workers(transitions.agents_per_worker)
        observations = (collector.reset(args.seed) if recurrent else transitions.reset(args.seed))
        start_step, counters = 0, {}
        if checkpoint is not None:
            start_step, counters = restore_checkpoint(checkpoint, learner, config,
                                                      vecenv.driver_env, config.get("fastdsac_load_mode", "weights"))
            print("FastDSAC load: new simulator and empty replay; fresh collection warmup applies")
        received, valid_received, sampled, trained, actor_samples, q_updates, actor_updates = (
            counters.get(key, 0) for key in ("received", "valid_received", "sampled", "trained",
                                            "actor_samples", "q_updates", "actor_updates"))
        agent_steps = counters.get("agent_steps", 0)
        legacy_axis_reset = checkpoint is not None and start_step > 0 and "agent_steps" not in counters
        config["fastdsac_logging"] = {
            "contract": "spiced_metrics_v1",
            "agent_steps": "sum of received environment masks; separate from received slots and replay eligibility",
            "agent_steps_scope": counters.get("agent_steps_scope", "since_legacy_resume" if legacy_axis_reset else "learner_lifetime"),
            "uptime": "seconds in current process since training-loop initialization",
            "SPS": "received mask-count increment / seconds since last log",
            "environment/perc_transitions_used": "eligible collection positions / received slots in current log window; not replay UTD",
            "learning_rate": "current Actor optimizer LR; critic/alpha rates under fastdsac/",
            "ent_coef": "current learned FastDSAC alpha",
            "recurrent_precision": "FP32 LSTM/Cell and h/c; encoder and heads retain configured AMP" if recurrent else None,
            "optimizer_backend": "fused_adamw" if learner.q_optimizer.param_groups[0]["fused"] else "adamw",
            "learning_batch_layout": "dense_history_masked" if dense_history else "fixed_segments_masked" if use_per and recurrent else "compact",
            "successor_storage": "worker_frontier" if replay.next_observations is None else "full_ring",
            "losses": "last learner block in this vector iteration; not PPO epoch averages",
            "performance": "native Profile cumulative sampled elapsed seconds; eval=collection, train=replay and learning",
            "omitted_ppo_only": ["epoch", "data/anchor_entropy", "losses/value_loss", "losses/approx_kl", "losses/clipfrac"],
        }
        if shared:
            config["fastdsac_logging"].update(
                shared_trunk_gradient_owner=learner.shared_trunk_gradient_owner,
                shared_updates=("q_updates" if args.td_only_updates_trunk else "actor_updates") +
                               "; attempted optimizer steps, including any FP16-skipped steps",
                shared_learning_rate="single trunk optimizer; critic LR and outer-loop schedule",
                gradient_norms={
                    "losses/critic_grad_norm": "trunk + Q heads, unscaled, before joint clipping; zero when clipping disabled",
                    "losses/actor_grad_norm": "Actor heads only, unscaled, before clipping; zero when clipping disabled",
                    "fastdsac/shared_critic_grad_norm": "trunk only in Critic phase, unscaled, before clipping; measured even if clipping disabled",
                    "fastdsac/shared_actor_grad_norm": "zero by design: Actor gradients do not enter the shared trunk"})
            if args.joint_shared_update:
                norms = config["fastdsac_logging"]["gradient_norms"]
                del norms["fastdsac/shared_critic_grad_norm"], norms["fastdsac/shared_actor_grad_norm"]
                norms["fastdsac/shared_joint_grad_norm"] = "trunk only, unscaled and before clipping; includes Actor on its update batches"
        if legacy_axis_reset:
            print("Logging: legacy checkpoint has no received-mask counter; agent_steps restarts at zero in this new logger run")
        if logger is None:
            logger_type = (SwanLabLogger if config.get("swanlab") else
                           WandbLogger if config.get("wandb") or args.use_wandb else
                           NeptuneLogger if config.get("neptune") else NoLogger)
            logger = logger_type(config)
        directory = Path(config["train"]["data_dir"]) / f"puffer_drive_fastdsac_{config['fastdsac_network']}_{logger.run_id}_{uuid4().hex[:8]}"
        directory.mkdir(parents=True, exist_ok=False)
        print(f"FastDSAC artifacts: {directory.resolve()}")
        (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        history_rejected, current_tokens, successor_tokens, empty_batches = (
            counters.get(key, 0) for key in ("history_rejected", "current_tokens", "successor_tokens", "empty_batches"))
        environment_stats = defaultdict(list)
        idm_executed = idm_bounded = idm_exceeded = 0
        mobil_entries = mobil_unsafe = mobil_prohibited = 0
        all_logs = []
        pending_shared_gradients = {}
        train_interval = config["train"].get("train_interval_agent_steps", 0)
        if type(train_interval) is not int or train_interval < 0:
            raise ValueError("train_interval_agent_steps must be a nonnegative integer")
        collected_since_update = 0
        total_agent_slots = args.total_timesteps * args.num_envs
        beta_steps = config.get("fastdsac_per_beta_anneal_steps", 0)
        beta_agent_slots = ((beta_steps + args.num_envs - 1) // args.num_envs * args.num_envs
                            if beta_steps else total_agent_slots)
        if agent_budget is not None:
            beta_agent_slots = beta_steps or agent_budget
        eval_points = config.get("fastdsac_eval_agent_steps") or []
        if (not isinstance(eval_points, (list, tuple))
                or any(type(p) is not int or p <= 0 or p > (agent_budget or total_agent_slots) for p in eval_points)
                or list(eval_points) != sorted(set(eval_points))
                or any(b - a < args.num_envs for a, b in zip(eval_points, eval_points[1:]))):
            raise ValueError("Evaluation agent steps must be sorted, unique, in budget, and at least one vector step apart")
        profile = Profile()
        start_time = last_log_time = time.time()
        last_log_step = agent_steps
        last_log_received, last_log_valid = received, valid_received
        if _profiler is not None:
            _profiler.start(device, directory, q_updates)
        iterations = count(start_step) if agent_budget is not None else range(start_step, args.total_timesteps)
        for collection_step, global_step in enumerate(iterations):
            previous_agent_steps = agent_steps
            mark_step()
            profile("eval", global_step)
            # Match native SPiCED recv/send batches. Each returned group is
            # paired with its own outstanding action before the next inference.
            # The collector groups a fixed number of received slots per outer step.
            for _ in range(transitions.receives_per_step):
                if recurrent:
                    with autocast(device_type=learner.amp_device_type,
                                  dtype=learner.amp_dtype, enabled=learner.amp_enabled):
                        data, valid = collector.step(learner.policy)
                else:
                    active = torch.as_tensor(np.flatnonzero(transitions.active), device=device)
                    actions = torch.zeros((transitions.receive_agents, transitions.n_act), device=device)
                    if active.numel():
                        with torch.no_grad(), autocast(device_type=learner.amp_device_type,
                                                       dtype=learner.amp_dtype, enabled=learner.amp_enabled):
                            norm_obs = learner.normalize_obs(observations[active])
                            proposals, _ = learner.policy(obs=norm_obs)
                            actions[active] = proposals.float()
                    data, valid = transitions.step(actions)
                    if memory_config["timeout_bootstrap"] == "ppo_proxy":
                        timeout = data["next"]["truncations"].bool()
                        data["next"]["observations"] = torch.where(
                            timeout[:, None], data["observations"], data["next"]["observations"])
                replay.extend_workers(data, valid, transitions.transition_ids,
                                      metadata=collector.last_worker_metadata if recurrent else None,
                                      cpu_events=transitions.last_cpu_events)
                observations = transitions.observations
                if config["fastdsac_platform_projection"]["requires_full_masks"] and not transitions.masks.all():
                    raise pufferlib.APIUsageError("Platform agent-unit budget/period projection requires every received mask to be valid")
                agent_steps += int(transitions.masks.sum())
                received += transitions.receive_agents
                valid_received += transitions.last_valid_count
                if transitions.capture_idm_dx:
                    executed, bounded, exceeded = transitions.last_idm_dx_counts
                    idm_executed += executed
                    idm_bounded += bounded
                    idm_exceeded += exceeded
                if transitions.capture_mobil:
                    entries, unsafe, prohibited = transitions.last_mobil_counts
                    mobil_entries += entries
                    mobil_unsafe += unsafe
                    mobil_prohibited += prohibited
                for info in transitions.last_environment_infos:
                    for key, value in pufferlib.unroll_nested_dict(info):
                        if isinstance(value, (list, tuple, np.ndarray)):
                            values = np.asarray(value)
                            if np.issubdtype(values.dtype, np.number) or values.dtype == np.bool_:
                                environment_stats[key].extend(values.reshape(-1).tolist())
                        elif isinstance(value, (int, float, np.number)):
                            environment_stats[key].append(float(value))
            profile("train", global_step)
            metrics = None
            last_per_sample = None
            beta = beta_value(replay_config, agent_steps if agent_budget is not None else received, beta_agent_slots)
            # A resumed learner cannot sample a missing historical replay pool.
            ready_to_learn = (global_step > args.learning_starts
                              and collection_step > args.learning_starts)
            if ready_to_learn:
                collected_since_update += agent_steps - previous_agent_steps if agent_budget is not None else args.num_envs
            if (ready_to_learn
                    and (train_interval == 0 or collected_since_update >= train_interval)
                    and (not use_per or replay.segments.num_ready > 0)):
                if train_interval:
                    collected_since_update -= train_interval
                else:
                    collected_since_update = 0
                for update_index in range(args.num_updates):
                    update_actor = (update_index % args.policy_frequency == 1 if args.num_updates > 1
                                    else global_step % args.policy_frequency == 0)
                    if use_per:
                        if replay.segments.num_ready == 0:
                            break
                        batch = replay.sample(global_learning_positions, beta, include_actor=update_actor and not shared,
                                              include_actor_labels=update_actor,
                                              fixed_shape=recurrent, dense_history=dense_history)
                        last_per_sample = batch.sample
                    else:
                        batch = replay.sample(max(1, args.batch_size // args.num_envs))
                    sampled += replay.last_sampled
                    if recurrent:
                        history_rejected += replay.last_history_rejected
                        current_tokens += replay.last_current_tokens
                        successor_tokens += replay.last_successor_tokens
                    learned_positions = batch.numel() if recurrent or use_per else batch.batch_size[0]
                    if learned_positions == 0:
                        empty_batches += 1
                        continue
                    if use_per:
                        metrics = learner.update(batch, global_step, update_index, metrics,
                                                 priority_feedback=replay.update_priorities)
                    else:
                        metrics = learner.update(batch, global_step, update_index, metrics)
                    trained += learned_positions
                    q_updates += 1
                    if update_actor:
                        actor_updates += 1
                        actor_samples += learned_positions
            if args.shared_grad_log_interval and metrics is not None:
                keys = [key for key in metrics.keys() if key.startswith("shared_gradients/")]
                # Hold the latest sample until the next regular log tick.
                pending_shared_gradients.update((key, metrics.pop(key).detach().clone()) for key in keys)
            learner.step_schedulers(agent_steps, agent_budget)
            if global_step % profile.frequency == 0:
                profile.end()
            next_step = global_step + 1
            counters = dict(agent_steps=agent_steps,
                            agent_steps_scope=config["fastdsac_logging"]["agent_steps_scope"],
                            received=received, valid_received=valid_received, sampled=sampled,
                            trained=trained, actor_samples=actor_samples, q_updates=q_updates,
                            actor_updates=actor_updates, history_rejected=history_rejected,
                            current_tokens=current_tokens, successor_tokens=successor_tokens,
                            empty_batches=empty_batches)
            done = agent_steps >= agent_budget if agent_budget is not None else next_step == args.total_timesteps

            def due(key, native_interval):
                if _profiler is not None:
                    return False
                if key in platform_steps:
                    period = platform_steps[key] * config["train"]["batch_size"]
                    return period > 0 and (done or previous_agent_steps // period < agent_steps // period)
                return native_interval > 0 and (done or next_step % native_interval == 0)

            evaluate_due = due("eval.eval_interval", args.eval_interval)
            render_due = due("eval.eval_interval", args.render_interval)
            scheduled_eval = [p for p in eval_points if previous_agent_steps < p <= agent_steps]
            evaluate_due = evaluate_due or (_profiler is None and bool(scheduled_eval))
            checkpoint_due = _profiler is None and (due("train.checkpoint_interval", args.save_interval) or done)
            wosac_due = checkpoint_due and config["eval"]["wosac_realism_eval"]
            evaluation_logs = {}
            if checkpoint_due or evaluate_due or render_due:
                final_path = save_checkpoint(directory / f"step_{next_step:012d}.pt", learner,
                                             config, vecenv.driver_env, next_step, counters,
                                             collection_progress=(None if collector is None else {
                                                 key: getattr(collector, key) for key in (
                                                     "window_id", "window_steps", "window_slots",
                                                     "total_steps", "last_window_slots")}))
                snapshot_metadata = (next_step, counters)
                if checkpoint_due:
                    # Mark before the SDK call: propagate failures without retrying
                    # the same uncertain upload during finalization.
                    artifact_attempted_path = final_path
                    log_checkpoint_artifact(logger, final_path, learner.model_spec, next_step, counters,
                                            kind="final" if done else "periodic")
            if evaluate_due or render_due or wosac_due:
                result = run_evaluation(final_path, config, directory / f"eval_{next_step:012d}",
                                        render=render_due, standard=evaluate_due or render_due, wosac=wosac_due)
                mode = result["policy_mode"]
                evaluation_logs = {key if mode == "stochastic" else key.replace("eval/", "eval/mean/", 1): value
                                   for key, value in result["metrics"].items()}
                if scheduled_eval:
                    evaluation_logs["eval/requested_agent_steps"] = scheduled_eval[0]
                if hasattr(logger, "wandb") or hasattr(logger, "swanlab"):
                    video_counts = defaultdict(int)
                    for video in result["videos"]:
                        path = Path(video)
                        prefix = "render/" + ("mean/" if mode == "mean" else "") + path.parent.name
                        index = video_counts[prefix]
                        video_counts[prefix] += 1
                        key = prefix if index == 0 else f"{prefix}/{index}"
                        caption = f"{path.stem}_agent_steps_{agent_steps}_{mode}"
                        evaluation_logs[key] = (logger.video(video, caption) if hasattr(logger, "swanlab") else
                                                logger.wandb.Video(video, format="mp4", caption=caption))
            if done or agent_steps == 0 or time.time() > last_log_time + 0.25 or evaluate_due or render_due or wosac_due:
                tick = time.time()
                elapsed = max(tick - last_log_time, 1e-12)
                # SPiCED names and collection units; algorithm-only fields stay explicit.
                names = {"qf": "fastdsac/target_q1_mean", "qf_min": "fastdsac/target_q1_min",
                         "qf_max": "fastdsac/target_q1_max",
                         "mean_std1": "fastdsac/mean_std1", "mean_std2": "fastdsac/mean_std2",
                         "shared_critic_grad_norm": "fastdsac/shared_critic_grad_norm",
                         "shared_actor_grad_norm": "fastdsac/shared_actor_grad_norm",
                         "shared_joint_grad_norm": "fastdsac/shared_joint_grad_norm"}
                logs = {names.get(key, "losses/" + key): value.detach().float().mean().item()
                        for key, value in (metrics.items() if metrics is not None else ())}
                logs.update(agent_steps=agent_steps,
                            SPS=(agent_steps - last_log_step) / elapsed,
                            uptime=tick - start_time,
                            learning_rate=learner.actor_optimizer.param_groups[0]["lr"].item(),
                            ent_coef=learner.log_alpha.detach().exp().item())
                logs["environment/perc_transitions_used"] = (
                    (valid_received - last_log_valid) / max(1, received - last_log_received))
                logs.update({"performance/" + key: value["elapsed"] for key, value in profile})
                logs.update({"fastdsac/critic_learning_rate": learner.q_optimizer.param_groups[0]["lr"].item(),
                             "fastdsac/alpha_learning_rate": learner.alpha_optimizer.param_groups[0]["lr"].item()})
                # Update counts are learner calls, not confirmed FP16 scaler-applied steps.
                logs.update({"fastdsac/vector_steps": global_step + 1, "fastdsac/agent_slots": received,
                             "fastdsac/valid_transitions": valid_received, "replay/draws": sampled,
                             "fastdsac/learned_samples": trained, "fastdsac/actor_samples": actor_samples,
                             "fastdsac/q_updates": q_updates, "fastdsac/actor_updates": actor_updates,
                             "fastdsac/alpha_updates": actor_updates,
                             "fastdsac/q_sample_utd": trained / max(1, valid_received),
                             "fastdsac/actor_sample_utd": actor_samples / max(1, valid_received),
                             "replay/proposal_sample_utd": sampled / max(1, received),
                             "replay/empty_batches": empty_batches})
                if shared:
                    logs.update({"fastdsac/shared_learning_rate": learner.shared_optimizer.param_groups[0]["lr"].item(),
                                 "fastdsac/shared_updates": q_updates if args.td_only_updates_trunk else actor_updates})
                if use_per:
                    segments = replay.segments
                    logs.update({"replay/ready_segments": segments.num_ready,
                                 "replay/beta_enabled": replay_config["per_beta_enabled"],
                                 "replay/beta": beta if beta is not None else 0.0,
                                 ("replay/beta_agent_steps" if agent_budget is not None
                                  else "replay/beta_received_slots"): agent_steps if agent_budget is not None else received,
                                 "replay/expired_segments": segments.expired_segments,
                                 "replay/stale_feedback": segments.stale_feedback,
                                 "replay/nonfinite_updates": segments.nonfinite_updates,
                                 "replay/historical_max_mass": segments.max_mass.item()})
                    if last_per_sample is not None:
                        draws = last_per_sample.segment_ids.numel()
                        logs.update({"replay/drawn_segments": draws,
                                     ("replay/dense_segment_rows" if dense_history else "replay/unique_segments"): replay.last_unique_segments,
                                     **({} if dense_history else {"replay/duplicate_draws": draws - replay.last_unique_segments}),
                                     ("replay/dense_learning_slots" if dense_history else "replay/unique_learning_positions"): replay.last_unique_positions,
                                     "replay/valid_learning_positions": replay.last_valid_draws,
                                     "replay/learning_batch_positions": replay.last_sampled,
                                     "replay/valid_learning_fraction": replay.last_valid_draws / max(1, replay.last_sampled)})
                        summaries = {"probability": last_per_sample.probabilities}
                        if last_per_sample.weights is not None:
                            summaries["is_weight"] = last_per_sample.weights
                        for name, values in summaries.items():
                            logs.update({f"replay/{name}_min": values.min().item(),
                                         f"replay/{name}_mean": values.mean().item(),
                                         f"replay/{name}_max": values.max().item()})
                if recurrent:
                    logs.update({"replay/history_rejected": history_rejected,
                                 "replay/current_history_tokens": current_tokens,
                                 "replay/successor_history_tokens": successor_tokens,
                                 "fastdsac/memory_windows": collector.window_id,
                                 "fastdsac/completed_window_slots": collector.last_window_slots})
                logs.update({"environment/" + key: float(np.mean(values))
                             for key, values in environment_stats.items()})
                environment_stats.clear()
                if transitions.capture_idm_dx:
                    logs.update({"idm/executed_actions": idm_executed,
                                 "idm/bounded_actions": idm_bounded,
                                 "idm/exceeded_actions": idm_exceeded})
                    if idm_executed:
                        logs["idm/coverage"] = idm_bounded / idm_executed
                    if idm_bounded:
                        logs["idm/executed_violation_rate"] = idm_exceeded / idm_bounded
                    idm_executed = idm_bounded = idm_exceeded = 0
                if transitions.capture_mobil:
                    logs.update({"mobil/boundary_entries": mobil_entries, "mobil/unsafe_entries": mobil_unsafe,
                                 "mobil/prohibited_entries": mobil_prohibited})
                    mobil_entries = mobil_unsafe = mobil_prohibited = 0
                logs.update({key: value for key, value in evaluation_logs.items()
                             if isinstance(value, (int, float))})
                logs.update({key: value.item() for key, value in pending_shared_gradients.items()})
                pending_shared_gradients.clear()
                logger.log({**logs, **evaluation_logs}, step=agent_steps)
                with (directory / "metrics.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps(logs) + "\n")
                all_logs.append(logs)
                last_log_time = time.time()
                last_log_step = agent_steps
                last_log_received, last_log_valid = received, valid_received
                profile.clear()
            if done or (_profiler is not None and _profiler.step(q_updates)):
                break
        completed = True
        return all_logs
    finally:
        environment_closed = not owns_env
        try:
            if owns_env:
                vecenv.close()
                environment_closed = True
        finally:
            if owns_logger and logger is not None:
                if getattr(logger, "swanlab", None) is not None:
                    success = completed and environment_closed
                    try:
                        if final_path is not None and artifact_attempted_path != final_path:
                            saved_step, saved_counters = snapshot_metadata
                            log_checkpoint_artifact(logger, final_path, learner.model_spec,
                                                    saved_step, saved_counters, kind="interrupted")
                    except BaseException:
                        success = False
                        raise
                    finally:
                        logger.finish(success)
                elif getattr(logger, "wandb", None) is not None:
                    finish_code = 0 if completed and environment_closed else 1
                    try:
                        # A failed evaluation may leave a local-only temporary
                        # snapshot. Preserve it once as an interrupted model.
                        if final_path is not None and artifact_attempted_path != final_path:
                            artifact_attempted_path = final_path
                            saved_step, saved_counters = snapshot_metadata
                            log_checkpoint_artifact(logger, final_path, learner.model_spec,
                                                    saved_step, saved_counters, kind="interrupted")
                    except BaseException:
                        finish_code = 1
                        raise
                    finally:
                        logger.wandb.finish(exit_code=finish_code)
                elif final_path is not None:
                    logger.close(final_path)
                elif hasattr(logger, "neptune"):
                    logger.neptune.stop()
