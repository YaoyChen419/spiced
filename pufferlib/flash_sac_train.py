"""FlashSAC entry point using SPiCED configs, vector backends and evaluator."""
import argparse
import ast
import configparser
import copy
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import pufferlib
import pufferlib.vector
from pufferlib.flash_sac_data import FlashSACCollector
from pufferlib.flash_sac.learner import Config, Learner, UPSTREAM_COMMIT
from pufferlib.flash_sac.replay import PrioritizedSequenceReplay

BASELINE = "c8ea358305e76615018d7adf1f82a886450f09c5"


def literal(value):
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def load_config(argv=None):
    root = Path(__file__).parent
    cfg = configparser.ConfigParser()
    cfg.read([root / "config/default.ini", root / "config/ocean/drive.ini"])
    sections = {section: {key: literal(value) for key, value in cfg[section].items()}
                for section in ("vec", "env", "policy", "rnn", "train", "eval")}
    # Do not accept/log unused PPO hyperparameters as if they controlled FlashSAC.
    train_keys = ("seed", "torch_deterministic", "total_timesteps", "gamma", "data_dir",
                  "batch_size", "rollout_horizon")
    sections["train"] = {key: sections["train"][key] for key in train_keys}
    sections["env"].update(action_type="continuous", reg_mode="None", capture_final_observations=True,
                           uses_memory=True, memory_size=32)
    parser = argparse.ArgumentParser(description="SPiCED Drive/LSTM + native FlashSAC (+ optional PER)")
    parser.add_argument("mode", choices=("train", "eval"))
    parser.add_argument("env_name", choices=("puffer_drive",))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--buffer-max-transitions", type=int, default=1_000_000)
    parser.add_argument("--buffer-min-transitions", type=int, default=10_000)
    parser.add_argument("--replay-steps", type=int, default=None, help="Explicit capacity per global vehicle")
    parser.add_argument("--sample-batch-size", type=int, default=2048)
    parser.add_argument("--utd", type=float, default=4.0,
                        help="Nominal critic samples per new vehicle transition; includes batch size")
    parser.add_argument("--per", type=literal, choices=(True, False), default=True)
    parser.add_argument("--per-alpha", type=float, default=0.4)
    parser.add_argument("--per-beta0", type=float, default=0.4)
    parser.add_argument("--amp", type=literal, choices=(True, False), default=True)
    parser.add_argument("--compile", type=literal, choices=(True, False), default=True)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="pufferlib")
    parser.add_argument("--wandb-group", default="flashSAC")
    parser.add_argument("--tag")
    parser.add_argument("--load-model-path")
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--checkpoint-interval-agent-steps", type=int, default=None)
    parser.add_argument("--eval-interval-agent-steps", type=int, default=None)
    for section, values in sections.items():
        for key, value in values.items():
            parser.add_argument(f"--{section}.{key}".replace("_", "-"), type=literal, default=value)
    flat = vars(parser.parse_args(argv))
    args = {k: v for k, v in flat.items() if "." not in k}
    args.update({section: {key: flat[f"{section}.{key}"] for key in values}
                 for section, values in sections.items()})
    if args["env"]["reg_mode"] is None:
        args["env"]["reg_mode"] = "None"
    args["train"]["device"] = args["device"]
    args["train"]["use_rnn"] = True
    if args["checkpoint_path"] is None:
        args["checkpoint_path"] = str(Path(args["train"]["data_dir"]) / "flashSAC/latest.pt")
    args["algorithm"] = "FlashSAC+PER" if args["per"] else "FlashSAC"
    if args["env"]["action_type"] != "continuous" or args["env"]["dynamics_model"] != "delta_local":
        parser.error("This adapter requires the agreed continuous delta_local task")
    if args["env"]["reg_mode"] != "None" or not args["env"]["capture_final_observations"]:
        parser.error("FlashSAC requires reg_mode=None and final-observation capture")
    if args["policy"] != {"input_size": 64, "hidden_size": 256} or args["rnn"] != {"input_size": 256, "hidden_size": 256}:
        parser.error("Keep the shared Drive/LSTM structure")
    if args["train"]["rollout_horizon"] != 32 or args["env"]["memory_size"] != 32 or not args["env"]["uses_memory"]:
        parser.error("Keep the shared 32-step recurrent training convention")
    if args["sample_batch_size"] < 32 or args["sample_batch_size"] % 32:
        parser.error("sample-batch-size must be a positive multiple of 32")
    if not math.isfinite(args["utd"]) or args["utd"] <= 0:
        parser.error("utd must be finite and positive")
    if args["checkpoint_interval_agent_steps"] is None:
        args["checkpoint_interval_agent_steps"] = literal(cfg["train"]["checkpoint_interval"]) * args["train"]["batch_size"]
    if args["eval_interval_agent_steps"] is None:
        args["eval_interval_agent_steps"] = args["eval"]["eval_interval"] * args["train"]["batch_size"]
    if min(args["train"]["batch_size"], args["eval_interval_agent_steps"], args["checkpoint_interval_agent_steps"]) < 1:
        parser.error("Collection, evaluation and checkpoint intervals must be positive")
    if not 0 <= args["per_beta0"] <= 1 or args["buffer_min_transitions"] < 0:
        parser.error("Invalid PER beta or replay warmup")
    if args["buffer_max_transitions"] < 1 or (args["replay_steps"] is not None and args["replay_steps"] < 32):
        parser.error("Replay capacity must be positive and cover at least 32 steps per vehicle")
    if args["eval"]["wosac_realism_eval"]:
        parser.error("FlashSAC evaluation currently supports the shared self-play/HR evaluator")
    return args


def load_env(args):
    from pufferlib.ocean import env_creator
    return pufferlib.vector.make(env_creator("puffer_drive"), env_kwargs=args["env"], **args["vec"])


class Logger:
    def __init__(self, args):
        self.wandb = None
        if args["wandb"]:
            import wandb
            self.wandb = wandb
            wandb.init(project=args["wandb_project"], group=args["wandb_group"],
                       tags=[args["tag"]] if args["tag"] else [], config=args)
            wandb.define_metric("agent_steps")
            for prefix in ("environment/*", "eval/*", "render/*", "losses/*", "performance/*", "data/*",
                           "SPS", "uptime", "epoch", "learning_rate", "ent_coef"):
                wandb.define_metric(prefix, step_metric="agent_steps")

    def log(self, values, step):
        values = dict(values, agent_steps=step)
        print(json.dumps(values), flush=True)
        if self.wandb is not None:
            # W&B's internal row counter is independent of the shared vehicle-step x-axis.
            self.wandb.log(values)

    def close(self, checkpoint):
        if self.wandb is not None:
            if Path(checkpoint).is_file():
                saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
                metadata = {"agent_steps": int(saved["global_step"]),
                            "update_calls": int(saved["learner"]["update_step"])}
                del saved
                artifact = self.wandb.Artifact("flashsac-" + self.wandb.run.id, type="model",
                                              metadata=metadata)
                artifact.add_file(str(checkpoint))
                self.wandb.run.log_artifact(artifact)
            self.wandb.finish()

    def log_media(self, values, step):
        if self.wandb is not None:
            # Media must share the same vehicle-step row as the following evaluation metrics.
            self.wandb.log(dict(values, agent_steps=step), commit=False)


def evaluate(args, actor, logger, step):
    started = time.monotonic()
    from pufferlib.ocean.benchmark.evaluator import Evaluator
    config = copy.deepcopy(args)
    config["env"]["capture_final_observations"] = False
    evaluator = Evaluator(config, logger)
    # Preserve the original evaluator's scene setup, statistics and recurrent rollout lifecycle.
    for mode, key, attribute in (("human_replay", "human_replay_eval", "hr_env"),
                                 ("self_play", "self_play_eval", "sp_env")):
        if not config["eval"][key]:
            continue
        env_config = evaluator.hr_eval_config if mode == "human_replay" else evaluator.sp_eval_config
        env = load_env(env_config)
        setattr(evaluator, attribute, env)
        try:
            evaluator.rollout(actor, mode=mode)
        finally:
            env.driver_env.stop_recorder(0)
            env.close()
        if config["eval"]["render_" + mode + "_eval"]:
            evaluator.log_videos(mode, step)
    return dict(evaluator.collect_stats(), **{"performance/benchmark": time.monotonic() - started})


def save_checkpoint(path, learner, args, global_step, rng, update_credit=0.0):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = dict(learner=learner.state_dict(), full_args=args, global_step=global_step,
                 update_credit=float(update_credit),
                 rng_numpy=rng.bit_generator.state, rng_torch=torch.get_rng_state(),
                 rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                 rng_python=random.getstate(),
                 resume_scope="Learner continuation; replay/environment reset, not exact simulator resume")
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main(argv=None):
    args = load_config(argv)
    seed = args["train"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.deterministic = args["train"]["torch_deterministic"]
    torch.backends.cudnn.benchmark = True
    args["upstream_commit"], args["baseline_commit"] = UPSTREAM_COMMIT, BASELINE
    vec = load_env(args)
    collector = FlashSACCollector(vec)
    total = args["train"]["total_timesteps"]
    estimated_updates = max(1, math.ceil(total * args["utd"] / args["sample_batch_size"]))
    args["updates_per_interaction_step"] = vec.agents_per_batch * args["utd"] / args["sample_batch_size"]
    cfg = Config(gamma=args["train"]["gamma"], decay_updates=estimated_updates,
                 warmup_updates=int(1e-6 * estimated_updates),
                 use_amp=args["amp"], compile=args["compile"])
    learner = Learner(vec.driver_env, vec.num_agents, cfg, args["device"])
    from dataclasses import asdict
    args["flashsac"] = asdict(cfg)
    args["flashsac"].update(n_step=1, actor_hidden_dim=128, critic_hidden_dim=256,
        num_blocks=2, num_bins=101, min_v=-5.0, max_v=5.0, normalized_G_max=5.0,
        actor_bc_alpha=0.0, actor_noise_zeta_mu=2.0, actor_noise_zeta_max=16,
        reward_preprocessing="native_reward_normalizer_only", exploration_repeat_scope="vector_interaction",
        implementation="official_source_direct_call", native_config=vars(learner.native_config))
    rng = np.random.default_rng(seed)
    global_step = 0
    update_credit = 0.0
    if args["load_model_path"]:
        state = torch.load(args["load_model_path"], map_location=learner.device, weights_only=False)
        global_step = state["global_step"]
        args["source_checkpoint"] = args["load_model_path"]
        if args["mode"] == "eval":
            learner.actor.load_state_dict(state["learner"]["actor"])
            args["algorithm"] = state["full_args"]["algorithm"]
            args["flashsac"] = state["full_args"]["flashsac"]
        else:
            learner.load_state_dict(state["learner"])
            update_credit = float(state.get("update_credit", 0.0))
            rng.bit_generator.state = state["rng_numpy"]
            torch.set_rng_state(state["rng_torch"].cpu())
            if state["rng_cuda"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in state["rng_cuda"]])
            random.setstate(state["rng_python"])
            # Simulator state is not serializable: explicitly start fresh trajectories/replay.
            learner.normalizer.G_r.zero_()
            learner.noise_count.zero_()
            print("Continuing learner with fresh simulation/replay; this is not exact rollout resumption.", flush=True)
    logger = Logger(args)
    print(f"Target sample UTD: critic={args['utd']}, actor={args['utd'] / cfg.actor_period}; "
          f"critic updates per full receive={args['updates_per_interaction_step']}", flush=True)
    try:
        if args["mode"] == "eval":
            if not args["load_model_path"]:
                raise ValueError("Evaluation requires --load-model-path")
            logger.log(evaluate(args, learner.actor, logger, global_step), global_step)
            return
        capacity = args["replay_steps"] or max(32, math.ceil(args["buffer_max_transitions"] / vec.num_agents))
        replay = PrioritizedSequenceReplay(vec.num_agents, capacity, vec.single_observation_space.shape,
                                           vec.single_action_space.shape, length=32, alpha=args["per_alpha"])
        print(f"Replay array allocation: {replay.allocated_bytes + replay.priorities.nbytes} bytes", flush=True)
        collector.reset(seed)
        window_size = args["train"]["batch_size"]
        window_steps = observed = 0
        eval_period = args["eval_interval_agent_steps"]
        checkpoint_period = args["checkpoint_interval_agent_steps"]
        next_eval = (global_step // eval_period + 1) * eval_period
        next_checkpoint = (global_step // checkpoint_period + 1) * checkpoint_period
        sample_sequences = args["sample_batch_size"] // 32
        start_time = last_log = time.monotonic()
        last_log_step = global_step
        last_eval_step = None
        stats = {}
        losses = defaultdict(list)
        profile = defaultdict(float)
        log_slots = log_valid = 0
        environment_stats = defaultdict(list)
        while global_step < total:
            forward_start = time.monotonic()
            if cfg.compile and learner.device.type == "cuda":
                torch.compiler.cudagraph_mark_step_begin()
            actions = learner.act(collector.observations, collector.agent_ids, collector.memory_starts)
            profile["eval_forward"] += time.monotonic() - forward_start
            env_start = time.monotonic()
            collector.send(actions)
            batch = collector.recv()
            profile["env"] += time.monotonic() - env_start
            copy_start = time.monotonic()
            count = len(batch["agent_ids"])
            global_step += count
            window_steps += count
            observed += int(batch["valid"].sum())
            log_slots += count
            log_valid += int(batch["valid"].sum())
            replay.add(batch)
            learner.observe(batch)
            profile["eval_copy"] += time.monotonic() - copy_start
            train_start = time.monotonic()
            if observed >= args["buffer_min_transitions"] and replay.ready_count:
                beta = args["per_beta0"] + (1 - args["per_beta0"]) * min(1, global_step / total)
                # Start credits only when replay can train; never catch up the warmup interval.
                update_credit += count * args["utd"] / args["sample_batch_size"]
                updates = int(update_credit)
                update_credit -= updates
                for _ in range(updates):
                    if cfg.compile and learner.device.type == "cuda":
                        # Graph iteration boundary only; collection LSTM h/c is unchanged.
                        torch.compiler.cudagraph_mark_step_begin()
                    critic_sample = replay.sample(sample_sequences, rng=rng, beta=beta, prioritized=args["per"])
                    actor_sample = (replay.sample(sample_sequences, rng=rng, prioritized=False)
                                    if args["per"] and learner.update_step % cfg.actor_period == 0 else None)
                    update_stats, errors = learner.update(critic_sample, actor_sample)
                    for key, value in update_stats.items():
                        if key.startswith("losses/"):
                            losses[key].append(value)
                        else:
                            stats[key] = value
                    if args["per"]:
                        replay.update_priorities(critic_sample["indices"], errors, critic_sample["mask"])
                stats.update({"data/per_beta": beta, "data/replay_ready_fragments": replay.ready_count,
                              "data/critic_target_utd": args["utd"],
                              "data/actor_target_utd": args["utd"] / cfg.actor_period,
                              "data/critic_sample_utd": learner.critic_samples / max(1, global_step),
                              "data/actor_sample_utd": learner.actor_samples / max(1, global_step)})
            profile["train"] += time.monotonic() - train_start
            if window_steps >= window_size:
                collector.begin_collection()
                window_steps = 0
            # Keep simulator logs separate from normalized learning rewards/losses.
            for info in collector.infos:
                for key, value in pufferlib.unroll_nested_dict(info):
                    try:
                        environment_stats[key].extend(np.asarray(value, dtype=np.float64).ravel().tolist())
                    except (TypeError, ValueError):
                        continue
            if time.monotonic() - last_log >= 1 or global_step >= total:
                now = time.monotonic()
                stats.update({"environment/" + key: float(np.mean(values))
                              for key, values in environment_stats.items() if values})
                stats.update({key: float(np.mean(values)) for key, values in losses.items()})
                # Match SPiCED's public metrics; epoch counts collection windows, not SAC updates.
                stats.update({"SPS": (global_step - last_log_step) / max(1e-9, now - last_log),
                              "uptime": now - start_time, "epoch": global_step // window_size,
                              "learning_rate": learner.optimizers[1].param_groups[0]["lr"],
                              "ent_coef": float(learner.temperature().detach().item()),
                              "environment/perc_transitions_used": log_valid / max(1, log_slots)})
                stats.update({"performance/" + key: elapsed for key, elapsed in profile.items()})
                logger.log(stats, global_step)
                stats = {}
                losses.clear()
                profile.clear()
                environment_stats.clear()
                log_slots = log_valid = 0
                last_log, last_log_step = now, global_step
            if global_step >= next_eval:
                logger.log(evaluate(args, learner.actor, logger, global_step), global_step)
                last_eval_step = global_step
                next_eval = (global_step // eval_period + 1) * eval_period
            if global_step >= next_checkpoint:
                save_checkpoint(args["checkpoint_path"], learner, args, global_step, rng, update_credit)
                next_checkpoint = (global_step // checkpoint_period + 1) * checkpoint_period
        if last_eval_step != global_step and (args["eval"]["human_replay_eval"] or args["eval"]["self_play_eval"]):
            logger.log(evaluate(args, learner.actor, logger, global_step), global_step)
        save_checkpoint(args["checkpoint_path"], learner, args, global_step, rng, update_credit)
    finally:
        collector.close()
        logger.close(args["load_model_path"] if args["mode"] == "eval" else args["checkpoint_path"])


if __name__ == "__main__":
    main()
