"""Stage-1 audit of RoaD-inspired expert-guided sampling (not a trainer).

Only reads the first --training-pool numbered training maps. No external
teacher, state teleportation, C changes, or fallback recovery is implemented.
Candidate coverage and aggressive motion are reported, not assumed solved.
Reference: https://arxiv.org/abs/2512.01993 (Sample-K, Section 4.2).
This single-step delta-action audit is an adaptation, not full RoaD reproduction.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from examples import train_bc_policy as bc
from pufferlib.bc_guidance import (ACTION_SCALE, corner_distance, executed_from_poses,
                                  predict_candidates, select_candidate, wrap)
from pufferlib.ocean.drive.drive import Drive


def pose_of(state):
    return np.array([state[k][0] for k in ("x", "y", "heading")], dtype=np.float64)


def rollout(path, policy, mode, args):
    rng = np.random.default_rng(args.seed)
    samples, trace = [], []
    with tempfile.TemporaryDirectory(prefix="bc_guided_") as directory:
        (Path(directory) / "map_000.bin").symlink_to(path)
        config = bc.build_env_args("delta_local", 1, action_type="continuous")["env"]
        config.update(map_dir=directory, num_maps=1, num_agents=1, seed=args.seed,
                      init_steps=0, dt=0.1, reg_mode="None", async_resets=False,
                      resample_frequency=0, report_interval=10000,
                      obs_partner_noise_pos=0.0, obs_partner_noise_speed=0.0)
        env = Drive(**config)
        try:
            obs, _ = env.reset(seed=args.seed)
            goal_m = float(np.linalg.norm(obs[0, 4:6]) / 0.005)
            if env.num_agents != 1:
                raise RuntimeError("Audit requires exactly one controlled SDC")
            gt = env.get_ground_truth_trajectories()
            state = env.get_global_agent_state()
            if int(state["id"][0]) != int(gt["id"].reshape(-1)[0]):
                raise RuntimeError("Expert and controlled vehicle IDs differ")
            if policy is None:
                policy, _ = bc.load_bc_policy(
                    str(args.checkpoint), obs_dim=env.num_obs, input_size=128, hidden_size=512,
                    max_partner_objects=env.max_partner_objects, partner_features=env.partner_features,
                    max_road_objects=env.max_road_objects, road_features=env.road_features,
                    ego_dim=env.ego_features, output_sizes=bc.get_output_sizes("delta_local"),
                    device="cpu", action_type="continuous")
            poses = np.stack([gt[k].reshape(-1) for k in ("x", "y", "heading")], axis=-1)
            valid = gt["valid"].reshape(-1).astype(bool)
            length, width = float(state["length"][0]), float(state["width"][0])
            previous = None
            stop = "step_limit"
            for t in range(env.episode_length):
                reference_available = bool(t + 1 < len(poses) and valid[t] and valid[t + 1])
                before = pose_of(env.get_global_agent_state())
                with torch.inference_mode():
                    dist = policy.get_action_dist_logits(torch.from_numpy(obs))
                mean = dist.loc[0].numpy()
                std = dist.scale[0].numpy()
                action = np.clip(mean, -1, 1).astype(np.float32)
                record = {"frame": t, "warmup": previous is None,
                          "reference_available": reference_available,
                          "pose": before.tolist(), "std": std.tolist()}
                if reference_available:
                    delta = before[:2] - poses[t, :2]
                    heading = poses[t, 2]
                    record.update(lateral_error_m=float(-np.sin(heading) * delta[0] + np.cos(heading) * delta[1]),
                                  heading_error_rad=float(wrap(before[2] - heading)))
                predicted = None
                if previous is not None and reference_available:
                    candidates = np.vstack((mean, rng.normal(mean, std, (args.candidates - 1, 3))))
                    candidates = np.clip(candidates, -1, 1).astype(np.float32)
                    selected, index, scores, predictions = select_candidate(
                        before, previous[0], candidates, poses[t + 1], env.dt, length, width)
                    if mode == "guided":
                        action = selected
                    current_error = float(corner_distance(before, poses[t], length, width)[0])
                    record.update(mean_corner_error_m=float(scores[0]),
                                  best_corner_error_m=float(scores[index]), selected_index=index,
                                  current_corner_error_m=current_error,
                                  candidate_improvement_m=float(scores[0] - scores[index]),
                                  next_error_below_current=bool(scores[index] < current_error),
                                  expert_forward=bool(executed_from_poses(poses[t], poses[t + 1])[0] > 0))
                if previous is not None:
                    predicted, executed = predict_candidates(before, previous[0], action[None], env.dt)
                    predicted = predicted[0]
                    record["executed_action"] = executed[0].tolist()
                saved_obs = obs[0].copy()
                obs, _, term, trunc, _ = env.step(action[None])
                done = bool(term[0] or trunc[0])
                after = pose_of(env.get_global_agent_state())
                # Goal removal can replace pose with an invalid sentinel. Terminal
                # transitions are neither used to estimate history nor collected.
                if not done:
                    actual = executed_from_poses(before, after)
                    record["actual_action"] = actual.tolist()
                    if reference_available:
                        record["actual_corner_error_m"] = float(corner_distance(after, poses[t + 1], length, width)[0])
                    if predicted is not None:
                        position_error = float(np.linalg.norm(after[:2] - predicted[:2]))
                        heading_error = float(abs(wrap(after[2] - predicted[2])))
                        record.update(prediction_error_m=position_error, prediction_error_rad=heading_error)
                        if position_error > args.position_tolerance or heading_error > args.heading_tolerance:
                            raise RuntimeError(f"C prediction mismatch {path.name}, {mode}, frame {t}: "
                                               f"{position_error:.6g} m, {heading_error:.6g} rad")
                        if mode == "guided" and reference_available:
                            samples.append((saved_obs, action.copy(), t))
                    if previous is not None:
                        record["action_change"] = (actual - previous).tolist()
                    previous = actual
                record.update(command=action.tolist(), done=done)
                trace.append(record)
                if done:
                    stop = "terminated" if term[0] else "truncated"
                    break
            logs = env.get_env_logs()[0]
            keys = ("score", "route_progress", "offroad_rate", "collision_rate")
            if not all(k in logs for k in keys):
                raise RuntimeError("Incomplete episode logs; refusing dataset acceptance")
            clean = stop in ("terminated", "truncated") and logs["score"] >= 0.999 and logs["offroad_rate"] == 0 and logs["collision_rate"] == 0
            result = {"map": path.name, "mode": mode, "stop": stop,
                      "scenario_id": str(gt["scenario_id"].reshape(-1)[0]), "vehicle_id": int(gt["id"].reshape(-1)[0]),
                      "clean_full_episode": bool(clean), "goal_m": goal_m,
                      **{k: float(logs[k]) for k in keys}, "trace": trace}
            return policy, result, samples if clean else []
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/anchors/bc_delta_local_200maps_cqrea2y7_gaussian_best.pt"))
    parser.add_argument("--map-dir", type=Path, default=Path("resources/drive/binaries/training"))
    parser.add_argument("--training-pool", type=int, default=200)
    parser.add_argument("--maps", type=int, default=20)
    parser.add_argument("--candidates", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--position-tolerance", type=float, default=0.003)
    parser.add_argument("--heading-tolerance", type=float, default=0.0001)
    parser.add_argument("--output", type=Path, required=True, help="New audit directory; never overwritten")
    args = parser.parse_args()
    # As in train_bc_policy.main: load_config parses process-wide sys.argv.
    # Collector flags must not leak into the underlying RL config parser.
    sys.argv = sys.argv[:1]
    if not 1 <= args.maps <= args.training_pool or args.candidates < 2:
        parser.error("Require 1 <= maps <= training-pool and candidates >= 2")
    if not all(np.isfinite(v) and v > 0 for v in (args.position_tolerance, args.heading_tolerance)):
        parser.error("Prediction tolerances must be finite and positive")
    if not args.checkpoint.is_file() or not args.map_dir.is_dir():
        parser.error("Checkpoint or training map directory is missing")
    if "validation" in args.map_dir.resolve().parts or "test" in args.map_dir.resolve().parts:
        parser.error("Collection is training-only")
    maps = [args.map_dir.resolve() / f"map_{i:03d}.bin" for i in range(args.training_pool)]
    if any(not p.is_file() for p in maps):
        parser.error("Numbered training pool is incomplete")
    if any(not p.resolve().is_relative_to(args.map_dir.resolve()) for p in maps):
        parser.error("Training map symlink resolves outside the training directory")
    chosen = np.random.default_rng(args.seed).choice(len(maps), args.maps, replace=False)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    metadata = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    metadata.update(schema="bc_guided_audit_v1", eligible_for_training=False,
                    method="RoaD-inspired Sample-K; one-step corner metric; no recovery fallback",
                    checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                    git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    warmup="First mean-policy step is unscored; subsequent history is measured from motion",
                    safety="No candidate-level collision oracle; only clean full episodes saved for review")
    extension = Path(bc.binding.__file__)
    metadata.update(c_extension=str(extension),
                    c_extension_sha256=hashlib.sha256(extension.read_bytes()).hexdigest())
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    policy, rows, dataset = None, [], []
    for i in chosen:
        for mode in ("baseline", "guided"):
            try:
                policy, result, samples = rollout(maps[i], policy, mode, args)
            except Exception as error:
                (args.output / "failure.json").write_text(json.dumps(
                    {"map": maps[i].name, "mode": mode, "error": str(error)}, indent=2))
                raise
            rows.append(result)
            dataset.extend((o, a, f, maps[i].name) for o, a, f in samples)
            (args.output / "report.json").write_text(json.dumps(rows, indent=2))
            print(json.dumps({k: v for k, v in result.items() if k != "trace"}), flush=True)
    for mode in ("baseline", "guided"):
        group = [r for r in rows if r["mode"] == mode]
        trace = [t for r in group for t in r["trace"]]
        turns = [abs(t["actual_action"][2]) / 0.1 for t in trace if "actual_action" in t]
        changes = [abs(t["action_change"][2]) / 0.1**2 for t in trace if "action_change" in t]
        coverage = [t["candidate_improvement_m"] for t in trace if "candidate_improvement_m" in t]
        print("SUMMARY", mode, json.dumps({
            "maps": len(group), "full": sum(r["score"] >= .999 for r in group),
            "offroad": sum(r["offroad_rate"] > 0 for r in group),
            "collision": sum(r["collision_rate"] > 0 for r in group),
            "progress": float(np.mean([r["route_progress"] for r in group])),
            "peak_yaw_rate_rad_s": max(turns, default=0),
            "peak_yaw_accel_rad_s2": max(changes, default=0),
            "peak_long_accel_m_s2": max((abs(t["action_change"][0]) / .1**2 for t in trace if "action_change" in t), default=0),
            "negative_dx_frames": sum(t["actual_action"][0] < -.01 for t in trace if "actual_action" in t),
            "mean_abs_lateral_error_m": float(np.mean([abs(t["lateral_error_m"]) for t in trace if "lateral_error_m" in t])),
            "mean_abs_heading_error_deg": float(np.rad2deg(np.mean([abs(t["heading_error_rad"]) for t in trace if "heading_error_rad" in t]))),
            "candidate_better_than_mean_fraction": float(np.mean(np.array(coverage) > 1e-6)) if coverage else None,
        }), flush=True)
    if dataset:
        np.savez_compressed(args.output / "review_only.npz",
                            observations=np.stack([r[0] for r in dataset]),
                            actions=np.stack([r[1] for r in dataset]),
                            frame=np.array([r[2] for r in dataset]), maps=np.array([r[3] for r in dataset]))
    print("Audit only: candidates require review; no trainer was changed.", args.output, flush=True)


if __name__ == "__main__":
    main()
