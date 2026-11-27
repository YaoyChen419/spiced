"""Collect one supervised continuous delta_local dataset from an IL split."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np


@contextmanager
def sdc_scene(binding, map_dir, row, timeline, ini, seed, *, terminate_on_done=False):
    obs_size = (binding.EGO_FEATURES + binding.PARTNER_FEATURES * (binding.MAX_AGENTS - 1)
                + binding.ROAD_FEATURES * binding.MAX_ROAD_SEGMENT_OBSERVATIONS)
    obs = np.zeros((1, obs_size), dtype=np.float32)
    action = np.zeros((1, 3), dtype=np.float32)
    rewards = np.zeros(1, dtype=np.float32)
    terminals, truncations, mask = (np.zeros(1, dtype=bool) for _ in range(3))
    ranked = (row["scenario_id"].encode().ljust(16, b"\0"), row["sdc_track_id"],
              row["sdc_takeover_frame"], np.empty((0, 3), dtype=np.int32), timeline)
    # Native env_init indexes ranked_maps directly using the original BIN ID.
    ranked_maps = (None,) * row["map_id"] + (ranked,)
    handle = binding.env_init(
        obs, action, rewards, terminals, truncations, seed, ranked_maps=ranked_maps,
        ranked_mask=mask, map_id=row["map_id"], map_dir=str(map_dir), ini_file=str(ini),
        max_agents=1, max_controlled_agents=1, max_scene_actors=0,
        init_steps=0, init_mode=0, control_mode=4, goal_behavior=0,
        goal_target_distance=30.0, goal_radius=2.5, goal_speed=100.0,
        sdc_controller=1, non_sdc_controller=2, non_vehicle_controller=2,
        action_type=1, dynamics_model=2, render_mode=0, human_agent_idx=0,
        dt=0.1, async_resets=0, termination_mode=int(terminate_on_done),
        fix_lambdas=1, lambda_value=0.0, fix_rewards=1,
        obs_partner_noise_pos=0.0, obs_partner_noise_speed=0.0,
    )
    try:
        yield handle, obs, action, truncations, mask
    finally:
        binding.env_close(handle)


def collect(binding, map_dir, row, timeline, ini, seed):
    with sdc_scene(binding, map_dir, row, timeline, ini, seed) as (handle, *_):
        return binding.collect_ranked_sdc_il(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True, help="JSON from select_il_maps.py")
    parser.add_argument("--map-dir", type=Path, help="Override the original BIN directory")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--limit-per-split", type=int, help="Collect only this many maps per split for a smoke check")
    args = parser.parse_args()
    if args.limit_per_split is not None and args.limit_per_split < 1:
        parser.error("--limit-per-split must be positive")
    from pufferlib.ocean.drive import binding

    if not hasattr(binding, "collect_ranked_sdc_il"):
        raise SystemExit("Rebuild the Drive binding with the ranked SDC IL patch")
    split = json.loads(args.split.read_text(encoding="utf-8"))
    if split.get("schema_version") != 1:
        raise ValueError("Unknown IL split schema")
    map_dir = (args.map_dir or Path(split["source_manifest"]).parent).resolve(strict=True)
    manifest = json.loads((map_dir / "training_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "SPIDM001":
        raise ValueError("Expected an SPIDM001 dataset")
    maps = {row["map_id"]: row for row in manifest["maps"]}
    ini = Path(__file__).resolve().parents[1] / "pufferlib/config/ocean/drive.ini"

    args.output.mkdir(parents=True, exist_ok=False)
    dataset = {
        "schema_version": 1, "split_source": str(args.split.resolve()),
        "dynamics": "delta_local", "action_axes": ["dx_m", "dy_m", "dyaw_rad"],
        "mask_partner_padding": True, "diagnostic_only": args.limit_per_split is not None,
        "splits": {}, "summary": {},
    }
    seen = set()
    for name in ("train", "dev", "test"):
        selected = split["splits"][name][:args.limit_per_split]
        entries, errors = [], []
        clips = np.zeros(3, dtype=np.int64)
        samples = skipped = later_samples = 0
        folder = args.output / name
        folder.mkdir()
        for i, picked in enumerate(selected, 1):
            map_id = picked["map_id"]
            row = maps[map_id]
            sid = row["scenario_id"]
            if (sid in seen or any(row[key] != picked[key] for key in
                    ("scenario_id", "file", "frames", "sdc_track_id"))
                    or row["file"] != f"map_{map_id:03d}.bin"
                    or not (map_dir / row["file"]).is_file()):
                raise ValueError(f"Split and BIN manifest disagree for map {map_id}")
            seen.add(sid)
            timeline = np.asarray(row["frame_times_s"], dtype=np.float64)
            if (timeline.shape != (row["frames"],) or not np.isfinite(timeline).all()
                    or np.any(np.diff(timeline) <= 0)):
                raise ValueError(f"Invalid timeline for {sid}")
            data = collect(binding, map_dir, row, timeline, ini, split["seed"])
            frame = np.flatnonzero(data[:, -1]).astype(np.int32)
            values = data[frame, :-1]
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite IL data for {sid}")
            obs, action, raw, error = np.split(values, (values.shape[1] - 9,
                                                        values.shape[1] - 6,
                                                        values.shape[1] - 3), axis=1)
            clipped = np.abs(raw) > 1
            skipped += len(data) - len(frame)
            if not len(frame):
                print(f"{name}: {sid} has no valid adjacent SDC frames", flush=True)
                continue
            clips += clipped.sum(axis=0)
            errors.append(np.abs(error))
            samples += len(frame)
            later_samples += int((frame >= 91).sum())
            path = folder / f"{map_id:04d}.npz"
            np.savez(path, obs=obs, actions=action, raw_actions=raw, clipped=clipped,
                     frame=frame, log_dt_s=timeline[frame + 1] - timeline[frame],
                     reconstruction_error=error)
            entries.append(dict(picked, data_file=str(path.relative_to(args.output)), samples=len(frame)))
            if i % 25 == 0 or i == len(selected):
                print(f"{name}: {i}/{len(selected)} maps, {samples} transitions", flush=True)
        if not samples:
            raise ValueError(f"No valid SDC transitions in split {name}")
        absolute_error = np.concatenate(errors, axis=0)
        dataset["splits"][name] = entries
        dataset["summary"][name] = {
            "maps_selected": len(selected), "maps_written": len(entries), "samples": samples,
            "invalid_pairs": skipped, "samples_from_frame_91": later_samples,
            "action_clip_fraction": (clips / samples).tolist(),
            "reconstruction_mae": absolute_error.mean(axis=0).tolist(),
            "reconstruction_p95": np.quantile(absolute_error, 0.95, axis=0).tolist(),
        }
    manifest_path = args.output / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(dataset, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dataset["summary"], indent=2))
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
