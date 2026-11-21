"""Sample enhanced SPiCED maps and measure traffic retained by scene caps.

Uses recorded trajectories throughout, including the SDC's. Models admission
at init_step in create_all_valid mode, before any policy or physics runs.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import struct


FOOTER = struct.Struct("<8sQQ32s")
ENTITY_HEADER = struct.Struct("<4i")


@dataclass
class Track:
    kind: int
    frames: tuple


def read_map(path):
    data = path.read_bytes()
    tag, prefix_size, raw_size, digest = FOOTER.unpack_from(data, len(data) - FOOTER.size)
    payload = memoryview(data)[:-FOOTER.size]
    if tag != b"SPIDM001" or prefix_size + raw_size != len(payload):
        raise ValueError("invalid SPIDM001 footer")
    if hashlib.sha256(payload).digest() != digest:
        raise ValueError("checksum mismatch")

    scenario = data[:16].rstrip(b"\0").decode("ascii")
    sdc, predict_count = struct.unpack_from("<2i", data, 16)
    offset = 24 + 4 * predict_count
    count, _ = struct.unpack_from("<2i", data, offset)
    offset += 8
    tracks = []
    for _ in range(count):
        _, kind, _, size = ENTITY_HEADER.unpack_from(data, offset)
        offset += ENTITY_HEADER.size
        if kind not in (1, 2, 3) or size <= 0 or offset + 52 * size + 28 > prefix_size:
            raise ValueError("invalid actor record")
        arrays = struct.unpack_from(f"<{7 * size}f{size}i", data, offset)
        frames = tuple(zip(*(arrays[i * size:(i + 1) * size] for i in (0, 1, 3, 4, 6, 7))))
        tracks.append(Track(kind, frames))
        offset += 52 * size + 28
    return scenario, sdc, tracks


def state(track, tick):
    if 0 <= tick < len(track.frames):
        x, y, vx, vy, yaw, valid = track.frames[tick]
        if valid == 1:
            return x, y, vx, vy, yaw
    return None


def measure(tracks, sdc, admitted, ticks, radius):
    vehicles = [tracks[i] for i in admitted if i != sdc and tracks[i].kind == 1]
    moving_counts = []
    visible_counts = []
    total_vehicle_counts = []
    scene_moving_counts = []
    following_frames = 0
    for tick in ticks:
        ego = state(tracks[sdc], tick)
        if ego is None:
            continue
        ex, ey, evx, evy, yaw = ego
        c, s = math.cos(yaw), math.sin(yaw)
        visible = moving = valid = 0
        scene_moving = int(evx * evx + evy * evy > 1.0)
        following = False
        for track in vehicles:
            position = state(track, tick)
            if position is None:
                continue
            valid += 1
            x, y, vx, vy, heading = position
            is_moving = vx * vx + vy * vy > 1.0
            scene_moving += is_moving
            dx, dy = x - ex, y - ey
            if dx * dx + dy * dy > radius * radius:
                continue
            visible += 1
            moving += is_moving
            ahead = dx * c + dy * s
            lateral = abs(-dx * s + dy * c)
            if (0 < ahead <= 30 and lateral < 2 and math.cos(heading - yaw) >= 0.9
                    and evx * c + evy * s > 1):
                following = True
        total_vehicle_counts.append(valid + 1)
        scene_moving_counts.append(scene_moving)
        moving_counts.append(moving)
        visible_counts.append(visible)
        following_frames += following
    return {
        "ego_valid_frames": len(visible_counts),
        "mean_scene_vehicles_on_ego_valid_frames": statistics.mean(total_vehicle_counts),
        "peak_scene_vehicles_on_ego_valid_frames": max(total_vehicle_counts),
        "mean_scene_moving_vehicles": statistics.mean(scene_moving_counts),
        "mean_ego_nearby_vehicles": statistics.mean(visible_counts),
        "mean_ego_nearby_moving_vehicles": statistics.mean(moving_counts),
        "peak_ego_nearby_moving_vehicles": max(moving_counts),
        "following_proxy_frame_fraction": following_frames / len(visible_counts),
    }


def audit(path, caps, init_step, radius):
    scenario, sdc, tracks = read_map(path)
    if not 0 <= sdc < len(tracks) or tracks[sdc].kind != 1 or state(tracks[sdc], init_step) is None:
        raise ValueError("SDC has no valid vehicle state at init_step")
    eligible = [sdc] + [i for i, t in enumerate(tracks) if i != sdc and state(t, init_step) is not None]
    ticks = range(init_step, len(tracks[sdc].frames))
    all_recorded = [i for i, track in enumerate(tracks) if any(frame[-1] == 1 for frame in track.frames[init_step:])]
    admitted_by_cap = {cap: eligible[:cap] if cap else all_recorded for cap in caps}
    return {
        "file": path.name,
        "scenario_id": scenario,
        "recorded_tracks": len(tracks),
        "recorded_vehicle_tracks": sum(t.kind == 1 for t in tracks),
        "valid_actors_at_init": len(eligible),
        "valid_vehicles_at_init": sum(tracks[i].kind == 1 for i in eligible),
        "vehicles_valid_only_after_init": sum(
            t.kind == 1 and state(t, init_step) is None
            and any(frame[-1] == 1 for frame in t.frames[init_step + 1:]) for t in tracks
        ),
        "caps": {
            str(cap): {
                "admitted_actors": len(admitted),
                "admitted_vehicles": sum(tracks[i].kind == 1 for i in admitted),
                **measure(tracks, sdc, admitted, ticks, radius),
            } for cap, admitted in admitted_by_cap.items()
        },
    }


def summarize(rows, caps):
    def nearby(row, cap):
        return row["caps"][str(cap)]["mean_ego_nearby_moving_vehicles"]

    output = {}
    baseline = caps[0]
    for cap in caps:
        selected = [r["caps"][str(cap)] for r in rows]
        output[str(cap)] = {
            "maps_at_cap": sum(r["admitted_actors"] == cap for r in selected),
            "maps_with_actors_truncated": sum(row["valid_actors_at_init"] > cap for row in rows) if cap else 0,
            "median_admitted_vehicles": statistics.median(r["admitted_vehicles"] for r in selected),
            "median_mean_scene_moving_vehicles": statistics.median(
                r["mean_scene_moving_vehicles"] for r in selected
            ),
            "median_ego_nearby_moving_vehicles": statistics.median(nearby(r, cap) for r in rows),
            "median_added_nearby_moving_vehicles": statistics.median(
                nearby(r, cap) - nearby(r, baseline) for r in rows
            ),
            "median_following_proxy_frame_fraction": statistics.median(
                r["following_proxy_frame_fraction"] for r in selected
            ),
        }

    def top(key):
        return [r["file"] for r in sorted(rows, key=key, reverse=True)[:5]]

    return output, {
        "highest_scene_moving_count_at_max_cap": top(
            lambda row: row["caps"][str(caps[-1])]["mean_scene_moving_vehicles"]
        ),
        "highest_moving_density_by_cap": {str(cap): top(lambda r: nearby(r, cap)) for cap in caps},
        "largest_moving_density_gain_by_cap": {
            str(cap): top(lambda r: nearby(r, cap) - nearby(r, baseline)) for cap in caps[1:]
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="enhanced BIN directory or a single BIN")
    parser.add_argument("--sample", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--caps", type=int, nargs="+", default=[32, 64, 128],
                        help="0 replays all recorded tracks, including late arrivals")
    parser.add_argument("--init-step", type=int, default=0)
    parser.add_argument("--radius", type=float, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.sample < 1 or args.init_step < 0 or not math.isfinite(args.radius) or args.radius <= 0:
        parser.error("sample and radius must be positive, init-step must be nonnegative")
    if any(not 0 <= cap <= 128 for cap in args.caps):
        parser.error("each cap must be 0 for full replay or between 1 and 128")
    caps = sorted(set(args.caps), key=lambda cap: (cap == 0, cap))
    maps = [args.source] if args.source.is_file() else sorted(args.source.glob("map_*.bin"))
    if not maps:
        parser.error("source contains no maps")
    selected = sorted(random.Random(args.seed).sample(maps, min(args.sample, len(maps))))
    rows, skipped = [], []
    for path in selected:
        try:
            rows.append(audit(path, caps, args.init_step, args.radius))
        except (OSError, ValueError, struct.error) as exc:
            skipped.append({"file": path.name, "error": str(exc)})
    summary, representative = summarize(rows, caps) if rows else ({}, {})
    report = {
        "source": str(args.source),
        "available_maps": len(maps),
        "sampled_maps": len(selected),
        "valid_maps": len(rows),
        "seed": args.seed,
        "init_step": args.init_step,
        "ego_radius_m": args.radius,
        "summary": summary,
        "representative_maps": representative,
        "skipped_maps": skipped,
        "maps": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("valid_maps", "summary", "representative_maps")}, indent=2))
    print(f"Report: {args.output}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
