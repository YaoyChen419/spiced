"""Prepare Waymo MOBIL sidecars for the exact BIN files used by Drive."""
import argparse
from collections import Counter
from pathlib import Path
import struct

import numpy as np

from convert_drive_bin import parse_current


def read_scenario(path, raw_dir, scene_id):
    from waymo_open_dataset.protos import scenario_pb2

    footer = struct.Struct("<8sQQ32s")
    with path.open("rb") as stream:
        stream.seek(-footer.size, 2)
        tag, offset, size, _ = footer.unpack(stream.read())
        if tag == b"SPIDM001" and offset + size + footer.size == stream.tell():
            stream.seek(offset)
            return scenario_pb2.Scenario.FromString(stream.read(size))
    if raw_dir is not None:
        return scenario_pb2.Scenario.FromString((raw_dir / f"{scene_id}.pb").read_bytes())
    raise ValueError("BIN has no embedded Waymo Scenario; supply --raw-dir")


def progress_at(point, simulator_points):
    start = simulator_points[:-1]
    delta = simulator_points[1:] - start
    length = np.linalg.norm(delta[:, :2], axis=-1)
    valid = length > 1e-3
    if not valid.any():
        return None
    offset = point - start
    t = np.clip((offset[:, :2] * delta[:, :2]).sum(-1) /
                np.maximum(length * length, 1e-6), 0.0, 1.0)
    error = point - (start + t[:, None] * delta)
    dist = np.where(valid & (np.abs(error[:, 2]) <= 1.0), np.linalg.norm(error[:, :2], axis=-1), np.inf)
    nearest = int(np.argmin(dist))
    if dist[nearest] > 0.75:
        return None
    return float(length[:nearest].sum() + t[nearest] * length[nearest])


def rules_for_map(scene, simulator_map):
    if scene.scenario_id != simulator_map["scenario_id"]:
        raise ValueError("Waymo Scenario ID differs from the simulator map")
    roads = simulator_map["roads"]
    counts = Counter(road["id"] for road in roads)
    road_by_id = {road["id"]: (index, road) for index, road in enumerate(roads) if counts[road["id"]] == 1}
    features = {feature.id: feature for feature in scene.map_features}
    rules = set()
    for feature_id, feature in features.items():
        if not feature.HasField("lane") or feature.lane.type not in (1, 2) or feature_id not in road_by_id:
            continue
        source, road = road_by_id[feature_id]
        lane = feature.lane
        if road["type"] != 4 or road["size"] < 2:
            continue
        sim_points = np.asarray(road["points"], dtype=np.float64).T
        raw_points = np.array([(p.x, p.y, p.z) for p in lane.polyline])
        if len(raw_points) < 2:
            continue
        # IDs alone are insufficient when the converter has reversed or replaced a lane.
        first = progress_at(raw_points[0], sim_points)
        last = progress_at(raw_points[-1], sim_points)
        if first is None or last is None or first >= last:
            continue
        for side, boundaries, neighbors in ((1, lane.left_boundaries, lane.left_neighbors),
                                            (-1, lane.right_boundaries, lane.right_neighbors)):
            def add(boundary, start, end, target, target_lo=0.0, target_hi=0.0):
                line = road_by_id.get(boundary.boundary_feature_id)
                if line is None or line[1]["type"] not in (5, 6) or not 0 <= start < end < len(raw_points):
                    return
                lo = progress_at(raw_points[start], sim_points)
                hi = progress_at(raw_points[end], sim_points)
                if lo is not None and hi is not None and lo < hi:
                    rules.add((source, side, target, line[0], lo, hi, target_lo, target_hi))

            # Use double-solid markings or physical edges as restrictions.
            # Single-solid markings alone do not establish a universal prohibition.
            for boundary in boundaries:
                line = features.get(boundary.boundary_feature_id)
                if boundary.boundary_type in (3, 7) or (line is not None and line.HasField("road_edge")):
                    add(boundary, boundary.lane_start_index, boundary.lane_end_index, -1)
            for neighbor in neighbors:
                target = road_by_id.get(neighbor.feature_id)
                target_feature = features.get(neighbor.feature_id)
                if (target is None or target[1]["type"] != 4 or target_feature is None or
                    not target_feature.HasField("lane") or target_feature.lane.type not in (1, 2)):
                    continue
                other_points = target_feature.lane.polyline
                if not 0 <= neighbor.neighbor_start_index < neighbor.neighbor_end_index < len(other_points):
                    continue
                target_points = np.asarray(target[1]["points"], dtype=np.float64).T
                if len(target_points) < 2:
                    continue
                left = other_points[neighbor.neighbor_start_index]
                right = other_points[neighbor.neighbor_end_index]
                target_lo = progress_at((left.x, left.y, left.z), target_points)
                target_hi = progress_at((right.x, right.y, right.z), target_points)
                if target_lo is None or target_hi is None or target_lo >= target_hi:
                    continue
                for boundary in neighbor.boundaries:
                    if boundary.boundary_type == 1:
                        add(boundary, max(neighbor.self_start_index, boundary.lane_start_index),
                            min(neighbor.self_end_index, boundary.lane_end_index),
                            target[0], target_lo, target_hi)
    return np.asarray(sorted(rules), dtype=np.float32).reshape(-1, 8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, help="Optional original Waymo Scenario .pb files by scene ID")
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    total = maps_with_rules = missing = 0
    for path in sorted(options.maps.glob("map_*.bin")):
        simulator_map = parse_current(path, road_points=True)
        try:
            scene = read_scenario(path, options.raw_dir, simulator_map["scenario_id"])
        except (FileNotFoundError, ValueError) as error:
            print(f"{path.name}: {error}")
            missing += 1
            continue
        rules = rules_for_map(scene, simulator_map)
        np.savez(options.out / f"{path.stem}.mobil.npz", scene_id=scene.scenario_id, rules=rules)
        total += len(rules)
        maps_with_rules += bool(len(rules))
    print(f"MOBIL: {total} rules across {maps_with_rules} maps; {missing} source scenarios unavailable")
    if not maps_with_rules:
        raise SystemExit("No map produced verifiable MOBIL rules")


if __name__ == "__main__":
    main()
