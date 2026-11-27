"""Build reproducible, disjoint SDC imitation-learning splits from ranked BINs."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import sqlite3


def allocate(total, weights, capacity):
    """Apportion an exact total, redistributing quota when a group runs out."""
    counts = {key: 0 for key in weights}
    remaining = total
    while remaining:
        active = [key for key in sorted(weights) if counts[key] < capacity[key]]
        if not active:
            raise ValueError(f"Pool is short by {remaining} maps")
        weight_sum = sum(weights[key] for key in active)
        shares = {
            key: remaining * (weights[key] / weight_sum if weight_sum else 1 / len(active))
            for key in active
        }
        floors = {
            key: min(int(shares[key]), capacity[key] - counts[key]) for key in active
        }
        for key, count in floors.items():
            counts[key] += count
            remaining -= count
        for key in sorted(active, key=lambda key: (-(shares[key] % 1), key)):
            if remaining and counts[key] < capacity[key]:
                counts[key] += 1
                remaining -= 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--map-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-maps", type=int, required=True)
    parser.add_argument("--mix", type=float, nargs=3, metavar=("MIXED", "STRAIGHT", "OTHER"),
                        default=(50, 30, 20))
    parser.add_argument("--dev-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not all(math.isfinite(w) and w >= 0 for w in args.mix) or not any(args.mix):
        parser.error("--mix must contain finite, nonnegative weights with a positive total")
    if not all(0 < f < 1 for f in (args.dev_fraction, args.test_fraction)):
        parser.error("dev and test fractions must each be between 0 and 1")
    dev_size = round(args.num_maps * args.dev_fraction)
    test_size = round(args.num_maps * args.test_fraction)
    if min(dev_size, test_size, args.num_maps - dev_size - test_size) < 1:
        parser.error("train, dev and test must each contain at least one map")

    database = args.database.resolve(strict=True)
    map_dir = args.map_dir.resolve(strict=True)
    manifest_path = map_dir / "training_manifest.json"
    if args.output.resolve() in (database, manifest_path):
        parser.error("--output must differ from the source database and BIN manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "SPIDM001":
        parser.error("Expected an SPIDM001 training_manifest.json")
    with sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True) as db:
        categories = dict(db.execute("SELECT scenario_id, category FROM map_task_classification"))

    weights = dict(zip(("mixed", "straight_following", "other"), args.mix))
    groups = {key: [] for key in weights}
    excluded = Counter()
    seen = set()
    for row in sorted(manifest["maps"], key=lambda row: row["map_id"]):
        sid = row["scenario_id"]
        if sid in seen:
            excluded["duplicate_scenario"] += 1
            continue
        category = categories.get(sid)
        if category in (None, "unavailable", "insufficient_evidence"):
            excluded[category or "missing_classification"] += 1
            continue
        if row.get("sdc_track_id") is None or row["sdc_track_id"] < 0 or row["frames"] < 2:
            excluded["missing_sdc_or_frames"] += 1
            continue
        if not (map_dir / row["file"]).is_file():
            parser.error(f"Missing BIN listed in manifest: {row['file']}")
        seen.add(sid)
        fields = ("scenario_id", "map_id", "file", "frames", "sdc_track_id")
        group = category if category in weights else "other"
        groups[group].append(dict(category=category, **{key: row[key] for key in fields}))

    sizes = {key: len(rows) for key, rows in groups.items()}
    capacity = {key: size if weights[key] else 0 for key, size in sizes.items()}
    requested = allocate(args.num_maps, weights, dict.fromkeys(weights, args.num_maps))
    if args.num_maps > sum(capacity.values()):
        parser.error(f"Requested {args.num_maps} maps, only {sum(capacity.values())} are usable: {sizes}")
    # Preserve every feasible requested slot before redistributing any shortfall.
    selected = {key: min(requested[key], capacity[key]) for key in groups}
    extra = allocate(args.num_maps - sum(selected.values()), weights,
                     {key: capacity[key] - selected[key] for key in groups})
    selected = {key: selected[key] + extra[key] for key in groups}
    dev_counts = allocate(dev_size, selected, selected)
    test_counts = allocate(test_size, selected,
                           {key: selected[key] - dev_counts[key] for key in groups})
    splits = {"train": [], "dev": [], "test": []}
    rng = random.Random(args.seed)
    for key, rows in groups.items():
        rng.shuffle(rows)
        dev_end = dev_counts[key]
        test_end = dev_end + test_counts[key]
        splits["dev"].extend(rows[:dev_end])
        splits["test"].extend(rows[dev_end:test_end])
        splits["train"].extend(rows[test_end:selected[key]])
    for rows in splits.values():
        rng.shuffle(rows)

    summary = {
        "available_by_group": sizes,
        "requested_by_group": requested,
        "selected_by_group": selected,
        "shortfall_by_group": {key: max(0, requested[key] - selected[key]) for key in groups},
        "excluded": dict(excluded),
        "split_sizes": {key: len(rows) for key, rows in splits.items()},
        "split_categories": {
            key: dict(sorted(Counter(row["category"] for row in rows).items()))
            for key, rows in splits.items()
        },
    }
    result = {
        "schema_version": 1,
        "source_manifest": str(manifest_path),
        "source_database": str(database),
        "seed": args.seed,
        "mix": weights,
        "summary": summary,
        "splits": splits,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
