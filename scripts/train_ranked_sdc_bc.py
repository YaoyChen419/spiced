"""Train and evaluate a continuous delta_local BC anchor on ranked Waymo SDC data."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from collect_ranked_sdc_il import sdc_scene
from pufferlib.bc_policy import BCPolicy, load_bc_policy, save_checkpoint
from pufferlib.ocean.drive import binding


AXES = ("dx", "dy", "dyaw")
SCALE = (3.5, 0.1, math.pi / 6)
ROLLOUT_KEYS = ("score", "collision_rate", "offroad_rate", "route_progress", "episode_return", "episode_length")
INI = Path(__file__).resolve().parents[1] / "pufferlib/config/ocean/drive.ini"


def model_layout():
    ego = binding.EGO_FEATURES
    partners, partner_dim = binding.MAX_AGENTS - 1, binding.PARTNER_FEATURES
    roads, road_dim = binding.MAX_ROAD_SEGMENT_OBSERVATIONS, binding.ROAD_FEATURES
    return dict(obs_dim=ego + partners * partner_dim + roads * road_dim,
                input_size=128, hidden_size=512, output_sizes=[], action_type="continuous",
                max_partner_objects=partners, partner_features=partner_dim,
                max_road_objects=roads, road_features=road_dim, ego_dim=ego)


def data_loader(root, entries, obs_dim, batch_size, *, shuffle, seed, pin):
    size = sum(row["samples"] for row in entries)
    obs = np.empty((size, obs_dim), dtype=np.float32)
    actions = np.empty((size, 3), dtype=np.float32)
    offset = 0
    for row in entries:
        count = row["samples"]
        with np.load(root / row["data_file"], allow_pickle=False) as data:
            o, a = data["obs"], data["actions"]
        if (o.shape != (count, obs_dim) or a.shape != (count, 3)
                or not np.isfinite(o).all() or not np.isfinite(a).all() or np.any(np.abs(a) > 1)):
            raise ValueError(f"Invalid observation or action samples in {row['data_file']}")
        obs[offset:offset + count], actions[offset:offset + count] = o, a
        offset += count
    return DataLoader(TensorDataset(torch.from_numpy(obs), torch.from_numpy(actions)),
                      batch_size=batch_size, shuffle=shuffle, pin_memory=pin,
                      generator=torch.Generator().manual_seed(seed))


def driving_exposure(root, splits, rows):
    exposure = {}
    for name, entries in splits.items():
        durations = []
        for entry in entries:
            row = rows[entry["map_id"]]
            timeline = np.asarray(row["frame_times_s"], dtype=np.float64)
            with np.load(root / entry["data_file"], allow_pickle=False) as data:
                frame, elapsed = data["frame"], data["log_dt_s"]
            if (timeline.shape != (entry["frames"],) or frame.shape != (entry["samples"],)
                    or elapsed.shape != frame.shape or frame.dtype.kind not in "iu"
                    or np.any(frame < 0) or np.any(frame >= len(timeline) - 1)
                    or np.any(frame[1:] <= frame[:-1]) or not np.isfinite(elapsed).all()
                    or np.any(elapsed <= 0)
                    or not np.array_equal(elapsed, timeline[frame + 1] - timeline[frame])):
                raise ValueError(f"Invalid or changed logged timeline for {entry['scenario_id']}")
            durations.append(float(elapsed.sum(dtype=np.float64)))
        seconds = math.fsum(durations)
        exposure[name] = {"scenes": len(entries), "transitions": sum(e["samples"] for e in entries),
                          "human_driving_seconds": seconds, "human_driving_hours": seconds / 3600}
    return exposure


def train_epoch(model, batches, optimizer, device):
    model.train()
    loss_sum = torch.zeros((), device=device)
    start = time.perf_counter()
    for obs, action in batches:
        obs, action = obs.to(device, non_blocking=True), action.to(device, non_blocking=True)
        loss = -model.get_action_dist_logits(obs).log_prob(action).sum(dim=-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach() * len(obs)
    size = len(batches.dataset)
    nll = loss_sum.item() / size
    if not math.isfinite(nll):
        raise FloatingPointError("Non-finite training NLL")
    return {"nll": nll, "samples_per_second": size / (time.perf_counter() - start)}


@torch.inference_mode()
def open_loop(model, batches, device):
    model.eval()
    results = []
    for obs, action in batches:
        obs, action = obs.to(device, non_blocking=True), action.to(device, non_blocking=True)
        dist = model.get_action_dist_logits(obs)
        results.append(torch.stack((-dist.log_prob(action), (dist.loc - action).abs(), dist.scale), dim=1))
    nll, error, std = torch.cat(results).cpu().numpy().transpose(1, 0, 2)
    if not np.isfinite(nll).all():
        raise FloatingPointError("Non-finite evaluation NLL")
    metrics = {"nll": float(nll.sum(axis=-1).mean())}
    for i, axis in enumerate(AXES):
        metrics.update({
            f"nll_{axis}": float(nll[:, i].mean()),
            f"mae_{axis}": float(error[:, i].mean() * SCALE[i]),
            f"p90_{axis}": float(np.quantile(error[:, i], 0.9) * SCALE[i]),
            f"std_normalized_{axis}": float(std[:, i].mean()),
            f"std_floor_fraction_{axis}": float((std[:, i] <= math.exp(model.log_std_min) * 1.00001).mean()),
        })
    return metrics


def dev_preview(entries, count, seed):
    rng = np.random.default_rng(seed)
    order = [entries[i] for i in rng.permutation(len(entries))]
    first_by_category = {}
    for row in order:
        first_by_category.setdefault(row["category"], row)
    first = sorted(first_by_category.values(), key=lambda row: row["category"])
    chosen = {row["scenario_id"] for row in first}
    return (first + [row for row in order if row["scenario_id"] not in chosen])[:count]


@torch.inference_mode()
def closed_loop(model, entries, map_dir, rows, device, mode, seed, scene_batch_size):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    records = []
    for start in range(0, len(entries), scene_batch_size):
        with ExitStack() as stack:
            live = []
            for entry in entries[start:start + scene_batch_size]:
                row = rows[entry["map_id"]]
                timeline = np.asarray(row["frame_times_s"], dtype=np.float64)
                scene = stack.enter_context(sdc_scene(
                    binding, map_dir, row, timeline, INI, seed, terminate_on_done=True))
                binding.env_reset(scene[0], seed)
                live.append((entry, scene))
            for _ in range(max(entry["frames"] for entry, _ in live)):
                active = [scene for _, scene in live if scene[-1][0]]
                if active:
                    obs = torch.from_numpy(np.concatenate([scene[1] for scene in active])).to(device)
                    dist = model.get_action_dist_logits(obs)
                    action = dist.loc
                    if mode == "sampled":
                        noise = torch.randn(action.shape, device=device, generator=generator)
                        action = action + noise * dist.scale
                    for scene, act in zip(active, action.clamp(-1, 1).cpu().numpy()):
                        scene[2][0] = act
                remaining = []
                for entry, scene in live:
                    handle, _, action, truncation, mask = scene
                    if not mask[0]:
                        action.fill(0)
                    binding.env_step(handle)
                    if not truncation[0]:
                        remaining.append((entry, scene))
                        continue
                    log = binding.env_log(handle, 1)
                    if not log:
                        raise RuntimeError(f"No terminal SDC log for {entry['scenario_id']}")
                    records.append({
                        "scenario_id": entry["scenario_id"], "category": entry["category"],
                        **{key: float(log[key]) for key in ROLLOUT_KEYS},
                    })
                live = remaining
                if not live:
                    break
            if live:
                raise RuntimeError(f"SDC rollout exceeded map length for {live[0][0]['scenario_id']}")

    by_category = defaultdict(list)
    for row in records:
        by_category[row["category"]].append(row)
    report = {}
    for key, group in [("overall", records), *sorted(by_category.items())]:
        report[key] = {"scenes": len(group), **{
            metric: float(np.mean([row[metric] for row in group])) for metric in ROLLOUT_KEYS
        }}
    return report, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Collected dataset_manifest.json")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--map-dir", type=Path, help="Override the original BIN directory for closed loop")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=12, help="Early stop after this many epochs without improvement")
    parser.add_argument("--closed-every", type=int, default=10)
    parser.add_argument("--closed-dev-maps", type=int, default=16)
    parser.add_argument("--closed-batch-maps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--swanlab-project")
    parser.add_argument("--run-name")
    parser.add_argument("--dev-only", action="store_true", help="Report a sweep stage on dev only")
    parser.add_argument("--resume-trial", action="store_true", help="Continue an existing dev-only trial")
    parser.add_argument("--evaluate-checkpoint", type=Path, help="Evaluate a selected checkpoint without fitting")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.patience, args.closed_every,
           args.closed_dev_maps, args.closed_batch_maps) < 1 or not 0 < args.lr < math.inf:
        parser.error("Training and evaluation intervals, sizes and learning rate must be positive")
    if (args.resume_trial and not args.dev_only) or (args.dev_only and args.evaluate_checkpoint):
        parser.error("Resume requires --dev-only and final evaluation is a separate mode")

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    if (dataset.get("schema_version") != 1 or dataset.get("diagnostic_only")
            or dataset.get("dynamics") != "delta_local"
            or dataset.get("action_axes") != ["dx_m", "dy_m", "dyaw_rad"]):
        raise ValueError("Expected the full continuous delta_local SDC dataset")
    splits = dataset["splits"]
    if not all(splits.get(name) for name in ("train", "dev", "test")):
        raise ValueError("Train, dev and test splits must be populated")
    chosen = [entry for name in ("train", "dev", "test") for entry in splits[name]]
    if len({entry["scenario_id"] for entry in chosen}) != len(chosen):
        raise ValueError("Duplicate scene across dataset splits")
    if args.map_dir:
        map_dir = args.map_dir.resolve(strict=True)
    else:
        split_source = json.loads(Path(dataset["split_source"]).read_text(encoding="utf-8"))
        map_dir = Path(split_source["source_manifest"]).resolve(strict=True).parent
    manifest = json.loads((map_dir / "training_manifest.json").read_text(encoding="utf-8"))
    rows = {row["map_id"]: row for row in manifest["maps"]}
    for entry in chosen:
        row = rows[entry["map_id"]]
        if (any(entry[k] != row[k] for k in ("scenario_id", "file", "frames", "sdc_track_id"))
                or not (map_dir / row["file"]).is_file()):
            raise ValueError(f"BIN and SDC dataset disagree for {entry['scenario_id']}")
    exposure = driving_exposure(
        args.dataset.parent, {k: v for k, v in splits.items() if k != "test" or not args.dev_only}, rows)
    print("Retained human SDC driving data (one pass):", json.dumps(exposure), flush=True)

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.distributions.Distribution.set_default_validate_args(False)
    layout = model_layout()
    loader_kwargs = dict(obs_dim=layout["obs_dim"], batch_size=args.batch_size,
                         seed=args.seed, pin=device.type == "cuda")
    if not args.evaluate_checkpoint:
        train = data_loader(args.dataset.parent, splits["train"], shuffle=True, **loader_kwargs)
        dev = data_loader(args.dataset.parent, splits["dev"], shuffle=False, **loader_kwargs)
        model = BCPolicy(**layout, mask_partner_padding=True).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    preview = dev_preview(splits["dev"], args.closed_dev_maps, args.seed)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(map_dir=str(map_dir), model=dict(layout, mask_partner_padding=True),
                  dev_preview_ids=[row["scenario_id"] for row in preview],
                  data_summary={k: dataset["summary"][k] for k in exposure}, driving_exposure=exposure)
    state_path = args.output / "trial_state.pt"
    best, best_epoch, epoch = math.inf, 0, 0
    if args.resume_trial:
        original = json.loads((args.output / "config.json").read_text(encoding="utf-8"))
        for key in ("dataset", "map_dir", "seed", "lr", "batch_size", "patience", "dev_preview_ids",
                    "swanlab_project"):
            if original[key] != config[key]:
                raise ValueError(f"Trial setting changed on continuation: {key}")
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        train.generator.set_state(state["shuffle_rng"])
        torch.set_rng_state(state["torch_rng"])
        best, best_epoch, epoch = state["best"], state["best_epoch"], state["epoch"]
        del state
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    run = None
    if args.swanlab_project:
        import swanlab
        id_path = args.output / "swanlab_id.txt"
        resume = {"id": id_path.read_text(encoding="utf-8").strip(), "resume": "must"} if args.resume_trial else {}
        run = swanlab.init(project=args.swanlab_project, experiment_name=args.run_name,
                           group="waymo20s-sdc-il", config=config, **resume)
        if args.dev_only and not args.resume_trial:
            id_path.write_text(run.id + "\n", encoding="utf-8")

    def evaluate(entries):
        return {mode: closed_loop(model, entries, map_dir, rows, device, mode,
                                  args.seed, args.closed_batch_maps) for mode in ("mean", "sampled")}

    def log(path, values, step):
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(epoch=step, **values)) + "\n")
        if run is not None:
            run.log(values, step=step)

    def closed_metrics(name, evaluations):
        return {f"il/{name}/{mode}/{category}/{key}": value
                for mode, (report, _) in evaluations.items()
                for category, metrics in report.items() for key, value in metrics.items()}

    history = args.output / "metrics.jsonl"
    checkpoint = args.evaluate_checkpoint or (args.output / "best_nll.pt")
    completed = False
    try:
        if not args.resume_trial:
            log(history, {f"il/data/{name}/{key}": value for name, stats in exposure.items()
                          for key, value in stats.items()}, 0)
        first_epoch = epoch + 1
        stop_epoch = 0 if args.evaluate_checkpoint else args.epochs
        for epoch in range(first_epoch, stop_epoch + 1):
            train_stats = train_epoch(model, train, optimizer, device)
            dev_stats = open_loop(model, dev, device)
            if dev_stats["nll"] < best:
                best, best_epoch = dev_stats["nll"], epoch
                candidate = checkpoint.with_suffix(".tmp")
                save_checkpoint(candidate, model, dict(
                    epoch=epoch, val_nll=best, train_nll=train_stats["nll"],
                    num_maps=exposure["train"]["scenes"],
                    train_human_driving_hours=exposure["train"]["human_driving_hours"]))
                candidate.replace(checkpoint)
            metrics = {f"il/{name}/{k}": v for name, stats in
                       (("train", train_stats), ("dev_open", dev_stats)) for k, v in stats.items()}
            metrics.update({"il/best_dev_nll": best, "il/best_epoch": best_epoch})
            if epoch % args.closed_every == 0:
                metrics.update(closed_metrics("dev_closed_preview", evaluate(preview)))
            log(history, metrics, epoch)
            print(f"epoch {epoch}: train NLL {train_stats['nll']:.5f}, dev NLL {dev_stats['nll']:.5f}, "
                  f"best epoch {best_epoch}", flush=True)
            if epoch - best_epoch >= args.patience:
                print(f"Early stop at epoch {epoch}", flush=True)
                break

        if args.dev_only:
            temporary = state_path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                            best=best, best_epoch=best_epoch, shuffle_rng=train.generator.get_state(),
                            torch_rng=torch.get_rng_state()), temporary)
            temporary.replace(state_path)
        model, checkpoint_stats = load_bc_policy(checkpoint, device=str(device), **layout)
        if args.dev_only:
            results = evaluate(preview)
            stage = {"epoch_budget": args.epochs, "epochs_completed": epoch,
                     "best_epoch": best_epoch, "best_dev_nll": best,
                     "early_stopped": epoch - best_epoch >= args.patience,
                     "dev_closed": {mode: report for mode, (report, _) in results.items()}}
            (args.output / f"stage_{args.epochs:04d}.json").write_text(
                json.dumps(stage, indent=2) + "\n", encoding="utf-8")
            # Keep local epoch history monotonic when the next stage resumes.
            if run is not None:
                run.log({"il/sweep/epoch_budget": args.epochs,
                         **closed_metrics("dev_best_checkpoint", results)}, step=epoch)
            completed = True
            return
        if args.evaluate_checkpoint:
            best_epoch, best = int(checkpoint_stats["epoch"]), float(checkpoint_stats["val_nll"])
        test = data_loader(args.dataset.parent, splits["test"], shuffle=False, **loader_kwargs)
        test_stats = open_loop(model, test, device)
        final = {"best_epoch": best_epoch, "best_dev_nll": best, "test_open": test_stats,
                 "driving_exposure": exposure}
        metrics = {f"il/test_open/{k}": v for k, v in test_stats.items()}
        for name in ("dev", "test"):
            results = evaluate(splits[name])
            metrics.update(closed_metrics(f"{name}_closed_final", results))
            final[f"{name}_closed"] = {
                mode: {"summary": report, "scenes": records} for mode, (report, records) in results.items()
            }
        (args.output / "evaluation.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
        log(history, metrics, epoch + 1)
        print(f"Best anchor: {checkpoint}. Final test NLL: {test_stats['nll']:.5f}", flush=True)
        completed = True
    finally:
        if run is not None:
            run.finish(state="success" if completed else "crashed")


if __name__ == "__main__":
    main()
