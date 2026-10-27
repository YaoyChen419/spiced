"""Platform PER configuration and checkpoint semantics, outside native BaseArgs."""
import json
import math

FIELDS = {"prioritized_replay", "per_alpha", "per_beta0", "per_beta_enabled",
          "per_eps", "per_sequence_length"}
SEMANTICS = {"sampling": "global_segments_with_replacement_v1",
             "priority": "sum_valid_twin_mean_abs_td_eps_alpha_amax_new_v1",
             "importance": "raw_is_q_actor_alpha_valid_position_mean_v1",
             "beta_progress": "received_agent_slots_over_total_vector_iterations_times_agents"}


def replay_spec(settings):
    if not isinstance(settings, dict) or type(settings.get("prioritized_replay")) is not bool:
        raise ValueError("PER JSON requires an explicit boolean prioritized_replay")
    if not settings["prioritized_replay"]:
        if set(settings) != {"prioritized_replay"}:
            raise ValueError("Disabled PER accepts only prioritized_replay=false; remove unused fields")
        return {"prioritized_replay": False}
    if set(settings) != FIELDS:
        raise ValueError(f"Enabled PER requires exactly these explicit fields: {sorted(FIELDS)}")
    if type(settings["per_beta_enabled"]) is not bool:
        raise ValueError("per_beta_enabled must be boolean")
    for key in ("per_alpha", "per_beta0"):
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{key} must be finite and in [0,1]")
    eps = settings["per_eps"]
    if (type(eps) not in (int, float) or not math.isfinite(eps)
            or not float.fromhex("0x1p-126") <= eps <= float.fromhex("0x1.fffffep127")):
        raise ValueError("per_eps must be a positive normal FP32 value")
    if type(settings["per_sequence_length"]) is not int or settings["per_sequence_length"] <= 0:
        raise ValueError("per_sequence_length must be a positive integer")
    return {**settings, **SEMANTICS}


def checkpoint_replay_spec(checkpoint):
    if checkpoint["schema_version"] in (1, 2, 3):
        return {"prioritized_replay": False}
    if checkpoint["schema_version"] not in (4, 5):
        raise ValueError("Unsupported FastDSAC replay schema")
    saved = checkpoint.get("replay_spec")
    if not isinstance(saved, dict):
        raise ValueError("Checkpoint is missing replay semantics")
    expected = replay_spec({key: value for key, value in saved.items() if key in FIELDS})
    if saved != expected or checkpoint["full_args"].get("fastdsac_replay_spec") != expected:
        raise ValueError("Checkpoint replay metadata is inconsistent")
    if expected["prioritized_replay"]:
        received = checkpoint["counters"].get("received")
        if (type(received) is not int or received < 0
                or received != checkpoint["next_step"] * checkpoint["args"]["num_envs"]):
            raise ValueError("Checkpoint is missing consistent PER beta progress counters")
    return expected


def configuration(config, checkpoint):
    saved = checkpoint_replay_spec(checkpoint) if checkpoint is not None else {"prioritized_replay": False}
    path = config.get("fastdsac_per_config")
    if path:
        with open(path, encoding="utf-8") as file:
            spec = replay_spec(json.load(file))
    else:
        spec = dict(saved)
    inline = config.get("fastdsac_per", {})
    if not isinstance(inline, dict) or set(inline) - FIELDS:
        raise ValueError("fastdsac_per inline fields must match the explicit PER configuration")
    if inline:
        settings = {key: value for key, value in spec.items() if key in FIELDS}
        settings.update(inline)
        if inline.get("prioritized_replay") is False and set(inline) == {"prioritized_replay"}:
            settings = {"prioritized_replay": False}
        spec = replay_spec(settings)
    if checkpoint is not None and config.get("fastdsac_load_mode", "weights") == "resume" and spec != saved:
        raise ValueError("PER settings differ from checkpoint; use weights for a new experiment")
    return spec


def learning_budget(spec, args, collection):
    """Keep the native N*K nominal budget; reject unsupported mappings."""
    budget = args.num_envs * max(1, args.batch_size // args.num_envs)
    if spec["prioritized_replay"]:
        length = spec["per_sequence_length"]
        if args.buffer_size < length or budget % length:
            raise ValueError("PER capacity must fit a segment and native N*K learning budget must divide by segment length")
        if "sequence_length" in collection and length != collection["sequence_length"]:
            raise ValueError("Recurrent PER requires per_sequence_length == platform BPTT")
    return budget


def beta_value(spec, received, total_agent_slots):
    if not spec["prioritized_replay"] or not spec["per_beta_enabled"]:
        return None
    return spec["per_beta0"] + (1 - spec["per_beta0"]) * min(1.0, received / total_agent_slots)
