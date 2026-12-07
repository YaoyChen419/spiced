"""FastDSAC integration settings: explicit projection, replay and model contracts."""
import math
import json
from .config import BaseArgs


ALIASES = {
    "train.seed": ("seed",),
    "train.torch_deterministic": ("torch_deterministic",),
    "train.learning_rate": ("actor_learning_rate", "critic_learning_rate"),
    "train.gamma": ("gamma",),
    "train.minibatch_size": ("batch_size",),
    "train.compile": ("compile",),
    "train.compile_mode": ("compile_mode",),
    "train.max_grad_norm": ("max_grad_norm",),
}
DEFERRED = {"train.total_timesteps", "train.checkpoint_interval", "eval.eval_interval"}
PPO_ONLY = {
    "train.optimizer", "train.anneal_lr", "train.anneal_entropy", "train.ent_coef",
    "train.adam_beta1", "train.adam_beta2", "train.adam_eps", "train.gae_lambda",
    "train.update_epochs", "train.clip_coef", "train.vf_coef", "train.vf_clip_coef",
    "train.vtrace_rho_clip", "train.vtrace_c_clip", "train.max_minibatch_size",
    "train.prio_alpha", "train.prio_beta0", "train.compile_fullgraph", "train.cpu_offload",
}


# These declarations are derived, platform-owned or inactive in the native core.
# They remain legal in the original JSON; experiments must not pretend to tune them.
INACTIVE_NATIVE = {"env_name", "num_envs", "num_eval_envs", "cuda", "device_rank",
                   "checkpoint_path", "target_entropy", "use_nact", "measure_burnin",
                   "project", "exp_name", "use_wandb", "use_domain_randomization",
                   "use_push_randomization", "use_tuned_reward"}


def native_inline(config, allowed):
    values = config.get("fastdsac", {})
    if not isinstance(values, dict) or set(values) - set(allowed):
        raise ValueError("fastdsac inline configuration must contain only native BaseArgs fields")
    if set(values) & INACTIVE_NATIVE:
        raise ValueError(f"Derived/unsupported native inline fields: {sorted(set(values) & INACTIVE_NATIVE)}")
    result = dict(values)
    for key, value in values.items():
        expected = allowed[key]
        if ((expected in (bool, int) and type(value) is not expected)
                or (expected is float and (type(value) not in (int, float) or not math.isfinite(value)))
                or (expected is str and not isinstance(value, str))):
            raise ValueError(f"Native inline value has the wrong type: {key}")
        if expected is float:
            result[key] = float(value)
    return result


def explicit_keys(config):
    keys = config.get("_explicit_config_keys", [])
    selected = config.get("fastdsac_platform_keys")
    if selected is None:
        selected = ([] if config.get("fastdsac_config") else
                    config.get("_fastdsac_adapter_defaults", {}).get("platform_keys", []))
    if (not isinstance(keys, (list, tuple)) or not isinstance(selected, (list, tuple))
            or any(not isinstance(key, str) for key in (*keys, *selected))):
        raise ValueError("Explicit configuration keys must be lists of dotted field names")
    supported = set(ALIASES) | DEFERRED | {"train.precision", "train.batch_size", "train.rollout_horizon",
                                                      "rnn_name", "rnn.input_size", "rnn.hidden_size",
                                                      "policy.input_size", "policy.hidden_size"}
    if set(selected) - supported:
        raise ValueError(f"Unsupported explicit platform projection: {sorted(set(selected) - supported)}")
    result = set(keys) | set(selected)
    forbidden = result & PPO_ONLY
    if forbidden:
        raise ValueError(f"PPO-only settings cannot tune FastDSAC: {sorted(forbidden)}; use native/PER JSON fields")
    return result


def _value(config, key):
    section, field = key.split(".", 1)
    if section not in config or field not in config[section]:
        raise ValueError(f"Explicit platform value is missing: {key}")
    return config[section][field]


def _integer(value, key, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")


def project_native(overrides, config):
    keys = explicit_keys(config)
    projected, values, assignments = dict(overrides), {}, {}
    for key in sorted(keys & (set(ALIASES) | DEFERRED | {"train.precision"})):
        value = _value(config, key)
        values[key] = value
        if key in DEFERRED:
            _integer(value, key, 1 if key == "train.total_timesteps" else 0)
            continue
        if key in ("train.seed", "train.minibatch_size"):
            _integer(value, key, 0 if key == "train.seed" else 1)
            if key == "train.seed" and value >= 2 ** 32:
                raise ValueError("train.seed must fit NumPy's unsigned 32-bit seed")
        elif key in ("train.compile", "train.torch_deterministic"):
            if type(value) is not bool:
                raise ValueError(f"{key} must be boolean")
        elif key == "train.compile_mode":
            if not isinstance(value, str) or not value:
                raise ValueError("train.compile_mode must be a nonempty native mode string")
        elif key == "train.precision":
            modes = {"float32": {"amp": False},
                     "bfloat16": {"amp": True, "amp_dtype": "bf16"},
                     "float16": {"amp": True, "amp_dtype": "fp16"}}
            if not isinstance(value, str) or value not in modes:
                raise ValueError("train.precision must be float32, bfloat16 or float16")
            assignments.update(modes[value])
            continue
        elif (type(value) not in (int, float) or not math.isfinite(value) or value < 0
              or (key == "train.gamma" and value > 1)
              or (key == "train.max_grad_norm" and value == 0)):
            raise ValueError(f"Invalid explicit platform value: {key}")
        if key in ("train.learning_rate", "train.gamma", "train.max_grad_norm"):
            value = float(value)
        assignments.update({field: value for field in ALIASES[key]})
        if key == "train.max_grad_norm":
            assignments["use_grad_norm_clipping"] = True
    targets = set(assignments)
    for key, fields in (("train.total_timesteps", {"total_timesteps"}),
                        ("train.checkpoint_interval", {"save_interval"}),
                        ("eval.eval_interval", {"eval_interval", "render_interval"})):
        if key in values:
            targets.update(fields)
    conflicts = targets & set(config.get("fastdsac", {}))
    if conflicts:
        raise ValueError(f"Platform and native inline controls overlap: {sorted(conflicts)}")
    projected.update(assignments)
    ranked = bool(config.get("env", {}).get("ranked_manifest"))
    agent_clock = ranked and bool(DEFERRED & values.keys())
    rounding = config.get("fastdsac_platform_rounding")
    if rounding is None:
        rounding = ("exact" if config.get("fastdsac_config") else
                    config.get("_fastdsac_adapter_defaults", {}).get("platform_rounding", "exact"))
    if rounding not in ("exact", "ceil"):
        raise ValueError("fastdsac_platform_rounding must be exact or ceil")
    return projected, {"source": "explicit controls (overlaps rejected); native inline > external JSON or project INI > native defaults",
                       "values": values, "native_assignments": assignments,
                       "rounding": rounding,
                       "ranked_agent_clock": agent_clock,
                       "requires_full_masks": not ranked and ("train.total_timesteps" in values
                           or any(values.get(key, 0) > 0 for key in ("train.checkpoint_interval", "eval.eval_interval")))}


def resolve_vector_units(args, config, num_agents):
    """Project agent/rollout units before learner/scheduler construction."""
    spec = config["fastdsac_platform_projection"]
    values = spec["values"]
    resolved, rounded = {}, {}
    def vectors(slots, key):
        count, remainder = divmod(slots, num_agents)
        if remainder:
            if not spec.get("ranked_agent_clock") and spec.get("rounding", "exact") == "exact":
                raise ValueError(f"{key} must map exactly to complete {num_agents}-agent vector steps")
            count += 1
        if spec.get("ranked_agent_clock"):
            rounded[key] = {"requested_agent_steps": slots, "nominal_full_mask_vector_steps": count}
        else:
            rounded[key] = {"requested_agent_steps": slots,
                            "scheduled_agent_steps": count * num_agents,
                            "overshoot_agent_steps": count * num_agents - slots}
        return count
    if "train.total_timesteps" in values:
        resolved["total_timesteps"] = vectors(values["train.total_timesteps"], "train.total_timesteps")
    if "train.minibatch_size" in values and args.batch_size % num_agents:
        raise ValueError("Explicit train.minibatch_size must equal a whole native N*K learning budget")
    for key, fields in (("train.checkpoint_interval", ("save_interval",)),
                        ("eval.eval_interval", ("eval_interval", "render_interval"))):
        if key in values:
            window = config["train"]["batch_size"]
            _integer(window, "train.batch_size", 1)
            count = vectors(values[key] * window, key)
            resolved.update({field: count for field in fields})
    for field, value in resolved.items():
        setattr(args, field, value)
    spec["resolved_vector_values"] = resolved
    spec["agent_unit_resolution"] = rounded
    spec["actual_num_agents"] = num_agents
    if spec.get("ranked_agent_clock"):
        spec["period_unit"] = "valid received agent steps; platform intervals multiply train.batch_size"
    else:
        spec["period_unit"] = "platform rollout slot budget (train.batch_size), not gradient updates"


FIELDS = {"prioritized_replay", "per_alpha", "per_beta0", "per_beta_enabled",
          "per_eps", "per_sequence_length", "per_burn_in_steps"}
LEGACY_FIELDS = FIELDS - {"per_burn_in_steps"}
SEMANTICS = {"sampling": "global_segments_with_replacement_v1",
             "priority": "sum_valid_twin_mean_abs_td_eps_alpha_amax_new_v1",
             "importance": "raw_is_q_actor_alpha_valid_position_mean_v1",
             "beta_progress": "received_agent_slots_over_total_vector_iterations_times_agents"}


def replay_clock(spec, config):
    if not spec["prioritized_replay"]:
        return spec
    projection = config.get("fastdsac_platform_projection", {})
    ranked_budget = (projection.get("ranked_agent_clock")
                     and "train.total_timesteps" in projection.get("values", {}))
    return {**spec, "beta_progress": ("valid_agent_steps_over_agent_budget_v1" if ranked_budget
                                      else SEMANTICS["beta_progress"])}


def replay_spec(settings):
    if not isinstance(settings, dict) or type(settings.get("prioritized_replay")) is not bool:
        raise ValueError("PER JSON requires an explicit boolean prioritized_replay")
    if not settings["prioritized_replay"]:
        if set(settings) != {"prioritized_replay"}:
            raise ValueError("Disabled PER accepts only prioritized_replay=false; remove unused fields")
        return {"prioritized_replay": False}
    settings = dict(settings)
    if set(settings) == LEGACY_FIELDS:
        settings["per_burn_in_steps"] = 8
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
    if type(settings["per_burn_in_steps"]) is not int or settings["per_burn_in_steps"] < 0:
        raise ValueError("per_burn_in_steps must be a nonnegative integer")
    return {**settings, **SEMANTICS}


def checkpoint_replay_spec(checkpoint):
    if checkpoint["schema_version"] in (1, 2, 3):
        return {"prioritized_replay": False}
    if checkpoint["schema_version"] not in (4, 5, 6):
        raise ValueError("Unsupported FastDSAC replay schema")
    saved = checkpoint.get("replay_spec")
    if not isinstance(saved, dict):
        raise ValueError("Checkpoint is missing replay semantics")
    saved = dict(saved)
    recorded_spec = checkpoint["full_args"].get("fastdsac_replay_spec")
    if "per_burn_in_steps" not in saved:
        saved["per_burn_in_steps"] = 0
    if isinstance(recorded_spec, dict) and "per_burn_in_steps" not in recorded_spec:
        recorded_spec = {**recorded_spec, "per_burn_in_steps": 0}
    expected = replay_clock(replay_spec({key: value for key, value in saved.items() if key in FIELDS}),
                            checkpoint["full_args"])
    if saved != expected or recorded_spec != expected:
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
    elif checkpoint is None and not config.get("fastdsac_config") and config.get("_fastdsac_per_defaults"):
        spec = replay_spec(config["_fastdsac_per_defaults"])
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
    spec = replay_clock(spec, config)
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


SHARED_ARCHITECTURE = "drive_lstm_shared_actor_critic_v1"
ARCHITECTURES = {"native_mlp": "native_mlp_v1", "drive": "drive_shared_q_v1",
                 "drive_lstm": "drive_lstm_shared_q_v1",
                 "drive_lstm_shared": SHARED_ARCHITECTURE}
RECURRENT_NETWORKS = ("drive_lstm", "drive_lstm_shared")
RECURRENT_ARCHITECTURES = tuple(ARCHITECTURES[name] for name in RECURRENT_NETWORKS)
LAYOUT_FIELDS = {"ego_features", "max_partner_objects", "partner_features",
                 "max_road_objects", "road_features"}
ENCODER_FIELDS = LAYOUT_FIELDS | {"observation_size", "input_size", "hidden_size"}


def model_spec(args, n_obs, encoder_config=None, *, recurrent=False, memory_config=None):
    if memory_config is not None and not recurrent:
        raise ValueError("LSTM dimensions require the drive_lstm architecture")
    if recurrent and encoder_config is None:
        raise ValueError("Recurrent FastDSAC requires a Drive encoder")
    if encoder_config is None:
        return {"architecture": ARCHITECTURES["native_mlp"],
                "actor_encoder": None, "critic_encoder": None,
                "obs_normalization": args.obs_normalization}
    if args.obs_normalization is not False:
        raise ValueError("Drive requires explicit obs_normalization=False; categories must remain raw")
    critic = dict(encoder_config)
    dimensions = {key: value for key, value in critic.items()
                  if key not in ("mask_partner_padding", "grouped_observations")}
    if (set(dimensions) != ENCODER_FIELDS
            or any(type(value) is not int or value <= 0 for value in dimensions.values())
            or type(critic.get("mask_partner_padding", False)) is not bool
            or type(critic.get("grouped_observations", False)) is not bool):
        raise ValueError("Drive encoder metadata must contain the original positive integer layout and widths")
    layout_size = (critic["ego_features"] + critic["max_partner_objects"] * critic["partner_features"]
                   + critic["max_road_objects"] * critic["road_features"])
    if critic.get("grouped_observations", False):
        from pufferlib.drive_encoder import grouped_observation_size
        layout_size = grouped_observation_size(critic["ego_features"], critic["max_partner_objects"])
    if critic["observation_size"] != n_obs or layout_size != n_obs:
        raise ValueError("Drive encoder layout differs from the environment observation size")
    if type(args.actor_hidden_dim) is not int or args.actor_hidden_dim < 4:
        raise ValueError("Drive Actor requires native hidden_dim >= 4 for its output branches")
    actor = dict(critic, hidden_size=args.actor_hidden_dim // 2)
    if recurrent:
        if memory_config is None:
            memory_config = {
                "actor": {"input_size": actor["hidden_size"], "hidden_size": actor["hidden_size"]},
                "critic": {"input_size": critic["hidden_size"], "hidden_size": critic["hidden_size"]}}
        if (set(memory_config) != {"actor", "critic"}
                or any(not isinstance(role, dict) or set(role) != {"input_size", "hidden_size"}
                       or any(type(v) is not int or v <= 0 for v in role.values())
                       for role in memory_config.values())):
            raise ValueError("LSTM roles require positive integer input_size and hidden_size")
        if memory_config["critic"]["input_size"] != critic["hidden_size"]:
            raise ValueError("rnn.input_size must match policy.hidden_size (Drive output)")
        if memory_config["actor"]["hidden_size"] != args.actor_hidden_dim // 2:
            raise ValueError("rnn.hidden_size must match native actor_hidden_dim//2; no implicit projection or native width change")
        actor["hidden_size"] = memory_config["actor"]["input_size"]
    spec = {"architecture": ARCHITECTURES["drive_lstm" if recurrent else "drive"],
            "actor_encoder": actor, "critic_encoder": critic, "obs_normalization": False}
    if recurrent:
        spec["memory"] = {
            "actor_input_size": memory_config["actor"]["input_size"],
            "critic_input_size": memory_config["critic"]["input_size"],
            "actor_hidden_size": memory_config["actor"]["hidden_size"],
            "critic_hidden_size": memory_config["critic"]["hidden_size"],
            "cell_parameter_sharing": True,
            "encoder_initialization": "ppo_lstm_gain1",
        }
    return spec


def checkpoint_model_spec(checkpoint):
    args = BaseArgs(**checkpoint["args"])
    n_obs = checkpoint["spaces"]["observation_shape"][0]
    schema, architecture = checkpoint["schema_version"], checkpoint["architecture"]
    if schema == 1 and architecture == ARCHITECTURES["native_mlp"]:
        return model_spec(args, n_obs)
    if schema not in (2, 3, 4, 5, 6) or architecture not in ARCHITECTURES.values():
        raise ValueError("Unsupported FastDSAC checkpoint schema or network architecture")
    shared = architecture == SHARED_ARCHITECTURE
    if shared != (schema == 6):
        raise ValueError("Shared architecture requires schema 6; independent architectures use legacy schemas")
    recurrent = architecture in RECURRENT_ARCHITECTURES
    if recurrent and schema not in (3, 4, 5, 6):
        raise ValueError("Recurrent FastDSAC requires checkpoint schema 3, 4, 5 or 6")
    saved = checkpoint.get("model_spec")
    if not isinstance(saved, dict):
        raise ValueError("Checkpoint is missing model construction metadata")
    encoder = saved.get("critic_encoder") if architecture != ARCHITECTURES["native_mlp"] else None
    if architecture != ARCHITECTURES["native_mlp"] and encoder is None:
        raise ValueError("Drive checkpoint is missing encoder metadata")
    memory = memory_from_spec(saved) if recurrent and schema >= 5 else None
    expected = (shared_model_spec(args, n_obs, encoder, memory_config=memory) if shared else
                model_spec(args, n_obs, encoder, recurrent=recurrent, memory_config=memory))
    recorded = dict(expected)
    if recurrent and schema in (3, 4):
        recorded["memory"] = {key: value for key, value in expected["memory"].items()
                              if key not in ("actor_input_size", "critic_input_size")}
    if recurrent and schema >= 5 and checkpoint["full_args"].get("fastdsac_rnn_spec") != memory:
        raise ValueError("Checkpoint LSTM dimensions differ from recorded effective configuration")
    if encoder is not None:
        layout = checkpoint["spaces"]["observation_layout"]
        if any(encoder[key] != layout[key] for key in LAYOUT_FIELDS):
            raise ValueError("Checkpoint encoder layout differs from its recorded environment layout")
    if architecture != expected["architecture"] or saved != recorded:
        raise ValueError("Checkpoint architecture, normalization or encoder metadata are inconsistent")
    return expected


def validate_selection(selection, spec):
    # None lets inference reconstruct the saved model; explicit choices must agree.
    if selection is not None and ARCHITECTURES.get(selection) != spec["architecture"]:
        raise ValueError("Requested FastDSAC network differs from the checkpoint architecture")


def collection_spec(config, *, recurrent=False, timeout_bootstrap=None):
    """Platform memory and timeout semantics, independent of native BaseArgs."""
    mode = config.get("fastdsac_timeout_bootstrap") if timeout_bootstrap is None else timeout_bootstrap
    if mode is None:
        mode = "ppo_proxy"
    if mode not in ("ppo_proxy", "final_observation"):
        raise ValueError("Unknown FastDSAC timeout bootstrap mode")
    spec = {"timeout_bootstrap": mode}
    if recurrent:
        spec.update(sequence_length=config["train"]["rollout_horizon"],
                    memory_window_agent_steps=config["train"]["batch_size"])
        if any(type(spec[key]) is not int or spec[key] <= 0
               for key in ("sequence_length", "memory_window_agent_steps")):
            raise ValueError("Recurrent collection requires explicit positive integer BPTT and memory window")
    return spec


def checkpoint_collection_spec(checkpoint):
    if checkpoint["schema_version"] in (1, 2):
        return {"timeout_bootstrap": "final_observation"}
    if checkpoint["schema_version"] not in (3, 4, 5, 6):
        raise ValueError("Unsupported FastDSAC collection schema")
    saved = checkpoint.get("collection_spec")
    if not isinstance(saved, dict) or saved.get("timeout_bootstrap") not in ("ppo_proxy", "final_observation"):
        raise ValueError("Checkpoint is missing explicit collection semantics")
    recorded_mode = checkpoint["full_args"].get("fastdsac_timeout_bootstrap")
    if recorded_mode != saved["timeout_bootstrap"]:
        raise ValueError("Checkpoint timeout mode differs from its recorded configuration")
    recurrent = checkpoint["architecture"] in RECURRENT_ARCHITECTURES
    expected = collection_spec(checkpoint["full_args"], recurrent=recurrent,
                               timeout_bootstrap=saved["timeout_bootstrap"])
    if saved != expected:
        raise ValueError("Checkpoint collection metadata differs from its recorded configuration")
    return expected


def validate_timeout_selection(config, checkpoint):
    requested = config.get("fastdsac_timeout_bootstrap")
    saved = checkpoint_collection_spec(checkpoint)["timeout_bootstrap"]
    if requested is not None and requested != saved:
        raise ValueError("Requested timeout semantics differ from the checkpoint")


def memory_from_spec(spec):
    memory = spec.get("memory")
    if not isinstance(memory, dict):
        raise ValueError("Checkpoint is missing LSTM construction dimensions")
    keys = {f"{role}_{field}" for role in ("actor", "critic") for field in ("input_size", "hidden_size")}
    if not keys <= set(memory):
        raise ValueError("Checkpoint is missing explicit LSTM input/hidden dimensions")
    return {role: {field: memory[f"{role}_{field}"] for field in ("input_size", "hidden_size")}
            for role in ("actor", "critic")}


def select_network(config, saved_network):
    keys = explicit_keys(config)
    selected = config.get("fastdsac_network")
    if "rnn_name" in keys:
        name = config.get("rnn_name")
        if name not in (None, "Recurrent"):
            raise ValueError("FastDSAC supports the platform Recurrent component only")
        if name == "Recurrent":
            if selected is not None and selected not in RECURRENT_NETWORKS:
                raise ValueError("Explicit rnn_name=Recurrent conflicts with the selected FastDSAC network")
            selected = selected or (saved_network if saved_network in RECURRENT_NETWORKS else "drive_lstm")
        elif (selected or saved_network) in RECURRENT_NETWORKS:
            raise ValueError("Explicit rnn_name=None conflicts with the recurrent network/checkpoint")
    network = selected or saved_network
    if keys & {"rnn.input_size", "rnn.hidden_size"} and network not in RECURRENT_NETWORKS:
        raise ValueError("Explicit LSTM dimensions require --fastdsac-network drive_lstm or --rnn-name Recurrent")
    if keys & {"policy.input_size", "policy.hidden_size"} and network == "native_mlp":
        raise ValueError("Explicit Drive encoder dimensions require drive or drive_lstm")
    if "train.rollout_horizon" in keys and network not in RECURRENT_NETWORKS:
        raise ValueError("Explicit BPTT length requires drive_lstm")
    window_used = network in RECURRENT_NETWORKS or any(
        key in keys and config[section][field] > 0
        for key, section, field in (("train.checkpoint_interval", "train", "checkpoint_interval"),
                                    ("eval.eval_interval", "eval", "eval_interval")))
    if "train.batch_size" in keys and not window_used:
        raise ValueError("train.batch_size is a collection/lifecycle window; select recurrence or platform periods, or use fastdsac.batch_size for the learning batch")
    return network


def recurrent_config(config, encoder, checkpoint=None):
    """Bind platform settings to real module dimensions; inherit saved roles on load."""
    keys = explicit_keys(config)
    saved = checkpoint_model_spec(checkpoint) if checkpoint is not None else None
    if saved is not None:
        for field in ("input_size", "hidden_size"):
            if "policy." + field not in keys:
                encoder[field] = saved["critic_encoder"][field]
                config["policy"][field] = encoder[field]
        memory = memory_from_spec(saved)
        if keys & {"rnn.input_size", "rnn.hidden_size"}:
            shared = {}
            for field in ("input_size", "hidden_size"):
                if "rnn." + field in keys:
                    shared[field] = config["rnn"][field]
                elif memory["actor"][field] == memory["critic"][field]:
                    shared[field] = memory["actor"][field]
                else:
                    raise ValueError("Legacy checkpoint has different Actor/Q memory widths; specify both shared dimensions explicitly")
            memory = {role: dict(shared) for role in ("actor", "critic")}
        source = "checkpoint, with explicit platform overrides"
    else:
        shared = {field: config["rnn"][field] for field in ("input_size", "hidden_size")}
        memory = {role: dict(shared) for role in ("actor", "critic")}
        source = "platform rnn.input_size/hidden_size"
    if memory["actor"] == memory["critic"]:
        config["rnn"].update(memory["actor"])
    config["fastdsac_rnn_spec"] = memory
    config["fastdsac_rnn_source"] = source
    return memory


def shared_model_spec(args, n_obs, encoder_config, *, memory_config=None):
    """Validate equal Actor/Q memory dimensions before allocating one trunk."""
    spec = model_spec(args, n_obs, encoder_config, recurrent=True,
                      memory_config=memory_config)
    memory = memory_from_spec(spec)
    if (spec["actor_encoder"] != spec["critic_encoder"]
            or memory["actor"] != memory["critic"]):
        raise ValueError("Shared Drive-LSTM requires identical Actor/Critic encoder and LSTM dimensions")
    return dict(spec, architecture=SHARED_ARCHITECTURE)
