"""Network metadata for construction and checkpoint compatibility; no tensor math."""
from .config import BaseArgs
from .platform_config import explicit_keys

ARCHITECTURES = {"native_mlp": "native_mlp_v1", "drive": "drive_shared_q_v1",
                 "drive_lstm": "drive_lstm_shared_q_v1"}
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
    if set(critic) != ENCODER_FIELDS or any(type(value) is not int or value <= 0 for value in critic.values()):
        raise ValueError("Drive encoder metadata must contain the original positive integer layout and widths")
    layout_size = (critic["ego_features"] + critic["max_partner_objects"] * critic["partner_features"]
                   + critic["max_road_objects"] * critic["road_features"])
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
    if schema not in (2, 3, 4, 5) or architecture not in ARCHITECTURES.values():
        raise ValueError("Unsupported FastDSAC checkpoint schema or network architecture")
    recurrent = architecture == ARCHITECTURES["drive_lstm"]
    if recurrent and schema not in (3, 4, 5):
        raise ValueError("Recurrent FastDSAC requires checkpoint schema 3, 4 or 5")
    saved = checkpoint.get("model_spec")
    if not isinstance(saved, dict):
        raise ValueError("Checkpoint is missing model construction metadata")
    encoder = saved.get("critic_encoder") if architecture != ARCHITECTURES["native_mlp"] else None
    if architecture != ARCHITECTURES["native_mlp"] and encoder is None:
        raise ValueError("Drive checkpoint is missing encoder metadata")
    memory = memory_from_spec(saved) if recurrent and schema == 5 else None
    expected = model_spec(args, n_obs, encoder, recurrent=recurrent, memory_config=memory)
    recorded = dict(expected)
    if recurrent and schema in (3, 4):
        recorded["memory"] = {key: value for key, value in expected["memory"].items()
                              if key not in ("actor_input_size", "critic_input_size")}
    if recurrent and schema == 5 and checkpoint["full_args"].get("fastdsac_rnn_spec") != memory:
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
    if checkpoint["schema_version"] not in (3, 4, 5):
        raise ValueError("Unsupported FastDSAC collection schema")
    saved = checkpoint.get("collection_spec")
    if not isinstance(saved, dict) or saved.get("timeout_bootstrap") not in ("ppo_proxy", "final_observation"):
        raise ValueError("Checkpoint is missing explicit collection semantics")
    recorded_mode = checkpoint["full_args"].get("fastdsac_timeout_bootstrap")
    if recorded_mode != saved["timeout_bootstrap"]:
        raise ValueError("Checkpoint timeout mode differs from its recorded configuration")
    recurrent = checkpoint["architecture"] == ARCHITECTURES["drive_lstm"]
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
            if selected not in (None, "drive_lstm"):
                raise ValueError("Explicit rnn_name=Recurrent conflicts with the selected FastDSAC network")
            selected = "drive_lstm"
        elif (selected or saved_network) == "drive_lstm":
            raise ValueError("Explicit rnn_name=None conflicts with the recurrent network/checkpoint")
    network = selected or saved_network
    if keys & {"rnn.input_size", "rnn.hidden_size"} and network != "drive_lstm":
        raise ValueError("Explicit LSTM dimensions require --fastdsac-network drive_lstm or --rnn-name Recurrent")
    if keys & {"policy.input_size", "policy.hidden_size"} and network == "native_mlp":
        raise ValueError("Explicit Drive encoder dimensions require drive or drive_lstm")
    if "train.rollout_horizon" in keys and network != "drive_lstm":
        raise ValueError("Explicit BPTT length requires drive_lstm")
    window_used = network == "drive_lstm" or any(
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
