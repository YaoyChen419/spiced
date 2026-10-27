"""Explicit platform-to-native configuration projection; no model/tensor code."""
import math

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


def explicit_keys(config):
    keys = config.get("_explicit_config_keys", [])
    selected = config.get("fastdsac_platform_keys") or []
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
        assignments.update({field: value for field in ALIASES[key]})
        if key == "train.max_grad_norm":
            assignments["use_grad_norm_clipping"] = True
    projected.update(assignments)
    return projected, {"source": "explicit platform values > native JSON > native defaults",
                       "values": values, "native_assignments": assignments,
                       "requires_full_masks": ("train.total_timesteps" in values
                           or any(values.get(key, 0) > 0 for key in ("train.checkpoint_interval", "eval.eval_interval")))}


def resolve_vector_units(args, config, num_agents):
    """Project exact agent/rollout units before learner/scheduler construction."""
    spec = config["fastdsac_platform_projection"]
    values = spec["values"]
    resolved = {}
    def vectors(slots, key):
        if slots % num_agents:
            raise ValueError(f"{key} must map exactly to complete {num_agents}-agent vector steps")
        return slots // num_agents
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
    spec["actual_num_agents"] = num_agents
    spec["period_unit"] = "platform rollout slot budget (train.batch_size), not gradient updates"
