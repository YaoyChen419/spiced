"""Network metadata for construction and checkpoint compatibility; no tensor math."""
from .config import BaseArgs

ARCHITECTURES = {"native_mlp": "native_mlp_v1", "drive": "drive_shared_q_v1"}
LAYOUT_FIELDS = {"ego_features", "max_partner_objects", "partner_features",
                 "max_road_objects", "road_features"}
ENCODER_FIELDS = LAYOUT_FIELDS | {"observation_size", "input_size", "hidden_size"}


def model_spec(args, n_obs, encoder_config=None):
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
    return {"architecture": ARCHITECTURES["drive"], "actor_encoder": actor,
            "critic_encoder": critic, "obs_normalization": False}


def checkpoint_model_spec(checkpoint):
    args = BaseArgs(**checkpoint["args"])
    n_obs = checkpoint["spaces"]["observation_shape"][0]
    schema, architecture = checkpoint["schema_version"], checkpoint["architecture"]
    if schema == 1 and architecture == ARCHITECTURES["native_mlp"]:
        return model_spec(args, n_obs)
    if schema != 2 or architecture not in ARCHITECTURES.values():
        raise ValueError("Unsupported FastDSAC checkpoint schema or network architecture")
    saved = checkpoint.get("model_spec")
    if not isinstance(saved, dict):
        raise ValueError("Checkpoint is missing model construction metadata")
    encoder = saved.get("critic_encoder") if architecture == ARCHITECTURES["drive"] else None
    if architecture == ARCHITECTURES["drive"] and encoder is None:
        raise ValueError("Drive checkpoint is missing encoder metadata")
    expected = model_spec(args, n_obs, encoder)
    if encoder is not None:
        layout = checkpoint["spaces"]["observation_layout"]
        if any(encoder[key] != layout[key] for key in LAYOUT_FIELDS):
            raise ValueError("Checkpoint encoder layout differs from its recorded environment layout")
    if architecture != expected["architecture"] or saved != expected:
        raise ValueError("Checkpoint architecture, normalization or encoder metadata are inconsistent")
    return expected


def validate_selection(selection, spec):
    # None lets inference reconstruct the saved model; explicit choices must agree.
    if selection is not None and ARCHITECTURES.get(selection) != spec["architecture"]:
        raise ValueError("Requested FastDSAC network differs from the checkpoint architecture")
