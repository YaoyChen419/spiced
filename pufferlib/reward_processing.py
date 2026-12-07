"""Shared per-transition reward processing for PPO and FastDSAC."""


def process_reward(reward, mode="clip"):
    if mode == "clip":
        return reward.clamp(-1, 1)
    if mode == "opengigaflow":
        return reward.sign() * reward.abs().log1p()
    if mode == "none":
        return reward
    raise ValueError(f"Unknown reward_processing mode: {mode}")
