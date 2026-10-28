"""Native FastDSAC core with SPiCED interfaces; loaded only when selected."""
from .config import BaseArgs
from .learner import build_fastdsac
from .networks import Actor, Critic, GaussDistribution
from .utils import EmpiricalNormalization, RewardNormalizer, SimpleReplayBuffer, mark_step

__all__ = [
    "Actor", "BaseArgs", "Critic", "EmpiricalNormalization", "GaussDistribution",
    "RewardNormalizer", "SimpleReplayBuffer", "build_fastdsac", "mark_step",
]
