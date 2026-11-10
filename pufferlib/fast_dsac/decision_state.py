"""Independent world-model state; never registered on the FastDSAC learner.

Construct only when enabling the decision layer. The ordinary Actor path does
not allocate a reference copy, model optimizer, or additional random streams.
"""
from copy import deepcopy

import torch

from .checkpoint import _restore_optimizer_state
from .settings import SHARED_ARCHITECTURE


class DecisionState:
    def __init__(self, learner, model, optimizer, model_spec, *, reference_version=0):
        if learner.model_spec["architecture"] != SHARED_ARCHITECTURE:
            raise ValueError("The decision layer requires the original shared LSTM FastDSAC")
        if type(reference_version) is not int or reference_version < 0:
            raise ValueError("Reference version must be a nonnegative integer")
        native = {id(p) for module in (learner.shared_model, learner.target_model)
                  for p in module.parameters()} | {id(learner.log_alpha)}
        parameters = tuple(model.parameters())
        device = next(learner.shared_model.parameters()).device
        owned = {id(p) for p in parameters}
        trainable = {id(p) for p in parameters if p.requires_grad}
        optimized = [id(p) for group in optimizer.param_groups for p in group["params"]]
        if (not trainable or any(p.device != device for p in parameters)
                or native & owned or len(optimized) != len(set(optimized))
                or set(optimized) != trainable):
            raise ValueError("World-model optimizer must own only its independent trainable parameters")
        self.model, self.optimizer = model, optimizer
        self.model_spec = deepcopy(model_spec)
        self.reference = deepcopy(learner.shared_model).requires_grad_(False).eval()
        self.reference.memory.lstm.flatten_parameters()
        self.reference_alpha = learner.log_alpha.detach().exp().clone()
        self.reference_version = reference_version
        self.updates = 0
        self.ready = False
        self.planning_spec = None
        self.calibration = None
        self.model_rng = torch.Generator(device=device).manual_seed(learner.args.seed)
        self.planner_rng = torch.Generator(device=device).manual_seed(learner.args.seed + 1)
        self.validation_rng = torch.Generator(device=device).manual_seed(learner.args.seed + 2)

    @torch.no_grad()
    def refresh_reference(self, learner, version):
        if type(version) is not int or version <= self.reference_version:
            raise ValueError("Reference refresh requires an increasing version")
        if learner.model_spec != self.reference.model_spec:
            raise ValueError("Reference refresh cannot change the native architecture")
        self.reference.load_state_dict(learner.shared_model.state_dict(), strict=True)
        self.reference_alpha.copy_(learner.log_alpha.detach().exp())
        self.reference_version = version
        # Existing model weights may be reused, but require requalification.
        self.ready = False
        self.calibration = None

    def state_dict(self):
        return dict(schema_version=1, base_model_spec=deepcopy(self.reference.model_spec),
                    model_spec=deepcopy(self.model_spec), reference_version=self.reference_version,
                    reference=self.reference.state_dict(), reference_alpha=self.reference_alpha,
                    model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                    updates=self.updates, ready=self.ready,
                    planning_spec=deepcopy(self.planning_spec),
                    calibration=deepcopy(self.calibration), validation_rng=self.validation_rng.get_state(),
                    model_rng=self.model_rng.get_state(), planner_rng=self.planner_rng.get_state())

    def load_state_dict(self, state, *, load_optimizer=True):
        if (state["schema_version"] != 1 or state["base_model_spec"] != self.reference.model_spec
                or state["model_spec"] != self.model_spec):
            raise ValueError("Decision checkpoint model definitions differ")
        if (type(state["reference_version"]) is not int or state["reference_version"] < 0
                or type(state["updates"]) is not int or state["updates"] < 0
                or type(state["ready"]) is not bool
                or (state["ready"] and state["updates"] == 0)):
            raise ValueError("Invalid decision checkpoint version, updates or readiness")
        alpha = state["reference_alpha"]
        if alpha.numel() != 1 or not torch.isfinite(alpha).all() or not (alpha > 0).all():
            raise ValueError("Invalid reference entropy coefficient")
        self.reference.load_state_dict(state["reference"], strict=True)
        self.model.load_state_dict(state["model"], strict=True)
        self.reference_alpha.copy_(alpha.to(self.reference_alpha.device))
        if load_optimizer:
            _restore_optimizer_state(self.optimizer, state["optimizer"], self.reference_alpha.device)
        self.model_rng.set_state(state["model_rng"].cpu())
        self.planner_rng.set_state(state["planner_rng"].cpu())
        self.reference_version, self.updates = state["reference_version"], state["updates"]
        self.ready = state["ready"]
        self.planning_spec = deepcopy(state.get("planning_spec"))
        self.calibration = deepcopy(state.get("calibration"))
        if "validation_rng" in state:
            self.validation_rng.set_state(state["validation_rng"].cpu())
        if self.ready and (self.calibration is None or not self.calibration["passed"]
                           or self.calibration["reference_version"] != self.reference_version
                           or self.calibration["updates"] != self.updates):
            raise ValueError("Readiness requires calibration for the exact model/reference version")

    @classmethod
    def inference(cls, checkpoint, device):
        from .config import BaseArgs
        from .models import SharedRecurrentModel
        from .settings import memory_from_spec
        from .world_model import WorldModelEnsemble
        source, base = checkpoint["decision_state"], checkpoint["model_spec"]
        args = BaseArgs(**checkpoint["args"])
        device = torch.device(device)
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        # No native learner, target networks or optimizers are constructed here.
        with torch.random.fork_rng(devices=devices):
            result = cls.__new__(cls)
            result.reference = SharedRecurrentModel(args, checkpoint["spaces"]["observation_shape"][0],
                3, base["actor_encoder"], device, memory_config=memory_from_spec(base)).requires_grad_(False).eval()
            result.model_spec = deepcopy(source["model_spec"])
            spec = result.model_spec
            result.model = WorldModelEnsemble(spec["embedding_size"], spec["memory_size"], spec["dt"]).to(device).requires_grad_(False).eval()
        result.optimizer = None
        result.reference_alpha = torch.empty((), device=device)
        result.model_rng = torch.Generator(device=device)
        result.planner_rng = torch.Generator(device=device)
        result.validation_rng = torch.Generator(device=device)
        result.load_state_dict(source, load_optimizer=False)
        return result
