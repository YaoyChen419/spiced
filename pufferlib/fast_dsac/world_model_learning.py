"""Supervised model updates through a frozen native LSTM, independent of SAC."""
import math

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence

from .world_model_data import sample_sequences


class ReferenceCache:
    """Detached real features, owned by one fixed-data/reference update block."""
    def __init__(self, reference, data):
        self.reference, self.data = reference, data
        self.banks = {}

    @torch.no_grad()
    def get(self, name, positions, compute):
        keys = positions[:, 0] * self.data.batch_size[1] + positions[:, 1]
        unique = keys.unique()
        if name not in self.banks:
            valid = torch.zeros(self.data.numel(), dtype=torch.bool, device=keys.device)
            self.banks[name] = [valid, None]
        valid, bank = self.banks[name]
        missing = unique[~valid[unique]]
        if missing.numel():
            positions = torch.stack((missing // self.data.batch_size[1], missing % self.data.batch_size[1]), -1)
            values = compute(positions)
            if bank is None:
                bank = values.new_empty(self.data.numel(), values.shape[-1])
                self.banks[name][1] = bank
            bank[missing] = values
            valid[missing] = True
        return bank[keys]

    def encode(self, positions, *, successor=False):
        observations = self.data["world_model", "next_observations"] if successor else self.data["observations"]
        return self.get("next" if successor else "current", positions,
                        lambda ids: self.reference.memory.encoder(observations[ids[:, 0], ids[:, 1]]).float())


@torch.no_grad()
def initial_context(reference, data, starts, context_length, cache=None):
    if cache is not None:
        def compute(ids):
            embedding, (h, c) = _initial_context(reference, data, ids, context_length, cache)
            return torch.cat((embedding, h, c), -1)
        values = cache.get("context", starts, compute)
        embedding, h, c = values.split((reference.memory.input_size, reference.memory.hidden_size,
                                        reference.memory.hidden_size), -1)
        return embedding, (h, c)
    return _initial_context(reference, data, starts, context_length)


@torch.no_grad()
def _initial_context(reference, data, starts, context_length, cache=None):
    # Deduplicate real contexts before encoding or unrolling the native LSTM.
    unique, inverse = starts.unique(dim=0, return_inverse=True)
    agents, ends = unique.unbind(-1)
    lengths = data["world_model", "collection_step"][agents, ends].remainder(context_length) + 1
    offsets = torch.arange(int(lengths.max().item()), device=ends.device)[None]
    times = ends[:, None] - lengths[:, None] + 1 + offsets
    valid = offsets < lengths[:, None]
    # Padded categorical observations must never be passed into the encoder.
    tokens = torch.stack((agents[:, None].expand_as(times)[valid], times[valid]), -1)
    unique_tokens, token_inverse = tokens.unique(dim=0, return_inverse=True)
    encoded = (cache.encode(unique_tokens) if cache is not None else
               reference.memory.encoder(data["observations"][unique_tokens[:, 0], unique_tokens[:, 1]]).float())
    encoded = encoded[token_inverse]
    embedded = encoded.new_zeros(*valid.shape, reference.memory.input_size)
    embedded[valid] = encoded
    packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
    _, (h, c) = reference.memory.lstm(packed)
    current = embedded[torch.arange(ends.numel(), device=ends.device), lengths - 1]
    return current[inverse], (h[0, inverse], c[0, inverse])


@torch.no_grad()
def teacher_embeddings(reference, wm, mask, cache=None, starts=None):
    if cache is not None:
        times = starts[:, 1, None] + torch.arange(mask.shape[1], device=mask.device)
        positions = torch.stack((starts[:, 0, None].expand_as(times), times), -1)[mask]
        encoded = cache.encode(positions, successor=True)
        target = encoded.new_zeros(*mask.shape, reference.memory.input_size)
        target[mask] = encoded
        return target
    ids = torch.stack((wm["agent_id"][mask], wm["collection_step"][mask]), -1)
    unique, inverse = ids.unique(dim=0, return_inverse=True)
    first = torch.empty(unique.shape[0], dtype=torch.long, device=ids.device)
    first.scatter_reduce_(0, inverse, torch.arange(inverse.numel(), device=ids.device),
                          reduce="amin", include_self=False)
    encoded = reference.memory.encoder(wm["next_observations"][mask][first]).float()
    target = encoded.new_zeros(*mask.shape, reference.memory.input_size)
    target[mask] = encoded[inverse]
    return target


def rollout(model, memory, embedding, recurrent, wm, *, with_hidden=False,
            timeout_bootstrap="ppo_proxy", disable_bootstrap=False, context_length=32):
    """Teacher commands, open-loop features; optional states for calibration."""
    ego = wm["states"][:, 0, 0, :8]
    stopped, removed = (wm["states"][:, 0, 0, index].bool() for index in (8, 9))
    embeddings, events, physical, hidden = [], [], [], []
    horizon = wm["executed_actions"].shape[1]
    for k in range(horizon):
        embedding, logits, ego = model(embedding, recurrent, wm["executed_actions"][:, k], ego,
                                       stopped=stopped, removed=removed)
        embeddings.append(embedding)
        events.append(logits)
        if with_hidden:
            physical.append(ego)
        if k + 1 < horizon or with_hidden:
            h, c = recurrent
            reset = ((wm["collection_step"][:, k] + 1).remainder(context_length) == 0)[:, None]
            nh, nc = memory.cell(embedding, (torch.where(reset, 0, h), torch.where(reset, 0, c)))
            if timeout_bootstrap == "ppo_proxy" and not disable_bootstrap:
                proxy = (wm["truncated"][:, k] & ~wm["terminated"][:, k])[:, None]
                nh, nc = torch.where(proxy, h, nh), torch.where(proxy, c, nc)
            recurrent = nh, nc
            if with_hidden:
                hidden.append(recurrent[0])
    return (torch.stack(embeddings, 1), torch.stack(events, 1), torch.stack(physical, 1) if with_hidden else None,
            torch.stack(hidden, 1) if with_hidden else None)


def update_world_model(state, data, *, starts=None, cache=None):
    """Only state.model/state.optimizer may change; returns None without context.

    Real teacher embeddings are computed once from the frozen reference. Open-loop
    predictions retain their gradient through the frozen LSTM into the model;
    neither a live SAC representation nor a Q/entropy objective is involved.
    """
    settings = state.model_spec["learning"]
    batch_size, horizon = settings["batch_size"], settings["horizon"]
    rollout_decay, event_weight = settings["rollout_decay"], settings["event_weight"]
    max_grad_norm = settings["max_grad_norm"]
    if (not math.isfinite(rollout_decay) or not 0 < rollout_decay <= 1
            or not math.isfinite(event_weight) or event_weight < 0
            or not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
        raise ValueError("Invalid world-model loss weighting or gradient bound")
    batch = sample_sequences(data, batch_size, horizon, generator=state.model_rng, split="train", context_length=state.model_spec["context_length"], starts=starts)
    if batch is None:
        return None
    rows, mask = batch["transitions"], batch["mask"]
    memory = state.reference.memory
    # FP32 is local to model learning, preserving native FastDSAC AMP behavior.
    with torch.autocast(device_type=rows["observations"].device.type, enabled=False):
        embedding, recurrent = initial_context(state.reference, data, batch["starts"], state.model_spec["context_length"], cache)
        target = teacher_embeddings(state.reference, rows["world_model"], mask, cache, batch["starts"])
        wm = rows["world_model"]
        weights = mask.float() * rollout_decay ** torch.arange(horizon, device=mask.device)
        denominator = weights.sum().clamp_min(1)
        prediction_loss = event_loss = embedding.new_zeros(())
        labels = wm["events"][..., 0].long() + 2 * wm["events"][..., 1].long()
        for member in state.model.members:
            predicted, logits, _, _ = rollout(member, memory, embedding, recurrent, wm, context_length=state.model_spec["context_length"])
            errors = (predicted - target).square().mean(-1)
            events = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none").reshape_as(mask)
            prediction_loss = prediction_loss + (torch.where(mask, errors, 0) * weights).sum()
            event_loss = event_loss + (torch.where(mask, events, 0) * weights).sum()
        denominator = denominator * len(state.model.members)
        prediction_loss, event_loss = prediction_loss / denominator, event_loss / denominator
        loss = prediction_loss + event_weight * event_loss
    state.optimizer.zero_grad(set_to_none=True)
    if not torch.isfinite(loss).item():
        state.ready = False
        raise FloatingPointError("Nonfinite independent world-model loss")
    try:
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(state.model.parameters(), max_grad_norm, error_if_nonfinite=True)
    except RuntimeError:
        state.ready = False
        state.optimizer.zero_grad(set_to_none=True)
        raise
    state.optimizer.step()
    state.updates += 1
    state.ready = False
    state.calibration = None
    return dict(prediction_loss=prediction_loss.detach(), event_loss=event_loss.detach(),
                grad_norm=norm.detach(), valid_steps=mask.sum().detach(), reference_version=state.reference_version)
