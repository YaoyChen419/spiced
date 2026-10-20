# Native SPiCED Drive encoder integration for FastTD3

Base: ft-per `05251d0de01bb5b9cce8d7ae711f7b7023ad0d59`.
Reference: [SPiCED released Drive](https://github.com/Emerge-Lab/spiced_self_play/blob/b930fd664682cdd3298d60fa36d90e7bb373cf13/pufferlib/ocean/torch.py).
The original PPO Drive class is unchanged; its Git blob matches upstream
`0d4d618cea38bd419bc5d4b2b62d8c978da16715`.

## Encoder and existing output networks

The adapter preserves native initialization, layer order and activations:

```
ego/road/partner: Linear -> LayerNorm -> Linear
road/partner:    masked max over objects
fusion:         concat(ego, road, partner) -> GELU -> Linear -> ReLU
```

Actor object-stream/fusion widths remain 64/256. Drive training uses
128/512 for each Critic encoder; the downstream FastTD3 head widths remain
unchanged. This is a capacity experiment, not a demonstrated learning fix.
The earlier extra object ReLU and second fusion Linear are removed to match the
released code. Native seven-category road one-hot encoding is used directly.

The requested padding correction masks zero-filled missing objects before max;
an empty set gives a zero pooled vector. This explicitly differs from the
upstream unmasked pooling. Real category-zero/axis-zero objects remain valid.

The full FastTD3 downstream networks remain:

```
Actor: E(obs):256 -> 512 -> 256 -> 128 -> action:3 -> tanh
Q1/Q2: concat(E(obs):512, action:3) -> 1024 -> 512 -> 256 -> atoms:101
```

Actor, Q1 and Q2 own independent encoders; target Q includes its encoder in the
existing parameter Polyak update. Only parameter-free raw object preparation
is reused; learned features are recomputed after optimizer updates.

## Required input and checkpoint adaptation

Set `actor_encoder` and `critic_encoder` independently to `mlp` or `drive`.
Generic defaults are MLP/MLP; the Drive task defaults to Drive/Drive.
Full head widths retain their original parameter meanings.

`drive_encoder_input_size` / `drive_encoder_hidden_size` remain the shared
defaults (64/256), used by the Actor. Critic-only overrides
`critic_drive_encoder_input_size` / `critic_drive_encoder_hidden_size` default
to 0 (inherit each shared width) outside the Drive task. Drive sets them to
128/512. To reproduce the previous equal-width encoders, set both overrides
to 0. For the high-capacity Critic candidate, set the Critic input size to 256
while retaining its output size of 512. PPO policy options are separate.

FastTD3 reports reduced sample/time efficiency with smaller standard MLPs;
it does not prescribe Drive encoder widths. Prioritizing Critic capacity is
also supported by [BRO](https://arxiv.org/html/2405.16158) and
[SimBa, Section 7.2](https://arxiv.org/html/2410.09754#S7.SS2), in their own
experimental settings. See [FastTD3 Section 2.1](https://arxiv.org/html/2505.22642v1#S2.SS1)
and its [standard network source](https://github.com/younggyoseo/FastTD3/blob/229ed59bbf43ea2f7a2d5d90d1076314839944d7/fast_td3/fast_td3.py).
The 128/512 choice is a testable configuration, not a literature-proven optimum.
No ftLSTM changes are integrated. Changed Critic shapes require fresh training;
the existing checkpoint encoder-metadata check rejects mismatched training
widths. Actor-only evaluation still reconstructs the saved Actor widths.

Replay stores raw observations. MLP paths retain ft-per running normalization;
Drive receives native raw objects, including original category IDs. Mixed
combinations keep MLP statistics and PER masks while preparing Drive inputs
before normalization. Both-Drive skips unused MLP statistics.

Checkpoints record independent encoder configurations and layout, with
architecture_version=2. The loader reconstructs the selected Actor and its
input transform. Incompatible old experimental Drive structures are rejected;
ft-per MLP checkpoints remain loadable. Resume keeps ft-per weights-only behavior.

## Scope and correctness

Production batch=32768 and capacity=64 per agent are preserved. The capacity64
setting is the user's confirmed stable-run configuration; checked-in ft-per had
256. Other algorithm/environment defaults are unchanged. The original Actor
delay expression is restored verbatim; fast_td3_utils.py is byte-identical to
ft-per, including replay/PER, n-step, masks, serialization and normalization.

There is no activation checkpointing, lookup-table replacement, microbatching,
gradient accumulation, optimizer change or generic normalizer-mode repair.
Reward/simulation/observation-generation sources are unchanged.

```
python -m unittest tests.test_fast_td3_drive_encoder tests.test_fast_td3_normalization -v
FASTTD3_CUDA_TESTS=1 python -m unittest tests.test_fast_td3_drive_encoder tests.test_fast_td3_normalization -v
```

Small fixtures check native encoder parameter/output/input-gradient/parameter-gradient
equivalence on valid objects, padding/empty sets, complete heads, all four
combinations, action gradients through frozen critics, target projection and EMA,
uniform/PER, beta on/off, poisoned padding, checkpoints and CUDA BF16/compile.
A separate pinned-base audit compares actual MLP training weights, targets,
normalizers and PER priorities exactly with ft-per. Training deployment is the
user's RTX4090 24GB; local checks establish semantics, not learning convergence.

## Execution-only optimizations

Target C51 projection disables compilation only for the indexed accumulation
helper. The encoder, heads, softmax and bin calculations remain traceable.
The previous recursive=False wrapper did allow child forwards to compile;
it did not force all target networks into eager execution.

Object preparation computes masks and category indices from raw observations
before any AMP rounding. One-hot values are created directly in the destination
dtype using zeros/scatter, without an int64 one-hot intermediate. AMP training
prepares continuous object inputs once in the Linear autocast dtype; replay,
MLP normalization and boolean masks retain their original types and semantics.
Full-precision preparation remains available when AMP is disabled.

Native LayerNorm is retained. Explicitly casting its output before autocast
Linear produced the same dispatched operators as the existing path, so that
wrapper was not adopted as a performance optimization. No speedup or 4090 SPS
ceiling is inferred from static byte-count estimates.

Run execution regression checks together with the integration suite:

```
FASTTD3_CUDA_TESTS=1 python -m unittest tests.test_fast_td3_drive_execution tests.test_fast_td3_drive_encoder tests.test_fast_td3_normalization -v
```
