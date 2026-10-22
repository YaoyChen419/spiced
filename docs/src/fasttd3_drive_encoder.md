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

Drive training uses object-stream/fusion widths 128/512 for the Actor
and the shared recurrent backbone. With --rnn-name None, Actor and each Critic
retain independent encoders of those widths. The configured delta_local observation remains 1125 dimensions
(12 ego + 31*7 partner + 128*7 road features). Each object stream produces
128 features; pooling and concatenation produce 384 features, fused to 512.
The downstream FastTD3 hidden layers retain their original widths.
Object slicing, masks, layer order, activations and training rules are unchanged.
The earlier extra object ReLU and second fusion Linear are removed to match the
released code. Native seven-category road one-hot encoding is used directly.

The requested padding correction masks zero-filled missing objects before max;
an empty set gives a zero pooled vector. This explicitly differs from the
upstream unmasked pooling. Real category-zero/axis-zero objects remain valid.

The feedforward control retains the following FastTD3 downstream networks:

```
Actor: E(obs):512 -> 512 -> 256 -> 128 -> action:3 -> tanh
Q1/Q2: concat(E(obs):512, action:3) -> 1024 -> 512 -> 256 -> atoms:101
```

The feedforward control has independent Actor/Q1/Q2 encoders; target Q includes its encoder in the
existing parameter Polyak update. Only parameter-free raw object preparation
is reused; learned features are recomputed after optimizer updates.

## Required input and checkpoint adaptation

Set `actor_encoder` and `critic_encoder` independently to `mlp` or `drive`.
Generic defaults are MLP/MLP; the Drive task defaults to Drive/Drive.
Full head widths retain their original parameter meanings.

`drive_encoder_input_size` / `drive_encoder_hidden_size` remain the shared
defaults (64/256) outside the Drive task. Drive explicitly sets both shared
widths and both Critic-specific widths to 128/512. Critic overrides of 0 inherit
the respective shared width. PPO policy options are separate.

The current speed-oriented configuration uses object-stream width 128 and
fusion width 512; the previous configuration used 256/512. For the wider-representation candidate, retain both object
widths at 256 and set both fusion widths to 768. To reproduce the earlier
64/256 Actor and 128/512 Critic configuration, set the shared widths to 64/256
and the Critic-specific widths to 128/512.

Parameter counts for the configured 1125 observations, 3 actions and 101 atoms:
Actor 679,171 vs raw-MLP 741,123; each Q 1,462,373 vs raw-MLP 1,838,181.
The online total is 3,603,917 vs raw-MLP 4,417,485 (about 18.4% fewer).
These counts exclude target networks. Similar parameter counts do not imply
equal compute: object layers execute once per object. A 512-dimensional fusion
is a testable task representation, not a guarantee of lossless observation
encoding. Keep training/evaluation settings matched for comparison; existing
Drive raw-object and MLP running-normalization paths are retained.

FastTD3 reports reduced sample/time efficiency with smaller standard MLPs;
it does not prescribe Drive encoder widths. Prioritizing Critic capacity is
also supported by [BRO](https://arxiv.org/html/2405.16158) and
[SimBa, Section 7.2](https://arxiv.org/html/2410.09754#S7.SS2), in their own
experimental settings. See [FastTD3 Section 2.1](https://arxiv.org/html/2505.22642v1#S2.SS1)
and its [standard network source](https://github.com/younggyoseo/FastTD3/blob/229ed59bbf43ea2f7a2d5d90d1076314839944d7/fast_td3/fast_td3.py).
The 128/512 choice is a capacity/speed experiment, not a literature-proven
optimum or a demonstrated learning fix. No predictive auxiliary losses or
attention modules are added.
Shared Drive/LSTM integration is described in [fasttd3_lstm.md](fasttd3_lstm.md).
The diagrams/counts above describe the feedforward control (--rnn-name None).
Default recurrent mode shares Drive128/fusion512 -> LSTM256, then independent
full Actor512/256/128 and Q1024/512/256 heads. Only Q losses train the backbone;
unique online count is 3,233,229. The old Actor-only control remains available
with --train.shared-drive-memory False. Width alone does not establish fairness;
report sharing, gradient ownership and history availability in comparisons.
Changed Actor/Critic shapes require fresh training;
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
256. Other algorithm/environment defaults are unchanged. The existing persistent critic-update counter still controls Actor delay.
This shared-backbone change does not modify replay/PER, n-step, masks,
serialization or normalization implementation.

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
