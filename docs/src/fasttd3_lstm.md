# Recurrent FastTD3 on SPiCED

Branch ftLSTM starts from ft commit 95562ad2. Sequence PER is optional; n-step is unchanged.
Remote references were read through GitHub; no reference repositories were cloned.

## References and reuse

- [SPiCED LSTMWrapper](https://github.com/Emerge-Lab/spiced_self_play/blob/main/pufferlib/models.py):
  observation-only memory, shared LSTM/LSTMCell parameters, cell inference and fused sequence training.
- [POMDP baselines](https://github.com/twni2016/pomdp-baselines): sequence alignment,
  masked episode tails and separate actor/critic history (not its entire architecture).
  [ICML 2022 paper](https://proceedings.mlr.press/v162/ni22a.html).
- [R2D2](https://willdabney.com/publication/r2d2/): bounded burn-in for recurrent replay.
  This uses zero-state burn-in, not stored hidden states or R2D2's PER/n-step algorithm.

Existing FastTD3 actor MLP/action head, distributional Q heads, projection,
optimizers, schedules, exploration scales and environment transition pairing are reused.
Critics encode observations into memory before their existing MLP Q heads receive
candidate actions. They do not insert candidate policy actions into historical memory.
Actor and each Q have independent LSTM parameters; online and target Q also reconstruct
independent histories. Targets use the current actor, as on ft, not a newly added target actor.

## Configuration

Drive defaults to rnn_name=Recurrent. The existing parser derives train.use_rnn from
this setting; no PPO wrapper is instantiated in the FastTD3 training route.
Disable recurrence with --rnn-name None to retain the feed-forward ft path.

    puffer train puffer_drive --wandb --wandb-project spiced_self_play --train.buffer-size 100

Defaults: rnn_burn_in=8, rnn_sequence_length=8. Memory size is actor_hidden_dim / 2
(256 by default), including each critic memory. These lengths are initial engineering
choices, not paper-validated optimal values for SPiCED.

    --train.rnn-burn-in 8 --train.rnn-sequence-length 8

batch_size is a nominal count of learning transitions, excluding burn-in. A batch of
32768 therefore proposes 4096 sequences of length 8, divided across all ready workers.
Each worker samples agent/time starts uniformly, with replacement. Invalid starts are
filtered without retrying; this replaces the feed-forward per-agent fixed quota.
Episode tails and the replay write frontier reduce the valid learning count.
Insufficient burn-in history is left-padded; it does not discard early episode steps.
Uniform sequence starts do not imply exactly uniform transition inclusion near boundaries. Logs replay/sequences and replay/learning_transitions expose this.
Capacity must cover burn-in plus learning length, and batch_size must divide by length.

## Optional sequence PER

Enable with --train.prioritized-replay True. It defaults off and requires recurrence;
--rnn-name None retains the feed-forward ft path only when PER is disabled.
Sampling/importance weights reuse ft-per's proportional design. Sequence aggregation
follows [SEED RL R2D2](https://github.com/google-research/seed_rl/blob/master/agents/r2d2/learner.py).
This is a recurrent FastTD3 adaptation, not the full R2D2 DQN algorithm.

For each valid learning step, e_t is the mean absolute error of the two expected Q
values against their existing projected distributional targets. One sequence gets
p = 0.9 * max(e_t) + 0.1 * mean(e_t), excluding burn-in and padding.
Sampling probability is P(i) = (p_i + eps)^alpha / sum_j (p_j + eps)^alpha.

    --train.prioritized-replay True --train.per-alpha 0.4
    --train.per-beta-enabled False

Defaults match ft-per: alpha=0.4, beta0=0.4, eps=1e-6, beta_enabled=True.
When enabled, beta rises from beta0 to 1 by collected agent-step progress. The weight
w_i = (N * P(i))^(-beta) applies to both critic and actor learning steps, as on ft-per;
losses retain division by the number of valid learning steps. With variable valid
sequence lengths, this is not an exactly unbiased uniform-transition estimator.
Uniform sequence-start sampling itself gives overlapping transitions different
inclusion probabilities near boundaries. Beta does not correct normalization statistics.
When beta_enabled=False, probability/weight calculation and loss weighting are absent;
alpha continues to control sampling. Alpha=0 samples valid starts uniformly across
all workers and skips TD-priority computation. This differs from the non-PER path's
fixed worker quotas when workers have different available history/validity.

Worker replay buffers are views into one GPU observation/action allocation. There is
no second experience pool. Sampling draws globally from valid written starts and
builds fixed-size history/masks on-device; no sampled indices return to CPU. New starts
receive the maximum priority. Only windows whose learning history grows or whose
burn-in changes on overwrite are refreshed, stopping at episode/invalid boundaries.
Duplicate sampled starts merge priority updates by maximum. Replay/priorities reset
on resume, consistent with existing fresh replay/environment behavior.

Priorities use existing Q outputs, without extra network forwards. PER adds an FP64
cumulative scan/search over the pool, metadata, and TD reductions; it is not free.
Masked normalization uses fixed-shape reductions instead of dynamic gathers, preserving
valid-frame counts and existing moment merging up to floating-point reduction order.
Runtime throughput and CUDA graph behavior remain unverified.

## Boundaries, gradients and normalization

- Collection state is indexed by persistent global agent IDs, not asynchronous row order.
- True terminal transitions remain trainable. No learning sequence crosses a terminal,
  truncation, invalid gap or the newest written slot; trailing entries are masked.
- Burn-in consumes only the uninterrupted preceding suffix, with no gradients. Left
  padding leaves memory zero even after LSTM biases have been learned.
- One learning state chain includes the final next observation. Target state t+1 uses
  the same preceding history as state t, including the transition's final observation.
- Time limits use the existing pre-reset final observation and bootstrap rule. Memory
  is cleared before acting in the new episode, not before computing its old target.
- Critic loss backpropagates through each online Q memory. Actor loss backpropagates
  through actor memory and the Q action input; Q parameters/history are fixed during it.
- Padding and burn-in do not update replay normalization statistics. Valid learning
  current/next observations still update statistics; one resulting snapshot normalizes
  the whole sampled history. This replaces ft's two sequential normalization snapshots
  so repeated observations within a recurrent history have consistent scaling.
- Loaded evaluation actors and their observation normalizers are returned to training
  mode before recurrent training, so cuDNN backward is available.
- Checkpoints save recurrent weights/configuration. Replay and collector hidden states
  are reset on resume, as environment collection starts fresh. Feed-forward checkpoints
  cannot warm-start recurrent training; ordinary feed-forward evaluation still loads.
- Standard evaluation, periodic human/self-play evaluation and WOSAC maintain/reset
  per-agent state and use deterministic continuous actions.

## Throughput and limits

The replay allocation stays unchanged, with one additional CPU boundary flag per slot.
Sequence gather outputs are preallocated. The two Q encoders share one contiguous
observation input; feature/action concatenation precedes flattening to avoid separate
feature copies. Replay reward means are reduced only when logging.
Online cell inference shares actor weights,
avoiding a duplicate detached actor; cell placeholders allocate no discarded device weights,
and target Q is cloned without discarded LSTM initialization.
Burn-in embeddings are batched, learning uses fused cuDNN LSTM kernels, and target Q
histories are computed once before projecting already-computed logits. Actor burn-in
is computed once per sampled batch and shared between target calculation and the
actor update: actor parameters have not changed between those calls. Online Q history
is rebuilt after the Q update before evaluating actor actions, since Q parameters changed.

Recurrent updates retain default compilation around native LSTM calls;
cell inference can still use reduce-overhead. There is no forced cudagraph disable.
CUDA compiled recurrent training preallocates online actor/Q gradients, clears them
in place, and marks their addresses static. Backward, clipping and AMP unscaling
operate on these same buffers. All online parameters participate in their respective
updates, so zero gradients do not introduce updates to otherwise unused parameters.
The optimizer diagnostic about copied gradients is emitted when static annotations
are absent; it does not itself prove that graph replay is active. See the
[PyTorch optimizer tracing source](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/_dynamo/variables/optimizer.py)
and [static-address implementation](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/_dynamo/decorators.py).
Calls crossing LSTM/projection graph breaks keep results in explicit locals rather
than nested bound-method calls or suspended generators. Whether these changes remove
all recompilation and copies requires another training log; no runtime check was performed.
The feed-forward compile paths are retained. Constant recurrent learning rates skip
no-op scheduler steps, including warm-up; nonconstant schedules keep their existing
iteration time axis and may still emit the pre-optimizer warm-up warning. The default sequence
staging observations cost about 457 MiB (batch 32768, burn-in 8, learning length 8,
1125 FP32 observation features), separate from replay and autograd workspaces.

Zero-state burn-in is a bounded approximation when older episode history exists.
Collector states can also lag changing parameters between updates, as in recurrent
online collection; this implementation does not replay entire live histories after each
optimizer step. Dense sequence kernels still process masked padding; masking removes its loss and
statistics contribution, not every forward operation. This avoids variable-length
packing and per-episode kernel launches. Neither LSTM throughput nor learning gains
are established here.
Only static source review was performed. No tests, imports or training were run.

## Collection interval

Drive defaults to train_interval_agent_steps=65536: after the existing
learning_starts warm-up, accumulate received transition slots using the same
count as agent_steps, then execute the existing training block. Excess credit
is retained; collection and replay insertion continue on every return. A value
of 0 restores training after every return. This counts received slots, not
only transitions retained by the death filter.

With batch 32768 and num_updates=2, each block still performs two critic
updates and one actor update (policy_frequency=2), sampling the whole replay.
The nominal critic sample-to-collection ratio becomes 1 and the actor ratio 0.5;
PPO's joint actor/value update has ratio 1 for both. Padding and validity masks
change effective ratios. Networks, PER, replay capacity and losses are unchanged.
Target critics are still soft-updated after each critic update, so they update
less often per collected slot. Checkpoint/evaluation thresholds are serviced at
the next training block. Logging uses elapsed collection iterations rather than
requiring the training block to land on an exact multiple of 100.
