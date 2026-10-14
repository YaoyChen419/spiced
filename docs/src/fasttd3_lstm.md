# Recurrent FastTD3 on SPiCED

## Scope and references

This branch retains FastTD3's observation MLPs, independent actor/twin Q networks,
distributional single-step TD target, clipped double Q selection, target action
smoothing, exploration, optimizers, delayed actor updates and target-Q soft updates.
There is no target actor, PPO loss, GAE or added n-step return.

SPiCED models.LSTMWrapper supplies the observation-only memory interface, shared
LSTM/LSTMCell weights, cell inference, fused sequence training and zero initial
training state. The local ppo-continue baseline uses sequence length 32 and a
collection rollout of 524288 slots. See pufferlib/models.py and pufferlib/pufferl.py
on that baseline. Independent recurrent critic histories also follow the design
of twni2016/pomdp-baselines (https://proceedings.mlr.press/v162/ni22a.html).

## Memory and collection

Defaults are rnn_sequence_length=32, rnn_burn_in=0 and
rnn_rollout_agent_steps=524288. The retained burn-in option must be zero; obsolete
commands requesting burn-in fail explicitly rather than silently changing meaning.
LSTM input/hidden size remains 256 by default. No stored actor state is used to
initialize critics. Actor, online Q1/Q2 and target Q1/Q2 remain independent.

Collection uses per-agent memory indexed by persistent global agent ID. As in
SPiCED, each worker tracks 32-step segments; once the rollout has accumulated
524288 / 32 completed agent segments, all collector memories and segment counters
are cleared before the next inference. This counts nominal completed segments,
not only live agents. Initial asynchronous observations without a preceding action
are not replay transitions. Rollout-start markers travel with each pending action,
so late worker returns cannot assign an old transition to a new rollout.

FastTD3 additionally keeps explicit terminal/truncation memory resets and ends
replay fragments there. This is a deliberate adaptation: SPiCED's inspected PPO
wrapper does not reset its cell on each done, while TD targets must preserve the
old scene's final observation and must not join it to reset-scene history. Ordinary
32-step training boundaries do not clear live collector memory. Collector memory
can therefore span more than one training segment, as in the PPO baseline.

This alignment does not make off-policy replay identical to PPO: online parameters
and observation statistics can change during collection, and old experience was
collected with old parameters. Existing observation-normalization updates are
retained; this change does not claim to eliminate representation drift or guarantee
identical historical hidden states. Training starts from zero rather than borrowing
stale collector states, following the selected PPO training rule.

## Replay and learning

Each worker/agent publishes non-overlapping segments only after 32 valid transitions,
a terminal/truncation, a validity gap or a collection-rollout boundary closes them.
Boundary fragments may be shorter and are right-padded. A validity gap ends the
previous fragment before the missing transition. No growing segment is sampled.
A published segment stays immutable; overwriting its first slot removes it from
sampling before the overwritten data can be used. Capacity must be at least the
sequence length. Replay remains GPU-resident, with worker views of shared storage;
only small segment bookkeeping uses CPU environment flags.

Every online/target sequence forward starts with zero h/c. A T+1 observation history
supplies current and successor recurrent features for the original one-step TD target.
The final observation is consumed before ending a fragment; bootstrap is disabled
for true termination, retained for ordinary truncation. Masked padding contributes
neither loss nor observation-normalization statistics. Backpropagation stops at the
sampled fragment boundary. Fused dense LSTM still computes padded positions.

Batch 32768 and length 32 give 1024 sampled segments. Short fragments reduce the
valid transition count. This is not 32-step reward bootstrapping. Actor updates
recompute online Q histories after the critic optimizer step, since Q parameters
changed. No burn-in tensors, burn-in cell loops or actor burn-in cache remain.

## Optional PER

SequenceReplay serves both uniform and prioritized completed-segment sampling.
Uniform mode samples all published segments equally using CPU eligibility indices;
it adds no GPU prefix scan. PER uses proportional GPU sampling and
p = 0.9 * max(e_t) + 0.1 * mean(e_t), where e_t averages the two absolute expected-Q
TD errors. This aggregation follows SEED RL R2D2:
https://github.com/google-research/seed_rl/blob/master/agents/r2d2/learner.py

Newly published segments start at maximum priority. After that, only their measured
TD errors update priorities; new collection does not reset existing segment
priorities. Duplicate samples merge their priority by maximum. Alpha zero is uniform
published-segment sampling. Beta disabled skips importance weights entirely; enabled
weights (N * P(i))**(-beta) multiply actor and critic step losses as before. N is the
number of published segments. Valid-step loss normalization means this is not an
exact unbiased uniform-transition estimator for variable-length fragments. PER does
not importance-correct observation-normalization statistics.

    --train.prioritized-replay True --train.per-alpha 0.4
    --train.per-beta-enabled False

## Scheduling and execution

Drive retains train_interval_agent_steps=65536: after learning_starts, received slots
accumulate and the existing block executes when due and a published segment exists.
Excess credit is retained. Batch 32768, num_updates=2, policy_frequency=2 still mean
two critic updates and one actor update per block. Interval 0 restores training on
every return once samples exist. Save/evaluation thresholds are serviced at training
blocks; learning-rate schedules keep their prior collection-iteration axis.

Disable recurrence with --rnn-name None; sequence PER must also be disabled.
Feed-forward networks and sampling retain their previous path. Recurrent updates
retain default compilation around native cuDNN LSTM; cell inference retains
reduce-overhead. No forced CUDA Graph disable is introduced. Persistent CUDA gradient
buffers and their static-address annotations remain in place.

Only static source/diff review was performed. No tests, imports, compilation checks
or training were run. Runtime correctness, throughput and learning gains are not
established by this review. New comparison runs should start without an old checkpoint.
