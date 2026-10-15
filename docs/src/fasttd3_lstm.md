# Recurrent FastTD3 on SPiCED

## Scope

FastTD3 retains its observation MLPs, independent actor/twin Q networks,
distributional single-step TD target, clipped double Q selection, target action
smoothing, exploration, optimizers, delayed actor updates and target-Q soft updates.
There is no target actor, PPO loss, GAE or n-step return.

SPiCED LSTMWrapper supplies observation-only memory, shared LSTM/LSTMCell weights,
cell inference, fused sequence training and zero initial training states. The local
ppo-continue baseline uses a 32-step backpropagation horizon. This revision does not
claim to reproduce its collector reset rule: PPO's long-rollout collector memory
and zero-state minibatches are not automatically consistent with recurrent Q
bootstrapping. The earlier 524288-slot global memory reset is removed.

## One memory boundary rule

Defaults remain rnn_sequence_length=32 and rnn_burn_in=0. Each agent now starts
collection and replay fragments from zero memory, carries memory through at most
32 consecutive valid transitions, and starts the following fragment from zero.
True termination, truncation and invalid observations also clear its memory.
Counters are indexed by persistent global agent IDs, not asynchronous batch rows.
The old rnn_rollout_agent_steps configuration is removed; do not pass it on the CLI.

Collection remembers observation validity with each pending action. A transition
whose input observation was invalid is excluded, even if its returned observation
is valid. The next valid fragment begins from zero. Invalid observations do not
advance the agent's memory counter or update collection normalization statistics.
Worker returns still pair pending observations/actions using exact agent IDs.

Replay publishes each completed non-overlapping 32-step segment, or a shorter
terminal/truncation/validity-gap fragment. Each actor and each Q replays that fragment
from its own zero h/c. Current features receive observations s_0 through s_(T-1);
targets additionally consume each transition's stored successor observation.
No hidden-state detach occurs inside the gradient-bearing fragment. Padding is
excluded from losses, priorities and normalization statistics. Dense kernels still
process padded positions, which repeat the last valid transition rather than
reading unrelated or unwritten replay slots.

This explicitly bounds memory to the configured segment length. It is a behavior
change made to align collection, replay initialization and target memory boundaries,
not a guarantee of better learning. Collector hidden states can still reflect older
network parameters/statistics between online updates. The original normalization
update behavior is retained; no full-episode history recomputation is introduced.

## TD target at the boundary

Inside a fragment, targets use the T+1 history and successor features shifted by
one position. At the final transition of a full 32-step fragment, the policy will
reset memory before processing the successor. The target therefore replaces only
that successor action and target-Q features with their zero-state equivalents.
Existing shared-weight LSTMCells compute one additional tail state per segment for
the actor and each target Q, without another full sequence pass. The rest of the
sequence is unchanged; target noise is added after the action replacement.

True terminals still have zero bootstrap. Ordinary time-limit truncation uses the
old scene's final observation, not the reset scene's observation. A short truncated
fragment continues its old history for that bootstrap; if a timeout coincides with
a full memory horizon, the zero-memory continuation also applies to the old scene's
final observation. Memory resets are not incorrectly treated as reward termination.

Actor updates retain the Q-to-action gradient and backpropagate through their own
encoder/LSTM. Online Q histories are recomputed after the critic optimizer step;
Q parameters are frozen during actor optimization. Target construction stays under
no_grad. No learned representations are cached across parameter updates.

## Evaluation and checkpoints

recurrent_action uses the same per-agent horizon and environment-reset rule as the
collector. The actor's horizon is reconstructed from the checkpoint sequence length;
loading a policy with a different training horizon raises a configuration error.
The weight shapes are unchanged, but old checkpoints were trained under different
memory semantics. Start a fresh comparison run; loading old weights is not evidence
that the previous training semantics were repaired.

## Replay, PER and scheduling

Replay stays GPU-resident with shared worker views. Finished segments alone are
eligible; overwriting a segment's first slot removes it. Batch 32768 and length 32
sample 1024 fragments. Short fragments reduce the valid learning count. This is
still single-step TD, not a 32-step reward target.

PER remains optional. The existing R2D2-style priority rule is retained:
0.9 * maximum valid twin-Q error + 0.1 * mean valid twin-Q error. No switch to the
ft-per branch's summed-error priority is included. Beta disabled skips importance
weights; enabled weights apply to actor and critic as before. Variable fragment
lengths with valid-step loss normalization are not an exactly unbiased estimator
of uniform transition learning. No normalization-statistics correction is added.

Drive retains train_interval_agent_steps=65536, num_updates=2 and
policy_frequency=2. Collection/replay insertion continue at each return. Learning
waits for a completed fragment and retains excess collection credit. No update
schedule or learning-rate tuning is included in this memory repair. Use the default
2/2 actor-delay configuration; that branch's general delay-counter limitation is
unchanged. Logging includes replay/segments_available and replay/learning_transitions.

## References and review limits

SPiCED source: pufferlib/models.py and pufferlib/pufferl.py on ppo-continue.
Separate recurrent actor/critic histories: https://proceedings.mlr.press/v162/ni22a.html
Priority aggregation: https://github.com/google-research/seed_rl/blob/master/agents/r2d2/learner.py

Only static source/diff review was performed. No tests, imports, compilation checks
or training were run. Runtime correctness, speed and learning gains are unverified.
