# FastTD3 segment prioritized replay

## Scope

PER now selects non-overlapping completed segments from each worker/agent rather
than independently selecting transitions. Sampled segments are flattened into
ordinary MLP transition batches. This adds neither LSTM nor multi-step returns.
FastTD3 actor/critic networks, twin distributional TD targets, exploration, actor
delay, optimizers, soft updates and collection interval retain their existing rules.
SPiCED PPO sums absolute advantages across its rollout segments; this adaptation
sums absolute TD residuals across replay segments. These are analogous aggregation
rules, not identical algorithms or priority values.

## Controls

PER stays disabled by default; disabling it retains the original sampler.
Drive defaults to per_sequence_length=32 when PER is enabled. The global default
is 1, and passing --train.per-sequence-length 1 restores transition-level PER.
Capacity must cover one segment; batch_size must be divisible by segment length.

    puffer train puffer_drive --train.prioritized-replay True --train.per-sequence-length 32

Alpha=0.4, beta0=0.4 and eps=1e-6 retain their previous defaults. Beta correction
can be disabled with --train.per-beta-enabled False without disabling prioritized
sampling. When enabled, beta anneals to 1 according to collected agent steps and
the configured budget. Importance weights are not normalized by maximum or mean.
Alpha zero samples published segments uniformly, not individual transitions when
segment lengths vary.

## Segment boundaries and storage

Each agent contributes at most 32 consecutive transitions per segment. A terminal,
truncation or validity gap ends the segment early; terminal transitions are retained.
No segment crosses agent IDs, worker IDs or episode resets. Completed segments alone
become eligible. Short boundary segments use right padding, preserving failures and
early terminations rather than discarding them. Unfinished newest segments wait for
completion. Overwriting a segment's first slot removes it from sampling before any
of its overwritten data can be used. Whole-segment expiration can discard retained
tails whose beginning has expired; they are not republished with a new meaning.

Worker buffers still write views of one GPU allocation, preserving per-agent replay
depth and avoiding duplicate observation storage. Segment starts, readiness and open
lengths use CPU metadata derived from existing environment flags. GPU metadata holds
segment lengths, priorities and the prefix distribution. No sampled GPU indices are
copied back to CPU. Sampled padding repeats a segment's last valid transition before
being masked; it never reads an unwritten or unrelated transition.

## Priorities, masks and gradients

For each valid transition, e_t is the mean absolute residual of the two online Q
expectations against the existing projected targets, including clipped-double-Q
selection when configured. A segment gets p_i=sum_t e_t over valid positions, as
requested, then sampling mass (p_i+eps)**alpha. Errors reuse existing logits; no extra
Q forward or advantage estimator is added. Longer segments can have higher priority
because aggregation is a sum, not a length-normalized mean.

A newly completed segment receives historical maximum mass. Its contents do not
grow after publication; subsequent priority changes come from sampled TD errors.
Duplicate sampled segment indices merge by maximum. Nonfinite priorities fall back
to finite maximum mass; this does not repair a nonfinite training loss.

Batch_size=32768 and length=32 sample 1024 segments with replacement. Padding reduces
the effective transition count. Actor and critic losses sum valid positions and
divide by their count, preserving the existing transition-mean interpretation.
Observation-normalization statistics also exclude padding; the original moment
merge formula is retained, and the masked update implementation is reused from the
existing ftLSTM utility. Observation statistics still reflect prioritized sampling.
Reward statistics remain collection-based as before. Dense MLPs still process padded
positions, but padding contributes neither losses nor segment priorities.

When beta is enabled, w_i=(N*P(i))**(-beta), with N the number of eligible segments,
repeats across the segment's learning positions for both actor and critic. Disabled
beta skips weight computation. Valid-transition normalization with variable segment
lengths is not an exact unbiased uniform-transition estimator. Beta does not correct
behavior-policy differences or observation-normalization statistics.

## Scheduling and observability

Drive retains train_interval_agent_steps=65536, batch_size=32768, num_updates=2 and
policy_frequency=2. Collection continues at every return. After learning_starts,
credit accumulates; updates wait until a completed segment exists, retaining credit.
Two batches are sampled per block, with priority refresh between them. The actor
uses the second batch under current defaults. Nominal critic sample/collection
ratio remains 1; effective ratios depend on masks. Use the existing original
actor-delay configuration (2/2) for this comparison; general delay compatibility
changes on ft-driveencoder are not imported by this sampling-only revision.

Logs replay/segments_available and replay/segments count eligible and sampled
segments respectively. replay/learning_transitions reports valid positions in the
last sampled batch, not a whole-interval total. Weight ESS excludes padding.
Checkpoint format remains unchanged; replay contents/priorities are not restored.

## Cost and review limits

PER retains proportional sampling with a reusable FP64 GPU prefix distribution.
Small CPU boundary bookkeeping and GPU segment metadata replace transition counters.
Dense fixed batches retain the existing compile/graph paths. Masked normalization
uses fixed-shape reductions, avoiding GPU nonzero gathers of large observations.
Priority refresh is consumed before later compiled updates can overwrite outputs.

Only static source/diff review was performed; no tests, imports, compilation checks
or training were run. Segment sampling is an experiment, not a guarantee of better
learning or exact equivalence to PPO. Compare with per_sequence_length=1 using the
same batch, alpha/beta settings and collection interval.
