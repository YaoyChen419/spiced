# FastTD3 with the native Drive encoder

This branch retains its existing feed-forward Drive integration. Optional single-transition PER is reused from ft-per; no LSTM
is added. Drive defaults to native encoder widths input_size=64, hidden_size=256,
matching the PPO baseline's encoder configuration. Ego, partner and road slicing,
seven-category road one-hot encoding, independent object MLPs, max pooling and
final concatenation/embedding retain SPiCED input semantics. Running observation
normalization stays disabled so categorical road IDs and native features are
preserved. This differs from the normalized raw-MLP baseline by design.

Actor and each online/target Q own independent learned encoders. Actions enter
critics after observation encoding. Only parameter-free object preparation is
reused across networks. Learned features are not cached across optimizer steps.
All encoder parameters belong to their corresponding optimizers, and target Q
encoders participate in the existing soft update. The original single-step TD
projection, twin-Q selection, delayed actor updates and exploration are retained.

## Collection interval

After the existing learning_starts warm-up, accumulate received transition slots
until train_interval_agent_steps is reached. Drive defaults to 65536. Each block
retains batch_size=32768, num_updates=2 and policy_frequency=2: two critic updates
and one actor update. Excess collection credit is retained. Collection/replay
insertion continue at every return. Interval 0 restores the original schedule.
The nominal critic sample-to-collection ratio is 1, actor ratio 0.5; these are not
identical to PPO's joint actor/value updates. Validity filtering changes effective
ratios. Checkpoint/evaluation thresholds are serviced at the next training block;
learning-rate schedules retain their previous collection-iteration time axis.

This revision adds collection scheduling and reuses ft-per replay sampling,
importance correction and priority updates. The existing dynamic default compile mode is retained. For an
encoder comparison, use the same collection interval, batch, buffer, AMP, compile mode and
optimizer settings on the MLP baseline, with matching PER settings and LSTM disabled. Do not load a
raw-MLP checkpoint into the Drive model. Enabling --train.drive-encoder False on
this branch also requires explicitly choosing the MLP observation-normalization
setting because Drive's configured default is False.

Static source/diff review only. No tests, imports, compilation checks or training
were run; runtime equivalence, throughput and learning improvement are unverified.

## Optional transition PER

Enable with --train.prioritized-replay True. Defaults are alpha=0.4, beta0=0.4,
per_beta_enabled=True and eps=1e-6; PER itself defaults off. Disable importance
correction alone with --train.per-beta-enabled False. It does not disable priority
sampling. Sampling uses the whole global pool of valid transitions, not sequences.
Worker buffers write views of the PER-owned GPU storage, without a second replay
allocation. Priorities average the twin expected-Q absolute TD errors against the
existing distributional TD targets. Updating priorities reuses existing logits,
with no additional learned encoder or Q forward. Alpha zero is uniform sampling
of valid transitions under this sampler, rather than the original per-agent quota.

Drive object preparation happens after replay sampling, once for current and next
observations. Actor and both Q encoders reuse only these parameter-free objects.
Beta weights affect both actor and critic loss exactly as on ft-per; disabled beta
skips probability/importance-weight calculation. Sampled TD errors are consumed
before subsequent compiled updates can overwrite graph-owned outputs.
PER does add a GPU priority prefix scan, sampling metadata and TD-error reductions.
It does not add recurrent history or change terminal/truncation semantics.

## Delayed actor compatibility

Actor delay is counted across actual nonempty critic update calls, independently
of collection iterations and training blocks. With policy_frequency=2, critic
updates 2, 4, 6, ... update the actor. num_updates=1 or odd-sized training blocks
therefore preserve the delay phase across blocks. Empty batches do not advance
the counter. Both num_updates and policy_frequency must be positive integers.
New checkpoints save this counter; loading an older checkpoint explicitly reports
that the unknown phase restarts at zero. This does not add optimizer/replay resume
support beyond the existing checkpoint loader.
The current batch 32768, interval 65536, num_updates=2 settings remain unchanged:
nominal critic sample-to-collection ratio 1, actor ratio 0.5.
