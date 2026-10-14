# FastTD3 prioritized replay

Based on proportional [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952).
SPiCED PPO prioritizes rollout segments by advantage; this implementation instead
prioritizes individual FastTD3 transitions using the existing distributional critics.

## Controls

PER is disabled by default. The original sampler remains active when disabled.

    puffer train puffer_drive --train.prioritized-replay True

Defaults: per_alpha=0.4, per_beta0=0.4, per_eps=1e-6.
With per_beta_enabled=True (default), beta increases to 1 according to agent steps
divided by the configured training budget. To keep priority sampling but disable
importance correction for the entire run:

    puffer train puffer_drive --train.prioritized-replay True --train.per-beta-enabled False

When disabled, skip the beta schedule and weight computation; both actor and critic
use unweighted mean losses. Logged replay/beta is 0 and weight_ess_fraction is 1.
Alpha, sampled indices, priority updates and all other training settings are unchanged.
For the global uniform-sampling control, enable PER and pass --train.per-alpha 0.

## Semantics

- Supported: one-step, symmetric FastTD3 replay on CUDA or CPU.
- Worker buffers write views of one allocation; observations are not duplicated.
- Sample the configured batch size with replacement from all valid written slots.
  This removes the old per-agent quota and post-sampling batch shrinkage.
- Priority is the average absolute residual of both Q expectations against the
  existing projected targets, after the configured clipped-double-Q selection.
  Compute it before the optimizer update, without additional network forwards.
- Sampling mass is (residual + epsilon) ** alpha; invalid/unwritten slots have zero mass.
- When beta correction is enabled, both critic and actor sample losses use
  (valid_count * probability) ** (-beta).
  Weights are not normalized by the sampled batch maximum or mean.
- New valid entries receive the historical maximum priority (initially 1).
  Overwriting a slot replaces its priority and validity count.
- Duplicate samples update a slot with their maximum priority, replacing its old score.
  Nonfinite priorities retain a finite maximum; this does not repair nonfinite training losses.
- Observation normalization, terminal handling, optimizer schedules and update
  frequencies remain as on ft. Replay normalization statistics therefore also
  reflect the prioritized sampling distribution.
- Checkpoints retain the existing format and do not save replay contents or priorities.
  Loading a checkpoint starts a fresh replay pool, as the baseline already does.

## Cost and review limits

Sampling uses a reusable FP64 cumulative distribution and GPU inverse-CDF lookup.
FP64 accumulation avoids losing small positive sampling masses in a large pool;
right-sided lookup skips zero-mass slots. No full-pool neural-network pass is added.
Priority updates use max scatter reduction to handle duplicate indices.

Metadata costs about 24 MiB at 8192 agents and depth 256
(FP32 masses plus FP64 cumulative distribution), excluding small batch temporaries.
Each draw batch scans the scalar mass array; throughput has not been measured.
The global-uniform control is not identical to the old ft sampler because its
agent quotas and actual batch sizes differ.

Only static source review was performed; no tests or training were run.

## Collection interval

Drive defaults to train_interval_agent_steps=65536. After learning_starts,
received transition slots accumulate until a training block is due; excess
credit is retained. Collection and replay insertion continue on every return.
Set the interval to 0 to restore training after each return.
With batch_size=32768, num_updates=2 and policy_frequency=2, a block performs
two critic updates and one actor update, giving nominal sample-to-collection
ratios of 1 and 0.5 respectively. Validity filtering changes effective ratios.
PER sampling, networks, losses and target updates within each block are unchanged.
Checkpoint/evaluation thresholds are serviced at the next training block.
Learning-rate schedules retain their existing collection-iteration time axis.
