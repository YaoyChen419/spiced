# FlashSAC deployment source review

Review base: 42461afd273697108dc60575323d0de8e1a98604. User requested no training/tests.
This review reads source, parses syntax and checks diffs; it cannot establish actual
CUDA/ABI/map compatibility, memory peaks, throughput, or W&B server delivery.

## Algorithm and interface

The native entry constructs NativeFlashSACLearner, which delegates construction and
update to the pinned FlashSACAgent. Actor and DoubleCritic are the native raw-input
networks; Drive/LSTM is absent. NativeReplay supports optional transition PER and pairs rows by global agent ID,
calls the unchanged native n-step aggregation, and defaults to the unchanged uniform sampler. With --per True, Critic sampling uses proportional categorical-KL priorities and IS-weighted CE, while Actor/temperature use independent uniform samples. This explicit extension reuses the existing isolated PER update binding; no vendor source is modified.
The one-step storage insertion setting prevents double n-step aggregation; the
learner's configured n_step remains 3. Existing removed-agent masks and final-observation
transport retain the actual action/reward/terminal/truncated/next-observation pairing.
No loss, target, optimizer, reward normalization, noise rule or simulator code is changed
by this deployment review.

The original project CPU concurrency remains 8 workers, 8 environments, 1024 agents
each, receive batch 4 environments: 8192 slots, 4096 received rows. Batch 2048 with
4 updates per recv gives nominal Critic UTD=2; 8 gives 4. Actual sample-to-valid-data
ratios can differ due to warmup and removed-agent rows. Replay capacity 131072 is
above the unchanged IsaacLab recipe warmup 100000 and learning batch 2048. It is a
small feasible capacity, not an experimentally optimized hyperparameter.

## Logging findings and corrections

C sets score from goal completion and failure_before_goal; offroad_rate is a binary
ever-offroad episode flag. C exports their means plus the number of agent episodes n.
SPiCED PPO and FastTD3 average the received report values equally.
The earlier FlashSAC-only n-weighting and report-n summation have been removed
to preserve that project interface for all C environment fields. The native
report mean is not a claim of a global episode-weighted estimate. Publishing
windows still differ across trainers; existing C Delta-V definitions are unchanged.
The terminal keeps last known values without re-uploading stale values to W&B.

The project Evaluator uses sim_steps=90 while configuring episode_length=130.
Its per-scene log reads consume C logs, and _run_rollout returns only the last read.
The FlashSAC adapter now covers the environment horizon and retains the first
completed report per scene for that reset. Evaluation's scene-mean convention stays
intact; offroad_rate is now exported alongside score for self-play and human replay.

WandbLogger uses wandb.init(config=args) and wandb.log(logs, step=global_step).
The installed SDK source confirms an explicit step defaults to a noncommitting
partial history row, so repeated logs at the same step can merge; no speculative
step-handling rewrite is made. Only the training process sends scalar metrics;
evaluation workers return data to it. Authentication/network delivery is unverified.
Startup banners and W&B counters expose the actual architecture, receive width,
capacity and nominal UTD. Logger initialization retains its original ordering
after model construction, avoiding a change in random-number side-effect order.

## Deployment boundaries

Reuse the existing working SPiCED environment and its map binaries. Build the Drive
binding with the active Python and NumPy; do not reuse another Python ABI's .so.
The prior local attempt failed in C map/environment initialization before reaching
the learner. This source review does not establish or claim that failure is fixed.
No tests or training are run for this review. The documented command keeps the
existing 20-billion-step total budget explicit and shortens checkpoint/evaluation
cadence to 20 platform collection windows with videos disabled.
