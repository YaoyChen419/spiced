# FlashSAC step 2: sampling and replay

Status: data interface only. No FlashSAC learner, PER priority updates, training entry point,
or W&B integration is enabled by this change.

Baseline: main c8ea358305e76615018d7adf1f82a886450f09c5.
The original worktree is untouched; this worktree is /home/cyy/projects/spiced-flashSAC,
branch flashSAC.

## Platform boundary

Drive physics, rewards, scene selection/reset rules, and encoder/LSTM code are unchanged.
Continuous delta_local declares three action coordinates, matching ppo-continue.
capture_final_observations is opt-in and defaults to False. It exports pre-reset observations
without replacing the normal observation buffer. Map-resampling metadata additionally carries
the original terminal flags before the platform marks every slot terminated/truncated.
Vector backends preserve metadata offsets; the collector removes internal metadata from logs.

Observation noise must be zero when capture is enabled. Extra observation evaluation otherwise
consumes random samples and changes the platform trajectory; positive partner noise is rejected
explicitly rather than silently changing this behavior. No general noisy-observation support is claimed.

## Collector

Create Drive with capture_final_observations=True and pass its vector environment to
FlashSACCollector. reset() receives initial observations. For each batch:

1. Use collector.observations and collector.agent_ids to select the corresponding actor state.
2. Apply collector.memory_starts to that state before inference.
3. send(normalized_float32_actions), then recv(), then replay.add(collector.transitions).
4. At the original PPO collection-window boundary, call begin_collection().
   Do not call it on done, map reset, or replay sampling.

The caller owns LSTM state; the collector records memory boundaries and never adds hidden-state
inputs or changes the component. Results are paired by global vehicle ID. Initial worker responses
do not become transitions. raw_rewards and rewards both retain the simulator rewards without clipping.
The step-3 learner applies only the official FlashSAC reward normalizer. A terminal transition is valid; later dead-slot positions remain real
context but are excluded from loss until the world resets. Missing pre-reset observations fail fast.

## Replay

SequenceReplay stores bounded raw observations, next observations, actions, rewards, true terminal,
truncation, valid flags, and collection-memory boundaries. capacity_steps is explicit and means
steps per vehicle, not total transitions. Allocate according to available RAM; allocated_bytes reports
actual array bytes. No production capacity is silently selected.

Default training fragments are length 32 and use zero initial recurrent state, matching the agreed
PPO training convention. A terminal does not cut the history. Collection boundaries close partial
fragments. Padding has context_mask=False; mask additionally excludes invalid learning positions.
The future learner must use context_mask for recurrent history and mask for loss, not zero real
post-terminal observations. seal() publishes partial tails without resetting collector memory.

sample() currently samples uniformly. Pass an explicitly seeded numpy Generator for reproducibility.
Stable live anchor indices allow a later PER sampler to choose fragments and update priorities.
Overwriting any member invalidates the old fragment. No stale hidden states or learned encodings
are stored. PER weights, priority aggregation, recurrent target computation, and update schedule
remain step 3 work; this module does not claim to implement the complete algorithm.

## Validation

- 12 focused unit tests passed: asynchronous first responses/global IDs, immutable snapshots,
  terminal/truncation/resampling metadata, dead-slot loss masks vs real context, collection
  boundaries, partial padding, ring overwrite, uneven-agent wraparound, all-invalid fragments.
- Both main and modified native bindings compiled using existing dependencies; no packages installed.
- 40 fixed-action steps per configuration: main vs modified capture off/on, async_resets True/False.
  Observations, rewards, terminal and truncation arrays match exactly, including forced map resampling.
- Real Drive -> Serial/Multiprocessing/nested Serial -> collector -> replay -> sample passed.
  Received transitions: 640 / 640 / 624. Different async arrivals explain the nested count.
- Ray offset path has no live Ray integration test.
- Existing local maps use an older eight-array format; main expects thirteen arrays.
  Native checks use a temporary COPY with five zero expert-action arrays appended per object.
  Original maps and simulation sources were not changed. This is an interface fixture test,
  not formal-dataset verification or evidence of learning performance.

Run unit tests in the project environment:
python -m unittest discover -s tests -p test_flash_sac_data.py -v

Native build/parity helpers and their GitHub-fetched main sources are kept outside the repository
in work/flashsac_migration_20261021/validation under the Windows project folder.
