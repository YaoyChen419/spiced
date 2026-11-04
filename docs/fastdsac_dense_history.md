# FastDSAC dense history SPS experiment

Experimental opt-in, default behavior unchanged. Supported: drive_lstm_shared,
recurrent PER, ppo_proxy. Other combinations fail before learner construction.
No simulator, reward, network, precision, optimizer or update-frequency change.

## A/B/C comparison

Keep the existing server training command and all its settings. Change only:

| Case | Additional flags |
|---|---|
| A: existing history | `--fastdsac.compile-mode default` |
| B: dense history | `--fastdsac-dense-history --fastdsac.compile-mode default` |
| C: dense + CUDA Graph attempt | `--fastdsac-dense-history --fastdsac.compile-mode reduce-overhead` |

Use fresh processes, the same GPU and seed. Exclude compilation warmup,
evaluation and saving from timed windows. Compare wall-clock agent-step delta
divided by elapsed time, not just the arithmetic mean of per-log SPS.
Repeat short measurements to distinguish a gain from normal variation.
Record peak allocated/reserved CUDA memory and graph-break/recompile diagnostics.
`TORCH_LOGS=graph_breaks,recompiles,perf_hints` can help diagnose skipped capture;
do not time verbose diagnostic runs as throughput evidence.

## Implementation and limits

The PER draw is unchanged. Each drawn segment becomes its own dense row;
duplicate draws stay independent learning occurrences. At batch 32768 / length
32: current context is 1024x32; successor base is 1024x33 plus 1024x1
zero-state window successors. Episode-terminal and proxy-timeout targets query
their original current history. Ordinary successors query the full prefix,
not a shifted sequence initialized from zero. Loss-ineligible observations
inside a real prefix are retained. Only absent tails and loss inputs are padded.

History building no longer packs lengths or performs GPU-to-CPU length copies,
unique or nonzero layout construction. Fail-fast validation/valid counters retain
one combined CPU transfer per sample. Existing PER sampling/feedback and logging
still have synchronization; this does not promise an entirely GPU-only loop.
Dense rows repeat encoder/LSTM work and use more memory. CUDA Graph capture is
not guaranteed: fused LSTM calls remain outside Dynamo as in the baseline.
Default mode is deliberately unchanged until measured SPS justifies adoption.
Gaussian distribution and draw multiplicity are preserved; RNG consumption and
floating-point order differ, so training is not bitwise identical.

Dense work counters are logged as replay/dense_segment_rows and
replay/dense_learning_slots rather than claiming deduplication. History token
counters include padded computation and must not be compared as valid samples.

## Validation

`python -m unittest discover -s tests -p 'test_fastdsac_dense_history.py'`

Tests compare original and dense shared-trunk updates with coupled Gaussian
noise: masks, valid data, PER draws, losses, gradients, weights, target parameters,
running Q statistics and priority feedback. They include terminal/proxy timeout,
loss-invalid context, memory reset and duplicate draws. GPU smoke is opt-in:

`FASTDSAC_CUDA_COMPILE_SMOKE=1 python -m unittest discover -s tests -p 'test_fastdsac_dense_history.py'`

The small synthetic smoke checks consecutive compiled updates, not server SPS.

Local CUDA smoke observed partial CUDA Graph skips around in-place gradient
clipping. Successful consecutive updates do not imply whole-update graph capture
or an SPS improvement. No change to gradient clipping is made in this patch.
