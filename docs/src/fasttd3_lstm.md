# Recurrent FastTD3: memory alignment on ea432f68

## Scope and retained baseline

This change aligns recurrent memory lifecycle with the repository PPO collector.
Actor and twin Q networks keep independent LSTMs and their ea432f68 widths
(Actor 256, each Q 512). Encoders, optimizer settings, normalization order,
distributional TD loss, policy loss, PER settings, n-step defaults, target smoothing,
and target-Q soft updates remain unchanged.

Default training still performs two Q updates per 65536 received agent slots,
with batch size 32768 and one Actor update per two Q updates (nominal UTD=1).
Replay capacity remains 256. No claim of unchanged upstream FastTD3 architecture
or complete PPO architecture parity is made.

## Independent collector memory window

1. Carry per-agent h/c through done, truncation, dead slots and invalid slots.
2. Count returned history slots that have a preceding action, including masked
   context. Initial asynchronous observations without a transition are excluded.
3. At rnn_memory_window_agent_steps (default 524288), close returned workers'
   replay histories and clear collector h/c. The threshold is checked per recv;
   excess slot credit is retained. This is not an exact per-agent step horizon.
4. Tag pending actions with a memory epoch, so delayed worker results close the
   preceding window at the correct transition.

The memory clock is independent of learning_starts and optimizer updates.
Learning may occur repeatedly inside one memory window; h/c can therefore reflect
older parameters. This is a retained off-policy approximation, not exact PPO
collection/training equivalence.

## Sequence training and TD targets

Training unrolls 32-step segments from zero h/c without burn-in or stored hidden
states. Segments may cross episodes. Dead/masked slots remain recurrent context
but do not enter losses, priorities or normalization statistics. Segments without
any valid learning transition are not sampled.

Memory-window boundaries reset recurrent context without terminating TD returns.
Actual done/truncation/invalid transitions still stop n-step reward accumulation.
At an episode boundary, evaluate the saved final observation on a separate branch
of the old recurrent history for the TD target. Continue the main history only
with the actual post-reset observation. Apply this rule to target actions and
both recurrent target Q networks.

Standard evaluation initializes memory once per rollout and then carries it
through episode boundaries, matching the repository PPO evaluation path.

## Drive side channel and deployment

Final observations and immediate removal flags use separate buffers. Capturing
final observations uses a separate RNG and does not overwrite normal observations
or platform terminal flags. Vehicle dynamics and reward formulas are unchanged.

Rebuild the C binding after pulling this change:

```bash
python setup.py build_c --inplace --force
python -m pufferlib.pufferl train puffer_drive --train.rnn-memory-window-agent-steps 524288
```

The command uses repository defaults; preserve any previous explicit PER/n-step
and other experiment overrides separately. Start a fresh run to compare changed
memory semantics. No long-run learning conclusion follows from source review.

## Review

Final static review checks Python syntax, the asynchronous epoch/sequence/TD
paths, and exact preservation of the baseline loss functions, network classes,
optimizers, normalization and existing configuration values. Earlier local checks
were run before the user requested stopping tests; no further dynamic checks are
part of the final review.
