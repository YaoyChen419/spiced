# Recurrent FastTD3: PPO-style single-call sequence memory

## Scope and retained baseline

This change aligns recurrent memory lifecycle with the repository PPO collector.
Actor and twin Q networks keep independent LSTMs and their ea432f68 widths
(Actor 256, each Q 512). Encoders, optimizer settings, normalization order,
distributional TD loss, policy loss, PER settings, n-step reward accumulation,
target smoothing and target-Q soft updates remain unchanged. Timeout bootstrap
now deliberately approximates final-state features with the last action-state
features, following the repository PPO collector's previous-state proxy idea.
This approximation is not an exact final-observation TD target.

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
For a transition at offset t with k effective reward steps, let e = t + k - 1:

- Ordinary bootstrap uses the recurrent features at observation e + 1.
- A time-limit truncation uses the already-computed features at observation e,
  before that transition's action, as a proxy for the unavailable final features.
- A true terminal has zero bootstrap. Its chosen feature index is immaterial.
- disable_bootstrap still suppresses timeout bootstrap as before.

Apply the same target index to the Actor and each independent target Q history.
The Actor produces its own target action with the retained smoothing noise; target
Q networks produce their own distributions. Keep accumulated rewards and gamma**k
unchanged. Do not copy PPO scalar values into Q targets or add bootstrap to replay
rewards. This proxy is analogous to SPiCED's PPO heuristic, not mathematically
identical to PPO's value target and not an unbiased final-state estimate.

## One LSTM call per network sequence pass

ObservationMemory follows LSTMWrapper's batched encoder -> nn.LSTM -> features
path. Collection uses the shared-weight LSTMCell. There are no per-position final
branches, state-mask loops, repeated prefixes or custom handwritten LSTM cells.

Prepare the target history and index mapping once per sampled replay batch, then
reuse them for the Actor and both target Qs. Use actual successive observations
through auto-resets; use the stored next observation only at the written replay
frontier. Retain dead/masked observations when they precede a required feature.
Trim unused trailing history. For equal-length histories without memory resets,
use an ordinary dense batch. Otherwise split at real memory boundaries and pack
the independent fragments together, all starting at zero state. A single nn.LSTM
call processes the complete packed batch. Gather target features directly from
packed output; do not unpack or pad recurrent features.

Packing does not terminate or shorten n-step returns. It prevents target history
from carrying h/c across a real collector reset, even when an n-step tail crosses
the sampled segment boundary. Epoch-tagged delayed boundaries remain necessary.
The small CPU topology transfer/packing is performed once per sampled batch, not
per network or branch position. PackedSequence.batch_sizes remains on CPU.

On delayed policy-update iterations, run the Actor once over the union of current
and successor histories. Gather current actions with gradients and successor
actions without gradients from the same recurrent features. Actor weights stay
unchanged during the intervening Q optimizer step. Recompute online Q features for
the policy loss after that step; never reuse stale Q features. With 64 Q updates
and policy_frequency=2 this removes 32 of 416 recurrent forward calls per block.
This call count is not a measured speedup or a claim of one LSTM call per TD3 update.

Recurrent replay stores observations once in the ring and only one latest next
observation per worker/agent. The one-step writer shares that frontier cache;
recurrent sampling never allocates or gathers a full next-observation batch.
Non-recurrent replay retains its full next-observation storage and sampling.

Reuse sampled raw observation prefixes through the actual segment length, keeping
dead/masked context. Read only up to n_steps additional observations per segment;
use the frontier cache when the needed observation lies past the latest written
transition. Short-segment padding must not be mistaken for real history.

Normalization retains the current-then-next masked moment update order and sample
counts. Compute next statistics on the shared raw history with occurrence weights
at t + effective_n_steps, retaining repeated next samples without duplicating
observations. Normalize the combined history once with the final statistics, then
gather current observations from it. Reduction order can differ in floating point.
The accepted timeout proxy applies only to network target features; next-statistic
indices still refer to the observations after the accumulated transitions.

Standard evaluation initializes memory once per rollout and then carries it
through episode boundaries, matching the repository PPO evaluation path.

## Drive side channel and deployment

Final observations and immediate removal flags are independently optional buffers.
capture_transition_terminals enables replay-only immediate removal flags without
requiring final observations. capture_final_observations retains the complete
final-observation path and implicitly enables those flags for existing callers.

Recurrent FastTD3 enables only transition terminals: do not allocate or compute
final observations, send observation payloads, or replace observations on the GPU.
Non-recurrent FastTD3 retains final-observation capture and timeout bootstrap.
Both the initial and map-resample C environments receive the independent flag
buffer. Preserve pre-resample transition terminals before scene replacement;
resample still emits its existing truncation flags. A caller-supplied vecenv must
be constructed with the corresponding capture options before training starts.

The retained final-observation path uses a separate RNG and does not overwrite
normal observations or platform terminal flags. Vehicle dynamics, reward formulas,
seed schedules and platform done/truncation behavior are unchanged. The C binding
must be rebuilt for the independent terminal-buffer interface before running.

Rebuild the C binding after pulling this change:

```bash
python setup.py build_c --inplace --force
python -m pufferlib.pufferl train puffer_drive --train.rnn-memory-window-agent-steps 524288
```

The command uses repository defaults; preserve any previous explicit PER/n-step
and other experiment overrides separately. Start a fresh run to compare changed
memory semantics. No long-run learning conclusion follows from source review.

## Source basis and review limits

- Repository main: models.LSTMWrapper and pufferl.PuffeRL.evaluate's explicit
  "Truncation bootstrap hack" using the preceding value.
- [Time Limits in Reinforcement Learning](https://proceedings.mlr.press/v80/pardo18a/pardo18a.pdf)
  motivates bootstrap at external truncation, but does not establish the proxy
  above as unbiased.
- [TD3 reference implementation](https://github.com/sfujim/TD3/blob/master/TD3.py)
  supplies the target-action smoothing/delayed-update reference; retain this
  project's existing distributional and recurrent adaptations.
- [PyTorch LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
  supports dense and packed sequences in one forward call.

This revision receives source/diff and syntax review only, at the user's request.
No unit tests, simulator runs, training, GPU benchmark or learning-equivalence
claim accompanies it. Parameter names and tensor shapes remain compatible with
existing weights, but the timeout target and normalization snapshot have changed.
