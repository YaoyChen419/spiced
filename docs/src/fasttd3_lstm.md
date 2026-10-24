# Recurrent FastTD3 with the PPO Drive frontend

## Architecture and retained algorithm

The continuous-action baseline is ppo-continue. PPO and recurrent FastTD3 now
share the same DriveEncoder implementation, extracted from ocean/torch.py.
PPO inherits it with unchanged parameter names, module construction order,
forward operations and action/value heads. Its LSTMWrapper is unchanged.

The released ego, partner and road branches are Linear -> LayerNorm -> Linear,
width 64. Road categories use seven-class one-hot; partner/road objects use
ordinary max pooling. Concatenate three 64-wide features, then GELU ->
Linear(192,256) -> ReLU. No padding masks, extra features or raw-state shortcut.

```text
Actor: DriveEncoder -> LSTM(256,256) -> Linear(256,3) -> Tanh
Critic: DriveEncoder -> LSTM(256,256) -> concatenate current action (259)
    -> Q1: Linear(259,256) -> ReLU -> Linear(256,101)
    -> Q2: Linear(259,256) -> ReLU -> Linear(256,101)
```

Actor and Critic backbones are independent. The twin Q heads are independent;
both TD losses train the shared Critic backbone through one optimizer. Target Q
is a complete Critic copy, including its one shared memory, updated by the
existing Polyak rule. The online Actor supplies target actions as before.

Encoder initialization matches LSTMWrapper's effective gain-1 matrix weights,
zero biases and unchanged LayerNorm scales. LSTM defaults and LSTM/LSTMCell
weight sharing remain. The deterministic Actor head retains FastTD3 init_scale;
Q heads retain its C51 projection rather than PPO's scalar V objective.

This matches feature/memory components, not total model capacity, compute or
optimizer. PPO shares one backbone between policy and V; FastTD3 retains its
separate Actor and shared twin-Q Critic, PER, replay, n-step TD, smoothing and
delayed updates. Loss formulas, collection/update timing and TD support are
unchanged by this architecture revision; retain experiment overrides separately.

Use environment-scaled inputs directly, matching PPO. Running observation
normalization must be False; road category integers must remain intact. Network
LayerNorm remains. No previous action or received reward is appended.

Drive policy input_size=64 and hidden_size=256; RNN input/hidden widths are 256.
actor_hidden_dim must match that width; critic_hidden_dim is the Q-head width,
default 256. SimNorm is outside this matched frontend.

New checkpoints store recurrent_architecture=drive_shared_critic_v1 and encoder
dimensions, used by evaluation to reconstruct the Actor. Legacy recurrent
checkpoints require their original code and are rejected explicitly here.
Start a fresh run. PPO state-dict keys remain compatible after extraction.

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
and successor histories. Current actions retain gradients; target actions are
detached. Recompute Critic features after its optimizer step for the policy loss.
Each Critic forward computes its backbone once before applying both Q heads.
Two Q updates plus one Actor update require seven sequence forwards, versus
twelve before sharing the Critic. This count does not prove a wall-time speedup.

Recurrent replay stores observations once in the ring and only one latest next
observation per worker/agent. The one-step writer shares that frontier cache;
recurrent sampling never allocates or gathers a full next-observation batch.
Non-recurrent replay retains its full next-observation storage and sampling.

Reuse sampled raw observation prefixes through the actual segment length, keeping
dead/masked context. Read only up to n_steps additional observations per segment;
use the frontier cache when the needed observation lies past the latest written
transition. Short-segment padding must not be mistaken for real history.

Running normalization and its replay moment updates are disabled in this matched
frontend. Raw prefixes and tails feed the shared Drive implementation directly.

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

The earlier independent terminal-buffer revision requires its matching C binding.
No additional C rebuild is needed specifically for this Python network revision.
No simulation, dynamics, rewards, environment flags, seeds or data change here.

## Source basis and review limits

- Repository ppo-continue: Drive, models.LSTMWrapper and pufferl.PuffeRL.evaluate's explicit
  "Truncation bootstrap hack" using the preceding value.
- [Time Limits in Reinforcement Learning](https://proceedings.mlr.press/v80/pardo18a/pardo18a.pdf)
  motivates bootstrap at external truncation, but does not establish the proxy
  above as unbiased.
- [TD3 reference implementation](https://github.com/sfujim/TD3/blob/master/TD3.py)
  supplies the target-action smoothing/delayed-update reference; retain this
  project's existing distributional and recurrent adaptations.
- [PyTorch LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
  supports dense and packed sequences in one forward call.

- [POMDP Baselines Critic](https://github.com/twni2016/pomdp-baselines/blob/main/policies/models/recurrent_critic.py)
  supplies the independent Actor/Critic, shared Critic history and twin-head
  reference. Its extra action/reward inputs and shortcut branches are not copied.

This revision receives source/diff and syntax review only, at the user's request.
No unit tests, simulator runs, training, GPU benchmark or learning-equivalence
claim accompanies it. The new FastTD3 architecture requires new weights; no learning-equivalence or
throughput claim accompanies these source checks.
