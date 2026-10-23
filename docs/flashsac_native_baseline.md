# FlashSAC native-network baseline

`--network native` is the default and requires `--per False` (also its default).
It uses the pinned upstream `FlashSACAgent` constructor, Actor, DoubleCritic,
temperature, optimizers, schedulers, normalization, AMP and `update()`.
Raw SPiCED observations enter the native networks directly. Drive encoder/LSTM
and recurrent-history replay are absent. This is a separate architecture baseline,
not a PPO comparison with shared Drive/LSTM components.

The adapter pairs async transitions by global agent ID, filters removed-agent
rows until episode boundaries, and calls the original n-step aggregation before
inserting records into the original uniform ring. The original loss, targets,
sampling batch, update ordering, and exploration routine are unchanged.
Native uniform replay has no priority index or importance weights.

Use the existing command with `--network native --per False`; remove the old
`--rnn-name Recurrent` and PER tuning options. `--updates-per-receive 8`, buffer
capacity, recipe, seed, compile mode and platform evaluation options remain explicit.
Fresh training is required: Drive/LSTM checkpoints are rejected across architectures.
Native checkpoints support training restore and stateless platform evaluation.

The old experiment remains available through `--network drive-lstm`; its PER
default stays enabled. Old checkpoints without a network field mean `drive-lstm`.

`remaining` estimates the full configured interaction budget using recent SPS;
use increasing `agent_steps`/`flashsac/network_updates` and successful parameter
changes to verify execution. A source review or short smoke test cannot establish
long-run learning quality or rule out all environment-specific compatibility issues.

## Semantic and interface review boundary

The delivered change is reviewed statically at the user's request; no passing
runtime-compatibility claim is made. The vendored algorithm, simulator sources,
transition transport, environment defaults and reward/action definitions are untouched.
The native learner delegates construction and updates directly to the pinned Agent;
counter bookkeeping adds no gradients or parameter updates. Its replay adapter calls
the original n-step routine and uniform sampler. Setting the storage ring to one-step
insertion prevents aggregating already-computed three-step returns a second time;
the Agent's TD-target configuration retains the original n_step value.

Training, snapshot evaluation and WOSAC select the same saved architecture. Native
actors accept raw observations and ignore recurrent state. Checkpoint loading rejects
architecture mismatches explicitly. The existing collection adapter still defines one
vector recv as one interaction; update-rate overrides and actual receive width are
recorded in the resolved native configuration. Async noise caching uses global IDs and
the existing shared native repeat-counter boundary; it is not a synchronous simulator
benchmark equivalence claim.
