# Actor-only LSTM control on the ft-per critic

Selected experiment A: keep the current recurrent Actor and restore both online
Q networks and target Q networks to the native ft-per Critic class. No recurrent
features replace the critic observation input, and no extra Q memory branch is added.

Default Actor: observation -> 512 -> 256 -> LSTM256 -> 128 -> 3 -> Tanh.
Each default Q: concat(observation1125, action3) -> 1024 -> 512 -> 256 -> 101.
The Q class, parameter layout and distributional projection are exactly those in
fast_td3.py, which is unchanged from ft-per. Online and target Q receive the current
and n-step successor observations directly. Only target actions need Actor history.

Memory follows original SPiCED main: clear collection h/c at each learning
window, approximately 64 collected steps per agent at the default interval, but
carry it through terminal, truncation and dead slots within that window. Train
each 32-step sequence from zero, without burn-in. Episode boundaries do not cut
the sequence; invalid positions retain their observations as context but do not
contribute loss or priority. Entirely invalid segments are not sampled. Window
ends still close replay segments and clear collector memory.

TD returns remain episode-aware: terminal/timeout/invalid slots stop accumulation.
After auto-reset, history uses the actual next episode observation, while a TD
bootstrap at the boundary evaluates the saved final observation on a separate
branch from the old h/c. That branch never contaminates subsequent history.
Standard evaluation starts each rollout from zero and carries memory throughout
it, without per-done or 64-step resets, matching original main's evaluator.

The collection interval remains an aggregate agent-slot threshold, not an exact
per-agent horizon. Worker imbalance and ring segment invalidation can reduce
replay coverage. Buffer capacity is now 96 per agent (previously 64), while the
collection interval remains 524288, sequence length 32 and num_updates 64. This
adds replay headroom and retains more old samples; it does not extend collector
memory, reconstruct lost context, or guarantee complete window retention.
Sampling policy is unchanged. Explicit CLI buffer-size overrides this default.
Original PPO and FastTD3 still differ in replay layout, masks/TD targets and
optimization; this alignment does not make the algorithms identical.

Learning rates, batch size, PER alpha/beta, n-step return rules, normalization,
target update and environment/reward behavior are unchanged. Actor delay now uses
a persistent Critic-update counter across learning blocks. Default 64/2 still
updates the Actor 32 times per block; frequency=1 and odd/small update blocks now
follow the requested ratio. Counters are logged. Checkpoint changes are deferred;
loading remains a warm-start rather than an exact training-state resume. Compare at the same UTD
and complete namespace; this control does not establish that recurrent Q caused
the earlier plateau until real training outcomes are available.

Start a fresh run: old recurrent-Q checkpoints are incompatible and are rejected.
Actor checkpoint loading for evaluation is unaffected. RecurrentCritic remains in
the source for historical/reference tests but is not selected by this trainer.

Validation: 22 local unit tests pass (12 in committed/new focused test files and
10 in pre-existing untracked local test files). New tests independently reconstruct
successor Actor actions across episode, invalid-slot, collection-window and ring
boundaries for 1/3/8-step targets with uniform and prioritized sampling. They also
check that the production Actor counter persists across learning blocks.

Full-width CUDA+compile asynchronous Drive smoke checks at scaled batch64,
sequence32, 3-step, num_updates64 and mean 64-step collection windows passed:
frequency2 performed 128 Critic / 64 Actor updates; frequency1 performed 128 / 128.
Selected Q and Actor-LSTM weights changed with finite nonzero gradients on every
update; collection memory was observed to continue through done. These are small
sanity-map checks, not production-batch, WOSAC or convergence evidence.
