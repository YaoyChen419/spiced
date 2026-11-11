# Frozen BC anchor integration

This branch extends fastdsac-shared with an optional frozen continuous BC anchor.
Candidate experiment names are historical identifiers, not supported algorithm versions or defaults.

## Parameter entry

Use the existing `python -m pufferlib.pufferl train puffer_drive` entry point.
Pass native training parameters using `--fastdsac-config /path/to/experiment.json`
and/or existing native flags such as `--fastdsac.actor-learning-rate`.
Native CLI fields override JSON values. Explicit platform/native overlaps are rejected.

Enable regularization with `--fastdsac.anchor-path /path/to/continuous_bc.pt`
and `--fastdsac.anchor-lambda 0.075`. The coefficient defaults to zero.
Set the budget explicitly with `--train.total-timesteps 200000000`.
When using constant actor/critic learning rates, pass matching start and end rates.

The historical candidate configurations below are observations, not defaults.
All four used weight decay 0.131730523158611, PER alpha/beta0 0.4/0.4,
buffer depth 128, nominal Q UTD 4, gradient clipping 1, training seed 42,
and evaluation map seed 1. Actor/critic end rates equal their start rates.

| Historical run | Actor LR | Critic LR | Tau | Log std init | Final eval SP | Final eval HR | HR collision |
|---|---:|---:|---:|---:|---:|---:|---:|
| base006-tau trial-001 | 9.777162168810082e-5 | 0.002712125221249977 | 0.1240300366861746 | -2.117935711382161 | 0.955356 | 0.833667 | 0.148297 |
| base006-lr trial-003 | 9.102703266240237e-5 | 0.002098244363096211 | 0.1 | -2.117935711382161 | 0.964578 | 0.890244 | 0.095528 |
| base006-tau012403-logstd trial-004 | 9.777162168810082e-5 | 0.002712125221249977 | 0.1240300366861746 | -1.826132413254773 | 0.941043 | 0.887734 | 0.091476 |
| base006-tau012403-logstd trial-002 | 9.777162168810082e-5 | 0.002712125221249977 | 0.1240300366861746 | -1.783410493665942 | 0.951751 | 0.852459 | 0.127049 |

The first candidate rose earliest. LR trial-003 had the best final SP/HR among these candidates.
Log-std trial-004 had the lowest HR collision metric but rose later.
Each observation is from one 200M run.

## Semantics and validation scope

The loss adds lambda times KL(BC || Actor) on raw current replay observations,
summing the action dimensions and preserving replay weights and learning masks.
BC remains frozen. Shared memory remains critic-owned. Loading BC preserves the
CPU initialization RNG, restores checkpoint standard-deviation bounds, and records
the anchor hash and regularization in RL checkpoints.

Standard evaluation map selection uses seed 1. Policy RNG uses the training seed,
and environment reset uses seed 0. WOSAC retains its separate protocol.

CPU contract tests and a real-checkpoint CUDA/BF16/default-compile short update
passed. The GPU check used a smaller replay batch and does not establish full-batch
server throughput or learning quality. Continuous Gaussian KL on replay states is
the FastDSAC adaptation of the author's categorical on-policy PPO regularization.

BC inference now merges duplicate valid PER positions before forwarding, then
expands only Normal parameters back to the original draw order. Dense batches
use segment ID and within-segment position because their learning inverse is an
identity mapping. KL reduction still uses original draw weights and masks.
The optimization passed CPU output/loss/gradient parity checks and a real-anchor
CPU learner update. Its GPU throughput benefit remains unmeasured; different GEMM
batch sizes can produce normal floating-point rounding differences.

## Lambda-only search

`configs/fastdsac/anchor_lambda_sweep.json` searches `fastdsac.anchor_lambda`
with Protein and log-space coordinates, maximizing `eval/sp_score`.
The range is 1e-6 to 3e-3, centered on 1e-4. The first trial uses the center;
later suggestions depend on observed results. A finite trial count does not
guarantee boundary coverage. Zero is excluded from logarithms; the historical
no-anchor run supplies an external reference.

The author's PPO Drive configuration uses `env.lambda_value`, `log_normal`,
min 1e-4, mean 0.015, max 0.15. PPO sums categorical head KL on rollout states;
this branch sums diagonal Gaussian KL on replay states. Equal lambda values do
not imply equal regularization strength. The narrower, weaker range here is an
experimental response to the observed 0.075 and 0.0075 runs, not an author default.

Use the existing sweep entry point with explicit `--max-runs 4` and
`--train.total-timesteps 200000000`, the chosen native training parameters and
anchor path. Omit `--fastdsac.anchor-lambda` so the searcher owns that field.
Temperature adaptation remains unchanged. Final SP score is the search objective;
training progress, HR score and collision must still be reviewed alongside it.
The sweep tests simulate training to check configuration semantics only.

## Shared no-anchor joint search

The shared_joint_search.json space jointly varies Actor LR (7e-5 to 1.2e-4),
Critic LR (0.0017 to 0.0028), log_std_init (-2.5 to -1.7), and std_min (-6 to -4).
LR coordinates are logarithmic. Log-standard-deviation coordinates are linear.
Pass tau=0.1, weight_decay=0.1 and anchor_lambda=0 explicitly. This center differs
from historical LR003's weight decay 0.131730523158611.

With max-runs=20 and fastdsac-sweep-initial-samples=8, Protein evaluates the
configured center first, then eight Latin-hypercube samples spanning the full
normalized bounds, then eleven model suggestions. All observations go to the same
searcher. Without this opt-in flag, existing search behavior is preserved.
The objective is final eval/sp_score. Every trial is independent, with an explicit
200M agent-step budget and constant Actor/Critic rates (start/end tied).
Shared and temperature LR coupling follows the existing learner implementation.

### Final-objective Pareto search (opt-in)

Install `botorch==0.16.1` with its dependencies in the training environment.
Use `scripts/fastdsac_shared_pareto.sh` for the complete command. It selects
`shared_pareto_search.json`: Actor LR 1e-5 to 5e-4, Critic LR 3e-4 to 5e-3
(log coordinates), log_std_init -3.5 to -0.5, and std_min -8 to -4
(linear coordinates). The earlier narrow Protein space stays available.
Start with `GPU=2 bash scripts/fastdsac_shared_pareto.sh 8` (eight total attempts). Review results, then use the SAME directory and
`GPU=2 bash scripts/fastdsac_shared_pareto.sh 10` to append two Bayesian trials;
subsequent totals are 12, 14, etc. Each trial has a 200M agent-step budget.
Install dependencies first with
`python -m pip install -r configs/fastdsac/requirements-pareto.txt`.
The launcher fixes shared/dense, tau=weight_decay=0.1, anchor=0 and the
existing PER configuration; both HR and SP stochastic evaluation are enabled.

This route replaces Protein selection with BoTorch qLogEHVI. Start at the
center, then bootstrap from the seeded stratified pool until two trials have
completed. Every new suggestion after that uses all completed observations.
Thus a fresh uninterrupted eight-attempt sweep has two bootstrap observations
and six Bayesian suggestions. The initial-samples flag sizes the fallback pool,
not a mandatory fixed prelude. Pending suggestions retain their parameters on
resume; the scientific configuration identity is unchanged. Each trial
keeps its parameters fixed. Evaluations are added at the first vector boundary
crossing 25M, 50M, 75M and 200M agent steps. Requested and actual steps are logged.
The three maximization objectives are final SP, final HR, and negative final HR
collision rate (`eval/hr_mean_did_collide`), all at 200M. Early evaluations are
retained for inspection but do not enter the GP, Pareto frontier or trial acceptance.
Objectives are scaled separately, without a weighted sum. SP collision metrics
and evaluation coverage remain in the saved evaluation records.

The author standard protocol runs 90 steps with episode_length=130 and averages
only populated scene statistics. Partial coverage is recorded and warned about,
but does not reject the trial. Missing metrics, zero populated coverage, and
nonfinite objectives still fail. No training scores or zero collision rates are
substituted for missing evaluation data. Coverage counts refer to scene slots,
not unique map identities.
No numeric safety threshold or automatic early stopping is imposed.

`state.json` atomically stores completed observations and the next pending
suggestion; `pareto.json` contains all nondominated completed candidates.
Rerunning the same command reuses completed results and starts any interrupted
trial from scratch with the same parameters. The configuration must match;
only max-runs and directory spelling may change. Use one process per directory.
After a hard crash, remove `search.lock` only after confirming its process has
exited. This resumes the search, not a partial learner checkpoint.
Candidate advantages still require independent seed reruns before freezing the
RL baseline for BC tuning.

### Author standard evaluation and recovery

Use the original Evaluator directly: sim_steps=90, episode_length=130,
termination_mode=1, async_resets=False and the original per-step statistics reads.
The paper states that scenarios span 9 seconds / 90 steps and defines metrics
per controlled-agent episode, but does not specify extending this loop to 130.
Source basis: Emerge-Lab/spiced_self_play, evaluator.py at upstream b930fd66.
The full-episode override from e7857830 is withdrawn because it changes the
standard protocol. Full coverage at 130 steps does not establish fidelity to
the author's 90-step evaluation. Incomplete coverage at 90 remains a limitation
of that protocol; it is not silently redefined as failure score zero.

For a pending trial that completed 200M, use
`python -m pufferlib.fast_dsac.recover_pareto --search-dir
runs/shared-joint4-pareto --trial-dir experiments/<trial-directory>`.
It re-evaluates four saved checkpoints under the author protocol and stores
results under pareto_recovery/author_90_v1/. Results from full_episode_v1 or
previous unversioned recovery directories are not reused. Only after validating
all objectives is the pending observation committed to state.json.
Original logs remain unchanged and training is not repeated.


### Explicit manual early stop

Stop the running sweep gracefully with Ctrl+C and wait for its shell prompt.
Then run `python -m pufferlib.fast_dsac.skip_pareto --search-dir
runs/shared-joint4-pareto --trial-dir experiments/<interrupted-trial-directory>
--reason "manual budget decision"`. The command verifies the pending suggestion
against a saved evaluation request, requires an incomplete budget, backs up the
state and archives parameters, actual steps and partial evaluations. It refuses
to operate while the search lock exists. No completed result is overwritten.
Rerun the same sweep command to advance to the next trial number.

A manually stopped trial counts against the attempted-trial budget, but has no
fabricated 200M objectives and is excluded from the GP and Pareto frontier.
Partial evaluations remain available for manual analysis; the current optimizer
does not learn a censored final score from them. With trial 002 stopped, trial 003 supplies the second complete observation;
trial 004 and later use Bayesian suggestions. Bayesian selection needs at least
two completed trials. Stopped trials remain archived and excluded from fitting.


Coverage notices use ordinary logging, not warnings.warn(RuntimeWarning): the
pufferl CLI treats RuntimeWarning as an exception. Numerical warning policy is
unchanged. Recovery first reuses original eval_<vector-step>/result.json when
its protocol is author_90_v1 and its checkpoint path matches request.json;
otherwise it uses a matching recovery result or re-evaluates the checkpoint.
This permits accepting a completed trial after an outer sweep validation error
without repeating training or already-saved compatible evaluation work.


### Existing-environment acquisition initialization

Keep the server's installed dependencies. qLogEHVI still uses the complete
four-objective observation vectors and the same bounded optimize_acqf solver.
The application supplies 256 Sobol candidates and selects eight restart points
with BoTorch initialize_q_batch, then passes them as batch_initial_conditions.
This avoids gen_batch_initial_conditions' Tensor.split keyword call seen in the
server traceback, without patching installed libraries or reverting to random
parameter suggestions. Restart sampling is explicitly seeded.

Before resuming a long sweep, run in the original server environment:
`PYTHONPATH="$PWD" python -m pufferlib.fast_dsac.pareto_search
--check-suggestion runs/shared-joint4-pareto`.
This fits the real observations, optimizes an acquisition candidate and checks
bounds without writing state, consuming a trial, or starting training. It prints
installed Torch/BoTorch versions. Local validation used Torch2.6.0+cpu,
TensorDict0.7.2, BoTorch0.16.1 and actual trial001/003 four-dimensional records;
it does not substitute for this check on the original server environment.


To continue the completed eight-attempt search with final-only objectives, stop
all sweep processes, then run `python -m pufferlib.fast_dsac.pareto_search
--use-final-objectives runs/shared-joint4-pareto`. It backs up the original state,
checks each stored final score against its evaluation record and removes only
the early-SP coordinate. All seven complete observations, skipped trial002,
parameters and evaluation records remain. Then run --check-suggestion, and use
`GPU=2 bash scripts/fastdsac_shared_pareto.sh 10` to add trials009 and010.
The original parameter bounds, environment and author90 evaluation are unchanged.


### Trial010 anchor30 lambda-only search on AutoDL

Use scripts/fastdsac_trial010_lambda_search.sh from the active project venv.
GPU=0 bash scripts/fastdsac_trial010_lambda_search.sh 4 starts four serial
100M agent-step trials (actual100007936 with8192 agents). First lambdas are
1e-4 and1e-3, then each subsequent suggestion uses all completed observations.
Only anchor_lambda varies in1e-5..1e-2 logarithmically; the native base config
freezes trial010 rates, standard-deviation controls and all other native fields.
The default anchor is models/anchors/bc_delta_local_200maps_cqrea2y7_gaussian_best.pt;
ANCHOR_PATH may select its verified local path. The script verifies all50000
training map filenames and retains the200-map author90 stochastic evaluation.
Final three objectives are measured at100M. Early25M/50M/75M evals are diagnostic.
State uses runs/trial010-anchor30-lambda-100M, separate from the previous200M
search. Reuse the same script and directory with total6 to append two trials.
Never mix100M observations or the current partial lambda0.05 run into the200M
RL-parameter search. Recovery and manual skip infer the budget from state identity.
Existing200M searches retain their exact original milestone schedule.
