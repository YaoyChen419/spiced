# Recurrent FastTD3 with SPiCED components

Base: `6ba3927b876a21565ac35a2797480e5eb5371154`.
Branch: `codex/ftlstm-shared-q256` (ablation from `191138a5`).

## Component contract

Drive object widths 64, fused output 256; observation-only LSTM(256,256).
The supplied PPO encoder operations and effective gain-1 initialization are reused.
Cell collection and fused sequence training share the same Parameter objects.
Training fragments start from zero, as in the PPO LSTMWrapper.
FP32 follows PPO: matmul high, no extra cuDNN TF32 override, benchmark enabled.
Running observation normalization is off; the encoder's LayerNorm is retained.

Collection clears all h/c after completed 32-step BPTT rows reach the PPO
524288-observation collection batch, independently of
TD3 learning starts, updates and learning interval. Episode flags do not clear h/c.
Evaluation starts at zero and carries memory, as does PPO evaluation.
Like PPO's full_rows counter, only completed rows advance the window count;
unfinished worker rows are discarded at the next window start. Context includes
masked/dead observations. Raw recv counting is not used as a substitute.
Late asynchronous workers' outstanding actions still belong to the old window:
their replay boundary is marked after that transition arrives, before their next
zero-state action. There are no epoch tags or episode-specific memory heuristics.

## Necessary off-policy interfaces

Replay preserves observations across episode flags, including masked context.
Losses/priorities use validity masks; fragments without learning data are omitted.
Windows close partial fragments; they do not terminate the TD reward return.
Only one-step TD is supported on this branch; n-step options are rejected.
Inside a fragment, successors use its current-observation prefix plus one tail.
Timeouts use the previously accepted PPO preceding-state bootstrap approximation.
Real terminals have zero bootstrap; memory-window tails start from zero h/c.
PackedSequence handles window tails and partial fragments in one nn.LSTM call;
packing is prepared once per sample and shared by the networks. The PyTorch
primitive changes sequence layout, not the LSTM recurrence or initialization.
Current short fragments are packed too, avoiding padded encoder/LSTM work.
Actor current and successor actions share a forward pass; targets are detached.
Critic features are recomputed after the critic optimizer step for the actor loss.

RNN replay stores one observation ring and one latest successor per agent, not a
second full next-observation ring. Existing sampled prefixes are reused; only
the tail is read separately. No final-observation capture is needed for the proxy.
A read-only C side channel preserves true terminals before automatic resets.
The core C change only adds/clears/fills that optional output; RNG, observations,
physics, rewards and reset logic are unchanged. PPO leaves the side channel off.
The binding exposes DRIVE_FINAL_TERMINALS_INTERFACE and rejects old binaries.
Rebuild the Drive extension before deployment. No simulator run was performed.

## Network revisions

Step 2 directly reuses native DistributionalQNetwork heads, with H=256:
259 -> 256 -> 128 -> 64 -> 101. This removes the duplicate custom head class.
Each head has 114277 parameters. Q1/Q2 share one Drive256/LSTM256;
the two distributional heads remain independent. Critic total is 819402,
versus 1410250 for the independent-trunk reference at 191138a5.
Actor owns its separate Drive256/LSTM256. Target Critic owns a separate copy
of the shared trunk and both heads. Both Q losses train the shared trunk;
optimizer and Polyak iteration visit each shared Parameter once.
Default two-critic-update/one-actor-update block has 7 LSTM sequence calls:
2 Actor, 3 online Critic, 2 target Critic. Features are shared within a
forward, never cached across a critic optimizer step.
Replay, memory lifecycle, support, update schedule and defaults match 191138a5.
AMP remains off by default. Enable BF16 with --train.amp True (amp_dtype=bf16
is already the default). Parameters/replay and explicit FP32 numerical paths
remain FP32. Changing both sharing and precision is a throughput experiment,
not a single-factor learning comparison. Start a fresh training run.
Actor: Drive256 -> LSTM256 -> Linear(256,3) -> Tanh.
Checkpoints from older component contracts are rejected; start a fresh run.
No extra previous action/reward inputs, raw-state shortcuts, burn-in, auxiliary
losses, normalization layers or context-specific learning rates are introduced.

## Minimal checks

Two four-step CUDA sequences: actual network, update functions, replay and save/
evaluation loader. Shapes, finite gradients, probability sums and call counts pass.
CPU short-fragment/window/proxy reference: maximum error 0.
Actual asynchronous marking and initial-worker/true-terminal/timeout adapter checks pass.
The optional C interface builds and imports. These checks do not establish learning
performance, formal SPS or full simulator integration.

## References

- SPiCED `ppo-continue`: models.py::LSTMWrapper, pufferl.py::evaluate/train/eval.
- FastTD3 native Q heads/targets/optimizer: https://github.com/younggyoseo/FastTD3
- PyTorch packing: https://docs.pytorch.org/docs/2.9/generated/torch.nn.utils.rnn.pack_padded_sequence.html
- ICML 2022 recurrent off-policy architecture: https://arxiv.org/html/2110.05038

## Step 4: task support range

The only tuned defaults in this step are v_min/v_max: -100/+100, with 101 atoms
(bin width 2). Rewards remain clipped to [-1,1], gamma remains .99, so the infinite
discounted absolute-return bound is 100. The finite 110-step bound (~66.90) is not
used as a hard support limit because timeouts still bootstrap.
Training resume rejects mismatched support/atom counts, head width, memory window
or architecture metadata; an old q_support buffer must not overwrite a new range.
No UTD, learning rate, replay capacity, reward or environment adjustment is made.

## Final compute/interface review

Recurrent return length remains exactly one; no unused n-step replay machinery is
added. Each sampled fragment can end at a memory boundary but cannot contain one,
so history preparation reads one reset marker per fragment (not T+1 markers).
Only three metadata columns cross to the host per fragment for packing.
PyTorch default auto-dynamic compilation handles changing packed token counts;
globally forcing every feature dimension dynamic is avoided. C51 projection,
clipped double-Q selection, delayed actor schedule and Polyak rule remain native.
No unused JAX imports, extra normalization, dead schedulers or full next-observation
ring remain on this recurrent path. Invalid observations needed for later history
are context, not loss samples. This ablation shares the twin encoder/LSTM
while retaining independent Q heads. Old component/shape/support checkpoints are rejected explicitly.

## Native sample-based UTD

Use U * B / N, not U alone. Native B=32768 and policy delay=2.
HumanoidBench 2*32768/128=512 (Actor256); Playground 2*32768/1024=64
(Actor32); IsaacLab 2*32768/4096=16 (Actor8); Isaac locomotion
4*32768/4096=32 (Actor16); Go1 8*32768/1024=256 (Actor128).
This branch retains 2*32768/65536=1 (Actor0.5), ignoring validity masks in this
nominal convention. CLI interval16384 would give 4/2; it is not changed here.
Reference: https://github.com/younggyoseo/FastTD3/blob/main/fast_td3/hyperparams.py
The final two packed layouts and critic-only compiled iteration passed on tiny
CUDA inputs. No simulator, throughput or learning benchmark was run.

## Equivalent overhead cleanup

The async adapter retains each returning worker's owning observation/action views
until that iteration writes replay directly. It no longer copies them through a
second full-batch staging buffer. Initial worker observations still have no
transition; validity, terminal/timeout flags, delayed boundaries and PER are unchanged.
Twin target Qs reuse the parameter-free C51 bin indices and interpolation weights.
Each Q keeps its own distribution, with the same two index_add_ operations, endpoint
handling and projection dtype. Row offsets are integer [batch,1] broadcasts.
No trainable feature is cached across optimizer steps. Networks, replay sampling,
precision defaults, losses, optimizer/Polyak order and all training defaults stay
unchanged. Q512 remains a CLI-only capacity experiment. Formal SPS is not measured.
