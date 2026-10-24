# Drive/LSTM network comparison based on 6ba3927b

## Scope

Base commit: 6ba3927b876a21565ac35a2797480e5eb5371154.
This branch changes the network frontend and Q heads only, together with the
required raw-input configuration and checkpoint loading metadata. Follow-up
cleanup uses SPiCED-aligned FP32 and removes redundant actor passes and inactive setup.
Replay, one-step targets, collector memory resets, update timing, PER, target
updates and timeout final-observation bootstrapping retain the base code.
No later ftLSTM replay, packed-history or collection-window changes are imported.

## Networks

Actor: raw observation -> supplied DriveEncoder (object width 64, output 256)
-> LSTM(256,256) -> Linear(256,3) -> Tanh.
Critic: independent DriveEncoder -> independent LSTM(256,256), shared by Q1/Q2.
Each independent Q head receives [history256, current action3] and applies
Linear(259,256) -> ReLU -> Linear(256,256) -> ReLU -> Linear(256,101).
The target critic is a full copy including its own encoder and LSTM.
No target actor, previous action/reward inputs, or raw-state shortcut is added.
Drive is extracted once and reused by the PPO Drive policy and recurrent TD3.
Running observation normalization is disabled to preserve road category inputs.
LayerNorm inside the supplied DriveEncoder is retained.
Old recurrent checkpoints are incompatible; start a fresh run.

## Baseline static audit

Each collection batch invokes one LSTMCell for the batched actor observations.
Each replay network pass invokes one nn.LSTM for the entire batch of sequences:
there is no Python loop over the 32 time positions.
Base critic update: actor successor 1 + target Q histories 2 + online Q histories 2 = 5.
Base actor update: actor current 1 + online Q histories 2 = 3.
Default two critic updates and one actor update therefore use 13 sequence calls.
This branch shares each pair of Q histories: 3 per critic update, 2 per actor
update, or 8 before actor-pass reuse. Reusing the actor prefix/successor pass reduces
this to 7 per default two-update block. Counts exclude backward kernels.
Actor current/successor outputs share one history pass. The target actions are
detached; current actions retain their graph across the critic optimizer step.

The one-step successor tensor [o0, next(o0), ..., next(oT-1)] and shifted output
are aligned inside a contiguous fragment. Stored final observations supply timeout
bootstrapping. True terminals have zero bootstrap. Segment padding is masked out.
The baseline explicitly rejects num_steps != 1 for recurrent/segment replay.

## Comparison with the supplied PPO baseline

The ppo-continue collector clears h/c at the start of each evaluate() collection
window, then carries cell state across 32-step storage fragments. Its training
passes lstm_h=None/lstm_c=None to LSTMWrapper for sampled segments.
Thus continuous collection plus zero-initialized training fragments is also a
PPO baseline approximation, not by itself a FastTD3 integration defect. No burn-in
or state reconstruction is added just to eliminate this shared approximation.

The precise reset schedule is not identical: this selected TD3 base resets on
episode termination, timeout and invalid observations, while the PPO wrapper does
not reset its cell from the done flag inside the collection window. This branch
preserves the selected base's reset schedule; it does not claim exact collector
lifecycle alignment. Both use the same observation encoder operations, shared
LSTM/LSTMCell parameters and zero-state fused sequence-training functionality.

The previous documentation's 32-step collector reset and extra tail-cell claims
did not match the actual baseline code and have been removed.

Full next-observation storage/gather is retained to reconstruct the exact one-step
T+1 history including saved final observations. Repeated actor history passes and
the unused symmetric critic normalizer have been removed. Constant-LR schedulers
and Identity normalization compilation are skipped.
No runtime speed or convergence claim follows from this static review.

## Review limits

CUDA FP32 checks used two four-step sequences and actual model, replay, update
and checkpoint loader code. Cell/sequence max error was 1.49e-7; actor reuse max
error was 1.12e-8; checkpoint output error was zero. Predicted parameter counts
(Actor 591619, Critic 907466), output shapes and seven LSTM calls matched.
Actual fixed-shape torch.compile critic/actor updates completed with finite losses.
No simulator run, training benchmark or learning-performance claim.

Precision follows SPiCED PPO: FP32 operations (amp=False), matmul high, and
no additional cuDNN TF32 override in training or checkpoint evaluation. Unused JAX/XLA imports/settings have been removed.
Target deepcopy is followed by one LSTM flatten_parameters() to avoid per-pass
cuDNN weight compaction. Dynamic-shape backward compilation failed in local
PyTorch 2.13; fixed sequence/batch shapes compile correctly with dynamic=False.

The tiny strict-FP32 results above predate precision alignment; they are not
measurements of the restored high/TF32-eligible runtime. No extra model-capacity,
input, normalization, or LSTM stabilizer changes accompany precision alignment.
