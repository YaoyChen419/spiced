# SPiCED recurrent capacity and collection lifecycle

Reference: Emerge-Lab/spiced_self_play upstream/main at b930fd66.

The default Actor LSTM has 256 hidden units, as in SPiCED. Each independent
FastTD3 Q LSTM now also has 256 hidden units. The Actor encoder stays
512 -> 256; each Q observation encoder stays Linear(n_obs, 512) -> ReLU.
Q LSTM input width is 512 and recurrent width is 256. The Q action-conditioned
network therefore accepts 256 memory features plus the action, with unchanged
1024 -> 512 -> 256 -> 101 output widths. No Drive structured encoder is added.
Actor, Q1 and Q2 retain separate recurrent weights, unlike PPO's shared trunk.

As explicitly selected for parity with the original PPO approximation, the
collector does not clear memory at a 32-step replay/BPTT cut. A collection block
of 524288 received slots across 8192 agents is approximately 64 steps per agent;
asynchronous workers can contribute different numbers of steps. Collector memory
is cleared after the learner block. Training still starts every sampled 32-step
segment from zero h/c, without burn-in, stored state, or prefix reconstruction.
Thus collection and replay histories can differ, just as in the original PPO
collection/zero-state training approximation. This is intentional compatibility,
not proof that the approximation causes or fixes a learning plateau.

FastTD3's existing environment-boundary handling, target-Q memories and timeout
final-observation bootstrap are retained. Actual collection-window resets remain
recorded separately from environment terminals; 3-step rewards and discounts do
not change. UTD, replay capacity, normalization and FastTD3 losses are unchanged.

Old checkpoints with 512-wide Q LSTMs are incompatible with the new Q shapes;
start a fresh training run. The Actor checkpoint format is unchanged at defaults.

Validation includes a direct LSTMWrapper comparison with unequal input/hidden
widths, sequence/cell equality, separate Q memories, collection across replay
cuts, actual collection-window and timeout boundaries, and recurrent gradients.
These checks establish implementation behavior, not convergence parity with PPO.
