# Drive + Actor-only LSTM on FastTD3

Merged source: ftLSTM 3e5f508c. Configuration baseline: ft-drive 05220550.
Only the Actor is recurrent. Q1/Q2 and target Qs retain the existing independent
Drive encoders and full feedforward FastTD3 heads. No auxiliary model losses,
attention, burn-in or replayed hidden-state snapshots are introduced.

## Actual network order

```
Actor: raw objects -> Drive256/fusion512 -> Linear512/ReLU -> Linear256/ReLU
       -> LSTM256 -> Linear128/ReLU -> action3/tanh
Q1/Q2: raw objects -> Drive256/fusion512 -> concat(action3)
       -> 1024 -> 512 -> 256 -> 101 distribution logits
```

This preserves the ftLSTM Actor placement and width; it does not put an additional
LSTM directly after Drive and then retain a second complete Actor MLP. Collection
uses an LSTMCell sharing the sequence LSTM weights. Drive is applied frame by
frame before the original Actor observation MLP. Current, successor and final
Actor histories retain raw road categories even with MLP critics. Critic-only
running normalization remains separate from those raw Actor histories.

## Memory and replay semantics inherited from the source implementation

Collection memory is indexed by persistent agent IDs and is cleared after each
learning window. It continues through done/truncation/dead slots within that
window, as in the source SPiCED-style experiment. Each sampled training fragment
starts with zero h/c; sequence length remains 32, without burn-in. This is not
episode-reset memory or a guaranteed 32-step collector horizon. The remaining
collection/replay context mismatch is an inherited experiment choice, not repaired
by this encoder merge. Evaluation starts from zero and carries state for the rollout.

Episode-aware TD targets use real final observations at resets. A final-observation
branch reads the old Actor state without contaminating subsequent reset-scene
history. Q targets need the successor Actor history, not a recurrent Q history.
Invalid positions do not contribute to losses or priorities, but can remain in
recurrent context according to the source lifecycle. Learned features are recomputed
after updates; critic parameters are frozen during Actor optimization while the
action gradient remains intact.

PER retains ft-drive's summed valid TD-error priority, not a new R2D2 aggregation.
Uniform recurrent replay samples completed segments using alpha=0. Standard
nonrecurrent replay and the existing one-step PER restriction are preserved.
The source persistent critic-update counter controls Actor delay across blocks.

## Configuration and loading

Drive now defaults to rnn_name=Recurrent. Use --rnn-name None for the feedforward
control. Object/fusion widths stay 256/512; buffer64, batch32768, num_updates2,
policy_frequency2 and train_interval_agent_steps65536 are unchanged. Width128
remains an explicit CLI option, not another default change in this merge.

Start a new run. Recurrent/nonrecurrent and Drive width/layout mismatches are
rejected on training load. Evaluation reconstructs both recurrence and the Drive
encoder from checkpoint metadata. Checkpoints remain weight warm-starts, not exact
optimizer/replay/RNG/collector resumes.

The imported C-binding changes isolate replay final observations/terminal flags
from platform outputs and use independent RNG state for side-channel noise. They
do not change reward or motion rules. Rebuild the Drive binding after updating.

## Focused verification

```
python -m unittest tests.test_fast_td3_drive_lstm tests.test_fast_td3_drive_encoder tests.test_fast_td3_actor_only tests.test_fast_td3_recurrent tests.test_fast_td3_segment_memory tests.test_fast_td3_spiced_lifecycle tests.test_drive_final_observations tests.test_fast_td3_normalization -q
PYTHONPATH=. python scripts/smoke_fasttd3_recurrent.py --device cuda --async-workers --horizon 32 --full-size
```

Coverage includes encoder combinations, PER on/off and beta off, cell/sequence
agreement, encoder/LSTM gradients, policy reload and the real final-observation
side channel. Small real-environment CUDA BF16 smoke checks use batch64 and eight
agents, not the production batch. Production speed, memory and learning are unverified.
