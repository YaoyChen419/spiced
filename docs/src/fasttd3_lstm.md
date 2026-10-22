# Shared Drive + LSTM on FastTD3

Updated 2026-10-22. Drive defaults to shared_drive_memory=True and Recurrent.
The shared representation is trained by the two Q losses only. There are no
auxiliary model losses, attention, burn-in or replayed hidden-state snapshots.

## Network and gradient ownership

```
raw ego/partner/road objects -> shared Drive64/fusion256 -> shared LSTM256
  -> Actor: 256 -> 512 -> 256 -> 128 -> action3/tanh
  -> Q1: concat(memory256, action3) -> 1024 -> 512 -> 256 -> 101 logits
  -> Q2: concat(memory256, action3) -> 1024 -> 512 -> 256 -> 101 logits
```

The original PPO also shares Drive/LSTM before its action and V heads.
The object64/fusion256/LSTM256 dimensions now match its released training
configuration. The PPO policy/rnn configuration explicitly uses those widths;
the FastTD3 critic-only backbone gradients and padding correction are retained. FastTD3
retains two independent distributional Q heads and its full native hidden widths;
only the observation/history backbone is shared. LSTM256 follows SPiCED, not a
claim that 256 is a lossless history representation or an optimal FastTD3 width.

The online Actor and Critic reference the exact same encoder and memory modules.
The critic optimizer owns the backbone and both Q heads exactly once. The Actor
optimizer owns only its 512/256/128 policy head. Actor optimization recomputes one
current history after the critic step, detaches it, and passes it to both policy
and frozen Q heads. The action-to-Q gradient remains intact. No learned features
are cached across optimizer steps.

The target critic has a separate shared Drive/LSTM and two target Q heads. As in
RSAC-Share, its reconstructed successor history supplies both the live policy
head (with FastTD3 target-action noise) and target Q heads. FastTD3 still has no
target policy head. This differs from the old Actor-only control, which used the
online Actor history and feedforward target Qs. All target backbone/Q parameters
follow the existing Polyak update, once per critic update.

At the configured dimensions: Drive 64,512 parameters; LSTM 526,336;
policy head 296,195; each Q head 948,325. Unique online total: 2,783,693,
excluding target networks. Do not sum Actor and Critic totals without deduplicating
the shared modules. Lower parameter count does not predict SPS or learning gains.

## Memory/replay semantics retained from ftLSTM 3e5f508c

Collection state is indexed by persistent agent IDs, continues through
termination/truncation/dead slots within a learning window, and is cleared after
that window. Sampled fragments start at zero h/c, length32, without burn-in.
Evaluation starts at zero and carries state for the rollout. This preserves the
existing lifecycle rather than introducing episode-reset memory. Collection and
replay context can still differ; shared representation does not fix that issue.
Only observation history is used, as in the supplied PPO; previous action/reward
inputs have not been added.

Successor histories retain real final observations at TD boundaries. Final-state
branches read old history without contaminating following reset-scene context.
Both target Qs now use that history. Invalid positions remain excluded from
loss/priority, but can remain in history under the existing lifecycle.

Replay/PER, summed valid TD-error priority, importance correction, one-step TD,
reward/noise rules, delayed policy updates and simulator sources are unchanged.
Uniform recurrent replay still uses segments with alpha=0.

## Configuration and loading

- Default: shared_drive_memory=True, rnn_name=Recurrent, Drive64/fusion256.
- --train.shared-drive-memory False: retain the old Actor-only recurrent control.
- --rnn-name None: retain independent feedforward Drive encoders; sharing is inactive.
- Shared mode requires both encoders to be Drive and their widths to match.

Buffer64, batch32768, num_updates2, policy_frequency2 and collection interval65536
are retained. The shared model requires a fresh run. Training rejects old
Actor-only/shared architecture mismatches. Evaluation reconstructs the saved
architecture and widths, including older nonshared policies. Checkpoints remain
weight warm-starts, not exact optimizer/replay/RNG/collector resumes.

## Evidence and verification

The sharing/critic-only gradients and target-history choice follow
[RSAC-Share, section6.3](https://arxiv.org/html/2110.12628#S6.SS3) and its
[official implementation](https://github.com/zhihanyang2022/off-policy-continuous-control/blob/pub/offpcc/algorithms_recurrent/recurrent_sac_sharing.py).
The independent policy and Q widths follow
[FastTD3](https://arxiv.org/html/2505.22642v1#S2.SS1).
This is a shared recurrent adaptation of FastTD3, not an unchanged native baseline
or a claim that the SAC sharing results transfer automatically.

```
python -m unittest tests.test_fast_td3_shared_memory tests.test_fast_td3_drive_lstm tests.test_fast_td3_drive_encoder tests.test_fast_td3_actor_only tests.test_fast_td3_recurrent tests.test_fast_td3_segment_memory tests.test_fast_td3_spiced_lifecycle tests.test_drive_final_observations tests.test_fast_td3_normalization -q
PYTHONPATH=. python scripts/smoke_fasttd3_recurrent.py --device cuda --async-workers --horizon 32 --full-size --compile
```

Tests cover actual uniform/PER updates, beta on/off, shared optimizer ownership,
critic-only backbone learning, action gradients, history-sensitive Q values,
target EMA, cell/sequence agreement and saved-policy reload. Real-environment
CUDA BF16 smoke uses batch64/eight agents. Production batch32768 speed/memory and
multi-seed learning remain unverified.
