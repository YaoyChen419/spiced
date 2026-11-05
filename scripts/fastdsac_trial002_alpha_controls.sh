#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Three fresh processes; no searcher or checkpoint loading. Stop on any failure.
for alpha in 0 0.6 0.85; do
python -m pufferlib.pufferl train puffer_drive \
  --agent fastdsac --fastdsac-network drive_lstm_shared \
  --fastdsac-dense-history --fastdsac-timeout-bootstrap ppo_proxy \
  --fastdsac-eval-mode stochastic --fastdsac-platform-rounding ceil \
  --fastdsac-config configs/fastdsac/shared_sweep_round2_base.json \
  --train.seed 42 --train.batch-size 524288 --train.rollout-horizon 32 \
  --train.train-interval-agent-steps 16384 --train.checkpoint-interval 500000 \
  --vec.num-workers 8 --vec.num-envs 8 --vec.batch-size 4 \
  --eval.eval-interval 500 --eval.render-human-replay-eval False --eval.render-self-play-eval False \
  --fastdsac-per.prioritized-replay True --fastdsac-per.per-eps 1e-6 \
  --fastdsac-per.per-alpha "$alpha" --fastdsac-per.per-beta0 0.4 \
  --fastdsac-per.per-beta-enabled True --fastdsac-per.per-sequence-length 32 \
  --swanlab --swanlab-project spiced_self_play \
  --swanlab-run-name "FastDSAC-trial002-alpha${alpha}-beta0.4-seed42" \
  --train.total-timesteps 200000000
done
