#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Historical LR sweep trial-003, varying only constant Critic LR.
# Existing shared/temperature LR coupling is preserved.
if (( $# == 0 )); then
    set -- 0.0024 0.0027 0.0030
fi

for critic_lr in "$@"; do
    python -m pufferlib.pufferl train puffer_drive \
      --agent fastdsac --fastdsac-network drive_lstm_shared \
      --fastdsac-dense-history --fastdsac-timeout-bootstrap ppo_proxy \
      --fastdsac-eval-mode stochastic --fastdsac-platform-rounding ceil \
      --fastdsac-config configs/fastdsac/shared_sweep_base.json \
      --fastdsac.actor-learning-rate 0.00009102703266240237 \
      --fastdsac.actor-learning-rate-end 0.00009102703266240237 \
      --fastdsac.critic-learning-rate "$critic_lr" \
      --fastdsac.critic-learning-rate-end "$critic_lr" \
      --fastdsac.tau 0.1 \
      --fastdsac.log-std-init -2.117935711382161 \
      --fastdsac.weight-decay 0.131730523158611 \
      --fastdsac.anchor-lambda 0 \
      --train.seed 42 --train.total-timesteps 200000000 \
      --train.batch-size 524288 --train.rollout-horizon 32 \
      --train.train-interval-agent-steps 16384 --train.checkpoint-interval 500000 \
      --vec.num-workers 8 --vec.num-envs 8 --vec.batch-size 4 \
      --eval.eval-interval 500 \
      --eval.render-human-replay-eval False --eval.render-self-play-eval False \
      --fastdsac-per.prioritized-replay True \
      --fastdsac-per.per-alpha 0.4 --fastdsac-per.per-beta0 0.4 \
      --fastdsac-per.per-beta-enabled True --fastdsac-per.per-eps 1e-6 \
      --fastdsac-per.per-sequence-length 32 \
      --swanlab --swanlab-project spiced_self_play \
      --swanlab-run-name "FastDSAC-lr003-criticLR${critic_lr}-noanchor-200M-seed42"
done
