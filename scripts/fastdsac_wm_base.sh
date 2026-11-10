#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${GPU:?Set GPU to an available GPU index}"

# Unmodified shared FastDSAC baseline. No world model is constructed or used.
python -m pufferlib.pufferl train puffer_drive \
  --agent fastdsac --fastdsac-network drive_lstm_shared \
  --fastdsac-config configs/fastdsac/trial010.json \
  --fastdsac-dense-history --fastdsac-timeout-bootstrap ppo_proxy \
  --fastdsac-platform-keys train.seed train.total_timesteps \
  --fastdsac-platform-rounding ceil \
  --train.device cuda:0 --train.seed 42 --train.total-timesteps 200000000 \
  --train.batch-size 524288 --train.rollout-horizon 32 \
  --train.train-interval-agent-steps 16384 \
  --vec.num-workers 8 --vec.num-envs 8 --vec.batch-size 4 \
  --env.num-agents 1024 --env.num-maps 50000 \
  --env.reg-mode None --env.lambda-value 0 --env.fix-lambdas True \
  --eval.render-human-replay-eval False --eval.render-self-play-eval False \
  --eval.wosac-realism-eval False \
  --fastdsac-per.prioritized-replay True --fastdsac-per.per-alpha 0.4 \
  --fastdsac-per.per-beta0 0.4 --fastdsac-per.per-beta-enabled True \
  --fastdsac-per.per-eps 1e-6 --fastdsac-per.per-sequence-length 32 \
  --swanlab --swanlab-project spiced_self_play \
  --swanlab-run-name FastDSAC-WM-base-trial010-200M-seed42 "$@"
