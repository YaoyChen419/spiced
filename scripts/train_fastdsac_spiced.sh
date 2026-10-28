#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

# Explicit experiment overrides; native BaseArgs defaults are preserved.
exec "${PYTHON:-python}" -m pufferlib.pufferl train puffer_drive \
  --agent fastdsac \
  --fastdsac-network drive_lstm \
  --fastdsac-config configs/fastdsac/spiced_native.json \
  --fastdsac-per-config configs/fastdsac/spiced_per.json \
  --fastdsac-platform-rounding ceil \
  --train.seed 42 \
  --train.total-timesteps 20000000000 \
  --train.batch-size 524288 \
  --train.rollout-horizon 32 \
  --policy.input-size 64 \
  --policy.hidden-size 256 \
  --rnn.input-size 256 \
  --rnn.hidden-size 256 \
  --train.checkpoint-interval 500 \
  --eval.eval-interval 500 \
  --env.lambda-value 0.0 \
  --env.fix-lambdas True \
  --wandb \
  "$@"
