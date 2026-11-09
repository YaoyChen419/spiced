#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${GPU:?Set GPU to an available GPU index}"
export SWANLAB_MODE=cloud
python -m pufferlib.pufferl sweep puffer_drive \
  --agent fastdsac --fastdsac-network drive_lstm_shared \
  --fastdsac-dense-history --fastdsac-timeout-bootstrap ppo_proxy \
  --fastdsac-eval-mode stochastic --fastdsac-platform-rounding ceil \
  --fastdsac-config configs/fastdsac/shared_sweep_base.json \
  --fastdsac-experiments-config configs/fastdsac/shared_pareto_search.json \
  --fastdsac.tau 0.1 --fastdsac.weight-decay 0.1 --fastdsac.anchor-lambda 0 \
  --fastdsac-pareto-dir "${SEARCH_DIR:-runs/shared-joint4-pareto}" \
  --fastdsac-sweep-initial-samples 7 --max-runs "${1:-8}" \
  --train.seed 42 --train.total-timesteps 200000000 \
  --train.batch-size 524288 --train.rollout-horizon 32 \
  --train.train-interval-agent-steps 16384 --train.checkpoint-interval 500000 \
  --vec.num-workers 8 --vec.num-envs 8 --vec.batch-size 4 \
  --eval.eval-interval 0 \
  --eval.human-replay-eval True --eval.self-play-eval True \
  --eval.render-human-replay-eval False --eval.render-self-play-eval False \
  --fastdsac-per.prioritized-replay True --fastdsac-per.per-alpha 0.4 \
  --fastdsac-per.per-beta0 0.4 --fastdsac-per.per-beta-enabled True \
  --fastdsac-per.per-eps 1e-6 --fastdsac-per.per-sequence-length 32 \
  --swanlab --swanlab-project spiced_self_play \
  --swanlab-run-name FastDSAC-shared-wide-pareto-wd0.1-tau0.1-200M-seed42
