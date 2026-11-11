#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${GPU:?Set GPU to an available GPU index}"
export SWANLAB_MODE=cloud
anchor="${ANCHOR_PATH:-$PWD/models/anchors/bc_delta_local_200maps_cqrea2y7_gaussian_best.pt}"
test -f "$anchor" || { echo "Missing anchor: $anchor"; exit 1; }
python - <<'PY'
from pathlib import Path
import torch
from botorch.models import SingleTaskGP
from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.optim.initializers import initialize_q_batch
if not torch.cuda.is_available():
    raise SystemExit('CUDA is unavailable in the active Python environment')
root=Path('resources/drive/binaries/training')
missing=[f'map_{i:03d}.bin' for i in range(50000) if not (root/f'map_{i:03d}.bin').is_file()]
if missing:raise SystemExit(f'Missing {len(missing)} training maps, examples: {missing[:10]}')
print('CUDA, search imports and 50k map filenames checked.')
PY
python -m pufferlib.pufferl sweep puffer_drive \
  --agent fastdsac --fastdsac-network drive_lstm_shared \
  --fastdsac-dense-history --fastdsac-timeout-bootstrap ppo_proxy \
  --fastdsac-eval-mode stochastic --fastdsac-platform-rounding ceil \
  --fastdsac-config configs/fastdsac/trial010_lambda_base.json \
  --fastdsac-experiments-config configs/fastdsac/trial010_lambda_search.json \
  --fastdsac.anchor-path "$anchor" \
  --fastdsac-pareto-dir "${SEARCH_DIR:-runs/trial010-anchor30-lambda-100M}" \
  --fastdsac-sweep-initial-samples 3 --max-runs "${1:-4}" \
  --train.seed 42 --train.total-timesteps 100000000 \
  --train.batch-size 524288 --train.rollout-horizon 32 \
  --train.train-interval-agent-steps 16384 --train.checkpoint-interval 500000 \
  --vec.num-workers 8 --vec.num-envs 8 --vec.batch-size 4 \
  --env.map-dir resources/drive/binaries/training --env.num-maps 50000 \
  --eval.map-dir resources/drive/binaries/training --eval.num-eval-maps 200 \
  --eval.eval-interval 0 --eval.human-replay-eval True --eval.self-play-eval True \
  --eval.render-human-replay-eval False --eval.render-self-play-eval False \
  --fastdsac-per.prioritized-replay True --fastdsac-per.per-alpha 0.4 \
  --fastdsac-per.per-beta0 0.4 --fastdsac-per.per-beta-enabled True \
  --fastdsac-per.per-eps 1e-6 --fastdsac-per.per-sequence-length 32 \
  --swanlab --swanlab-project spiced_self_play \
  --swanlab-run-name FastDSAC-trial010-anchor30-lambda-search-100M-seed42
