#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/fastdsac_wm_base.sh \
  --fastdsac-decision-config configs/fastdsac/wm_decision.json \
  --fastdsac-eval-control both \
  --fastdsac.eval-interval 3052 \
  --swanlab-run-name FastDSAC-WM-v2-trial010-200M-seed42 "$@"
