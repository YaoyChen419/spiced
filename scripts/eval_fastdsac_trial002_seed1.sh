#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
checkpoint="${1:-experiments/puffer_drive_fastdsac_drive_lstm_shared_5inx1anx_a6f1baee/step_000000024415.pt}"
if [[ ! -f "$checkpoint" ]]; then
  printf 'Checkpoint not found: %s\n' "$checkpoint" >&2
  exit 1
fi
exec python -m pufferlib.pufferl eval puffer_drive \
  --agent fastdsac --fastdsac-network drive_lstm_shared \
  --fastdsac-eval-mode stochastic --fastdsac-timeout-bootstrap ppo_proxy \
  --load-model-path "$checkpoint" \
  --eval.backend PufferEnv --eval.num-eval-maps 200 --eval.num-eval-agents 512 \
  --eval.self-play-eval True --eval.human-replay-eval True \
  --eval.render-human-replay-eval False --eval.render-self-play-eval False \
  --eval.wosac-realism-eval False
