#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
base=A
coefficient=0.075
steps=200000000
anchor=""
name=""
while (( $# )); do
    case "$1" in
        --base|--lambda|--steps|--anchor|--name)
            if (( $# < 2 )); then echo "Missing value for $1" >&2; exit 2; fi
            case "$1" in
                --base) base="$2" ;;
                --lambda) coefficient="$2" ;;
                --steps) steps="$2" ;;
                --anchor) anchor="$2" ;;
                --name) name="$2" ;;
            esac
            shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
case "$base" in A|B) ;; *) echo "--base must be A or B" >&2; exit 2 ;; esac
if [[ ! -f "$anchor" ]]; then echo "--anchor must point to an existing BC checkpoint" >&2; exit 2; fi
if [[ -z "$name" ]]; then name="FastDSAC-base${base}-BCanchor-lambda${coefficient}-seed42"; fi

exec python -m pufferlib.pufferl train puffer_drive \
  --agent fastdsac --fastdsac-network drive_lstm_shared \
  --fastdsac-dense-history --fastdsac-timeout-bootstrap ppo_proxy \
  --fastdsac-eval-mode stochastic --fastdsac-platform-rounding ceil \
  --fastdsac-config "configs/fastdsac/anchor_base_${base}.json" \
  --train.seed 42 --train.batch-size 524288 --train.rollout-horizon 32 \
  --train.train-interval-agent-steps 16384 --train.checkpoint-interval 500000 \
  --vec.num-workers 8 --vec.num-envs 8 --vec.batch-size 4 \
  --eval.eval-interval 500 --eval.render-human-replay-eval False --eval.render-self-play-eval False \
  --fastdsac-per.prioritized-replay True --fastdsac-per.per-eps 1e-6 \
  --fastdsac-per.per-alpha 0.4 --fastdsac-per.per-beta0 0.4 \
  --fastdsac-per.per-beta-enabled True --fastdsac-per.per-sequence-length 32 \
  --swanlab --swanlab-project spiced_self_play \
  --swanlab-run-name "$name" \
  --fastdsac.anchor-path "$anchor" --fastdsac.anchor-lambda "$coefficient" \
  --train.total-timesteps "$steps"
