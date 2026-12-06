#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
: "${MAP_DIR:?Set MAP_DIR to the 3.0 BIN directory}"
: "${ANCHOR_PATH:?Set ANCHOR_PATH to the original best_nll.pt}"
NUM_MAPS=$(find "$MAP_DIR" -maxdepth 1 -type f -name "*.bin" | wc -l)
RUN=${RUN:-FastDSAC-ogfreward-waymo3-$(date +%Y%m%d-%H%M%S)}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export SWANLAB_LOGDIR=${SWANLAB_LOGDIR:-"$PWD/experiments/$RUN/swanlog"}
args=(
  --fastdsac-config configs/fastdsac/waymo3_reward_native.json
  --fastdsac-per-config configs/fastdsac/waymo3_reward_per.json
  --fastdsac-network drive_lstm_shared --fastdsac-dense-history
  --fastdsac-timeout-bootstrap ppo_proxy
  --fastdsac-platform-rounding ceil
  --fastdsac-platform-keys train.seed train.total_timesteps train.checkpoint_interval eval.eval_interval
  --fastdsac.anchor-path "$ANCHOR_PATH"
  --env.map-format opengigaflow --env.reward-mode opengigaflow
  --env.map-dir "$MAP_DIR" --env.num-maps "$NUM_MAPS"
  --eval.map-dir "${EVAL_MAP_DIR:-$MAP_DIR}"
  --env.dt 0.1
  --env.reg-mode None
  --env.init-mode create_all_valid
  --env.goal-speed 100
  --env.init-steps 0
  --env.num-agents 1024
  --env.action-type continuous
  --env.fix-lambdas True
  --env.fix-rewards True
  --env.goal-radius 2.5
  --env.render-mode 1
  --env.reward-goal 1
  --env.async-resets True
  --env.control-mode control_agents
  --env.lambda-value 0
  --env.goal-behavior 0
  --env.dynamics-model delta_local
  --env.episode-length 110
  --env.sdc-controller policy
  --env.max-scene-actors 32
  --env.offroad-behavior 0
  --env.termination-mode 1
  --env.collision-behavior 0
  --env.non-sdc-controller policy
  --env.resample-frequency 910
  --env.goal-target-distance 30
  --env.mask-partner-padding True
  --env.max-controlled-agents 32
  --env.obs-partner-noise-pos 0
  --env.non-vehicle-controller auto
  --env.obs-partner-noise-speed 0
  --env.reward-offroad-collision -1
  --env.reward-vehicle-collision -1
  --vec.seed 42
  --vec.backend Multiprocessing
  --vec.num-envs 8
  --vec.batch-size 4
  --vec.num-workers 8
  --policy.input-size 64
  --policy.hidden-size 256
  --rnn.input-size 256
  --rnn.hidden-size 256
  --train.seed 42
  --train.device cuda
  --train.batch-size 524288
  --train.rollout-horizon 32
  --train.total-timesteps 2200000000
  --train.checkpoint-interval 200
  --train.train-interval-agent-steps 16384
  --train.data-dir "$PWD/experiments/$RUN"
  --eval.eval-interval 200
  --eval.num-eval-maps 200
  --eval.num-eval-agents 512
  --eval.max-scene-actors 32
  --eval.self-play-eval True
  --eval.human-replay-eval True
  --eval.render-self-play-eval False
  --eval.render-human-replay-eval False
  --eval.wosac-realism-eval False
  --eval.wosac-sanity-check False
  --swanlab --swanlab-project spiced_self_play --swanlab-run-name "$RUN"
)
exec bash scripts/train_fastdsac_spiced.sh "${args[@]}" "$@"
