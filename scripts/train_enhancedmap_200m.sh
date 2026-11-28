#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
agent="${1:?Usage: GPU=0 bash scripts/train_enhancedmap_200m.sh fastdsac|ppo [scene_actor_cap]}"
cap="${2:-64}"
dynamics="${DYNAMICS_MODEL:-delta_local}"
base="${SPICED_BASE:-/home2T/cyy/spiced}"
py="${PYTHON:-$base/.venv/bin/python}"
maps="$base/resources/drive/binaries/training_idm_2000"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${GPU:?Set GPU to the available physical GPU index}"
export SWANLAB_MODE=cloud
mkdir -p logs experiments

case "$agent" in
  fastdsac)
    algo=(
      --fastdsac-network drive_lstm_shared --fastdsac-dense-history
      --fastdsac-timeout-bootstrap ppo_proxy --fastdsac-platform-rounding ceil
      --fastdsac.joint-shared-update True --fastdsac.joint-shared-actor-grad True
      --fastdsac.td-only-updates-trunk True --fastdsac.anchor-lambda 0
      --fastdsac.idm-lambda "${IDM_LAMBDA:-0}"
      --fastdsac.shared-grad-log-interval "${SHARED_GRAD_LOG_INTERVAL:-0}"
      --train.train-interval-agent-steps 16384
      --fastdsac.buffer-size 128 --fastdsac.batch-size 32768 --fastdsac.learning-starts 10
      --fastdsac.num-updates 2 --fastdsac.policy-frequency 2 --fastdsac.num-steps 1
      --fastdsac.gamma 0.99 --fastdsac.tau 0.1 --fastdsac.bias 0.1 --fastdsac.use-cdq True
      --fastdsac.actor-hidden-dim 512 --fastdsac.critic-hidden-dim 256
      --fastdsac.actor-learning-rate 0.0001231855025985556
      --fastdsac.actor-learning-rate-end 0.0001231855025985556
      --fastdsac.critic-learning-rate 0.001195455555966674
      --fastdsac.critic-learning-rate-end 0.001195455555966674
      --fastdsac.weight-decay 0.1 --fastdsac.std-min -4 --fastdsac.std-max 0.4
      --fastdsac.log-std-init -2.235153832486837 --fastdsac.policy-noise 0.001
      --fastdsac.v-min -10 --fastdsac.v-max 10
      --fastdsac.obs-normalization False --fastdsac.reward-normalization False
      --fastdsac.use-grad-norm-clipping True --fastdsac.max-grad-norm 1
      --fastdsac.disable-bootstrap False --fastdsac.amp True --fastdsac.amp-dtype bf16
      --fastdsac.compile True --fastdsac.compile-mode default
      --fastdsac-per.prioritized-replay True --fastdsac-per.per-alpha 0.4
      --fastdsac-per.per-beta0 0.4 --fastdsac-per.per-beta-enabled True
      --fastdsac-per-beta-anneal-steps 100000000
      --fastdsac-per.per-eps 1e-6 --fastdsac-per.per-sequence-length 32
    )
    ;;
  ppo)
    algo=(
      --train.optimizer adam --train.learning-rate 0.004261385334377629
      --train.adam-beta1 0.9 --train.adam-beta2 0.999 --train.adam-eps 1e-8
      --train.anneal-lr True --train.update-epochs 1 --train.gamma 0.99
      --train.gae-lambda 0.95 --train.clip-coef 0.2 --train.vf-clip-coef 0.2
      --train.vf-coef 2 --train.ent-coef 0.0001 --train.anneal-entropy False
      --train.max-grad-norm 1 --train.prio-alpha 0.85 --train.prio-beta0 0.85
      --train.vtrace-rho-clip 1 --train.vtrace-c-clip 1
      --train.compile False --train.precision float32
      --train.minibatch-size 32768 --train.max-minibatch-size 32768
    )
    ;;
  *) echo "Unknown agent $agent" >&2; exit 2 ;;
esac

run="${agent}-enhanced2000-cap${cap}-200M-seed42-$(date +%Y%m%d-%H%M%S)"
if [[ "$dynamics" == classic ]]; then
  run="${run}-classic"
fi
if [[ "$agent" == fastdsac && -n "${IDM_LAMBDA:-}" ]]; then
  run="${run}-idm${IDM_LAMBDA}"
fi
common=(
  --agent "$agent"
  --env.map-dir "$maps" --env.num-maps 2000
  --env.action-type continuous --env.dynamics-model "$dynamics"
  --env.init-steps 0 --env.init-mode create_all_valid --env.control-mode control_mixed_play
  --env.sdc-controller policy --env.non-sdc-controller policy
  --env.max-controlled-agents 32 --env.max-scene-actors "$cap"
  --env.mask-partner-padding True --env.num-agents 1024
  --env.episode-length 110 --env.resample-frequency 910
  --env.reg-mode None --env.lambda-value 0 --env.fix-lambdas True --env.fix-rewards True
  --vec.num-workers 8 --vec.num-envs 8 --vec.batch-size 4
  --policy.input-size 64 --policy.hidden-size 256
  --rnn.input-size 256 --rnn.hidden-size 256
  --train.seed 42 --train.device cuda --train.total-timesteps 200000000
  --train.batch-size 524288 --train.rollout-horizon 32
  --train.checkpoint-interval 10 --train.data-dir "$PWD/experiments"
  --eval.eval-interval 0 --eval.human-replay-eval False --eval.self-play-eval False
  --eval.render-human-replay-eval False --eval.render-self-play-eval False
  --eval.wosac-realism-eval False
  --swanlab --swanlab-project spiced_self_play --swanlab-group "$agent"
  --swanlab-run-name "$run"
)
"$py" -u -m pufferlib.pufferl train puffer_drive "${common[@]}" "${algo[@]}" 2>&1 | tee "logs/$run.log"
