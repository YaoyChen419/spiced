# Human-like autonomy emerges from self-play and a pinch of human data

SPiCED self-play implementation.

[ArXiv](https://arxiv.org/abs/2606.19370) | [Project page](https://spiced-self-play.com/)

## Training

PPO 与 FastDSAC 的训练参数都从 [`configs/training.ini`](configs/training.ini) 读取。CLI 参数会覆盖配置文件。以下命令在 Linux Bash 中运行；先进入项目目录并激活 `.venv`，再登录 SwanLab（`swanlab login`）。地图目录按服务器实际位置调整。

`reward_processing` 控制环境单步总奖励进入算法前的处理，默认 `clip`：将奖励裁剪到 `[-1, 1]`。`opengigaflow` 使用 `sign(r) * log1p(abs(r))` 对奖励做对数压缩；`none` 保留原始奖励。配置文件可在 `[base]` 中修改 `reward_processing`，命令行可用 `--reward-processing` 覆盖：

FastDSAC 的 `reward_normalization` 保持独立；`none` 只关闭上述单步处理。

```bash
python -m pufferlib.pufferl train puffer_drive --config configs/training.ini --agent ppo --reward-processing opengigaflow
python -m pufferlib.pufferl train puffer_drive --config configs/training.ini --agent fastdsac --reward-processing none
```

单卡使用 `CUDA_VISIBLE_DEVICES=0` 和 `OMP_NUM_THREADS=1`。每次训练都使用新的实验名和输出目录。

### PPO

```bash
RUN="PPO-ogfobs-oldbin-lambda0-seed42-$(date +%Y%m%d-%H%M%S)"
mkdir -p "experiments/$RUN"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 \
SWANLAB_LOGDIR="$PWD/experiments/$RUN/swanlog" \
python -u -m pufferlib.pufferl train puffer_drive \
  --config configs/training.ini --agent ppo \
  --env.map-dir /root/autodl-tmp/spiced_self_play/resources/waymo3.0/waymo_shard00000/train \
  --env.num-maps 351 \
  --eval.map-dir /root/autodl-tmp/spiced_self_play/resources/waymo3.0/waymo_shard00000/train \
  --train.data-dir "$PWD/experiments/$RUN" \
  --swanlab-group ppo --swanlab-run-name "$RUN"
```

### FastDSAC

```bash
RUN="FastDSAC-ogfobs-oldbin-bc0-vmin100-seed42-$(date +%Y%m%d-%H%M%S)"
mkdir -p "experiments/$RUN"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 \
SWANLAB_LOGDIR="$PWD/experiments/$RUN/swanlog" \
python -u -m pufferlib.pufferl train puffer_drive \
  --config configs/training.ini --agent fastdsac \
  --env.map-dir /root/autodl-tmp/spiced_self_play/resources/waymo3.0/waymo_shard00000/train \
  --env.num-maps 351 \
  --eval.map-dir /root/autodl-tmp/spiced_self_play/resources/waymo3.0/waymo_shard00000/train \
  --train.data-dir "$PWD/experiments/$RUN" \
  --swanlab-group fastdsac --swanlab-run-name "$RUN"
```

FastDSAC 的评估检查点按 `training.ini` 中的 agent steps 列表执行。地图数量应与目录内的地图数一致。

## CLI 覆盖与配置查看

在启动命令末尾添加参数即可覆盖 INI，例如：

```bash
--ppo.learning-rate 0.003
--policy.hidden-size 320
--env.goal-speed 30                 # m/s
--fastdsac-per.per-burn-in-steps 4  # 序列步数
```

筛选参数说明或查看最终传入训练器的配置：

```bash
python -m pufferlib.pufferl config puffer_drive --config configs/training.ini --agent fastdsac --list-params burn
python -m pufferlib.pufferl train puffer_drive --config configs/training.ini --agent fastdsac --show-config
```

更多格式说明见 [分组观测](docs/grouped_observations.md) 与 [Waymo 3.0 奖励说明](docs/fastdsac_waymo3_reward.md)。
