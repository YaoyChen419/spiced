# Human-like autonomy emerges from self-play and a pinch of human data

This repo contains the code for spiced self-play.

[ArXiv](https://arxiv.org/abs/2606.19370) | [Project page](https://spiced-self-play.com/)

## Waymo 3.0 BIN：FastDSAC 使用步骤

本分支为 `codex/spiced-waymo-reward`。代码起点为 `enhancedmap@30ea888a96b071f9208468e236764626d4be5a4c`，配置取自 SwanLab 实验 `FastDSAC-bcanchor30h-pa0.35-pb0.4-bu256-20261128-014402`。

本次接入 OpenGigaFlow 奖励，并让 SPiCED 读取当前 3.0 BIN。观测迁移 OpenGigaFlow 分组结构，并适配 Waymo 交通控制与区域；总观测为 1661 维。共享 Drive-LSTM 的其余结构及 FastDSAC 算法沿用指定实验；场景中的参与者和策略对象由 SPiCED 普通选取流程决定。

以下命令在 AutoDL／WSL 的 Linux Bash 中执行，使用一张 GPU。

### 1．获取代码

第一次使用时，单独克隆到新目录：

```bash
cd /root/autodl-tmp
git clone --branch codex/spiced-waymo-reward --single-branch \
  https://github.com/YaoyChen419/spiced.git spiced-waymo3
cd /root/autodl-tmp/spiced-waymo3
```

已经有这个目录时，更新代码：

```bash
cd /root/autodl-tmp/spiced-waymo3
git switch codex/spiced-waymo-reward
git pull --ff-only origin codex/spiced-waymo-reward
```

### 2．准备 Python 环境和编译扩展

以下步骤复用服务器已有的 CUDA 版 PyTorch。新建的虚拟环境通过 `--system-site-packages` 使用它；已建立本项目虚拟环境时，直接激活该环境。

```bash
cd /root/autodl-tmp/spiced-waymo3
python -m venv --system-site-packages .venv
source .venv/bin/activate

python -c 'import torch; print("torch:", torch.__version__); print("CUDA:", torch.cuda.is_available()); print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable")'
```

编译需要 GCC／G++、make、OpenGL／EGL 开发库。Ubuntu 缺少这些依赖时，先安装；下面以 AutoDL 的 root 用户为例，普通用户在 `apt-get` 前加 `sudo`。

```bash
apt-get update
apt-get install -y build-essential libgl1-mesa-dev libegl1-mesa-dev libx11-dev libxrandr-dev libxi-dev libxcursor-dev libxinerama-dev
```

确认 `CUDA: True` 后安装项目依赖：

```bash
python -m pip install setuptools wheel Cython ninja "numpy==1.26.4"
python -m pip install --no-build-isolation -e .
python -m pip install "tensordict==0.7.2" "swanlab==0.10.3"
```

`tensordict` 和 SwanLab 的版本取自指定实验。该实验使用 `torch==2.6.0+cu124`；上面的命令保留服务器当前可用的 CUDA 版 PyTorch。

拉取包含 C 代码的更新后，在已激活的环境中重新编译：

```bash
python setup.py build_ext --inplace --force
```

`setup.py` 首次构建还会下载 Raylib、inih 等原生依赖，需要能够访问其下载地址。

确认实际导入当前目录中的扩展：

```bash
python -c 'from pufferlib.ocean.drive import binding; print(binding.__file__)'
```

输出应指向 `/root/autodl-tmp/spiced-waymo3/pufferlib/ocean/drive/binding.cpython-*.so`。

### 3．准备地图

已有的351张3.0 BIN可直接加载。完整的区域与停止标志信息需要使用v7转换器重新生成，转换指令见 [分组观测说明](docs/grouped_observations.md)。

```bash
find /root/autodl-tmp/PufferDrive3.0_bm/opengigaflow/resources/waymo_shard00000/train \
  -maxdepth 1 -type f -name '*.bin' | wc -l
```

启动命令中的 `--env.num-maps` 使用实际数量，`--env.map-dir` 指向对应目录。地图目录需可写，首次启动在 `.spiced_adapter` 生成缓存。旧缓存会按适配器版本自动更新。

旧BC本轮暂不处理，启动时关闭BC正则，不需要提供BC路径。

### 4．登录 SwanLab

```bash
swanlab login
```

已经登录时可跳过。训练记录写入项目 `spiced_self_play`，每次启动使用新的实验名。

### 5．完整启动命令

使用项目标准入口，所有路径直接在命令行传入。修改 `--env.map-dir`、`--env.num-maps` 即可指定训练数据。

```bash
cd /root/autodl-tmp/spiced-waymo3
source .venv/bin/activate

RUN="FastDSAC-ogfobs-waymo3-$(date +%Y%m%d-%H%M%S)"

CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 \
SWANLAB_LOGDIR="$PWD/experiments/$RUN/swanlog" \
python -m pufferlib.pufferl train puffer_drive \
  --agent fastdsac \
  --fastdsac-config configs/fastdsac/waymo3_reward_native.json \
  --fastdsac-per-config configs/fastdsac/waymo3_reward_per.json \
  --fastdsac-network drive_lstm_shared \
  --fastdsac-dense-history \
  --fastdsac-timeout-bootstrap ppo_proxy \
  --fastdsac-platform-rounding ceil \
  --fastdsac-platform-keys train.seed train.total_timesteps train.checkpoint_interval eval.eval_interval \
  --fastdsac-per-beta-anneal-steps 2200000000 \
  --fastdsac.anchor-lambda 0 \
  --env.map-format opengigaflow \
  --env.reward-mode opengigaflow \
  --env.map-dir "/root/autodl-tmp/PufferDrive3.0_bm/opengigaflow/resources/waymo_shard00000/train" \
  --env.num-maps 351 \
  --env.num-agents 1024 \
  --env.action-type continuous --env.dynamics-model delta_local \
  --env.dt 0.1 --env.init-steps 0 --env.init-mode create_all_valid \
  --env.control-mode control_agents \
  --env.sdc-controller policy --env.non-sdc-controller policy --env.non-vehicle-controller auto \
  --env.max-scene-actors 32 --env.max-controlled-agents 32 \
  --env.mask-partner-padding True \
  --env.fix-rewards True --env.fix-lambdas True --env.lambda-value 0 \
  --env.reward-goal 1 \
  --env.reg-mode None \
  --env.obs-partner-noise-pos 0 --env.obs-partner-noise-speed 0 \
  --env.goal-radius 2.5 --env.goal-speed 100 --env.goal-behavior 0 --env.goal-target-distance 30 \
  --env.collision-behavior 0 --env.offroad-behavior 0 \
  --env.episode-length 110 --env.termination-mode 1 \
  --env.resample-frequency 910 --env.async-resets True --env.render-mode 1 \
  --vec.backend Multiprocessing \
  --vec.num-envs 8 --vec.num-workers 8 --vec.batch-size 4 --vec.seed 42 \
  --rnn-name Recurrent \
  --policy.input-size 64 --policy.hidden-size 256 \
  --rnn.input-size 256 --rnn.hidden-size 256 \
  --train.device cuda --train.seed 42 \
  --train.total-timesteps 2200000000 \
  --train.batch-size 524288 --train.rollout-horizon 32 \
  --train.train-interval-agent-steps 16384 \
  --train.checkpoint-interval 200 \
  --train.data-dir "$PWD/experiments/$RUN" \
  --eval.map-dir "/root/autodl-tmp/PufferDrive3.0_bm/opengigaflow/resources/waymo_shard00000/train" \
  --eval.eval-interval 200 --eval.num-eval-maps 200 --eval.num-eval-agents 512 \
  --eval.max-scene-actors 32 \
  --eval.self-play-eval True --eval.human-replay-eval True \
  --eval.render-self-play-eval False --eval.render-human-replay-eval False \
  --eval.wosac-realism-eval False --eval.wosac-sanity-check False \
  --swanlab --swanlab-project spiced_self_play --swanlab-group fastdsac \
  --swanlab-run-name "$RUN"
```

`--eval.map-dir` 独立指定评估地图目录，也需要使用 3.0 BIN，并至少包含 `--eval.num-eval-maps` 指定数量的地图。上面的命令使用同一地图池训练和评估；有独立评估集时，直接替换该参数。

### 6．参数入口和当前规则

命令行参数由 `pufferlib/pufferl.py` 中的 `load_config()` 解析，再由 `pufferlib/fast_dsac/train.py` 接入 FastDSAC。环境入口为 `pufferlib/ocean/drive/drive.py`。

| 内容 | 当前设置／修改位置 |
| --- | --- |
| 训练地图 | `--env.map-dir`、`--env.num-maps` |
| BC 文件 | `--fastdsac.anchor-path`，系数 `--fastdsac.anchor-lambda 0` |
| 并行采样 | 8 个 worker、8 个环境进程、vector batch 4；每进程 1024 个 agent 槽位，总计 8192 个槽位 |
| 每场景选取 | SPiCED 普通选取流程，最多 32 个参与者、最多 32 个策略对象 |
| 观测和网络 | 1661 维，六组输入，Drive 编码器与 LSTM 共享，编码器宽度和 LSTM 隐藏维度均为 256 |
| 算法参数 | `configs/fastdsac/waymo3_reward_native.json`，学习 batch 32768、buffer 256、每轮 2 次更新 |
| PER 参数 | `configs/fastdsac/waymo3_reward_per.json`，alpha 0.35、beta0 0.4、sequence length 32 |
| 梯度裁剪 | native JSON 中 `use_grad_norm_clipping=true`、`max_grad_norm=1.0` |
| 任务规则 | 单终点，到达移除；碰撞、出界不移除；半径 2.5m、到达速度上限 100m/s，沿用指定实验 |
| 换图和时长 | `resample_frequency=910`、`episode_length=110`，沿用 SPiCED 现有计数方式 |
| 训练预算 | 2.2B agent 步 |

可直接在标准命令中追加原生参数，例如 `--fastdsac.batch-size 32768`、`--fastdsac.buffer-size 256`、`--fastdsac.max-grad-norm 1.0`。显式的 `--fastdsac.*` 参数覆盖 native JSON 中的同名值；PER 使用 `--fastdsac-per.*` 参数。环境参数使用 `--env.*`。

启用 `--env.reward-mode opengigaflow` 后使用1661维分组观测。自车、周车、车道、边界、交通控制和区域分别编码，详细字段及当前地图限制见 [分组观测说明](docs/grouped_observations.md)。实际碰撞惩罚为 `-(1.5 + 0.1 × speed)`，出界为 `-1.5`；奖励系数与观测共用同一份定义。

本轮关闭旧BC。新观测需要新建实验名，旧输入维度的RL checkpoint无法直接加载；先重新编译C扩展，再使用上面的标准命令启动。

[奖励接入与本地检查说明](docs/fastdsac_waymo3_reward.md)。

## Git 约定

后续 Git 提交信息、分支名、PR 标题和 PR 描述统一使用英文。

## Waymo 原始地图转换

本仓库已带入 `PufferDrive3.0_bm` 的 `debug/waymo@d4e4d9e` 转换器，完整命令、依赖和当前交通元素覆盖范围见 [地图转换器说明](tools/waymo_converter/README.md)。已有 3.0 BIN 可直接用于前文训练，重新转换使用单独的转换环境。

地图转换从 v6 起保留完整源 Scenario，供后续 STRIVE 长尾任务按本项目格式适配；被训练筛选排除的可解析场景也保留归档。数据组织与当前适配进度见 [STRIVE 地图数据要求](docs/waymo_strive_data.md)。
