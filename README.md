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

### 5．统一配置与 CLI

PPO 和 FastDSAC 的训练参数、环境开关、网络、并行采样、评估和日志默认值统一放在 [configs/training.ini](configs/training.ini)。 当前 OpenGigaFlow 模式不使用的旧参数已注释，并注明原因；这些参数不会出现在该配置的 CLI 查询中。每个参数行上方均有用途说明。使用 `--config` 后只加载这份文件。优先级为：命令行覆盖 ＞ 所选算法专属分组 ＞ 共用分组。

安装后可使用 `puffer`；下面使用等价的 `python -m pufferlib.pufferl`，确保调用当前 Python 环境。

列出所选算法的全部 CLI 参数及当前值：

```bash
python -m pufferlib.pufferl config puffer_drive \
  --config configs/training.ini --agent ppo --list-params

python -m pufferlib.pufferl config puffer_drive \
  --config configs/training.ini --agent fastdsac --list-params
```

按关键词查询；也可使用 `--help` 查看完整帮助：

```bash
python -m pufferlib.pufferl config puffer_drive \
  --config configs/training.ini --agent fastdsac --list-params grad

python -m pufferlib.pufferl config puffer_drive \
  --config configs/training.ini --agent ppo --list-params learning
```

| 配置分组 | CLI 示例 | 作用 |
| --- | --- | --- |
| `[base]`、`[cli]` | `--rnn-name Recurrent`、`--swanlab false` | 策略类型、运行和日志开关 |
| `[vec]` | `--vec.num-envs 8` | 采样进程、worker、接收批次 |
| `[env]` | `--env.map-dir /path/to/train` | 地图、任务、动作和环境观测开关 |
| `[policy]`、`[rnn]` | `--policy.hidden-size 256` | Drive 编码器和 LSTM 维度 |
| `[train]` | `--train.total-timesteps 2200000000` | 公共预算、采样窗口、种子和保存周期 |
| `[ppo]` | `--ppo.learning-rate 0.001` | PPO 专属参数，传入原 PPO 训练器 |
| `[fastdsac]` | `--fastdsac.actor-learning-rate 0.0002` | FastDSAC 原生算法参数 |
| `[fastdsac_per]` | `--fastdsac-per.per-alpha 0.35` | replay 与 PER 参数 |
| `[eval]` | `--eval.map-dir /path/to/eval` | 评估地图和周期 |

文件中的下划线对应 CLI 的连字符。例如 `max_grad_norm` 对应 `--fastdsac.max-grad-norm`。布尔参数支持 `true`／`false`；可空参数使用 `None`，例如 `--rnn-name None`。算法专属分组如 `[fastdsac.train]` 会在选择 FastDSAC 时覆盖 `[train]`，CLI 仍使用 `--train.*`。

预览最终配置，不创建环境或启动训练。将下面命令的覆盖项复制到启动命令即可：

```bash
python -m pufferlib.pufferl config puffer_drive \
  --config configs/training.ini --agent fastdsac \
  --env.map-dir /root/autodl-tmp/waymo_maps/waymo_shard00000/train \
  --fastdsac.max-grad-norm 0.5
```

也可以在完整启动命令末尾添加 `--show-config`。FastDSAC 预览会调用训练入口已有的配置解析器；环境创建后才能确定的步数换算记录在训练日志中。

### 6．PPO 完整启动命令

两种算法共用 8 个环境进程、8 个 worker、每次接收 4 个环境；每个进程 1024 个 agent 槽位。路径直接通过 CLI 指定。

```bash
cd /root/autodl-tmp/spiced-waymo3
source .venv/bin/activate
RUN="PPO-ogfobs-waymo3-$(date +%Y%m%d-%H%M%S)"

CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 \
SWANLAB_LOGDIR="$PWD/experiments/$RUN/swanlog" \
python -m pufferlib.pufferl train puffer_drive \
  --config configs/training.ini --agent ppo \
  --env.map-dir /root/autodl-tmp/waymo_maps/waymo_shard00000/train \
  --env.num-maps 351 \
  --eval.map-dir /root/autodl-tmp/waymo_maps/waymo_shard00000/train \
  --train.data-dir "$PWD/experiments/$RUN" \
  --swanlab-group ppo --swanlab-run-name "$RUN"
```

PPO 保留当前项目 PPO 参数：采样窗口 524288、rollout 32、学习 minibatch 32768、单次前后向上限 32768、总预算 20B。需要调整时，直接追加 `--ppo.minibatch-size`、`--ppo.learning-rate`、`--train.total-timesteps` 等参数。

### 7．FastDSAC 完整启动命令

```bash
cd /root/autodl-tmp/spiced-waymo3
source .venv/bin/activate
RUN="FastDSAC-ogfobs-waymo3-$(date +%Y%m%d-%H%M%S)"

CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 \
SWANLAB_LOGDIR="$PWD/experiments/$RUN/swanlog" \
python -m pufferlib.pufferl train puffer_drive \
  --config configs/training.ini --agent fastdsac \
  --env.map-dir /root/autodl-tmp/waymo_maps/waymo_shard00000/train \
  --env.num-maps 351 \
  --eval.map-dir /root/autodl-tmp/waymo_maps/waymo_shard00000/train \
  --train.data-dir "$PWD/experiments/$RUN" \
  --swanlab-group fastdsac --swanlab-run-name "$RUN"
```

FastDSAC 保留指定实验的训练设置，BC anchor 系数为 0，优化器 `weight_decay=0.1`。学习 batch 32768、每 agent 的 buffer 深度 256、每块 2 次更新、PER alpha 0.35／beta0 0.4、sequence length 32；使用共享 Drive-LSTM、梯度裁剪阈值 1.0，总预算 2.2B。

修改示例：在启动命令末尾加 `--fastdsac.actor-learning-rate 0.0001 --fastdsac.use-grad-norm-clipping true --fastdsac.max-grad-norm 0.5`。公共预算使用 `--train.total-timesteps`；原生和平台映射重复控制同一字段时，沿用已有冲突提示。

`--eval.map-dir` 独立指定评估地图目录，至少包含 `--eval.num-eval-maps` 指定数量的地图，默认 200 张。模板使用同一地图池训练和评估；有独立评估集时替换该路径。

两个 FastDSAC 辅助脚本也使用同一集中配置，允许直接追加相同 CLI 参数。旧入口未传 `--config` 时仍沿用项目原有配置加载方式。

### 8．参数单位与代码入口

| 参数 | 单位／含义 |
| --- | --- |
| `--vec.batch-size` | 每次接收的环境进程数量 |
| `--train.batch-size` | 平台采样／记忆窗口的 agent 槽位步数 |
| `--train.rollout-horizon` | 采样／记忆窗口的环境步长度 |
| `--ppo.minibatch-size` | PPO 学习 minibatch 样本量 |
| `--ppo.max-minibatch-size` | PPO 单次前后向上限，超过后累积梯度 |
| `--fastdsac.batch-size` | FastDSAC 学习样本预算 |
| `--fastdsac.buffer-size` | 每个 agent 槽位的 replay 深度 |
| `--train.train-interval-agent-steps` | FastDSAC 更新块间隔，按 agent 槽位步计 |
| `--train.checkpoint-interval`、`--eval.eval-interval` | 按平台 rollout 窗口计的保存／评估周期 |

CLI 注册与参数传入在 [pufferlib/pufferl.py](pufferlib/pufferl.py) 的 `load_config()`；集中配置读取和展示在 [pufferlib/training_config.py](pufferlib/training_config.py)。FastDSAC 继续通过 `pufferlib/fast_dsac/train.py` 接入，环境入口仍为 `pufferlib/ocean/drive/drive.py`。

固定在 C 中的观测字段、维度及迁移奖励系数仍在原有源码中定义。集中配置收纳当前接口能够调节的参数；这些编译期常量需要改源码并重新编译。

任务规则继续沿用本分支设置：每场景最多 32 个参与者、最多 32 个策略对象；单终点、到达移除、碰撞与出界不移除；到达半径 2.5m、速度上限 100m/s；换图 910、episode 110，沿用 SPiCED 现有计数方式。

启用 `--env.reward-mode opengigaflow` 后使用1661维分组观测。自车、周车、车道、边界、交通控制和区域分别编码，详细字段及当前地图限制见 [分组观测说明](docs/grouped_observations.md)。实际碰撞惩罚为 `-(1.5 + 0.1 × speed)`，出界为 `-1.5`；奖励系数与观测共用同一份定义。

本轮关闭旧BC。新观测需要新建实验名，旧输入维度的RL checkpoint无法直接加载；先重新编译C扩展，再使用上面的标准命令启动。

[奖励接入与本地检查说明](docs/fastdsac_waymo3_reward.md)。

## Git 约定

后续 Git 提交信息、分支名、PR 标题和 PR 描述统一使用英文。

## Waymo 原始地图转换

本仓库已带入 `PufferDrive3.0_bm` 的 `debug/waymo@d4e4d9e` 转换器，完整命令、依赖和当前交通元素覆盖范围见 [地图转换器说明](tools/waymo_converter/README.md)。已有 3.0 BIN 可直接用于前文训练，重新转换使用单独的转换环境。

地图转换从 v6 起保留完整源 Scenario，供后续 STRIVE 长尾任务按本项目格式适配；被训练筛选排除的可解析场景也保留归档。数据组织与当前适配进度见 [STRIVE 地图数据要求](docs/waymo_strive_data.md)。
