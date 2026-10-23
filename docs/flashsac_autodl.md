# AutoDL：flashSAC-manual 拉取、依赖、编译和训练

发布目标为 `YaoyChen419/spiced` 的 `flashSAC-manual`，保留旧flashSAC分支。
使用现有能运行PPO的AutoDL环境和原仓库目录；不重新clone，不重新下载地图，不升级Torch/CUDA/Gymnasium。
命令中的python应是你当前激活的训练虚拟环境。以下仅经过源码检查，未在AutoDL实际运行。

训练奖励采用 SPiCED 的逐步 `clip(r, -1, 1)`：先裁剪，再进行原生 n-step 聚合和奖励归一化。这是项目预处理，不是原生 FlashSAC 默认；聚合、归一化后的学习奖励不保证仍在 `[-1,1]`。`environment/episode_return`、score 等仍使用 C 环境原始指标；W&B config 的 `reward_preprocessing` 记录实际预处理。梯度范数裁剪保持未启用，学习 batch 默认保留原生设定 2048，可用 `--sample-batch-size` 覆盖。修改后使用新 run，不恢复旧奖励口径的回放和归一化统计。

本次吞吐对照使用 `--sample-batch-size 4096 --updates-per-receive 2`。每次接收 4096 条时，名义样本 UTD 为 2；其余配置不变。`--train.batch-size` 是平台采集窗口，不是学习 batch。实际学习 batch 会进入 W&B 的 `native_training.agent.sample_batch_size` 和 `flashsac/sample_batch_size`。

## 1. 拉取独立分支

先停止旧训练进程，并确认 `git status --short` 中需要保留的改动已自行提交或备份。
下面不包含reset、clean、强制覆盖或自动stash，也不改变origin地址。

```bash
set -e
cd /root/autodl-tmp/spiced_self_play
git status --short
git fetch https://github.com/YaoyChen419/spiced.git flashSAC-manual
if git show-ref --verify --quiet refs/heads/flashSAC-manual; then
  git switch flashSAC-manual
  git merge --ff-only FETCH_HEAD
else
  git switch -c flashSAC-manual FETCH_HEAD
fi
git log -1 --oneline
```

若本地未提交修改阻止切换，先处理自己的修改，不要强行覆盖。

## 2. 补充依赖

已激活原PPO虚拟环境后：

```bash
python --version
python -m pip install -r requirements-flashsac.txt
```

hydra-core/OmegaConf加载官方配置；CPU版JAX/JAXLIB仅满足原样保留的types.py导入。
无需安装官方整套pyproject或IsaacLab/IsaacSim/Flax/Optax，不运行uv sync。
NumPy保持项目要求的<2；不指定或安装新的Torch、Gymnasium、W&B、CUDA。

安装Drive构建所需系统库（AutoDL root终端）：

```bash
apt-get update
apt-get install -y build-essential curl libgl1-mesa-dev libegl1-mesa-dev libx11-dev
```

这是保留原渲染接口所需的编译/链接库；训练命令关闭评估录像。

原项目构建通常已下载以下两个目录。仅缺失时从原项目使用的官方源下载：

```bash
if [ ! -f raylib-5.5_linux_amd64/lib/libraylib.a ]; then
  curl -fL --retry 3 \
    https://github.com/raysan5/raylib/releases/download/5.5/raylib-5.5_linux_amd64.tar.gz \
    -o /tmp/spiced-raylib-5.5.tar.gz && \
  tar -xzf /tmp/spiced-raylib-5.5.tar.gz -C .
fi
if [ ! -f inih-r62/ini.c ]; then
  curl -fL --retry 3 \
    https://github.com/benhoyt/inih/archive/refs/tags/r62.tar.gz \
    -o /tmp/spiced-inih-r62.tar.gz && \
  tar -xzf /tmp/spiced-inih-r62.tar.gz -C .
fi
```

## 3. 重编Drive

```bash
python tools/build_flashsac_drive.py
```

只编译新分支的Drive binding，按当前解释器的ABI生成so，链接EGL/GL/X11。
失败时保留旧so；成功后替换。没有重编CUDA扩展，也没有屏蔽原有渲染能力。
这是已能运行SPiCED的安装上的增量构建，不是全新环境的安装器。

## 4. 原生网络正式训练（UTD=2，较小经验池）

沿用现有能运行 SPiCED 的虚拟环境、地图和仓库目录。不要改用其他项目的二进制地图。
按前面的步骤拉取、安装 requirements-flashsac.txt，并重编当前 Python/NumPy 对应的 Drive binding。
先在终端运行 `wandb login` 完成认证；正式命令显式使用 online 模式。

```bash
export WANDB_MODE=online
python -m pufferlib.flashsac_train train puffer_drive \
  --network native \
  --recipe isaaclab \
  --compile-mode default \
  --buffer-max-transitions 131072 \
  --per False \
  --updates-per-receive 4 \
  --vec.num-envs 8 \
  --vec.num-workers 8 \
  --vec.batch-size 4 \
  --env.num-agents 1024 \
  --train.seed 42 \
  --vec.seed 42 \
  --train.total-timesteps 20000000000 \
  --train.checkpoint-interval 20 \
  --eval.eval-interval 20 \
  --env.render-mode 1 \
  --eval.self-play-eval True \
  --eval.human-replay-eval True \
  --eval.render-self-play-eval False \
  --eval.render-human-replay-eval False \
  --wandb \
  --wandb-project spiced_self_play \
  --wandb-group flashSAC-native \
  --tag native_uniform_UTD2_buffer131072_seed42
```

保留原算法学习批量 2048、预热 100000、n_step=3、gamma=0.99 和学习率配方。
131072 是成熟 transition 的容量，不是每个并发 agent 各自的容量；它大于原配方预热下限。
这满足启动/继续均匀采样的条件，但不代表经验池大小经过学习效果调优。

此配置共有 8192 个 agent 槽位，每 recv 4096 行；名义 Critic UTD = 4×2048/4096 = 2，
Actor 每两次 Critic 更新一次，名义 Actor 样本 UTD=1。若要 Critic UTD=4，
只把 `--updates-per-receive 4` 改为 `8`，并修改 tag。有效行剔除后的真实累计比例见
`flashsac/samples_per_valid_transition`；预热期间和活跃行比例变化时不会等于名义 UTD。

保存/评估的单位仍是平台采集窗口：20 个窗口约 10485760 个接收位置，而不是 20 步。
训练总预算仍显式沿用 200 亿 agent steps；remaining 按最近 SPS 外推，不能据此判断卡死。
本次仅做源码语义、接口和补丁检查，不执行训练或测试，也不承诺吞吐或 AutoDL 网络连通性。

## 5. 启动和 W&B 核对口径

启动行应显示 `network=native agents=8192 recv=4096 batch=2048 updates/recv=4 critic_UTD=2`
及 `replay=131072 warmup=100000 n_step=3`，随后打印官方 FlashSACActor/FlashSACDoubleCritic 类名。
W&B 记录解析后的真实 native_training 配置；终端先打印配置，再构造/编译模型。

- `environment/score`：未在到达目标前碰撞/越界的成功 agent-episode 比例。
- `environment/offroad_rate`：episode 内发生过越界的 agent 比例，不是越界时间步比例。
- 所有 C 环境指标（包括 score、越界率、碰撞率、episode_return 和 n）按 SPiCED PPO/FastTD3 原有方式，对接收到的报告等权取均值；不另做 n 加权，也不将 n 改为报告计数之和。
- 这是项目原有的报告均值口径，不宣称是全体 episode 加权均值。各训练器上报窗口不同，数值不要求逐点相同；原有 Delta-V 定义也不在接口层重算。
- 只有场景结算且日志累计达到 C 层输出门槛时才有新 environment 数据，不人为补零；
  终端保留上次环境值，但 W&B 只上传新汇报。
- `eval/sp_score`、`eval/hr_score` 保留项目逐场景平均的评估口径；新增
  `eval/sp_offroad_rate`、`eval/hr_offroad_rate`，使用相同口径。
- 评估循环覆盖实际 130 步 episode，并保存各场景首次完成日志，避免原 90 步循环导致缺失。
- `flashsac/network_updates` 是更新函数调用数；AMP 是否跳过某次优化器步骤不由此计数证明。

旧 Drive/LSTM checkpoint 不能装入原生网络。此命令从头训练。
W&B SDK 上报链路已经静态核对；认证、online 网络和服务器接收情况必须以实际运行状态为准。

以下内容记录历史 Drive/LSTM + PER 模式，不适用于上面的原生正式训练命令。

## 动态PER/LSTM的CUDA Graph显存修复

用户运行日志在163840步发生OOM：GPU23.52 GiB、进程23.04 GiB，
其中CUDA Graph等私有池占13.72 GiB，并报告至少51种不同输入形状。
当前PER剔除空位后B变化、上下文T变化；reduce-overhead/max-autotune会不断捕获新CUDA图。
迁移入口现在默认`--compile-mode default`，保留torch.compile，但不启用上述模式的CUDA图缓存。
这是执行后端适配：不更改Drive/LSTM、2048名义位置、PER规则、3-step、学习率、UTD或回放容量。
CLI参数同时进入初始配方和真实训练配方，W&B配置与checkpoint的实际模式也随之记录。
官方源码和Torch环境未改，不采用仅隐藏警告或盲目缩小batch的处理。
必须重启Python进程才能释放原CUDA Graph私有池；不需要重编C、重装依赖或清理编译缓存目录。
本修复仅完成静态检查，尚未验证AutoDL峰值显存，不能保证其他显存瓶颈不存在。
参考：https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_cudagraph_trees.html
