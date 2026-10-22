# AutoDL：flashSAC-manual 拉取、依赖、编译和训练

发布目标为 `YaoyChen419/spiced` 的 `flashSAC-manual`，保留旧flashSAC分支。
使用现有能运行PPO的AutoDL环境和原仓库目录；不重新clone，不重新下载地图，不升级Torch/CUDA/Gymnasium。
命令中的python应是你当前激活的训练虚拟环境。以下仅经过源码检查，未在AutoDL实际运行。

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

## 4. 开始训练

```bash
python -m pufferlib.flashsac_train train puffer_drive \
  --recipe isaaclab \
  --compile-mode default \
  --buffer-max-transitions 262144 \
  --per True \
  --per-sequence-length 32 \
  --per-alpha 0.4 \
  --per-beta0 0.4 \
  --per-eps 1e-6 \
  --updates-per-receive 8 \
  --wandb \
  --wandb-project spiced_self_play \
  --wandb-group flashSAC-manual \
  --tag flashSAC_manual_PER32_seed42_norender \
  --rnn-name Recurrent \
  --train.seed 42 \
  --vec.seed 42 \
  --env.render-mode 1 \
  --eval.self-play-eval True \
  --eval.human-replay-eval True \
  --eval.render-self-play-eval False \
  --eval.render-human-replay-eval False
```

Drive/LSTM默认宽度、vec=8env/8workers/batch4、env.num_agents=1024、平台采集batch524288、
rollout_horizon=32、总预算200亿、保存和评估间隔500采集窗口由当前drive.ini加载。
官方IsaacLab配方保留学习batch2048位置、预热100000、n-step3、gamma0.99、原学习率和更新规则；
容量262144与PER属于授权扩展。片段内空位不进入网络，实际有效critic样本数另记。
不传PPO的minibatch-size/update-epochs，也不传旧分支的algorithm/utd参数。

本例按用户当前要求每recv更新8次；若实际recv=4096行，名义UTD=4。原配方的每recv更新2次默认值未改。
无效/未成熟位置剔除后的实际样本比例看 `flashsac/samples_per_valid_transition`。
PER关闭对照只改 `--per False`；保存完整回放需另加 `--save-replay`，默认不写大体积回放。

`environment/*`为训练采集指标，`eval/*`为独立评估。当前eval使用FlashSAC原生确定性动作；
ppo-continue eval仍为采样动作，确定性评估对齐和PPO全局seed修正尚未实施。
所以当前能提供算法训练入口，不能称两边eval协议已完全一致。
本地仅完成静态检查，尚无AutoDL依赖、编译、显存、训练或保存恢复的运行验证结果。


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
