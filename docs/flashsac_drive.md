# flashsac-drive：独立 Drive 编码器接入

基线：`flashSAC-manual@bcaffcd06b40cef6e505d360f7e76e8442c61137`。
新分支：`flashsac-drive`。本次仅源码、接口、AST与差异审查，不运行测试、训练、C编译或性能基准；不能据此保证CUDA运行、收敛、显存峰值、SPS或W&B云端接收。

## 推进步骤

1. 完成分支隔离：从已审查原生网络＋可选PER版本建立新分支，保留flashSAC-manual。
2. 完成模型接入：Drive对象流64、融合输出256；Actor、Q1、Q2独立参数；目标Q编码器分别对应在线Q。
3. 完成接口接入：在原生构造前注入完整网络，统一优化器、EMA、编译、采集、PER、评估和checkpoint。
4. 完成静态审查：核对梯度/权重归一化范围、原生公式不变、非循环标识、批维度和配置记录。运行验证尚未执行。

## 当前模型

| 分支 | 表征 | FlashSAC后端 |
|---|---|---|
| Actor | 独立Drive编码器，64→256 | 原生128宽、2残差块、tanh高斯策略 |
| Q1/Q2 | 各自独立Drive编码器，64→256 | 融合双Q，256宽、2残差块、101原子、支持[-5,5] |
| Target Q1/Q2 | 独立对象，初始化复制在线Q参数 | 对完整Q模型执行原生EMA，无优化器 |

64表示每个对象流的MLP宽度，不是观测维度。256是Drive融合输出；它通过原生输入投影接入不同宽度的Actor/Critic。没有额外适配MLP、原始观测旁路、辅助损失或LSTM。

`DriveFeatures`继承项目`pufferlib.ocean.torch.Drive`的网络模块和初始化，只去掉未使用的PPO动作/value输出头；观测准备与编码分开以供双Q共享无参数解析。保留原来的ego/partner/road切片、7类道路one-hot、对象max-pooling、LayerNorm、ego/road/partner拼接顺序和GELU/Linear/ReLU融合。没有新增padding mask或观测归一化。道路类别在Linear的AMP转换前从原始观测解析。

## 构造与计算边界

- 复用固定版本FlashSAC的初始化函数和agent初始化，通过局部函数globals替换模型构造器；保留原`__class__`闭包供原生`super()`使用。不修改模块全局或vendor文件，不先建裸网络再替换优化器参数。
- Adam在完整Drive＋原生主干上创建；目标网络先完整构造、复制在线权重，再建立原生EMA。所有编码器参数进入对应Actor/Critic优化器。原生权重投影仅发现原生Unit模块，不扩展到Drive普通Linear/LayerNorm。
- 每个double-critic forward只做一次无参数观测切片/one-hot，两路特征必须分别计算。原生双Q主干仍融合执行；原生当前/下一状态2B和BatchNorm规则保持不变。
- Actor更新时Critic全模块临时冻结，保留Q对动作的梯度；独立Actor编码器继续获得策略梯度。Target前向保留原生no_grad上下文。
- 没有跨更新缓存学习特征；回放仍存原始观测，采样后重新编码，避免表征陈旧。
- 采集只对当前recv槽位执行完整Drive Actor，仍使用原生全局噪声缓存/重复计数。独立均匀Actor批次只读取需要字段。
- 新模式`is_recurrent=False`，采集和评估不因存在编码模块误入旧LSTM路径。训练Actor与普通/WOSAC评估使用相同`DriveActor`结构。
- 模型参数统计仅在启动时计算并写入W&B config的`model_parameters`；架构写入`network_components`。旧`native`/`drive-lstm` checkpoint不会跨架构静默加载。

独立编码器会增加必要计算，压缩原始输入又会改变主干首层参数量；总参数量/吞吐不能从宽度或源码直接认定优劣。此版只对齐空间编码器，没有与带LSTM的PPO完整对齐。

## 算法与实验设置

保留逐步总奖励clip[-1,1]→原生3-step→原生奖励归一化；温度、探索、原生优化器/学习率配方不变。保持batch4096、updates/recv2、recv4096、Critic名义样本UTD2、Actor名义样本UTD1、容量131072、warmup100000。

正式对照显式开启逐transition PER：alpha0.4、beta0=0.4并按agent steps升至1、eps1e-6、长度1。Critic的KL优先级与IS加权保持原方案；Actor/温度使用独立均匀batch。PER不是原生FlashSAC默认；其BatchNorm采样分布变化和CDF开销仍存在。

默认`--network native`、默认PER关闭继续保留，必须在命令中显式选择本方案。环境指标继续使用SPiCED原字段/报告均值，raw episode_return不随学习奖励clip；W&B step与agent_steps字段仍为累计recv mask计数，包括初始recv，自定义面板可选择其他横轴。

## AutoDL拉取

在原有SPiCED虚拟环境中操作。停止旧训练，处理本地未提交修改后执行；不自动覆盖、不stash：

```bash
cd /root/autodl-tmp/spiced_self_play
git status --short
git fetch https://github.com/YaoyChen419/spiced.git flashsac-drive
if git show-ref --verify --quiet refs/heads/flashsac-drive; then
  git switch flashsac-drive
  git merge --ff-only FETCH_HEAD
else
  git switch -c flashsac-drive FETCH_HEAD
fi
git log -1 --oneline
```

相对上述基线仅Python/文档变更，无新增依赖，无需重新下载地图或重编C；前提是原实例已能运行最新flashSAC-manual。

## 从头训练

不加载旧网络checkpoint、回放或归一化统计，创建新W&B run；其他训练设置沿用当前对照。

```bash
unset WANDB_RUN_ID WANDB_RESUME
export WANDB_MODE=online
python -u -m pufferlib.flashsac_train train puffer_drive \
  --network drive-encoder \
  --recipe isaaclab \
  --compile-mode default \
  --policy.input-size 64 \
  --policy.hidden-size 256 \
  --buffer-max-transitions 131072 \
  --per True \
  --per-sequence-length 1 \
  --per-alpha 0.4 \
  --per-beta0 0.4 \
  --per-eps 1e-6 \
  --sample-batch-size 4096 \
  --updates-per-receive 2 \
  --vec.num-envs 8 \
  --vec.num-workers 8 \
  --vec.batch-size 4 \
  --env.num-agents 1024 \
  --train.seed 42 \
  --vec.seed 42 \
  --train.total-timesteps 20000000000 \
  --train.checkpoint-interval 1000 \
  --eval.eval-interval 0 \
  --eval.self-play-eval False \
  --eval.human-replay-eval False \
  --eval.render-self-play-eval False \
  --eval.render-human-replay-eval False \
  --env.render-mode 1 \
  --wandb \
  --wandb-project spiced_self_play \
  --wandb-group flashSAC-drive \
  --tag drive64_feature256_PER_b4096_u2_seed42
```

启动应打印`network=drive-encoder`、`batch=4096 updates/recv=2 critic_UTD=2`、`per=True per_length=1`，以及`object_width=64 feature_dim=256 independent=True LSTM=False actor_width=128 critic_width=256`。打印的模型类应为`pufferlib.flashsac_drive.DriveActor/DriveDoubleCritic`，并给出实际参数量。评估关闭，checkpoint每1000平台采集窗口保存一次；正常结束仍保存最终模型。
