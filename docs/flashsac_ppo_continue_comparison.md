# FlashSAC 与 ppo-continue：接入状态和参数传递

> 当前更新：已接入32步片段PER并将容量设为262144；最新参数、修改边界及未验证项见 [flashsac_per.md](flashsac_per.md)。下文含该阶段的历史记录。

## 对照依据

通过 GitHub 读取 YaoyChen419/spiced 的 ppo-continue；不以未找到的 ppo-baseline 代替。
当前 FlashSAC 是 WSL `spiced-flashSAC-manual` 的未提交工作树。

已核实文件 blob：

- 双方 drive.ini 相同：bfe422a6027cc1282ade76d4401201f6d2ab97ed。
- 原 Drive 编码器 ocean/torch.py 相同：0d4d618cea38bd419bc5d4b2b62d8c978da16715。
- 原 LSTMWrapper models.py 相同：0893a9db47171c59d396cbf207bd2d56ea9600e9。
- ppo-continue 的 drive.h 与迁移 main 基线相同：9f9228d0cdd55b8237d57173ef17e208bdfbec16。
  FlashSAC 当前版本在其上增加可选的 final-observation 导出，不重写动力学或奖励。
- vector 的源基线相同；FlashSAC 增加可选经验导出，recv 原七元组保持不变。

算法、采集回放、日志、评估、保存加载的代码接线已完成；仅静态检查。
未做实际训练、指标联网或保存恢复测试；JAX 依赖、显存容量等运行边界仍未解决。

## 参数怎么传

| 类型 | ppo-continue | flashSAC-manual |
| --- | --- | --- |
| 入口 | puffer train puffer_drive，等价 python -m pufferlib.pufferl train puffer_drive | python -m pufferlib.flashsac_train train puffer_drive |
| 参数加载 | default.ini → drive.ini → CLI 覆盖 | 同样加载平台配置；PPO 优化键被过滤；原生算法参数另由官方配方载入 |
| 环境/vector/Drive/LSTM | --env.*、--vec.*、--policy.*、--rnn.*、--rnn-name | 同名传递，原组件继续使用 |
| 实验参数 | --train.seed、--train.device、--train.total-timesteps、--train.data-dir | 同名传递 |
| 采集窗口 | --train.batch-size 524288 | 同值，只控制共同平台采集/记忆窗口，不是 SAC 学习 batch |
| LSTM 训练片段 | --train.rollout-horizon 32 | 同值，原片段记忆规则 |
| 实际学习 batch | --train.minibatch-size 32768（默认） | 官方 sample_batch_size=2048，不能用 PPO minibatch 参数覆盖 |
| gamma | --train.gamma 0.99 | 从官方配方取得0.99；当前入口不接受 --train.gamma |
| 学习率/优化规则 | --train.learning-rate、--train.update-epochs、--train.clip-coef 等 | 原生配方自动提供；不接受这些 PPO 选项 |
| 原生配方 | 无 | --recipe isaaclab，已是用户选定默认值 |
| 更新次数 | PPO 对 rollout 做优化 | 默认每 recv 2次；若显式覆盖用 --updates-per-receive，并标为额外覆盖 |
| 保存间隔 | --train.checkpoint-interval 500 | 同名、同为平台采集窗口数，不能误写成 agent_steps 间隔 |
| 评估间隔 | --eval.eval-interval 500 | 同名、同为采集窗口数 |
| W&B | --wandb、--wandb-project、--wandb-group、--tag | 同名参数和平台 logger，环境指标仍为 environment/*、评估为 eval/* |
| 回放落盘 | PPO 原 rollout 保存规则 | --save-replay；需要恢复成熟回放时用 --restore-replay |

不要向本版 FlashSAC 传旧迁移的 --algorithm flashsac、--utd、--sample-batch-size，
也不要传 --train.minibatch-size、--train.update-epochs、--train.learning-rate。
本版原生参数目前通过 recipe 取得，没有把旧版大量算法 CLI 当作有效接口保留。

## 三种 batch 的区别

1. 524288：共同平台一次采集窗口的经验位置总量；PPO 用它构造当轮 rollout，FlashSAC 用它保持记忆窗口。
2. 32768：PPO 的优化 minibatch。
3. 2048：当前 FlashSAC 的原生回放采样 batch。

PPO 当轮524288个1125维 float32 观测，元素量约2.20 GiB；不是1000万条长期回放。
FlashSAC 当前容量262144条；两份观测的元素量估算约2.20 GiB，实际历史引用和采样临时量另计，不能视为实际显存。
这些是静态数据量估算，不是实测峰值显存。

## 配置值相同，但有三处实现/评估协议尚未统一

1. ppo-continue 普通 train 路径：PuffeRL 中 random.seed、np.random.seed、torch.manual_seed 被注释；
   load_policy 直接构造网络。sweep 路径另有显式 seeding，不能拿来证明普通 train 已设置全局 seed。
   环境 reset 仍接收 train.seed。FlashSAC 则按原生规则显式设置这些全局种子。
   因此两边传 seed=42，不等于普通 PPO 的模型初始化已被固定到42。
2. PPO Evaluator 使用 Normal 采样再 clip；FlashSAC 使用官方 temperature=0 确定性动作。
   这是动作评估协议差异，当前没有擅自修改 PPO。
3. ppo-continue 的 human-replay 关闭渲染时会用 render_env_idx=None 索引 terminals，可能报错；
   外层 catch 又可能把该错误作为 Render failed 吞掉。FlashSAC 分支已加非 None 判断。
   worst 类渲染预跑缺 mode 和 WOSAC 合并位置的修正也仅在新分支，不应混用旧版异常结果。

要形成严格 PK，需要先确定上述两种动作评估协议怎么统一，并把共同的种子/评估接口修正落实到比较基线。
这不要求把 PPO 与 SAC 的原生 batch、优化次数或回放参数改成一样。本轮只对照，不修改 PPO 分支。

## 参数写法示例（静态核对，未运行）

在各自代码分支/目录中运行相应入口。共享参数可用同一个 Bash 数组表达：

```bash
COMMON_ARGS=(
  --wandb
  --wandb-project spiced_self_play
  --rnn-name Recurrent
  --vec.num-envs 8
  --vec.num-workers 8
  --vec.batch-size 4
  --vec.seed 42
  --env.num-agents 1024
  --env.render-mode 1
  --train.seed 42
  --train.total-timesteps 20000000000
  --train.batch-size 524288
  --train.rollout-horizon 32
  --train.checkpoint-interval 500
  --eval.eval-interval 500
)

# ppo-continue 代码目录：保持其本身 PPO 超参数
python -m pufferlib.pufferl train puffer_drive "${COMMON_ARGS[@]}" \
  --wandb-group ppo-continue --tag ppo_continue_seed42

# flashSAC-manual 代码目录：保持官方 IsaacLab 算法配方
python -m pufferlib.flashsac_train train puffer_drive "${COMMON_ARGS[@]}" \
  --recipe isaaclab \
  --buffer-max-transitions 262144 --per True --per-sequence-length 32 \
  --per-alpha 0.4 --per-beta0 0.4 \
  --wandb-group flashSAC-manual --tag flashSAC_manual_isaaclab_seed42
```

这里 env.render-mode=1 是无可见窗口模式，**不是完全关闭评估视频计算**。
上面没有给双方强行追加 render-*-eval=False，避免把已知会出错的 PPO 评估路径当作正确命令。
共同评估接口修正后，才适合给双方同时追加：

```bash
--eval.render-self-play-eval False --eval.render-human-replay-eval False
```

新分支尚未推送，且依赖、显存和运行验证未完成。这些是参数传递示例，不是已验证的正式训练发布命令。

来源：[ppo-continue配置](https://github.com/YaoyChen419/spiced/blob/ppo-continue/pufferlib/config/ocean/drive.ini)、
[普通训练入口](https://github.com/YaoyChen419/spiced/blob/ppo-continue/pufferlib/pufferl.py)、
[原评估器](https://github.com/YaoyChen419/spiced/blob/ppo-continue/pufferlib/ocean/benchmark/evaluator.py)。
