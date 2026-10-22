# 2.7：算法接入静态审查

> 当前更新：已接入32步片段PER并将容量设为262144；最新参数、修改边界及未验证项见 [flashsac_per.md](flashsac_per.md)。下文含该阶段的历史记录。

审查范围：`flashSAC-manual` 的未提交源码；不执行模型、配置、仿真或测试。
官方基准：Holiday-Robot/FlashSAC，提交 `87edc9061150ae9e962dd84e6544e27a1554b3ab`。

## 结论

已完成本轮源码审查，发现并修正一处归一化器状态传递遗漏。
当前静态调用链符合“平台组件保持功能、算法计算直接复用官方”的接入范围。
这不等于运行验证通过，也不等于当前已可正式训练。

## 审查结果

| 部分 | 源码证据与结论 |
| --- | --- |
| 更新算法 | `FlashSACLearner.update → super().update → FlashSACAgent.update → _update_networks`。官方 actor/temperature/critic/target 更新函数未修改。 |
| 损失与目标 | actor 目标、分类 critic 交叉熵、熵目标、gamma**n_step、terminal/bootstrap、BC 项均由官方函数计算，没有 PPO GAE、clip reward、value loss 混入。 |
| 更新顺序 | actor 在更新计数取模为 0 时执行（含第 0 次），随后 temperature，再 critic，再目标 EMA；未自行重排。 |
| 优化器 | 官方 Adam 参数、LambdaLR 与原调度函数、AMP/GradScaler、原生权重归一化/EMA 保留。构造接口收集完整 actor/critic 参数，包含各自 Drive/LSTM；实际梯度尚未运行检查。 |
| 共享组件 | `_DriveFeatures` 继承原 Drive，只改输出接口；实例化原 Recurrent/LSTMWrapper。ego/partner/road 编码、one-hot、max pooling 和 LSTMCell/LSTM 保留，未用原生 MLP 替代它们。 |
| 独立参数 | actor 一套、critic 两套、target critic 两套组件；目标初始化复制 online，EMA 包含目标 Drive/LSTM 参数。符合用户允许独立参数的范围。 |
| critic 副本 | constructor 的 AST 与官方相同；forward 输入准备之后的全部计算 AST 相同。唯一差别是接受每路 Q 各自的编码特征，再拼接同一动作。不是直接执行未经适配的官方 critic 类，不能把这点隐去。 |
| 记忆 | 采集按平台整窗边界清零，不因 done 清零；回放训练从原 PPO 的 rollout_horizon 对齐片段起点重建。原始观测历史重新前向，不复用旧参数生成的 latent。 |
| 原生 2B 语义 | actor/critic 的当前＋下一观测排列保持官方顺序；补上的上下文与之对应。只有真实查询特征进入原生 head/BatchNorm/loss，历史补齐位置不当作额外学习 batch。 |
| 异步配对 | send 时按全局 agent ID 保存 obs/action/记忆标记，recv 只配对 pending ID；共享导出按同一 worker 选择和行序读取，复制后再允许下一次 send。 |
| 最后观测 | C 重置前另存 final observation，保持原重置顺序；Python 换图前保留经验字段。TD 使用 final observation，后续采集使用重置后的观测。 |
| 终止/截断 | terminal 与 truncation 分开运输；原生 n-step 在二者处切断累加，官方 TD 仍仅用 terminated 关闭 bootstrap。没有用 PPO 的近似截断价值替代真实最后观测。 |
| 回放 | 官方均匀索引采样和 n-step 函数复用；按同一 agent 的时间顺序组窗。内部索引环的 n_step=1 仅存储已聚合记录，学习 cfg.n_step 保持真实配方 n。无效缺口前不拼出跨缺口 n-step。 |
| 训练参数 | base/MuJoCo/IsaacLab 固定脚本参数从官方文件提取；学习 batch、回放预热/容量/设备、n-step、学习率端点、head 宽度不改。3.4 用户已选择 recipe 默认 isaaclab。 |
| 交互映射 | 已按用户确认：每 recv 使用官方每交互更新次数。按实际 agents_per_batch 重组官方学习率总步数公式。采样 UTD 因接收宽度而变化，不能宣称等于论文实验的 UTD。 |
| 仿真边界 | 当前差异不改奖励、动作缩放、动力学、任务条件或重置条件；连续 delta_local 的 Box 形状修正为 C 实际读取的 3 维。最终观测额外计算仅写独立缓冲。邻域查询只读缓存；零观测噪声时不会额外取随机数。 |

## 修正：无效 done 行仍需更新归一化器的累计状态

原采集适配只向 RewardNormalizer 传有效行。removed agent 的后续 terminal 占位行、
其世界重置行被排除后，G_r 可能保留上次有效终止奖励，带进下一场景。

修正位于 `FlashSACCollection._observe`：无效 done 行只调用官方
`_update_reward_stats` 更新对应 ID 的 G_r，不将这些占位行计入运行均值、方差或最大回报。
有效行仍调用官方 `RewardNormalizer.update_reward_stats`，每条有效经验只统计一次。
官方公式没有复制改写；本轮没有改仿真文件。

## 保留的边界与未验证项

- 当前最终观测导出要求 partner 观测噪声为零；非零时明确报错，不能声称支持全噪声配置。
- 官方 types 对 JAX 的导入依赖仍存在；本轮没有安装包或改环境。
- compile/AMP、CUDA 内存及吞吐、实际梯度、长时间学习效果均未验证。
- 回放的容量限制学习记录数；原始历史、待完成 n-step 和 Python 元数据另占内存。
  不因未经测量的内存压力擅自缩小官方容量或 batch。
- 日志评估保存阶段未完成；当前入口会拦下 W&B、评估和 checkpoint 加载请求。
  仅原生 checkpoint 方法存在不代表平台保存/恢复路径已接好。
- 未引入 PER。未提交、推送或启动训练。

官方代码：[agent.py](https://github.com/Holiday-Robot/FlashSAC/blob/87edc9061150ae9e962dd84e6544e27a1554b3ab/flash_rl/agents/flashSAC/agent.py)、
[update.py](https://github.com/Holiday-Robot/FlashSAC/blob/87edc9061150ae9e962dd84e6544e27a1554b3ab/flash_rl/agents/flashSAC/update.py)、
[torch_buffer.py](https://github.com/Holiday-Robot/FlashSAC/blob/87edc9061150ae9e962dd84e6544e27a1554b3ab/flash_rl/buffers/torch_buffer.py)。
