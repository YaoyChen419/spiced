# FlashSAC：直接迁入官方源码的边界

官方固定版本：Holiday-Robot/FlashSAC@87edc9061150ae9e962dd84e6544e27a1554b3ab。
源码地址：https://github.com/Holiday-Robot/FlashSAC/tree/87edc9061150ae9e962dd84e6544e27a1554b3ab
逐文件差异见同目录 flashsac_upstream.patch；它比较官方源码与本项目迁入文件，而非两个本地版本。

## 实际调用链

```
SPiCED collector / sequence replay / PER
  -> Learner.update（只打包数据、计数和映射日志）
  -> native.agent._update_networks（直接摘取官方函数）
  -> native.update.update_actor / update_temperature / update_critic / update_target_network
  -> native.network_wrapper.Network（官方优化器/调度/权重归一化/EMA容器）
```

初始化直接调用官方 _init_flashsac_networks；采集直接调用官方 _sample_flashsac_actions；
归一化直接调用官方 RewardNormalizer.update_reward_stats / normalize_rewards。
learner.py 中不再定义 actor/critic/温度损失，不再写 backward、优化器step、Adam构造或目标EMA。
原先手写学习器及重复的 native/targets.py 已移除。

## 迁入文件及唯一允许的差异

| 本地 native/ 文件 | 官方来源 | 本地差异 |
| --- | --- | --- |
| update.py | agents/flashSAC/update.py | 导入/Batch类型接口；5处网络前向补充LSTM上下文及current/next选择；PER的critic权重与脱离梯度的KL优先级输出 |
| agent.py | agents/flashSAC/agent.py 的配置类及顶层函数原文 | 提取所需定义，未迁入官方环境/训练框架；构造器传入Drive环境；PER允许actor/温度使用独立均匀批次 |
| network_wrapper.py | agents/utils/network.py | 来源注释，无函数体改写 |
| network.py | agents/flashSAC/network.py | 导入路径；critic输入允许已带双Q轴的独立Drive/LSTM表示，后续网络原文不变 |
| layer.py | agents/flashSAC/layer.py | 导入路径及来源注释 |
| distribution.py | agents/utils/distribution.py | 来源注释 |
| reward_normalization.py | agents/utils/reward_normalization.py | 来源注释，官方compile装饰器保留 |
| scheduler.py | agents/utils/scheduler.py | 来源注释，完整官方文件 |

表中所有官方路径相对于 flash_rl/。
PER关闭时直接执行官方原句 critic_loss = ce_loss.mean()；不开启独立actor批次扩展。
LSTM适配只生成当前/下一状态的表示和有效位置，不改损失、TD目标或优化规则。
target和online critic各自使用自己的Drive/LSTM参数；下一状态沿共同历史分支展开。
异步ID只用于收集LSTM状态、奖励统计的gather/scatter和选取发送动作；
官方探索函数始终接收全车辆向量，保留全批共享噪声周期，不再手写噪声公式。

官方base的一阶TD及已选定的官方并行样本UTD=4/2保持不变；20B预算、seed、
Drive任务和共同LSTM规则沿用项目。不能称为完整复刻官方IsaacLab实验参数。
算法网络头仍为官方actor128/critic256/两个block/101bins[-5,5]，不增加raw-state旁路。

## 静态检查与使用边界

静态AST比较逐项剥离表中明确列出的接口和PER差异后，8份文件与官方原文一致；
另检查learner仅调用官方初始化、更新和探索函数，没有自写优化步骤。
此次没有导入项目、运行测试、编译扩展、仿真或训练；这不等于运行验证或收敛证明。

检查点格式升级为v3。旧v1/v2不能作为本版本的续训基线；旧run也不能补记为直接源码迁移实验。
新实验使用新run及checkpoint路径，例如 experiments/flashSAC_direct_v3_PER_UTD4_seed42/latest.pt。
不需要重编译Drive；启动入口及已确认的训练参数不变。
