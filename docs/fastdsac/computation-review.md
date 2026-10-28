# FastDSAC 等价计算优化（2026-10-28）

基准为 fastdsac@6b82ee64。本轮只删除不影响算法的重复工作，没有调整参数、采集/采样概率、损失权重、优化器、更新频率、target 更新、scheduler、归一化更新顺序、记忆清零、超时规则或 checkpoint schema。

## 修改

1. 双 Q 共用目标均值与目标采样值的计算，分别保留各自的标准差边界截断；两路随机 Q 采样仍独立，调用顺序不变。复用已有 target_bounds，不再保留未使用的 compute_target_q 副本。
2. 所有 Actor 更新只请求 Q 均值，跳过不参与损失的 Q 标准差分支。暂时冻结 Q 参数，保留 dQ/da，使 Actor 正常反向；finally 恢复每个参数原有 requires_grad。Q 优化后仍重新计算 Q 表示/输出，不使用更新前的值代替。
3. 普通 LSTM 回放按 (agent、绝对时间、观测类型) 去重原始观测，按 (父状态、观测) 合并相同前缀。当前/后继 Q 各用必要视图，Actor 在同一更新内共用联合历史。保留原采样顺序、重复学习样本的损失次数及每个位置的独立高斯随机采样，不缓存跨更新的可训练特征。
4. RecurrentBatch 只增加可选的批内原始 actor_plan；未提供计划的手工/旧 packed batch 继续走兼容路径。新字段不写入 checkpoint，不修改网络参数布局，PER 原有树及优先级接口保留。

## 验证

- 原生 networks.py 逐字节、BaseArgs AST 与上游相同。固定 RNG、CDQ 开/关的原始上游更新函数对照均通过：损失差 0，更新后参数完全一致（CPU FP32）。
- 普通 LSTM 与优化前基准逐项比较采样数据、当前/后继状态、损失、模型参数及 RNG，覆盖环形覆盖、无效位置、真终止、ppo_proxy、真实最终观测和记忆窗口边界。样本/顺序及更新后 RNG 完全一致；浮点差来自 fused LSTM 与共享 Cell 展开的运算布局，未改方程。

| 合成批次 | Actor 编码行数：旧→新 | 最大损失差 | 最大参数差 |
|---|---:|---:|---:|
| BPTT=4，ppo_proxy，23 个有效位置 | 125→15 | 2.33e-9 | 4.25e-7 |
| BPTT=4，最终观测，23 个有效位置 | 131→18 | 1.49e-8 | 1.55e-7 |
| BPTT=32，最终观测，29 个有效位置 | 773→75 | 5.96e-8 | 5.85e-7 |

- 8 项 CPU 回归通过；新增检查验证 Q 均值与动作导数完全一致、Actor 阶段不执行 Q.std 及 Q 参数 backward、超时/窗口状态保持正确。21 项源码对照确认损失表达式、优化器/裁剪调用、随机 Q 采样、软更新与 scheduler 未改。
- native_mlp / Drive / Drive+LSTM 各含 uniform / PER 的六组真实仿真短程回归通过，每组仅 14 或 34 个向量步，均实际执行 Q、Actor、alpha 更新并保持检查点/推理/导出可用。
- RTX 4060 Laptop GPU、BF16、原生 compile=True / reduce-overhead 下：普通 LSTM 12 个向量步、PER 32 个向量步均通过，各实际执行 2 次 Q 与 1 次 Actor/alpha 更新，损失有限。GPU 仅验证运行正确性，没有声称逐位等价。

没有进行长训练或生产规模吞吐测量。上述编码行数是测试批次的实际调用计数，不代表固定比例的速度提升；新树结构本身也有索引构造开销。环境、评估、日志横轴及原生参数未改，不将去重解释成改变有效训练样本量。

普通循环回放的 replay/current_history_tokens 和 replay/successor_history_tokens 现按实际唯一状态节点计数；其他采样、损失位置和训练进度计数不变。旧验收证据保留为基准快照，本轮证据与源码 SHA256 见 [computation-evidence.json](computation-evidence.json)。

回归命令：`python -m unittest tests.test_fastdsac_acceptance tests.test_fastdsac_computation -v`。
