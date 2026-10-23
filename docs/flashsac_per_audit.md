# Native FlashSAC PER：接口、语义与计算开销审查

审查基线：`bf5ac5ec7a243b9be33be2906a39b1340cee6e72`。仅源码、AST和差异检查；没有运行测试、模拟器、训练或性能基准。以下不构成 CUDA 运行、学习收敛、实际 SPS 或 W&B 云端接收的保证。

## 修正的具体问题

1. 原生采集每 recv 只使用当前4096个槽位的动作，却对全部8192个槽位执行策略网络。现在只对当前 ids 执行 get_mean_and_std(training=False)，在小型输出表中填回结果，仍调用原生采样函数。噪声随机张量尺寸、全局缓存和重复计数保持原规则；非当前 ids 的输出会被丢弃。依据是原生 UnitBatchNorm 在 training=False 时读取 running statistics，策略均值/标准差计算无随机采样、无跨样本统计更新。此优化不适用于训练态 BatchNorm，也不用于 Drive/LSTM 路径。不能由推理行数减半推断总 SPS 翻倍；不同 GEMM 批尺寸也不保证逐位相同。
2. PER Actor 独立均匀 batch 原来读取完整六字段。现在只取 observation/next_observation，BC开启才取action，不读取reward、terminated、truncated；按原生 actor_observation_dim 提供 Actor 输入视图。采样分布及样本数保持不变。
3. PER诊断原来每个标量分别读回CPU，现在合并为一次张量传输，仍按每次更新汇入原有日志均值。原生损失标量转换和有限性校验仍可能同步；没有宣称消除了所有同步。
4. 完整学习恢复现在要求奖励预处理一致，避免把旧未clip的奖励统计与当前clip配置混用；仅加载策略仍允许作为显式迁移。优先级恢复增加max_error/beta有效性校验。

## 逐项接口和算法语义

| 环节 | 源码结论 |
|---|---|
| 开关 | native默认PER关闭；`--per True --per-sequence-length 1`开启逐transition采样；native拒绝PER片段长度32。循环路径仍使用旧32步片段。 |
| 回放行 | 按全局agent ID配对，剔除无效成熟记录；逐步clip后按原生公式聚合3-step；底层n_step=1仅用于存储，不再叠加一次3-step。 |
| 环形覆盖 | 新记录覆盖对应槽位后重置其优先级为历史最大值；未写入槽位不参与采样。 |
| 分布 | `P(i)=(KL_i+eps)^alpha/sum_j (KL_j+eps)^alpha`，有放回采样；重复索引按最大KL合并更新。 |
| IS | `w_i=(P(i)/P_min)^(-beta)`等价于全池最大权重归一化；Critic交叉熵逐条加权后取均值。beta按agent steps线性从beta0到1。 |
| 优先级 | 同一Critic前向已经计算的CE减去目标熵，得两路分布KL的均值，无额外网络前向；优先级detach，不反向传播。 |
| Actor/温度 | 使用独立均匀样本，保持原生Actor目标及由其熵计算的温度更新；Actor仅在原生延迟条件满足时采样/更新。 |
| 更新顺序 | 复用原生agent.update和_update_networks的私有函数命名空间，仅替换Actor取样及Critic加权入口；顺序为Actor→温度→Critic→target；没有修改vendor或全局monkey patch。 |
| 设备 | 优先级与索引位于回放设备；IS权重和Actor样本转到learner设备。 |
| 保存 | --save-replay同时保存原生数据文件与.per.pt；完整恢复校验原生配置、PER参数、奖励预处理以及槽位与优先级一致性。 |
| W&B | environment字段仍按SPiCED报告均值；仅增加flashsac/per/*。agent_steps与wandb.log的step参数使用相同global_step，累计recv mask.sum()并包含初始化recv；自定义面板横轴仍由面板选择，不能据源码确认所有云端面板。 |

## 必须保留或仍存在的成本

- Actor的独立均匀批次是当前PER设计的一部分；复用Critic的优先样本会改变Actor状态分布。
- 原生Critic/target把当前与下一状态拼为2B，共用BatchNorm批统计。只计算被loss直接取用的一半会改变原生算法，不能作为冗余删掉。
- PER增加CDF、KL优先级与权重运算。当前CDF在回放设备上全池扫描，复杂度O(N+B log N)，不是sum-tree；每次更新优先级都可能改变分布，不能跨更新复用旧CDF。它不在CPU循环扫描，但也不是零额外开销。没有性能测量，不能认定它比树实现更快。
- 原生异步n-step适配仍使用官方存储插入过程，其中有张量复制；本次没有替换底层存储实现。
- IS只校正损失采样权重，不会把优先采样的BatchNorm统计变回均匀统计。因此这是显式PER扩展，不是原生算法的完全等价执行。

当前正式配置保持batch4096、updates/recv2、recv4096、名义Critic样本UTD2、Actor样本UTD1、容量131072、warmup100000、3-step、奖励clip和原生归一化。没有接入Drive/LSTM，没有改网络宽度或优化器公式。
