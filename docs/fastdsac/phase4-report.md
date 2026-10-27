# FastDSAC 第四阶段报告：PER 接入

日期：2026-10-27；分支：`fastdsac`；阶段起点：`808f53a6`；实现审查截止：`028fffd3`。

第四阶段的实现接线和静态审查已完成，PER 可通过独立配置接入 `native_mlp`、`drive`、`drive_lstm` 三条训练路径。PER 行为按用户确认的 FastTD3 规则对齐，Q、Actor、alpha 使用同一原始 IS 权重；原生 FastDSAC 的逐位置 Gaussian 学习表达式、参数、优化器、更新条件和目标更新规则保留。

本阶段没有导入或执行项目模块，没有构造模型、执行张量计算、运行测试、编译、模拟器、评估或训练。因此这里只确认源码接线和静态对照，不宣称运行正确、学习有效或实测提速。第三阶段之后曾经完成的极小 CPU 检查不包含本阶段 PER，不能作为 PER 验收结果。

## 1. 来源与提交

| 来源 | 固定版本及用途 |
|---|---|
| SPiCED main | `c8ea358305e76615018d7adf1f82a886450f09c5`；环境、组件和平台语义 |
| FastDSAC main | `7c916b430d474ee80df0dc391ddfd1c90c50bbe0`；原生算法 |
| ftlstm-sharedQ | `0a9ffcefee3ee0f2893967b96ad323356e5ca3ec`；FastTD3 PER 行为参考，不是算法继承起点 |

| 步骤 | 提交 | 内容 |
|---|---|---|
| 4A | `91d60422` | 评分、采样、IS、恢复契约 |
| 4B | `314afc78` | 独立段元数据、覆盖失效和优先级采样 |
| 4C | `c5fb0307` | 原始回放接线、有效学习位置和去重历史树 |
| 4D | `6f7aa680` | 复用现有 mean TD 误差反馈 |
| 4E | `8dfa4d00` | Q/Actor/alpha 加权、确定性计算复用 |
| 4F | `028fffd3` | 配置、训练入口、日志和检查点 |
| 4G | 本报告所在提交 | 最终静态审查、统一报告；未新增学习逻辑 |

## 2. 最终 PER 语义

对段 i 的有效学习位置 t，使用本次 Q 更新前的均值和现成的未裁界均值 target：

- `e_t = (abs(Q1_mean_t - y_t) + abs(Q2_mean_t - y_t))/2`，其中 y 包含 FastDSAC 原生熵项、discount 和 bootstrap 规则。
- `p_i = sum_valid(e_t)`，`mass_i = (p_i + eps)**alpha`；不以 Gaussian loss、Q 随机样本或 3-std 裁界 target 评分。
- 全部 ready 段按 `P_i = mass_i / sum(mass)` 有放回抽样。新段使用历史最大 mass，初值为 1；非有限新 mass 回退到历史最大值。
- 同一段重复抽中时，每次抽样保留独立随机动作及误差；反馈只在最后按新 mass 的 amax 合并，允许旧优先级下降。
- `w_i = (N_ready * P_i)**(-beta)`，不按 max、mean 或权重和归一化，不自动裁剪。Q、Actor、alpha 均按 `sum_valid(w_i*loss_t)/N_valid` 归约。
- `per_beta_enabled=false` 传入 weights=None，保留优先级采样；`per_beta0=0` 仅改变退火起点。
- beta 使用累计 received agent slots，含无效槽，线性退火到 1；分母是原生向量迭代预算乘实际 agent 数。同一完整向量返回内只计算一次 beta。
- Q std EMA 保持原生不加权统计，仍按恢复抽样重复计数后的 batch 取均值；本阶段没有另行改变这项算法特征。

原生名义学习预算仍为 `B=N*max(1,floor(batch_size/N))`，每次抽 `B/L` 段。短段和无效位置使实际有效学习量可能小于 B；不补抽、不静默丢弃已经抽中的候选。原生每 agent 均匀抽样与 PER 全局段抽样的分布不同，这是本阶段显式引入的 PER 功能。

## 3. 环境、历史和覆盖

原始经验只写一份，PER 组件只增加段元数据。稳定 agent ID、连续完整向量时钟、绝对 generation 和槽位 owner 联合保护候选；任何必要历史槽被覆盖，候选立即失效，过期反馈明确拒绝。

循环路径目前要求 PER 段长等于平台 BPTT（原项目当前为 32），容量至少容纳一段，B 可被段长整除。学习只发生在有效位置，死亡/无效观测作为必要历史上下文保留。terminal/timeout 不单独清空采集记忆，采集窗口和训练零状态片段语义沿用第三阶段。

默认 `ppo_proxy` 的纯超时 successor 使用当前观测及当前历史节点；不会再次输入当前观测。可选 `final_observation` 保留旧历史上的真实最终观测分叉。普通采集窗口结束后的后继从零记忆开始；超时 proxy、真实最终观测及终止按既定边界分别处理。

本阶段未修改 `delta_local`、DriveTransitions、奖励裁剪、环境动力学、道路类别、采集记忆策略或评估 Actor 行为。PPO 源码仅新增 FastDSAC 专用 CLI 参数，其训练逻辑未修改。

## 4. 计算复用

| 对象 | 实现规则 |
|---|---|
| 原始经验 | 一次写入；抽中段先去重，每个独立学习位置只 gather 一次 |
| 循环历史 | 单个原始观测池；按观测 token 去重编码，按父状态和 token 去重递推；Q 使用联合树裁剪出的视图 |
| Actor | 同一更新内参数未变时，复用唯一状态的表示及 mu/std；target detach，Actor 当前位置保留梯度 |
| 随机动作 | 恢复每次抽样维度后独立调用原生 Gaussian 抽样；不合并随机数 |
| 当前 Q | 相同存储状态/动作计算一次，再恢复重复 loss 与 EMA 计数 |
| 目标 Q | 唯一后继只编码一次，动作相关头保留每个独立随机动作的计算 |
| Actor 所需 Q | Q optimizer 已更新，必须重新计算；仅求均值，跳过未使用的 std 头；临时冻结 Q 参数，保留动作梯度并 finally 恢复 |
| TD 反馈 | 复用本次 Q 均值和 target，Q 更新后立即回调；无额外网络前向、target 或随机采样 |
| 日志 | 输出时才归约已有抽样元数据；不额外扫描候选池或计算 TD |

不同网络参数、Q 更新前后、不同原生归一化统计快照之间不复用表示。计算图仅在当前 learner.update 中存活，不在 replay 内缓存学习特征。上述是静态复用设计，不是吞吐或显存测量结果；FP32/BF16/FP16 的浮点分组差异仍须运行验证。

## 5. 配置、检查点和兼容

`--fastdsac-config` 继续只接受原生 BaseArgs。独立 `--fastdsac-per-config` 开启文件必须显式包含六个字段：`prioritized_replay`、`per_alpha`、`per_beta0`、`per_beta_enabled`、`per_eps`、`per_sequence_length`。未代选运行 alpha/beta0/eps，也未更改学习率、网络宽度、容量、warmup、num_updates 或 policy_frequency。

新运行不提供 PER 文件时保留无 PER 路径；加载不提供时继承检查点回放设置。显式关闭文件只写 `{"prioritized_replay": false}`。循环段长、容量和 B 的不兼容组合在网络/replay 分配前拒绝，不自动改参数。

新保存 schema 4，记录回放设置、采样/评分/加权版本及 beta 进度来源；schema 1/2/3 明确解释为无 PER。resume 要求 PER 设置一致，恢复学习状态和累计 received；weights 可显式切换 PER 设置作为新实验，计数归零。

恢复仍新建环境、空 replay 和零采集记忆，并重新预热；缺少原始经验时不单独恢复段优先级。覆盖/非有限反馈等 replay 会话计数重新开始，不宣称环境精确续跑。评估读取相同 Actor，无需创建回放。

日志覆盖 ready 段数、beta 和进度、历史最大 mass、覆盖失效/过期反馈/非有限回退，以及最后一次当前抽样的概率/IS 摘要、重复段数、有效和唯一位置数；已有实际 Q/Actor 样本 UTD 保留。未发生当前学习时不沿用旧抽样摘要。

## 6. 静态审查证据

| 对照组 | 结果 |
|---|---|
| 4B 元数据与 FastTD3 公式对照 | 23 项匹配；无差异 |
| 4C 去重历史、边界及旧路径对照 | 35 项匹配；无差异 |
| 4E 原生表达式、IS 和复用对照 | 29 项匹配；无差异 |
| 4F 配置、派发、恢复与旧调用对照 | 32 项匹配；无差异 |
| 4G 阶段三/固定上游及反馈链路对照 | 32 项匹配；无差异 |

这些项目有重叠，均为字节、AST 或源码结构对照，不是单元测试。4D 反馈在最终源码上重新核对：双 Q mean residual 表达式、无额外网络/随机调用、Q 后立即 pop 回调、有效位置映射和一次 sampler.update。

最终确认：networks.py 与固定 FastDSAC 上游逐字节一致；BaseArgs 与上游 AST 一致。原生 normalizer/replay 工具、Drive 编码器、已有网络构造、采集器、动作转移和评估文件相对第三阶段保持不变；优化器、scheduler、Q std EMA、Polyak 和原生目标辅助函数 AST 保持一致。无 PER 的学习表达式及训练调用保留，所有登记 Python 接口均可作 AST 解析。

## 7. 未完成的运行验收及 benchmark 限制

- 尚未验证 PER 概率/权重实算、覆盖/短段/mask、重复反馈、树递推及反向梯度数值；尤其第三阶段的小检查没有覆盖当前历史树和 PER 计算适配器。
- 尚未验证 AMP、torch.compile/CUDA Graph、预先保留的 Actor 计算图及实际峰值显存、吞吐、检查点读写恢复。静态审查不能替代这些结果；未自动关闭原生 AMP/compile 参数。
- 循环路径只支持已明确的 L==BPTT、完整稳定 ID 向量、单设备和对称观测；不自动扩展到任意段长、多步、DDP 或任意异步返回。
- PPO 现有源码虽然计算 PER 权重，但没有将 mb_prio 用于 loss；本阶段没有改 PPO。FastDSAC 以 FastTD3 的实际加权行为对齐，因此平台功能已接通，不代表三种算法采样分布、权重用法或统计量已经完全一致。
- PER 数值配置和正式实验预算尚未冻结，没有算法效果或公平对比的运行结论。后续极小运行检查须另行确认范围；未授权训练或额外实验。

接入规格见 [phase4-contract.md](phase4-contract.md)，参数接口见 [configuration.md](configuration.md)，来源和阶段状态见 [sources.json](sources.json)。
