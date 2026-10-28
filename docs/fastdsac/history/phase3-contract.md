# 第三阶段结构与记忆契约：3A

> 本文保留 3A 契约及已明确的接口修订；最终接入状态、证据和限制见[第三阶段报告](phase3-report.md)。

日期：2026-10-27；分支：`fastdsac`；起点：第二阶段收尾 `4f6a6d83`。

状态：本步只确定结构和数据契约，尚未实现第三阶段功能。未修改 Python/C/配置实现，未导入项目模块、实例化模型、运行测试、编译、模拟器或训练。后续每步简短说明，阶段结束统一报告。

## 1. 已确认的基线

- 保留 `native_mlp`、`drive`，新增显式 `drive_lstm` 变体；原生 FastDSAC 计算来源及第二阶段组件边界继续有效。
- SPiCED main 固定为 `c8ea358305e76615018d7adf1f82a886450f09c5`；FastDSAC 固定为 `7c916b430d474ee80df0dc391ddfd1c90c50bbe0`。
- 参考 `ftlstm-sharedQ@0a9ffcefee3ee0f2893967b96ad323356e5ca3ec` 已核对的记忆语义，不继承其 C51、Tanh 策略头、PER、回放抽样概率、学习间隔和网络宽度。
- BPTT=32；采集记忆窗口阈值为 524288 个观测槽。它们不是 FastDSAC 的 batch_size、learning_starts 或更新预算。
- 新主对照采用 PPO/FastTD3 的前一状态超时近似；真实最终观测保留为独立可选语义，不能混用或据此声称算法性能提升。
- 单步 TD、Gaussian 策略及 Q、目标动作变换/log-prob、损失、alpha、Q std EMA、optimizer、scheduler、Polyak 规则保留。FastDSAC 自带参数不主动调整。

## 2. 网络和状态归属

```text
Actor：Actor 独立 DriveEncoder → Actor LSTM → 原生 fc_mu / fc_log

Critic：Q1/Q2 共享 DriveEncoder → 共享 Q LSTM
                                  ├→ 拼接动作 → 独立原生 GaussianQNetwork #1
                                  └→ 拼接动作 → 独立原生 GaussianQNetwork #2

Target Critic：独立目标编码器 + 目标 LSTM + 两个目标 Gaussian Q
```

| 项目 | 来源与约定 |
|---|---|
| 编码器对象支 I | 继续使用平台 policy.input_size，现有值 64 |
| Actor 编码输出 / LSTM 输入与隐藏宽度 | 均为原生 actor_hidden_dim//2；现有 512 派生为 256，不回写算法参数 |
| Actor 输出分支 | 保持原生 Ha//2→Ha//4→动作维数的两套分支，现有 256→128→3 |
| Q 编码输出 / LSTM 输入与隐藏宽度 | 均为平台 policy.hidden_size，现有值 256 |
| Q 后续网络 | 保留原生 critic_hidden_dim，现有 1024，不因接入 LSTM 调成 256 |
| Actor / Q 记忆 | 两套独立权重；不互相复用隐藏状态 |
| Q1 / Q2 | 共享编码器和 LSTM，后续 Gaussian Q 网络独立 |
| 目标 Q 记忆 | 参数独立；沿用在线参数初始化复制及原生 Polyak 更新，不直接复用在线 h/c |
| actor_detach | 循环分支参考 FastTD3 复用在线 Actor，在 no_grad 下采集，保留 LSTM/Cell 的 Parameter 绑定；非循环分支保持原生 from_module 参数数据共享；不是目标 Actor |

采集只需维护 Actor 的逐 agent h/c；训练中的 Actor/Q/target Q 各自根据同一份原始历史、各自当前参数重新展开，不把采集 Actor 状态当成 Q 状态，也不回放旧参数产生的训练 h/c。

组件同时提供单步 LSTMCell 与序列 nn.LSTM 路径，两者绑定同一套 weight_ih、weight_hh、bias_ih、bias_hh 参数。布局转换可以适配，不能改变递推公式。短片段只展开真实上下文，padding 不作为真实观测前推。

## 3. 初始化与归一化

- `drive_lstm` 的编码器匹配原生 LSTMWrapper 的有效编码初始化：矩阵 orthogonal gain=1，bias=0，LayerNorm 的一维尺度保持原值。这与第二阶段无 LSTM 的编码器 gain=sqrt(2) 明确区分，记录为组件初始化规格。
- nn.LSTM 使用原生组件的 PyTorch 默认初始化；LSTMCell 与其共享参数，不另外训练一套 Cell 参数。
- 不直接套用会遍历整个 policy 并重新初始化所有矩阵/偏置的 PPO Wrapper。FastDSAC 输出头、Gaussian Q 网络及它们的原生初始化规则保留，不接受 Wrapper 的批量 gain=1 覆盖。
- 原生 Actor 最后层 uniform(-0.001,0.001)、均值 bias=0、log_std bias=用户 log_std_init 保持不变。
- Drive/LSTM 要求显式 obs_normalization=False，继续使用环境缩放及原生编码器 LayerNorm；不新增归一化层、额外输入、burn-in 或辅助损失。

## 4. 采集记忆和窗口

1. 采集开始时全部 h/c 为零，按稳定全局 agent ID 存取；收发顺序不得成为状态索引。
2. 所有实际观测槽都用于记忆前推，包括死亡/被 loss mask 排除但仍属于平台上下文的观测；不能沿用第二阶段只对 active 槽调用策略的处理。物理槽 mask、terminal/timeout 和 loss validity 分别保存。
3. terminal 或 truncation 不单独清空 h/c。环境 reset 后的新场景观测按参考项目的协议继续承接采集记忆，直到采集窗口结束。
4. 每个采集行累计到 32 步后才增加完整行计数；完成行的观测槽累计达到 524288 才关闭窗口。无效/死亡上下文仍计入槽数，不用有效学习样本数、recv 次数、Q 更新次数或固定逻辑步数替代。记录实际完成槽数，不能静默改阈值或并行数。当前完整向量入口要求窗口至少容纳每 agent 一个完整 BPTT 行（W>=N×32，对应 PPO 的总 agent 不超过采集行数条件）；不满足时明确报错。
5. 窗口末动作对应的 transition 属于旧窗口；先保留其观测、动作、标志和旧窗口有效性，再在下一次动作前使用零 h/c。窗口边界写入独立 memory_end，不能伪造 terminal/truncation。
6. 对齐参考项目窗口结束时清空逐 agent dead 有效性记账的处理，同时不修改 C 中实体的 removed 状态或物理环境。与第一、二阶段持续到环境 reset 的 dead 跟踪差异要在 3C 明确实现和记录，不能把“h/c 清零”偷偷当成“物理实体复活”。窗口首步的有效性按锁定基线及真实事件逐项核对，不能顺手修正共同基线行为。
7. 当前继续只支持完整向量返回，不引入 partial async。参考分支迟到 worker 的规则仅作为边界约束：旧动作返回之前不能把其 transition 记为新窗口；不为当前同步完整返回额外搭建无用的异步机制。

BPTT=32 不等于采集 h/c 每 32 步清零。采集可以跨多个 BPTT 行携带状态，训练片段按原项目从零展开；这项采集/训练初始化差异明确保留。

## 5. TD 边界和超时模式

设 A 是执行动作前的观测，B 是执行动作后、reset 前的真实最终观测，C 是 reset 后新场景观测。

| 事件 | 默认 ppo_proxy 的 TD 后继表示 | 记忆处理 |
|---|---|---|
| 正常 transition | 当前训练历史接真实下一观测 | 正常延续 |
| 普通后继跨采集记忆窗口 | 下一观测从零 h/c 计算 | 不将 memory_end 当作 TD terminal |
| 纯 timeout / 地图截断 | 使用 A 对应的当前历史表示，不使用 B 或 C | bootstrap 使用旧历史；下一次采集仍处理实际返回观测 |
| terminal 与 timeout 同时出现 | terminal 优先，bootstrap=0 | 采集 h/c 仍只按记忆窗口协议处理 |
| 纯 timeout 与记忆窗口同时结束 | proxy 仍取旧窗口 A 的当前历史表示 | 不把 proxy 换成新窗口零状态表示；下一次采集 h/c 为零 |

“前一状态”是动作前的 A，不是再退回 A 之前的 h/c。Actor 和 target Q 分别用自己的参数展开包含 A 的原始前缀，提取 A 位置的表示；不能在已经处理 A 的状态上再输入一次 A，也不能复用另一个网络的隐藏向量。

PPO 的实际实现以此前保存的 V 值修补 reward，并带 l>0 的保护；FastTD3 使用对应 Q 的状态代理。FastDSAC 对齐后继状态/历史取法，不复制 PPO 的 reward 修补表达式，不双加 bootstrap，不更改 Gaussian Q、熵项和原生 TD 公式。首次 recv 没有前序动作时不构造经验，不能拿 reset 观测补造历史。

可选 final_observation 模式继续使用 B 及旧场景历史进行 timeout bootstrap，不能用 C。若同时结束记忆窗口，B 仍属于旧场景、旧窗口的 bootstrap 分支，下一次实际采集 C 才从零状态开始。真实 terminal 始终按原生 bootstrap 开关及真实终止输入处理。

原生 disable_bootstrap=True 时，保持原代码对 done 的处理，不因平台 mode 再次打开 bootstrap。

## 6. 回放、BPTT 和学习样本量

- Replay 继续存原始观测与动作/奖励/真实事件，增加时间序号、窗口/32步片段边界及必要上下文元数据；不缓存可训练编码特征或旧网络 h/c。
- 采集返回的稳定 ID 行附带 `_collection_step`、`_memory_window`、`_memory_position` 和 `_memory_end`；分别记录本次回放会话的逻辑时间、旧动作窗口、窗口内零基位置和窗口结束标记，独立于 TD 标志。额外的 `_timeout_bootstrap` 为 0=ppo_proxy、1=final_observation；采集与回放必须一致。
- 每次完整采集返回都写入回放，包括没有有效 loss 的上下文包，不能跳过中间包而破坏时间连续性。
- 3D 的采样接口返回 `RecurrentBatch`：`data` 是学习位置，`current_history/successor_history` 是原始观测 PackedSequence，`current_indices/successor_indices` 将学习位置映射到相应打包 token；空 batch 的历史为 None，调用模型前必须跳过。
- 保留 FastDSAC 每 agent 均匀时间提案抽样和现有名义学习位置数 N×max(1,floor(batch_size/N))。32 是历史展开上限，不把 batch_size 当序列数再乘 32；不搬入参考分支的 PER 或分段采样概率。
- 每个抽中位置从其所属 32 步训练片段起点以零 h/c 展开至该位置；多个位置可以共享原始前缀布局，但不能跨 optimizer 步缓存可训练特征。
- 上下文位置不自动增加 loss；重复抽中的学习位置按原生有放回抽样保留计数。实际有效学习样本、历史 token 数、空 batch 跳过分别统计。
- 保留死亡/无效观测所需上下文，loss 由有效学习位置筛选。环形覆盖导致前缀不完整时不能跨新旧代拼接或伪造历史；缺失所需历史的位置过滤并单独计数，不拒绝重采样补满。
- 普通 successor 可以需要片段前缀加一个尾观测，即最多 T+1 个上下文位置；尾部不是第 33 个学习位置，目标分支不反向传播。ppo_proxy timeout 使用当前位置，不追加尾观测。
- 记忆窗口切断训练片段，episode 标志不自行切断记忆上下文；terminal/timeout 仍分别决定 TD bootstrap。短片段不补造梯度或将 padding 编码为真实上下文。

这保留的是 FastDSAC 的时间提案与学习位置预算，不声称与 FastTD3 的整段抽样分布完全一致；二者的算法回放特征应分别记录。

## 7. 学习、优化器与目标更新

原生 Gaussian 采样、目标变换、Q target、Actor/Q/alpha 损失、Q std EMA 和原生更新调度保持。历史输入可以作接口适配，但不能借此改公式或另设更新频率。仍是单步 TD，不使用 32 步回报。

- actor_optimizer：Actor 编码器 + Actor LSTM + 原生均值/log_std 输出头。
- q_optimizer：一套共享 Q 编码器/LSTM + 两套独立 Gaussian Q 网络，只注册和优化一次共享参数。
- alpha_optimizer：原生 log_alpha，独立归属不变。
- target Q：原生 Polyak 遍历包含目标编码器、目标 LSTM 和两套目标 Q。
- Q optimizer 更新后，为 Actor loss 用当前 Q 参数重新展开历史；不复用更新前特征，也不通过 detach 动作或 Q 输出切断原生策略梯度。
- 目标 Actor 动作仍由在线 Actor 的原生规则计算；不得引入 FastTD3 式延迟目标 Actor。每个网络的历史都以该网络自己的参数展开。

接入 LSTM 后函数调用可因历史参数改变，不能继续宣称整个 learner 函数逐字不变；后续审查应区分接口改动和保留的原生数学片段。

## 8. 配置、兼容和评估

拟新增 drive_lstm 架构标识，单独保存编码器/LSTM 维度、BPTT=32、窗口阈值=524288、初始化规格和 timeout_bootstrap 模式。这些是组件/平台契约，不添加到原生 BaseArgs 中，也不改变已有算法参数。

timeout_bootstrap 提供 ppo_proxy / final_observation 两种明确模式：新实验主对照默认 ppo_proxy；同一 benchmark 中 PPO、FastTD3、FastDSAC 的模式必须一致。切换 mode 属于单独实验，不混入算法性能结论。

检查点格式在 3F 扩展；第一、二阶段 schema 1/2 未记录超时模式，必须按其实际实现推断为 final_observation，不能因新默认值静默变成近似。旧 checkpoint 推理/恢复继续遵守原模式；显式架构或语义冲突应拒绝。新的循环 checkpoint 不能当成旧 MLP/Drive checkpoint 加载。

恢复保留网络/optimizer/scheduler/EMA/alpha/RNG 与计数，并记录记忆窗口计数规格。环境、replay 与采集 h/c 重建，从新的零状态窗口重新采集预热；不把旧窗口未完成计数直接拼到新环境，不声称逐步精确续跑。精确 pending/环境状态恢复不在本阶段范围。

评估每次 rollout 从零开始，逐步携带 Actor 记忆；不按 terminal/truncation 或训练 BPTT=32 自动清零，也不套用训练的 524288 槽窗口。新 rollout/WOSAC 重复试验需新状态。按地图脚本、自博弈、人类回放、WOSAC 使用同一状态接口，PPO 原有行为保留。

## 9. 资源和后续步骤

不为节省资源主动降低 FastDSAC 的 batch_size、并行或 replay 深度。循环历史会增加采样、目标分支及梯度临时开销；共享布局可以减少重复读取，但不能缓存跨参数更新的特征。具体资源和首跑配置仍由用户确定。

- 3B：整理原生 LSTM/LSTMCell 组件，保留算法头初始化。
- 3C：接入逐 agent 采集状态、完整行计数、窗口有效性记账及边界标记。
- 3D：补齐原始历史、学习位置和 successor 布局，保留原生抽样提案/样本预算。
- 3E：接入循环 Actor/Q/target，核对原生公式、梯度归属和目标更新。
- 3F：接通模式配置、检查点兼容、恢复及全部现有评估接口。
- 3G：最终静态审查，统一第三阶段报告；未经另行授权不运行测试、编译或训练。

本步停止在 3A，只交付契约，不提前实现后续步骤。前两阶段仍没有运行验收结果。
