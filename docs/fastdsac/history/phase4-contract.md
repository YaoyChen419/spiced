# 第四阶段 PER 接入契约：4A

日期：2026-10-27；分支：fastdsac；起点：808f53a6。

状态：4A 完成语义核对与接口约定，尚未修改训练实现。用户已确认先以 FastTD3 的实际 PER 规则为准；保留独立 beta 权重开关，供后续排查。本步不运行测试、编译、模拟器或训练。后续逐步实施，阶段结束统一报告。

## 1. 来源与实际差异

- SPiCED main：c8ea358305e76615018d7adf1f82a886450f09c5。
- FastDSAC main：7c916b430d474ee80df0dc391ddfd1c90c50bbe0。
- FastTD3 功能参考：ftlstm-sharedQ@0a9ffcefee3ee0f2893967b96ad323356e5ca3ec，仅参考回放及平台语义。

| 行为 | PPO 当前 / main 固定源码 | FastTD3 参考分支 | FastDSAC 本阶段选择 |
|---|---|---|---|
| 候选集合 | 当前采集窗口中的轨迹段 | 有限 replay 中已结束的逐 agent 段 | 沿用 replay 段语义，不照搬 PPO on-policy 窗口 |
| 段评分 | 段内 absolute advantage 求和 | 有效位置 absolute TD 误差求和 | 使用 FastDSAC 自身 TD 误差，按有效位置求和 |
| 采样方式 | torch.multinomial 未传 replacement，默认不放回 | 有放回、全候选段质量采样 | 与 FastTD3 相同 |
| 优先级质量 | nan_to_num(adv_sum**alpha)，随后加 epsilon；不同于先加 epsilon 再求幂 | (sum_valid_error + eps)**alpha | 与 FastTD3 相同 |
| PER 权重 | mb_prio 被赋值，但整个文件没有读取该变量，未进入 loss | Q、Actor loss 实际使用 IS 权重 | Q、Actor 及 FastDSAC 独有的 alpha loss 使用同一权重 |
| beta 进度 | beta0+(1-beta0)*alpha*epoch/total_epochs | 按累计采集 agent slots 线性退火到 1 | 与 FastTD3 同一计数含义，不引入其学习间隔 |
| mask | PPO 现有有效性与 loss 处理 | 段 loss 和优先级排除无效位置 | 保留上下文，学习及优先级只使用有效位置 |

PPO 证据：pufferlib/pufferl.py::PuffeRL.train，422–452 行以及 498–526 行。对当前文件、锁定 main 快照和参考分支分别作 AST 检索，mb_prio 均只有赋值，没有读取。未据此修改 PPO，也不将其 PER 视为与 FastTD3 数值完全一致。

FastTD3 证据：fast_td3_utils.py::PrioritizedReplay，453–577 行；fast_td3_train.py 的 Q/Actor 归约约 670–735 行、beta 与优先级回写约 1074–1158 行。参考快照保存在工作区 fastdsac_plan_20261026/reference_2a/。

## 2. 功能边界

PER 是本 benchmark 的共同回放功能。FastDSAC 使用自己的 Gaussian Q、target、熵项与损失；不继承 C51、TD3 策略头、网络宽度、优化器参数、容量或学习间隔。当前原生均匀路径保留以支持兼容、排查，但不要求额外开展三组采样消融。

本阶段修改范围为段管理、优先级采样、有效性/历史元数据、loss 重要性归约及配置生命周期。保持第三阶段的 delta_local、奖励、记忆窗口、超时模式和全部原生更新条件。

## 3. 段形成、历史和预算

- 默认 PER 段长 32，与参考分支一致；BPTT 和 PER 段长是不同概念，当前循环基线均为 32，配置分别保存。若组合不受实现支持，报错而非静默改值。
- drive_lstm：所有原始观测槽构成上下文，terminal/timeout 不单独结束记忆段；按长度或采集记忆窗口关闭段，至少有一个有效学习位置才进入候选集。沿用 keep_episode_memory=True 的语义。
- native_mlp / drive：没有循环上下文要求，段的有效性和 episode 截断按参考分支 keep_episode_memory=False 路径处理。不得强行套入循环清零规则。
- 数据只存一次原始经验；段元数据指向存储，不再分配第二份完整 replay。覆盖任意所需数据或历史时，及时使对应候选段失效。
- 段从全体可用候选中按质量有放回采样，与参考 FastTD3 一致；不保留原生均匀路径的逐 agent 等额配额。这是 PER 的显式采样差异。
- 令 B_native=N*max(1,floor(args.batch_size/N))，保留 FastDSAC 原有名义学习位置预算。PER 抽 B_native/L 段；要求 B_native 能被段长 L 整除，capacity>=L。不以段数乘 32 扩大预算，也不从 PPO train.batch_size 取算法学习 batch。
- 短段、死亡位置及 padding 不贡献学习量。允许将有效学习位置压紧，并携带 position_to_segment 映射；必要上下文仍保留。不得将 padding 作为真实观测展开。
- 段有效性、历史完整性必须在候选登记/失效时维护。无候选时跳过学习；不得先任意抽出缺历史段再用旧概率静默重采样。
- TD 仍为单步。普通后继、ppo_proxy timeout、final_observation timeout 与 memory_end 的历史构造沿用第三阶段；不重新定义 bootstrap。

## 4. FastDSAC 评分与回写

每个有效学习位置使用更新前 Q 均值及本次已有的原生 target：

    y_t = r_t + bootstrap_t * gamma**effective_n_steps * (Q_next_mean_t - alpha_entropy * next_log_prob_t)
    e_t = (abs(mu1_t - y_t) + abs(mu2_t - y_t)) / 2
    priority_i = sum_t(mask_it * e_it)
    mass_i = (priority_i + per_eps)**per_alpha

Q_next_mean 的双 Q 选择保持 use_cdq 当前规则；不增加新的随机目标采样。priority 从 mean TD target 提取，不使用随机 Q 样本、裁界 target_q_bound、Gaussian loss 或 std 加权误差。

误差及权重均 detach。每次 Q 更新返回误差，沿用参考分支在该次更新后回写；Actor 不另行刷新优先级。重复抽中同一个段时用本批新 mass 的 amax 合并，include_self=False，允许旧 mass 下降。

新关闭的有效段使用历史最大 mass 初始化（初始为 1），仅提高被采样机会，不保证下一批一定抽中。非有限 mass 按参考实现回退历史最大 mass 并计数。段 ID 携带覆盖代次，拒绝过期回写。

## 5. 重要性权重、alpha 与统计量

    P(i) = mass_i / sum_j(mass_j)
    w_i = (N_ready * P(i))**(-beta)
    weighted_mean(loss_t) = sum_valid(w_segment(t) * loss_t) / N_valid

N_ready 是可采样段数，不是 transition 数。alpha=0 时在同一段候选中均匀有放回采样；它不等价于关闭 PER 返回原生逐位置路径。

不额外做 max-weight、sum-weight 或 batch-mean 归一化，不改变参考实现的 loss 尺度。Q 两项原生逐位置 loss 使用同一权重；均值/标准差的原生 TD、bound、detach 和 EMA 系数保留。Actor 的 -Q+alpha_entropy*log_prob 与 alpha loss 的原生逐位置表达式保留，只替换最终归约。

FastDSAC 的 alpha optimizer 在 PPO/FastTD3 中没有对应模块。用户已确认将其每个学习位置的 alpha loss 也使用同一 IS 权重，避免只修正 Actor 而让熵系数目标继续按另一种采样分布归约。

Q std EMA 继续对有效学习位置按原生规则求 mean 并更新，不额外作 IS 修正；IS 只作用于 loss 归约，因此不宣称全部统计量或学习过程严格无偏。无效/padding 行应在进入学习计算前排除，不能依赖 0*NaN 来实现屏蔽。

## 6. beta 与配置

沿用字段语义：prioritized_replay、per_sequence_length、per_alpha、per_beta0、per_beta_enabled、per_eps。FastDSAC 使用独立的回放配置，不写入原生 BaseArgs，也不把 PPO prio_alpha/prio_beta0 当作同义值自动套用。

- per_beta_enabled=True：beta=beta0+(1-beta0)*min(1,received_agent_slots/(num_agents*total_timesteps))。received 包括无效观测槽，计数按采集量而非有效 loss、optimizer 次数或 token 数。
- per_beta_enabled=False：不应用 IS，等价于每个有效位置权重为 1；优先级采样仍生效。
- per_beta0=0 且开关开启：仅从 0 开始退火，随后 beta 增大，不能当作全程关闭 IS。
- prioritized_replay=False：直接选择现有原生回放及归约路径，不计算无意义的 PER 权重或误差。

alpha/beta0/eps 的运行值在 4F 显式接线和保存；4A 不代选最优值，不照搬历史调参结果。原生 batch_size、buffer_size、学习率、学习预算和更新频率不改变。PER 容量仍为原生每 agent 时间深度，不重新解释为总 transition 容量。

## 7. 配置、恢复和未来公共接口

返回样本需附带段 ID、覆盖代次、采样时概率、IS 权重、有效位置到段的映射及实际样本计数。模型只读取原始数据及历史，优先级采样不侵入 Drive/LSTM 内部；后续可抽成公共 replay 组件，不要求本阶段重构所有算法。

检查点扩展记录 PER 配置、采样模式及 beta 进度来源。旧 schema 1/2/3 未启用本 PER，保持可识别；同模式 resume 检查冲突。若用户显式从旧无 PER 权重初始化 PER 实验，应作为新实验，不能标为同语义 resume。

恢复仍新建环境、空 replay 和零采集记忆；旧段优先级不在缺失 replay 时恢复。累计采集计数与 beta 进度的恢复和 weights 初始化分别处理，不声称精确环境续跑。

日志至少包含 ready 段数、优先级/概率/权重摘要、beta、重复抽样、覆盖失效、非有限回退、有效学习位置及实际 Q/Actor 样本 UTD。不同算法评分定义各自保留，功能对齐不意味着采样分布或学习收益相同。

## 8. 后续步骤与验收

- 4B：段元数据、覆盖生命周期及优先级采样组件。
- 4C：循环历史、段到有效学习位置映射、目标边界接线。
- 4D：FastDSAC mean TD 评分与回写。
- 4E：Q/Actor/alpha 逐位置 IS 归约及 beta 关闭路径。
- 4F：配置、检查点、恢复、统计和旧路径兼容。
- 4G：最终静态审查；运行测试范围再确认，仅允许极小合成检查，不自动开展正式训练；统一阶段报告。

关闭 PER 的原路径回归、概率与权重手算、mask、覆盖代次、重复回写、短段、LSTM 边界及一次学习更新属于后续验收点。本步仅交付契约，没有 PER 运行结果；上一次已完成的两样本 CPU 检查未包含 PER，不能用来证明本阶段正确。

## 4B 组件接口补充

`prioritized_segments.py` 的 `PrioritizedSegments` 只保存段元数据；不持有原始观测、动作、奖励或模型，不在本步接入训练。

- 构造参数为 num_agents、capacity、device、alpha、eps、length 和 keep_episode_memory；capacity 沿用每 agent 时间深度。
- `record(step, valid, ends, memory_end=False)`：由调用者写入同一步原始经验后立即登记，要求完整稳定 ID 向量、从零连续的逻辑步。覆盖任意段内时槽即使候选失效。
- `sample(learning_positions, beta=None)`：按名义学习位置预算抽段，返回 SegmentSample，包含段 ID、绝对 start/generation、agent、实际长度、采样时概率及可选 IS 权重。beta=None 只关闭 IS，不关闭优先采样；没有候选时调用者应跳过学习。
- `update(sample, errors, mask)`：接收 [抽中段数,L] 的误差和有效 mask；padding/无效误差在求和前被排除，重复回写取新 mass 的 amax。覆盖代次失效或跨回放会话的反馈被拒绝。
- 采样器仅管理段自身时槽。4C 必须在登记候选前核对 PER/BPTT 对齐和额外历史完整性；不允许抽样后再用原概率静默剔除、补抽或拼接已覆盖历史。
- 4C 再负责关联原始存储、压紧有效学习位置、生成历史及 position_to_segment；4D/4E 再接评分和 loss。本步没有修改原生 replay、learner、网络或训练入口。

## 4C 历史接口与去重约束

用户额外要求不得有冗余、重复计算。当前新增独立 PER 适配器，不提前启用训练入口或修改 loss。

- `PrioritizedDriveReplay` / `PrioritizedRecurrentReplay` 继承既有原始存储，每次完整返回只写入一次。与 `PrioritizedSegments` 的登记同步，候选覆盖失效规则不变。循环接入当前要求 PER length == BPTT；不受支持的组合明确拒绝。
- 每次抽样仅调用一次优先级采样器。先按段 ID 去重，再读取独立学习位置；`PrioritizedBatch` 保留原始抽样的 sample、position_to_segment、position_in_segment、learning_inverse、IS 权重及 unique_data。重复抽中的段仍贡献每次抽样的 loss 和反馈，不通过去重改变有效预算。
- 无效/padding 位置在组装学习数据前被压紧。作为历史上下文的无效观测仍保留；没有概率过滤后补抽。候选若与存储不一致则报错，不静默改变采样概率。
- 一份原始观测池同时供 current / successor 使用。普通 interior successor 复用对应的下一次真实采集观测；段尾未采集的普通 successor 取已存的 next_observation。该别名依据当前完整向量 DriveTransitions 的连续观测契约，不把真实最终观测 B 与 reset 观测 C 混用。
- `ObservationHistory` 按实际查询剪掉无用尾部，并按原始观测 ID 去重编码输入，按 `(父状态,观测)` 去重递推节点。纯 timeout proxy 查询当前节点；真实 final-observation timeout 为旧前缀上的新分叉；普通 memory_end 后继为零状态根。共享前缀不重新从零展开。
- 新树接口使用现有、与 nn.LSTM 四个 Parameter 直接绑定的原生 LSTMCell，按层批量递推，保留 autograd；不新增门公式、参数或初始化。原 PackedSequence/nn.LSTM 路径保留不变。树接口在数学上使用相同 LSTM 递推，浮点、梯度与 AMP/compile 行为仍须后续极小验证。
- 每次前向只对唯一观测调用一次编码器，每个不同历史节点只递推一次。不同网络参数及 Q optimizer 更新前后不能复用特征；当前 Actor 参数未变时，可在同一次学习更新中计算联合表示，对 target 使用 detach、对 Actor loss 保留梯度。不能复用无梯度结果来代替所需的梯度，也不跨参数更新缓存。树布局减少理论重复计算，不等于已测得吞吐提升，逐层 Cell 调度的实际开销尚未测量。
- Actor 的联合树只生成一次，current/target Q 从该拓扑裁剪各自必要的视图，不重复构建前缀树。去重只作用于确定性数据/表示。后续 4D/4E 必须利用唯一位置映射复用确定性输出头，同时保留每个抽样位置自己的 Gaussian 随机动作与目标 Q 随机数；不得把独立重复抽样的 TD 误差误当作同一个值。优先级复用该次 Q 更新现成的 target/均值，不增加前向。

本步没有改动网络头、Gaussian 计算、学习公式、采样概率或 beta 规则，也没有接入训练/检查点。4D/4E 分别处理评分反馈和 IS loss，4F 再选择并启用这些适配器。

## 4D 优先级反馈接口补充

- learner.update 新增可选 `priority_feedback` 参数。PER 批次必须提供该回调；非 PER 批次保持原调用方式，不能误传优先级反馈。非循环和循环的 PER 批次均检查与学习器结构匹配，当前只支持对称观测。
- update_main 仅在 PER 批次中，从本次原生计算已存在的 qf1/qf2 与 target_q1/target_q2 生成 detached 平均 absolute TD 误差。使用更新前均值和包含原生熵项、bootstrap 开关的未裁界均值 target；不重新调用网络、采样随机数、重算 TD target 或使用 target_q_bound。
- 误差经私有临时字段返回，在 Q 更新结束后、Actor 更新和 Polyak 之前立即 pop 并传给回调；不混入标量日志，不跨下次更新缓存。关闭 PER 不生成该误差。
- 回放提供 `update_priorities(batch, errors)`，利用已有 position_to_segment / position_in_segment 将有效学习误差放回 [抽中段数,L]；padding 保持零且 mask=False。采样器接着执行既定的有效位置求和、epsilon/alpha、非有限回退和重复段新 mass amax，覆盖代次与来源检查只在该次 sampler.update 中执行。
- 本步未更改原生损失、Q std EMA、optimizer、Actor 延迟条件、Polyak、scheduler 或任何参数；也未启用训练入口。IS loss 加权及确定性头/Actor 联合表示复用由 4E 接续实现，4F 再接配置与训练派发。

本步只做源码/AST 对照，没有测试、编译或运行结果。

## 4E 加权与确定性计算复用

- Q 两项逐位置原生表达式、Actor 表达式及 alpha 表达式使用同一 `replay_mean`：有权重时 sum(w*loss)/有效位置数，无权重时直接 mean。权重 detach，不除以权重和，不作 max/batch 归一化或自动裁剪。beta 关闭后权重为 None，优先级采样仍生效。
- 编码器、LSTM、Gaussian 输出头及初始化保持原参数；`per_computation.py` 仅在 PER 路径调用这些原有子模块和 GaussDistribution 的原生采样方法。networks.py 未改动。
- 回放增加唯一学习位置的首个抽样位置映射及 timeout 模式元数据。归一化仍按原生顺序在完整有效 batch 调用，重复抽样的统计计数保留；计算适配器从已归一化的数据取快照，不再次更新统计。当前/后继使用不同统计快照时不做跨角色别名复用。
- 每次学习更新只准备一次 Actor 确定性均值/std。需要 Actor 更新时，循环路径使用联合历史；否则仅展开目标所需历史。确定性输出头按唯一状态执行，再恢复到每个抽样位置。目标参数 detach，当前位置保留所需梯度；中间结果只由当前 learner.update 的局部变量持有，Actor 更新后释放，不保存在 replay/模型或跨 Actor 参数版本复用。Actor 图在 Q 更新期间保留，其实际峰值内存仍待运行验证。
- 随机顺序保持目标 Actor 动作、Q1/Q2 目标随机样本、当前位置 Actor 动作。参数准备不采样；重复抽样在恢复维度后各自调用原生 Gaussian 抽样，不能共享随机动作或 TD 误差。
- 当前 Q 对相同存储状态/动作只计算一次，再恢复重复 loss 计数及 Q std EMA 的原统计权重。目标 Q 的编码按唯一后继状态处理，动作相关头保留每次随机动作的独立计算。Q1/Q2 输入拼接共用，两个原生网络仍独立。
- Q optimizer 更新后，为 Actor 重新计算 Q 表示；只计算 Actor 所需的均值分支，不执行无用的 Q std 头。PER Actor 步骤临时将 Q 参数 requires_grad 关闭，保留 dQ/da 和重参数化动作梯度，并在 finally 中恢复全部原标志；不计算不会被 optimizer 使用的 Q 参数梯度。不在无 PER 分支引入该优化。
- 两个 Q 的共同未裁界均值/随机 target 在 PER 分支只计算一次，各自 3*EMA std bound 独立应用；数学表达式与原生 compute_target_q 相同。优先级继续复用本次目标和更新前 Q，不另外前向。Q std EMA 不加 IS 权重，系数及原生 optimizer/scheduler/Polyak 不变。
- Actor 延迟条件仅提取成一次布尔判断，保持原 num_updates/policy_frequency/global_step 条件。原生参数不自动调整；本步没有接入训练入口或检查点，4F 继续完成。

本步只完成静态源码核对。去重后的浮点、梯度、AMP/compile 及实际吞吐尚未运行验证；不将减少理论重复计算表述为实测加速。


## 4F 生命周期接线补充

独立 PER JSON、flat/recurrent 回放派发、原预算校验、beta 按 received 退火、TD 回调和日志已接线。无 PER 保留旧调用；尚无完成段时跳过学习，采样/反馈每次只执行一次。配置与加载规则详见 configuration.md 第四阶段补充。

新检查点 schema 4 明确记录回放语义及 beta 计数来源；旧 schema 1/2/3 仍表示无 PER。resume 拒绝回放参数冲突，weights 可显式切换为新实验。环境、回放和记忆仍从零重建，beta 的累计计数仅在 resume 恢复；优先级不在缺失原经验时单独恢复。评估仅重建既有 Actor，不构造 PER。

仅对抽样元数据在日志输出时生成摘要，不为日志计算 TD、网络表示或额外扫描候选池。本步未修改 learner、网络、原生 BaseArgs 或算法参数；未执行目标模块、测试、编译或训练。4G 再进行最终审查并统一报告，极小运行验证须另外确认范围。
