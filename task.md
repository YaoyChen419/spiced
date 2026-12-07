# FastDSAC 的 off-policy LSTM 适配任务

## 工作起点与执行规则

- 分支：`debug/algorithm`。
- 起点：`debug/3.0` 的 `53740b981b2db669d7084164942cf11f54ea7ea0`。
- 本文先记录需求。只有用户指定某个任务后，才实施该任务；每次只推进一个任务。
- 动手前确认当前提交和相关文件，盘点已有接口并复用。本文记录的是起点代码的情况，后续以实际代码为准。
- 保持实现精简。只运行与本次修改直接相关的局部检查，不启动训练、全量检查或远端发布。新增检查代码留在本地，不提交、不推送。
- 每次完成后，在对应任务末尾简短记录实际修改、检查结果、尚未解决的问题和提交号（如有）。不要把静态查看或局部运行结果写成学习效果提升。

## 为什么需要改造

PPO 使用近期 rollout 做更新；FastDSAC 会重复采样旧 replay，并同时使用在线网络和目标网络。两者对历史、隐状态和采样边界的要求需要分别处理。复用 Drive 编码器和 LSTM 参数结构，同时为 off-policy 回放恢复正确的历史上下文。

PPO 本身也可能存在截断和隐状态近似，on-policy 身份不保证其 LSTM 实现正确。本任务保留 PPO 当前路径，不把 PPO 的窗口规则直接当作 FastDSAC 的目标设计，也不顺带修改 PPO。

起点代码已经具备以下行为：

- `configs/training.ini` 选择 `drive_lstm_shared`、dense history，`rollout_horizon = 32`、`per_sequence_length = 32`。
- 循环 PER 按连续片段采样；one-step TD 只描述回报目标，不能据此判断 LSTM 只读取一帧。
- replay 保存原始观测。在线网络和目标网络分别重新计算记忆，不从 replay 读取旧网络保存的 `h/c`。
- 训练片段从零隐状态开始；采集器跨片段保留隐状态，直到采集记忆窗口结束。两端的起始上下文存在差异。
- 采集器没有在每次 episode 结束时按 agent 清零；循环 PER 会保留跨 episode 上下文。
- 当前没有独立的无梯度 burn-in 前缀。

优先阅读：`pufferlib/fast_dsac/collection.py`、`prioritized_segments.py`、`prioritized_replay.py`、`dense_history.py`、`recurrent_replay.py`、`computation.py`、`learner.py`、`settings.py`，以及 `pufferlib/observation_memory.py`、`observation_history.py` 和 `configs/training.ini`。对照 PPO 时查看 `pufferlib/pufferl.py`、`pufferlib/models.py`，只读对照。

## 任务 1：统一 FastDSAC 的 episode 记忆边界

状态：实现已落地；运行检查待补。

### 可直接交给模型的需求 prompt

请在 `debug/algorithm` 分支完成本任务，仅修改 FastDSAC 的 episode 记忆边界。先沿着环境 transition 元数据确认 terminal、timeout、自动重置、新场景首帧和稳定 agent ID 的对应关系，再实施最小修改。

要求如下：

1. 采集时，在新 episode 的首个观测进入 LSTM 前，清零对应 agent 的 `h/c`。不能依赖下一次采集窗口结束；不能误清其他异步 worker 的状态。区分 agent 结束、失效槽位和世界重置，不能把 loss mask 当作 episode 标记。
2. replay 在同一 episode 边界截断历史。新 episode 的学习位置不能通过 LSTM 读到旧 episode；段内出现边界时，按现有结构选择切段或明确重置，dense 和非 dense 路径遵守同一规则。
3. 保留 timeout 的当前 `ppo_proxy` bootstrap 规则。若已有 `final_observation` 路径，结束前最终观测使用旧 episode 历史，重置后的首帧使用零状态，两者不能混用。
4. 仅统一 episode 边界；保留当前采集记忆窗口、32 步学习长度、PER 规则和损失公式。同步处理最后一步、短片段、ring 覆盖和异步返回，复用已有元数据与索引。
5. 做局部检查，覆盖段中结束、段尾结束、timeout 后首帧、异步 agent ID 和 dense／非 dense 的边界一致性。检查不能只看张量形状，应观察重置前后的状态或历史来源。

完成后说明：改了哪些文件，episode 首帧如何被识别，采集和回放如何在相同位置清零，以及做了哪些局部检查。此阶段仍然保留“采集跨片段携带状态、训练片段从零开始”的差异，留给任务 2 处理。

### 实际修改记录（2026-12-07）

- 修改 `pufferlib/fast_dsac/collection.py`：按稳定 agent ID 记录 terminal／timeout 后的新 episode 标记，并在对应首帧进入 LSTM 前清零 `h/c`。timeout 的 `ppo_proxy` successor 仍使用旧 episode 当前观测。
- 修改 `pufferlib/fast_dsac/prioritized_segments.py`：PER 片段在 episode 结束位置收尾，保留短片段和有效学习位置筛选；dense 与非 dense 共用这些片段边界。
- 修改 `pufferlib/fast_dsac/recurrent_replay.py`：非 PER 循环回放只从最近一次 episode 结束后的观测构造历史。
- 检查：三个修改文件通过 `py_compile`。`tests/test_fastdsac_replay_workspace.py` 和 `tests/test_fastdsac_compact_successors.py` 未能运行；当前 Python 没有安装 `torch`，也没有 `pytest`。因此段中／段尾结束、timeout 首帧、异步 ID、dense／非 dense 的运行时检查仍待补。
- 尚未解决：需在带 PyTorch 的项目环境运行上述局部检查。
- 提交号：无，修改尚未提交。

## 任务 2：为 off-policy 学习片段增加独立 burn-in 前缀

状态：实现已落地；运行检查待补。依赖任务 1 的代码修改已完成。

### 可直接交给模型的需求 prompt

请先读取本文件和任务 1 的实际改动，再为 FastDSAC 的序列回放增加无梯度 burn-in。目标是减轻训练片段零初始化与采集长期携带状态之间的差异。

要求如下：

1. 保留 32 步学习片段，在片段前额外读取同 agent、同 episode、同采集记忆窗口内的连续原始观测作为前缀。增加一个简单配置项控制前缀上限，先使用 8 步；不同时搜索其他参数。前缀必须额外读取，不能占用现有 32 步学习位置。
2. 使用当前网络对前缀做无梯度前向，恢复 `h/c`，在前缀和学习片段之间截断梯度，再对学习片段做 BPTT。前缀不参与 actor、critic、温度损失、PER TD 聚合、有效学习步数或学习 batch 计数。前缀中的观测仍按正常顺序影响恢复的状态。
3. 在线共享网络和目标网络分别使用各自参数恢复状态。禁止把在线隐状态直接交给目标网络；禁止把缓存的旧特征或旧 `h/c` 当作恢复依据。actor 和 critic 保持现有梯度归属和联合更新规则。
4. 不越过 episode 或采集记忆窗口。前缀在真实记忆起点不足 8 步时，使用实际可用历史并从零展开。若因为 ring 覆盖而缺历史，需要明确处理，不能把缺失误认成真实起点；在改变候选集合或采样概率前先报告影响。
5. 复用现有 replay 原始存储，保留 PER 优先级和重要性权重语义。不要通过延长学习片段、改变学习位置数量或修改 UTD 来容纳前缀。适配 dense／非 dense 路径，并处理当前 PER 长度与 BPTT 长度绑定的接口限制，避免另建一套回放系统。
6. 保留梯度监控含义：actor／critic 分量在同一学习批次、同一恢复状态下测量，且不能通过 burn-in 前缀反传。保留 FP32 LSTM 和现有编码器精度设置。
7. 做局部检查：恢复后的输出与相同参数、相同起点的连续展开一致；前缀没有梯度，学习片段有梯度；目标网络使用独立状态；episode、timeout、窗口和 ring 边界正确；学习位置数、PER 聚合和步数统计没有计入前缀。`burn-in = 0` 应保留任务 1 后的语义。

完成后明确说明：8 步前缀只会减轻历史差异，无法保证还原采集时的完整隐状态。采集期间网络持续更新，也会造成状态差异。不要声称短 burn-in 已让训练和采集完全一致；若要进一步从真实记忆起点重算，先报告额外代价，由用户决定后续范围。

### 实际修改记录（2026-12-07）

- 新增 `per_burn_in_steps` 配置，默认 8；0 会传入零状态并保留任务 1 的回放语义。配置写入 `configs/training.ini` 和 `pufferlib/config/ocean/drive.ini`，并记录进 PER 回放配置。
- 为本次 LSTM 对照训练在 `configs/training.ini` 设置 `shared_grad_log_interval = 10`，每 10 次联合 Actor 更新记录共享 Drive 编码器和 LSTM 梯度指标。
- `PrioritizedRecurrentReplay` 从现有原始观测环形缓冲区读取同 agent、同 episode、同 memory window 的最多 8 帧。遇到 ring 覆盖时保留实际可用的连续后缀，记录缺失比例，不改变候选集合、采样概率、学习位置数或 PER 权重。
- `ObservationMemory` 使用各自网络参数在无梯度模式下展开前缀，随后分离 `h/c` 并对原学习片段继续 BPTT。dense、非 dense、timeout proxy、final observation 和 reset successor 路径均携带对应的初始状态索引；在线网络和目标网络各自重算状态，共享 Actor／Critic 仍复用原有在线记忆模块。
- 增加 `replay/burn_in_steps_per_segment` 与 `replay/burn_in_missing_fraction` 记录。前缀不进入 loss mask、PER TD 聚合和学习步数计数。
- 检查：所有修改的 Python 文件通过 `py_compile`，`git diff --check` 通过。运行时检查仍未运行；当前 Python 环境没有 `torch` 或 `pytest`。
- 尚未解决：需在带 PyTorch 的项目环境检查连续展开等价、前缀无梯度、目标网络独立状态，以及 episode／timeout／窗口／ring 边界。
- 提交号：无，修改尚未提交。

## 后续观察与范围

各任务分别实施、分别检查。用户安排训练后，再结合学习表现和已有 `shared_gradients/drive_encoder_*`、`shared_gradients/lstm_*` 指标判断效果；本文件不授权启动训练。

当前不增加 actor／critic 前置系数，不改变奖励、动作、观测、bootstrap 公式、目标网络更新、优化器、学习率、PER 参数或算法更新频率。PPO 保持原样。若局部实现必须触及这些语义，先指出具体依赖和影响，等待用户指定范围。

## 任务 3：补充动作分布监控

状态：待执行。独立任务，可由用户单独指定执行；不要求先完成任务 1、2。

### 可直接交给模型的需求 prompt

请在 `debug/algorithm` 分支补充 FastDSAC 的动作分布监控。先查看当前采集、策略分布、环境动作映射和日志接口，复用已有张量与统计路径，只增加观测指标。

目的：观察各动作维度的均值、标准差和边界裁剪情况，以及实际策略熵与目标熵的差距，为后续单参数调整提供依据。当前配置为 3 维 `delta_local`，动作依次为 `dx`、`dy`、`dyaw`；不要按 classic 的加速度、转向解释。若实际配置不同，按实际动作维度和动力学命名。

#### 需要记录的指标

使用统一前缀 `action_distribution/`，在名称中区分 `collection`、`learner`、`target`。维度统计使用 `dx`、`dy`、`dyaw` 后缀或等价清晰层级，接入现有 SwanLab／W&B logger 和本地 `metrics.jsonl`，横轴沿用现有 agent steps。

1. 采集策略分布，每个动作维度分别记录：
   - `mu_mean`、`mu_std`、`mu_p05`、`mu_p95`：限制到均值边界后的策略均值，在采样位置上的分布。这里的 `mu_std` 指不同位置的均值离散程度。
   - `sigma_mean`、`sigma_p05`、`sigma_p95`：各位置高斯标准差的分布，使用 `exp(clamp(log_std))` 后的真实标准差。不要把配置中的 log 标准差写成 sigma。
   - `mu_lower_bound_fraction`、`mu_upper_bound_fraction`：均值达到或超过对应边界的位置比例。使用实际边界，口径采用 `<=`／`>=`，不引入任意贴边阈值。
   - `raw_action_mean`、`raw_action_std`、`raw_action_p05`、`raw_action_p95`：发送前、边界裁剪前的高斯动作样本分布。
   - `sent_action_mean`、`sent_action_std`：经过 Python 动作边界裁剪后，实际发给环境的归一化动作分布。
   - `below_lower_bound_fraction`、`above_upper_bound_fraction`、`clip_fraction`：原始动作严格越过下界、上界、任意一侧边界的比例。
   - `clip_abs_mean`、`clip_abs_max`：原始动作与发送动作之差的绝对值均值、最大值。另记录整体 `any_dimension_clip_fraction`，表示一条动作中至少一维被裁剪的比例。
2. 熵与温度：
   - 复用已有 learner `entropy` 和 `ent_coef`，明确它们对应 actor 更新批次的采样熵估计与 alpha。
   - 记录 learner 实际生效的 `target_entropy`，读取 learner 使用的值；当前实现是 `-n_act`，不能读取尚未生效的配置字段替代。
   - 记录 `entropy_gap = entropy - target_entropy`，使用同一 learner 批次的熵，不能混入采集批次。
   - 采集侧另记录 `gaussian_entropy_mean`，按未裁剪对角高斯的解析熵计算，先跨动作维度求和，再跨有效采样位置求平均。明确它描述裁剪前策略分布；不把它称为环境执行动作的熵，也不当作 target 截断分布的熵。
3. target 截断：
   - 记录实际生效的 `target_radius_c`。
   - 在已有 TD target 采样位置上，按维度记录 `target_offset_abs_mean`、`target_offset_abs_max`，即截断后 target action 与对应均值之差的绝对值。
   - 记录 `target_log_prob_mean`，使用当前算法已经算出的、包含变换修正的 log probability。只统计实际参与目标计算的有效 bootstrap 位置，排除 padding、无效位置和不使用目标值的 terminal；没有位置时跳过并记录数量。
   - 标明 target 指 critic 计算未来价值时使用的动作，不能把这组指标解释为采集探索强度。target 分布的 log probability 与普通 actor 的 log probability 分开记录。
4. 记录 `action_dim`、各维归一化动作上下界，以及 log 标准差上下界与对应 sigma 上下界，作为日志配置元数据；不必每次重复上传常量。

#### 统计口径与实现要求

- 采集侧只统计实际由策略产生且对当前 agent 有效的动作。排除随机热身动作、失效槽位、padding；使用采样时有效性，不用之后返回的存活标记反过来筛除发生碰撞的动作。依照稳定 agent ID 对齐原始动作、发送动作和对应分布参数。
- learner 侧使用现有 learning mask，保留现有熵统计的权重口径；target 侧额外使用真实 bootstrap 有效性。记录各侧样本数量，空集合不能伪装成零值。
- 均值、标准差和裁剪比例按实际统计样本数汇总；明确标准差采用总体标准差。分位数可以在固定间隔对有限数量的已有样本计算，明确它是采样窗口分位数；不通过无限缓存实现，不把各批次分位数平均成总分位数。
- 在常规日志节奏汇总标量。若诊断需要独立采样间隔，只增加一个简单配置项，默认关闭，并在任务完成说明给出开启命令。监控不额外调用策略或抽取随机数，不改变采样顺序，不逐步做 GPU 到 CPU 同步。
- 统计使用 detach／no_grad，复用同一次已有前向和采样结果，不把大张量长期挂在计算图上；兼容现有 compile 路径。说明启用后的额外统计开销。
- Python 发送动作仍可能被 C 环境的运动约束再次改变。`sent_action` 只表示发送值，不能称为最终位移、速度或转向；本任务不新增 C 环境接口，也不修改运动约束。当前已有 comfort／jerk 奖励保持原样。

#### 保留范围与局部检查

- 保留无 tanh 高斯策略、均值边界、动作维度和物理映射、采集裁剪及 replay 动作存储语义。
- 保留 `target_entropy = -n_act`、`policy_noise = 0.001`、当前 log 标准差上下界和初始化，以及 alpha 更新规则。任务执行时若参数已被用户另行修改，保留实际值并正确记录。
- 不调参数，不增加动作平滑、Action Rate／Jerk 惩罚，不修改奖励、环境、PPO、LSTM、PER、loss、bootstrap、更新频率或优化器。不执行参数扫描或训练。
- 只做直接相关的局部检查：用已知动作和上下界核对裁剪比例、裁剪幅度、mask、样本数量与空集合；核对解析高斯熵、熵差符号、target 变换后的 log probability 来源；检查开启监控前后相同输入和随机状态下的动作及更新结果不受统计影响。检查代码留在本地，不提交、不推送。
- 完成后说明实际字段名、统计窗口、采样间隔、开启命令、文件变化和局部检查结果。本任务不授权调参或启动训练。

## 任务 4：补充 Q 边界和 PER 采样集中程度监控

状态：待执行。独立任务，可由用户单独指定执行；复用任务 3 已有的日志与采样间隔（如已实施）。

### 可直接交给模型的需求 prompt

请在 `debug/algorithm` 分支增加 Q 边界与 PER 采样集中程度监控，只记录现有计算结果，不修改算法或参数。先核对当前代码，再复用已有前向、TD target、PER 候选集合和抽样概率。

#### Q 边界指标

使用 `q_diagnostics/` 前缀，双 Q 分开命名。主要统计在线 critic 对 replay 学习动作的输出；target critic 对下一动作的输出单列，不能与在线输出合并。

1. 每个 Q 记录裁剪前均值输出的 `mean`、`p05`、`p50`、`p95`，以及严格低于下界、高于上界的比例；裁剪后记录达到下界、上界的比例。边界读取实际生效值，当前为 `[-100, 10]`。同时记录有效位置数量。
2. 记录未经 Q 分布目标边界裁剪的 TD 均值目标 `target_q1` 的均值、分位数、低于 Q 下界和高于 Q 上界的比例。明确它与分布损失使用的 `target_q1_bound`／`target_q2_bound` 不同；若记录后者，另用字段命名。
3. 使用相同学习位置分解均值目标：`reward_term = r`、`bootstrap_q_term = b * gamma^k * next_mean`、`bootstrap_entropy_term = -b * gamma^k * alpha * next_log_prob`。分别记录均值及分位数，三项之和对应未裁剪均值目标。熵项使用算法已有的 target 变换修正后 log probability，不用 actor 普通高斯熵代替。
4. 在线输出和总 TD 目标按有效 learning mask 统计，target 输出按实际参与 bootstrap 的位置统计。terminal 的 bootstrap 两项为零，timeout 沿用当前规则。排除 padding，空集合跳过并记录数量。统计使用未乘 PER 重要性权重的值，并明确口径；不能通过权重改变贴边比例。
5. 若裁剪前输出未被现有接口返回，只在原前向中导出 detach 后的诊断值，不额外运行网络。保留原 clamp 及其梯度行为，不能为获得指标替换成其他约束方式。

#### PER 采样集中程度指标

使用 `per_diagnostics/` 前缀，按片段而非单帧统计。当前采样单位是连续 32 步片段，片段优先级来自有效位置双 Q 绝对 TD 误差的平均值之和，再加 epsilon 并取 `per_alpha` 次幂。

1. 碰撞身份：先核实环境实际碰撞标记的可用路径。含碰撞片段指含至少一个有效学习位置的车辆碰撞事件；不能用 `done`、负奖励或大 TD 误差代替。出界若记录则单列。若 replay 没有该标记，只增加最小的诊断元数据，沿用稳定 agent ID、episode 和 ring 覆盖规则，不改变候选集合。若现有环境接口无法提供，先报告所需接口改动，不擅自改环境。
2. 在同一次抽样前的可用候选集合中记录：`candidate_count`、`collision_candidate_count`、`collision_candidate_fraction`；按实际采样概率求和得到 `collision_probability_mass`。不要按 buffer 容量或所有历史片段充当分母。
3. 在实际抽样结果中记录：`draw_count`、`collision_draw_fraction`、`collision_amplification = collision_draw_fraction / collision_candidate_fraction`；候选碰撞比例为零时不输出倍数。重复抽中同一片段按实际抽取次数计数，同时记录 `unique_draw_fraction`。
4. 对抽样前候选概率分布记录 `top_1pct_probability_mass`、`max_probability`、`effective_candidate_fraction = (1 / sum(p_i^2)) / candidate_count`。最高 1％ 的片段数取向上取整且至少一个，概率按当前实际质量归一化；均匀抽样路径也须正确处理。这里的有效候选比例描述概率集中程度，不能当作重要性权重的有效样本量。
5. 对实际送入 loss 的重要性权重记录 `mean`、`p05`、`p50`、`p95`、`max`，标明原始或归一化口径以及是否按学习位置展开。重复抽样按实际频次计入；关闭重要性权重时记录关闭状态，不伪造零值。
6. 为核对误差与分布 critic 的关系，按含碰撞／不含碰撞片段分别记录有效位置原始绝对 TD 误差的均值、分位数，以及双 Q 预测标准差的均值、分位数；片段聚合优先级另列。缺少任一组时跳过该组并记录数量。只观察，不把 TD 误差除以标准差后用于优先级，也不把原始误差解释成实际梯度大小。
7. 候选比例、概率质量、实际抽样比例使用同一采样时刻的集合和标记。先计算该次抽样的诊断，再反馈更新优先级；不能用反馈后的概率解释刚发生的抽样。跨窗口汇总实际比例用计数加权，概率集中度明确为诊断时刻值或其均值。

#### 实现与保留范围

- 复用常规 logger，输出到 SwanLab／W&B 及本地 `metrics.jsonl`，横轴沿用 agent steps。分位数和候选全集统计仅在诊断采样时计算，使用有限窗口，不平均批次分位数冒充总体分位数；说明额外计算与元数据开销。
- 诊断默认关闭，优先复用已有诊断间隔；不额外抽随机数、不额外做网络前向、不改变随机序列。detach 后统计，避免每步 GPU 到 CPU 同步，兼容现有 compile 路径。
- 保留 Q 边界、critic 分布损失、target 截断及熵修正、奖励裁剪、动作映射、LSTM 和 PPO 行为。
- 保留 `gamma = 0.99`、`num_steps = 1`、`tau = 0.1`、当前 PER 参数及重要性权重规则。实现时若用户已另行调整，保留实际值。不得修改优先级公式、重排候选、改变抽样概率、增删学习位置或调整训练频率。
- 仅做直接相关的局部检查：已知 Q 输出核对裁剪前后比例及目标三项之和；已知候选概率核对碰撞概率质量、集中度和分母；重复抽样、无碰撞候选、空统计、padding 和 ring 覆盖均正确；相同输入与随机状态下开启诊断不改变抽样及更新结果。检查代码留在本地，不提交、不推送。
- 完成后给出实际字段名、统计口径、开启命令、局部检查结果和仍需观察的问题。Q 贴边或碰撞片段偏多本身不能直接证明应放宽边界、降低 PER 强度或引入 n-step。本任务不授权调参或训练。
