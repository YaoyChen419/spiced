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

状态：待执行。

### 可直接交给模型的需求 prompt

请在 `debug/algorithm` 分支完成本任务，仅修改 FastDSAC 的 episode 记忆边界。先沿着环境 transition 元数据确认 terminal、timeout、自动重置、新场景首帧和稳定 agent ID 的对应关系，再实施最小修改。

要求如下：

1. 采集时，在新 episode 的首个观测进入 LSTM 前，清零对应 agent 的 `h/c`。不能依赖下一次采集窗口结束；不能误清其他异步 worker 的状态。区分 agent 结束、失效槽位和世界重置，不能把 loss mask 当作 episode 标记。
2. replay 在同一 episode 边界截断历史。新 episode 的学习位置不能通过 LSTM 读到旧 episode；段内出现边界时，按现有结构选择切段或明确重置，dense 和非 dense 路径遵守同一规则。
3. 保留 timeout 的当前 `ppo_proxy` bootstrap 规则。若已有 `final_observation` 路径，结束前最终观测使用旧 episode 历史，重置后的首帧使用零状态，两者不能混用。
4. 仅统一 episode 边界；保留当前采集记忆窗口、32 步学习长度、PER 规则和损失公式。同步处理最后一步、短片段、ring 覆盖和异步返回，复用已有元数据与索引。
5. 做局部检查，覆盖段中结束、段尾结束、timeout 后首帧、异步 agent ID 和 dense／非 dense 的边界一致性。检查不能只看张量形状，应观察重置前后的状态或历史来源。

完成后说明：改了哪些文件，episode 首帧如何被识别，采集和回放如何在相同位置清零，以及做了哪些局部检查。此阶段仍然保留“采集跨片段携带状态、训练片段从零开始”的差异，留给任务 2 处理。

## 任务 2：为 off-policy 学习片段增加独立 burn-in 前缀

状态：待执行。依赖任务 1 完成。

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

## 后续观察与范围

两个任务分别实施、分别检查。用户安排训练后，再结合学习表现和已有 `shared_gradients/drive_encoder_*`、`shared_gradients/lstm_*` 指标判断效果；本文件不授权启动训练。

当前不增加 actor／critic 前置系数，不改变奖励、动作、观测、bootstrap 公式、目标网络更新、优化器、学习率、PER 参数或算法更新频率。PPO 保持原样。若局部实现必须触及这些语义，先指出具体依赖和影响，等待用户指定范围。
