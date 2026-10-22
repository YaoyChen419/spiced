# 2.4 采集状态、官方探索与奖励统计

> 当前更新：已接入32步片段PER并将容量设为262144；最新参数、修改边界及未验证项见 [flashsac_per.md](flashsac_per.md)。下文含该阶段的历史记录。

后续 2.5 已将回放接入：当前接口为 create_collection(vecenv, models, args, replay)，collection.step() 自己读取 replay.can_sample()。下文保留 2.4 时点的设计记录，最新数据流见 flashsac_recurrent_replay.md。

## 完成范围

新增 `pufferlib/flashsac_collection.py`，入口增加 create_collection(vecenv, models, args)。
工厂使用 2.3 的实际组合 actor；没有创建另一个普通 MLP actor。
本轮只写入接口并静态检查，未导入算法、构造模型、运行采集或执行测试。
正式训练仍保持禁用，等待循环回放和原生更新接通。
配方和最终默认值不在本轮选择；PER 没有加入。

## 数据路径

```text
create_collection -> FlashSACCollection
  reset(seed) -> original vector async_reset/recv -> DriveCollector stores initial observations/IDs
  begin_collection() -> clear global actor h/c at the original platform window boundary
  step(replay_ready):
    latest observation + per-ID actor h/c -> original Drive/LSTMCell -> native actor head
    official native exploration helper -> choose actions for current IDs
    DriveCollector.send -> original vector send/recv -> ID-paired raw transition
    valid transitions -> original RewardNormalizer.update_reward_stats
```

step() 必须传入真实回放 can_sample() 的结果；本轮不以单独计数替代预热条件。
回放本身在 2.5 接入，学习更新在 2.6 接入。

## 状态与边界

| 状态 | 保存方式 | 更新/清零规则 |
|---|---|---|
| actor LSTM h/c | 全局槽位表，按 agent_ids gather/scatter | 原采集窗口开始清零；terminal/truncated/换地图不自行清零 |
| 记忆开始标记 | 全局 bool 表 | begin_collection 时置 True，各 ID 首次发送动作后置 False |
| collection_id | 单调递增的采集窗口编号 | 由原平台窗口边界推进，不按 32 步擅自推进 |
| 待返回动作的记忆元数据 | DriveCollector 中按全局 ID 保存 | send 时保存，recv 时取回；不会被之后的新窗口覆盖 |
| 探索噪声 | 全局 (num_agents, action_dim) 缓存 | 官方 helper 刷新；环境 done 不额外清零 |
| zeta 重复长度/计数 | 两个向量批次共用的标量 | 沿用官方规则，未改成各车辆独立 zeta 计数 |
| 折扣回报 G_r | 全局槽位表 | 对本次有效 ID 调用原生统计，再写回对应全局位置 |
| G_r_max / running moments | 同一个原生 RewardNormalizer 实例 | 只由官方统计函数更新 |

begin_collection() 是外部窗口事件接口。何时调用必须由 2.6 的平台采集循环按原路径驱动，
不能把 rollout_horizon=32 直接当成全局清零周期，也不能用 SAC update 次数代替采集窗口。
critic/target 的历史由 2.5 原始观测回放重建，不为未使用的采集 critic 再计算一套状态。

## 探索：直接调用官方函数

调用固定提交 agent.py 中的 `_build_truncated_zeta_cdf` 和 `_sample_flashsac_actions`。
没有复制公式，没有另写高斯噪声、tanh、zeta 采样或标准差处理。
采样视图使用官方 Network 包装同一个 actor.head，不拥有另一套参数或优化器。

官方 helper 内部调用 get_mean_and_std，因此先由共同 Drive/LSTMCell 更新当前返回 ID 的隐特征，
再把完整全局隐藏表交给原生 head/helper。
这样在一次原生共享噪声刷新时，未出现在当前 recv 中的 ID 也会刷新缓存噪声，
而它们的 LSTM 不会额外前进一步。
只把当前 ID 的动作发送给仿真；没有让未返回 worker 多执行环境步。

代价是每次启用原生探索时，native head 会计算全局槽位的 mean/std，包含本次未返回的槽位。
这些 head 前向使用 training=False，不更新 BatchNorm 统计。
此处选择先保持原生全局重复语义，实际开销尚未测量，不能预先声称无开销或更快。

预热动作直接调用原平台 vector action_space.sample()，与官方 train.py 的随机预热路径对应。
在预热期间也按真实观测推进共同 LSTM，以免到正式采样时丢掉平台应有的记忆。
预热不会调用原生探索 helper 或推进其 zeta 时钟。

## 奖励统计：原函数加异步索引适配

原始 transition 奖励保持原值，不裁剪、不缩放、不在采集阶段归一化。
只对 valid=True 的经验调用原生 RewardNormalizer.update_reward_stats。
临时取出对应 ID 的 G_r 作为原函数输入，调用后 scatter 回全局表，再恢复完整 G_r 引用。
G_r_max 和 RunningMeanStd 始终为同一个原生实例，没有为每个 worker 独立建统计量。
无有效经验时跳过调用，避免把占位零值加入统计或对空张量求 max。
保留原生 done/折扣回报计算，不自行修正其公式，也不在 episode/窗口结束后额外清零 G_r。
后续 learner 必须复用这里的 normalizer，在回放采样后调用官方 normalize_rewards；不能再建第二份统计。
同一条经验只能统计一次；后续桥接不能再无条件调用官方 agent.process_transition 重复更新奖励统计。

## 计数与共享内存

DriveCollector 复制本次 recv 的 mask，保留发送时 memory_start 和 collection_id。
采样数据继续按全局 ID 配对，所有写入回放的原始数组均为复制，避免后续 worker 覆盖。
下一轮动作使用新场景 observation；transition.next_observation 仍使用重置前最后观测。

received_slots 记录原 vector recv mask.sum()，包括 reset 得到的初始观测槽位，
对应原 PPO 采集计数口径；它不是有效经验数。
valid_transitions 单独记录真正参与经验/奖励统计的位置。
最终日志横轴、计数展示及进度停止条件仍需由后续循环和第三步日志接入明确使用。

## 仍未接通

- 2.5：按原采集窗口保存原始历史，构造当前/下一观测正确的循环回放与 n-step。
- 2.6：官方优化器、损失及更新调度，以及平台窗口事件和终端面板的实际刷新。
- 第三步：正式日志、SP/HR 评估与保存恢复。
- 固定官方包的 JAX 类型导入依赖仍未处理；未安装依赖、注入类型 shim 或更换实现。

本轮没有修改 third_party/flashsac 中任何文件，也未改变仿真、动作缩放和重置条件。
