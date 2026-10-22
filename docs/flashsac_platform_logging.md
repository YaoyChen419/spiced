# 3.1：SPiCED 日志、终端与 W&B 接入

> 当前更新：已接入32步片段PER并将容量设为262144；最新参数、修改边界及未验证项见 [flashsac_per.md](flashsac_per.md)。下文含该阶段的历史记录。

## 数据路径

环境路径未重算指标：C `add_log` → binding `vec_log` → Drive.step info →
vector.recv → collection.infos → FlashSACMetrics → 同一份终端/W&B 汇总。
`score`、`route_progress`、碰撞、越界等已有数值保持原定义，统一写入 `environment/*`。
各次 report 返回条目的算术平均与 PPO 对齐，不改为按 agent 数二次加权。

学习路径：官方 `FlashSACAgent.update` 返回值 → FlashSACMetrics → 独立算法指标。
每个指标只平均本日志区间内实际返回的值；actor 延迟更新时，不填零、不重复旧 loss。

`training_logging.py` 从 pufferl.py 原样抽出 NoLogger、NeptuneLogger、WandbLogger；
PPO 改为导入同一批类。原有初始化、log、close、download 方法不变。
新增 finish 供本阶段只关闭日志、不上传模型 artifact；平台保存完成后再对接 artifact。
FlashSAC 不导入 PPO learner 或其 advantage kernel，也不使用官方 FlashRL logger。

## 指标对应

| 指标 | 本接入的含义 |
| --- | --- |
| `environment/<原 info 键>` | 真实采集指标，保留 SPiCED 含义；不是确定性评估指标。 |
| `agent_steps` / W&B step | recv 的 mask.sum 累计，包含首次 reset recv，沿用平台计步规则。 |
| `SPS` / `uptime` | 平台采集计步速率、累计墙钟时间。 |
| `epoch` | 完成的平台采集窗口数；终端显示 Collect，不能解释成 SAC 更新数。 |
| `learning_rate` | actor 优化器当前学习率，即策略学习率；另记三套优化器学习率。 |
| `environment/perc_transitions_used` | 最近完整返回的已关闭采集窗口中，有效位置 / 已发送位置。是平台 mask 有效比例，不是回放采样率或 UTD。首次完整窗口前不填假值。 |
| `flashsac/usage_collection_id` | 上述比例所对应的窗口 ID。异步未返回完时不拿不完整窗口覆盖它。 |
| `losses/actor_loss` | 官方 actor/loss，本区间实际 actor 更新调用的均值。 |
| `losses/critic_loss` | 官方 critic/loss 的均值。 |
| `losses/temperature_loss` | 官方 temperature/loss 的均值。 |
| `flashsac/actor/entropy`、`actor/mean_action`、`critic/max_entropy_bonus`、`temperature/value` | 原生返回值加 flashsac 前缀；不伪装为 PPO loss、ent_coef 或 eval。 |
| `performance/*` | 共享 Profile 的累计计时；performance/eval 在原 PPO 也表示采集阶段，FlashSAC 终端明确显示 Collect。 |
| `flashsac/replay_size` | 已成熟、可索引的回放记录条数，包含 n-step 和上下文就绪约束。 |
| `flashsac/valid_transitions` | 采集到的有效原始经验累计数；不同于成熟回放记录数。 |
| `flashsac/received_transition_rows` | 已配对返回的原始经验位置数，包含无效占位，不包含未配对 reset 返回。 |
| `flashsac/network_updates` | 完成的官方 update 调用次数；也是 critic 更新调用次数。 |
| `flashsac/actor_update_calls` | 按原生延迟规则计算的 actor 更新调用次数。AMP 可能跳过 optimizer.step，因此不能称为实际参数变动次数。 |
| `flashsac/critic_samples` | 累计真实有效critic学习位置数；PER空位先剔除，允许重复采样；名义位置数另记critic_sample_positions。 |
| `flashsac/nominal_sample_utd` | 每 recv 更新额度 × 原生学习 batch / agents_per_batch。 |
| `flashsac/samples_per_valid_transition` | 累计 critic_samples / 累计有效原始经验，预热等因素包括在内；不能与前一项混称同一个 UTD。 |
| `flashsac/{actor,critic,temperature}_learning_rate` | 对应优化器当前学习率。 |

不输出不存在的 PPO policy/value loss、clip fraction、explained variance、ent_coef，
也不填 anchor_entropy=0 冒充实际启用 anchor。不创建 eval/* 占位值。
条件分布直方图等 PPO 可选支路未在本步伪造；完整实验配置保存在 W&B config。

## 汇总和生命周期

- 每个 recv 的 info 只汇总一次，最后一个返回也不会丢掉。无新 info 的日志不重复旧环境指标。
- 非数值 info 不作为 scalar 指标；环境返回的数组按数值条目纳入均值。
- 沿用平台 0.25 秒日志门限；FlashSAC 可以在 recv 更新之间上报，PPO 在采集/训练窗口后检查门限，日志时间分辨率因此不完全相同。
- 终端保留原 PufferLib 面板、资源监控和性能布局，加入回放/有效经验/更新计数。
  终端可保留上次环境统计供查看，W&B 只发本区间新统计。
- logger 在运行时配置映射完成后创建，记录 native_reference 与 native_training。
  正常结束或异常退出时 finish；本轮不实际连接 W&B、不发任何远程日志。

## 验证范围和后续

仅 AST、官方文件哈希、PPO/logger 原方法源码比较及 diff --check；不运行测试。
不能据此声称 W&B 已成功联网或图表已验证。
仿真、采集记忆、回放和原生学习计算未在本步修改。
评估、checkpoint 和回放恢复留待 3.2/3.3；当前入口仍明确拦下这些未完成的请求。
已知 JAX 依赖和运行兼容性问题仍保留，尚不能发正式训练命令。


3.2 更新：self-play/human-replay 评估已接通并沿用原 eval/*；WOSAC 与保存仍待 3.3。详见 flashsac_platform_evaluation.md。
