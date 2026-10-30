# W&B / SPiCED 日志语义核查与适配

`fastdsac_logging.successor_storage` 记录 `worker_frontier`（循环PER的ppo_proxy）或 `full_ring`（其他路径）；不改变环境、奖励、终止/超时或agentstep指标。采样校验仍在学习前报告IS溢出和有效位置丢失，反馈仍报告过期generation和非法mask。

`fastdsac_logging.optimizer_backend` 记录实际优化器后端：CUDA 为 `fused_adamw`，其他设备为 `adamw`。旧检查点恢复时保留新运行的执行后端，继续加载原有 moments、step、学习率及调度器状态；融合实现不保证与旧运行逐位一致。

2026-10-29：`fastdsac_logging.recurrent_precision` 明确记录循环部分的执行约定：LSTM/Cell 与 h/c 状态为 FP32，编码器和输出头沿用配置的 AMP。因此算法 AMP=BF16 不代表循环算子也使用 BF16。环境指标公式和 agentstep 横轴不变。

日期：2026-10-27；分支：fastdsac；核查起点：0b8bc119。仅修改 FastDSAC 日志适配，不加入 KL/anchor 正则，不修改原生算法或环境指标公式。

## 基准与问题

基准为锁定 SPiCED main 的 `PuffeRL.mean_and_log`、`PuffeRL.evaluate`、`Profile`、`WandbLogger`、`Evaluator.collect_stats`，不是 FastDSAC 仓库的主训练脚本日志。

原接口虽然复用 SPiCED 的 W&B 客户端，但把全部 received 槽数作为横轴，缺少 mask 计数、SPS、uptime、learning_rate/ent_coef 和 performance；损失为无前缀字段，视频只以 stochastic/index 命名。不能把这些称为已经完整对齐。本轮修复如下。

| 字段 | 当前来源及语义 |
|---|---|
| `agent_steps` 与 W&B step | 按每次返回的环境 mask.sum 累计；不等于总槽数，也不等于死亡过滤后的学习位置，不计初始 reset 的空返回 |
| `SPS` | 本次记录较上次增加的 agent_steps / 当前日志间隔墙钟秒；与 SPiCED 的间隔 SPS 定义一致 |
| `uptime` | 本训练循环所在进程的运行秒数；恢复后重新计时，不拼接未保存的历史时间 |
| `learning_rate` | 当前 Actor optimizer 的真实 LR；FastDSAC 是多优化器，critic/alpha LR 额外放在 `fastdsac/`，不使用 PPO 配置默认值 |
| `ent_coef` | 当前 FastDSAC `exp(log_alpha)`；同为策略熵项系数，保留自动温度的算法特征，不复制 PPO 的 entropy schedule |
| `environment/*` | 原环境 info 解包，数值标量及列表/数组按记录窗口求 mean；转移私有旁路不进入指标 |
| `environment/perc_transitions_used` | 当前日志窗口 eligible 收集位置 / received 槽数；对齐原项目的有效采集位置比例，不把 replay 重用后的 UTD 伪装成比例 |
| `losses/*` | Q/Actor/alpha loss、entropy、梯度范数；保留算法含义，统一平台命名空间 |
| `performance/eval` | 复用原生 Profile 的累计采样耗时；eval 在原平台表示训练采集阶段，此处包含采集和 replay 写入，不表示正式 benchmark 评估 |
| `performance/train` | 同一 Profile 的累计采样耗时，覆盖 replay 抽样和原生学习；使用原组件 frequency=5，不外推为全部迭代总耗时 |
| `eval/*` | 原 Evaluator.collect_stats / WOSAC 返回的原生指标；随机模式沿用原字段，mean 模式继续用 `eval/mean/*` 单独标识，防止混用策略模式 |
| `render/human_replay`、`render/self_play` | 按视频实际评估模式记录；同次多视频追加 /1 等索引；mean 模式单列，caption 记录场景、agent_steps 和策略模式 |
| `fastdsac/*`、`replay/*` | Q/Actor 调用与样本计数、UTD、Q std EMA、下一状态目标 Q1 均值统计、PER 权重/概率与覆盖等算法/回放诊断 |

记录触发沿用平台约 0.25 秒墙钟节奏，并在最终步骤、评估/视频完成时强制记录；不改采集、学习、保存或正式评估触发条件。W&B、JSONL、返回的 all_logs 使用同一标量字典。继续直接使用 SPiCED 原生 WandbLogger 与 artifact 上传方式，未新增或调用外部 W&B 服务。

## 不冒充相同的部分

- `epoch` 是 PPO 的 rollout+train 轮次，不能把 FastDSAC 单个向量步骤直接叫同一个 epoch；此处保留 `fastdsac/vector_steps`。通用比较横轴采用 agent_steps。
- PPO 的 value_loss、approx_kl、clipfrac、explained_variance、anchor_entropy 没有同义的 FastDSAC 数值，不填零、不改名冒充。本轮没有新增 KL 正则。
- `losses/entropy` 是 FastDSAC 的采样负 log-prob 估计，不声称与 PPO 的解析熵估计器数值相同；losses 仍记录当前向量迭代最后 learner block 的值，不声称为 PPO minibatch epoch 平均。
- 原 PPO 有效比例取最近 rollout，本实现取日志窗口；分子/分母的含义相同，统计窗口不同。原项目环境 info 的均值并非重新按每个场景的 agent 数加权，本轮不改变评分口径。
- Q 的 qf/qf_min/qf_max 实际指下一状态 target Q1 的均值统计，已明确命名为 fastdsac/target_q1_mean/min/max；不是在线 Q 或包含奖励的 TD target。
- Profile 复用原生实现，只记录确有边界的 eval/train；没有虚构 env、copy、forward、learn 等未单独测量的分项。原组件会在抽样轮同步 CUDA；本轮没有额外模型前向、梯度或采样。
- SPiCED 现有评估汇总仍只输出其原生选定指标，本轮未扩张默认评估指标集合，也未改变随机/均值模式与评估预算。

## 恢复及预算

新的 mask agent_steps 和计数范围保存于既有 checkpoint.counters，resume 恢复，weights 新实验归零。旧 checkpoint 缺少历史 mask 计数时无法精确推导；明确提示并在新 logger run 中从零计数，配置记录 `agent_steps_scope=since_legacy_resume`，不拿 received 槽数冒充真实历史步数。

`received`、valid_received、FastDSAC 学习预算、scheduler、PER beta 进度仍保留原单位和原计数，未被新日志横轴替换。初始化 W&B 前，完整配置包含 fastdsac_logging 契约；算法配置以 fastdsac_requested/effective 为准，PPO train 默认参数不变成 FastDSAC 算法参数。

本轮为源码/AST 静态核查，未导入项目模块、运行测试、编译、训练、在线上传、创建 W&B run 或访问 dashboard。因此不能声称 W&B 在线曲线和视频已验收无误；日志单位与数据来源已静态修正，真实运行和上传仍待后续最小闭环验证。原生公式、学习器、数据语义及公共 WandbLogger 不改。

静态证据：36 项源码/AST 对照一致，包括原生 WandbLogger/Profile、指标汇总、原生算法文件、完整采样/更新块、预算/beta/scheduler/保存/评估调用以及新日志横轴。没有运行项目代码。


## WOSAC 后续修正（修复 3）

原初版接线仍有 eval/wosac/... 与平台 eval/wosac_... 的字段差异。本轮消除该差异：七个原生 W&B 键及取值来源共用 utils.wosac_log_metrics，PPO 原调用体除字典提取外保持一致。场景计算和汇总公式不动；更多原始 WOSAC 指标保存在评估 result.json，不额外写一套面板别名。

WOSAC 随周期/最终保存触发；标准评估临时快照不触发。重合事件共用子进程，协议独立选取，WOSAC 仅执行一次。只触发 WOSAC 时也在 mask agent_steps 横轴写出结果；mean 策略继续明确分开。该修正只做源码/AST 核查，未在线验证。


## Artifact 生命周期修正（修复 4）

周期保存不再只留本地文件：原子保存后提交原生 checkpoint 类型的 artifact，metadata 使用保存时的 mask global_step 和向量步骤。最终保留 run_id:model 入口；统一检查点已包含完整训练状态，单份文件提交，不重复生成 trainer_state 或在 close 时重复上报。

上传路径在 SDK 调用前登记，失败不在 finally 自动重试；未提交的中断快照仅使用其保存时计数提交一次，失败运行明确标记退出码。PPO 的 WandbLogger、保存和下载实现未改；FastDSAC 新接线未在线执行或验收。


### 普通循环回放去重后的历史计数（2026-10-28）

replay/current_history_tokens 与 replay/successor_history_tokens 在普通循环回放中现记录对应角色实际展开的唯一状态节点数，与已采用树结构的 PER 路径一致。此前普通回放记录 packed 展开中的重复节点出现次数，因此该两条资源计数不能跨此次重构当作相同开销口径比较。采样位置数、有效损失位置数、agent_steps、更新次数及所有环境/评估指标定义未改。计数减少不表示少计算了学习样本。
