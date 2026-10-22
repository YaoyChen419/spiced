# 3.3：保存与加载

> 当前更新：已接入32步片段PER并将容量设为262144；最新参数、修改边界及未验证项见 [flashsac_per.md](flashsac_per.md)。下文含该阶段的历史记录。

## 保存内容与结构

周期沿用平台 train.checkpoint_interval，单位为已完成的采集窗口，当前 ini 值为 500。
0 关闭周期保存；正常训练结束仍保存一次。不是每 500 次 SAC 更新。

目录：`<train.data_dir>/puffer_drive_<run_id>/`。

- `model_puffer_drive_<窗口>_step<agent_steps>.pt`：actor 原始 state_dict、完整配置、
  实际 native_config、平台计数、RNG、原生状态目录名称及是否含回放。
- 同名 `.flashsac/`：直接调用官方 FlashSACAgent.save 写出的 actor、online critic、
  target critic、temperature、reward_normalizer、agent_state 文件。
  包含原生优化器、调度器、更新计数、AMP GradScaler；不自行重写这些状态格式。
- 可选 `.flashsac/replay/slots.pt` 和 `contexts.pt`：官方索引环数据及实际原始历史对象图。
- `trainer_state.pt`：平台 latest 指针，包含 model_name、global_step、update、run_id。
- 正常结束时，data_dir 下 `puffer_drive_<run_id>.pt` 是指向最终描述文件的符号链接。
  文件名增加 step，防止同一窗口内结束时误用此前保存的旧状态。

原生目录先写入临时目录并发布，随后原子发布 .pt 和 latest 指针。
崩溃遗留的不完整目录不被当作有效 checkpoint；不自动删除或覆盖可疑残留。

W&B 的 checkpoint artifact 包含 .pt、latest 和完整 .flashsac 目录。
原平台最终 model artifact 保留为策略描述文件，可评估/策略加载；
**学习恢复应下载完整 checkpoint artifact，不能只下载单独的 model .pt。**

## 三种加载含义

| 使用方式 | 恢复什么 | 不恢复什么 |
| --- | --- | --- |
| `eval puffer_drive --load-model-path <文件>` | actor 权重及原生 head 配置，调用已接好的原评估器 | 不创建训练优化器或训练回放 |
| `train ... --load-model-path <文件> --load-mode policy` | 仅 actor，包含其 Drive/LSTM 与 head | critic、温度、优化器、统计和计数均新建，是策略 warm start |
| `train ... --load-model-path <文件> --load-mode learning` | 官方完整学习状态、调度器/AMP、平台累计计数、更新额度和 Python/NumPy/Torch RNG | 默认不加载回放；仿真物理状态不恢复 |

3.4 用户选择了默认 IsaacLab 配方；训练加载其他配方时需显式选择匹配的 recipe。
加载要求同一组件结构和动作接口；learning 模式进一步严格检查实际原生配置、
平台环境/vector、采集窗口、片段长度、种子、精度设置和预算。
不因为想延长训练就偷偷重设学习率调度；需要改变这些配置时应另行确定实验范围。
旧 flashSAC/PPO 格式明确拒绝，不猜测层名或自动部分加载。
`--load-id` 尚不支持，使用本地完整文件路径。参数不适用时明确报错，不静默忽略。

## 回放开关

- `--save-replay`：保存成熟学习记录与其原始历史；默认关闭，避免不经确认附带巨大回放。
- `--restore-replay`：仅允许与 learning 模式一起使用；若文件未含回放，明确报错。
- 回放保存沿用实际配置的容量、gamma、n-step、horizon；加载不匹配时拒绝。
- 不能只保存 slot 索引或旧 latent。已存记录的完整原始上下文随对象图保存并恢复。
- 未成熟 n-step、等待 bootstrap 上下文、尚未返回的采集经验不恢复。

## 恢复边界

**这是恢复学习状态并重启仿真，不是逐步无缝续训。**

仿真重新 reset，采集 LSTM 清零，从新 collection_id 开始，丢弃未完成窗口。
归一化器的均值/方差/max 保留，但旧场景逐 agent 的 G_r 清零，防止串入新场景。
这是新 episode 接口处理，不改归一化公式；已成熟回放的历史仍独立保存。

learning 模式恢复累计 agent_steps、有效经验、已配对经验和网络更新等计数；
新 reset recv 继续按平台规则计步。SPS 从新会话的新增步数计算，不把历史步数算成瞬时吞吐。
新会话使用新 logger/run_id，不覆盖旧实验；uptime/profile 和未发布日志区间不接续旧会话。
即使恢复 Python/NumPy/Torch RNG，也没有保存 C 仿真实体、C rand、worker 顺序或动作空间 RNG，
因此不能保证恢复后轨迹与未中断运行相同。

## WOSAC

保存后调用 checkpoint-backed 子进程，显式读取该 actor，不回退为随机策略。
继续使用原 WOSACEvaluator 的轨迹和 realism 公式、原场景配置映射及 600 秒超时。
FlashSAC 通过可选 sample_eval_actions 接口使用官方确定性动作，保留原 LSTM rollout 规则。
输出沿用原 eval/wosac_* 键。该选项默认仍关闭，没有改变实验默认任务。

修复原 evaluate 的结果合并缩进：首批已达到目标会先 break，旧代码可能未创建 df_combined；
现在统一在循环后合并所有已收集批次，不更改指标公式。
此修正也作用于本分支 PPO 的 WOSAC；跨分支比较需使用一致的评估器版本，
不能将旧版漏汇总的结果与修正版结果直接混比。
子进程失败、超时或缺字段会明确失败，不产生假分数。

## 本轮验证范围

仅 AST、调用路径、官方 31 文件哈希、PPO 原方法及评估公式源码比较、git diff --check。
没有实际保存/加载 checkpoint、运行回放、仿真、WOSAC、W&B 或测试。
磁盘原子性、跨设备加载、CUDA/compile、进程行为仍需后续运行验证。
未安装依赖或改变项目环境；已知 JAX 依赖问题仍保留。未提交或推送。
