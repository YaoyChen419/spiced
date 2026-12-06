# SPiCED：3.0 BIN 与 OpenGigaFlow 奖励

以 `enhancedmap@30ea888a96b071f9208468e236764626d4be5a4c` 为起点。参数取自 SwanLab 实验 `FastDSAC-bcanchor30h-pa0.35-pb0.4-bu256-20261128-014402`。

## 启动

完整的拉取代码、依赖安装、编译和启动命令统一维护在 [README](../README.md#waymo-30-binfastdsac-使用步骤)。使用标准入口 `python -m pufferlib.pufferl train puffer_drive`，通过 `--env.map-dir`、`--env.num-maps`、`--fastdsac.anchor-path` 传入路径及地图数量。

正式配置保留 `anchor_lambda=0.001`。首次加载在原地图目录的 `.spiced_adapter` 中生成布局缓存，后续启动复用。评估地图通过 `--eval.map-dir` 独立传入，也需要使用 3.0 BIN。

## 保留的设置

- 使用 SPiCED 普通场景加载和 `control_agents` 规则，每场景最多 32 个参与者、最多 32 个策略对象，未使用 ranked 任务选取。
- `delta_local`、`dt=0.1`、观测 1136 维，自车包含迁移奖励的全部系数。共享 Drive-LSTM 的隐藏层、Actor／Critic 构造和更新沿用原实验。
- 8 个 worker、8 个环境进程，每进程 1024 个 agent 槽位，vector batch 4。
- PER alpha 0.35、beta0 0.4，buffer 256，学习 batch 32768，dense history 32。
- 保留原实验单终点任务：到达半径 2.5m、速度上限 100m/s、到达移除、碰撞和出界不移除、换图频率 910、episode_length 110。

## 奖励

固定系数取自 OpenGigaFlow `d4e4d9e` 默认配置，公式和红灯／停车标志判定按其 MIT 源码移植。碰撞、出界、目标到达沿用 SPiCED 的事件判定；车道计算使用其原有空间查询和 BIN 中的车道信息。舒适度从 SPiCED 实际速度与航向变化计算。动力学和任务状态切换仍由 SPiCED 处理，因此此接入未声称两套模拟器产生逐步相同的奖励。

原实验提交引用的 `ranked_il.h` 未纳入该提交，当前补齐了本地 enhancedmap 工作区已有文件以支持原有编译入口。

## 本地检查

使用一个真实 3.0 BIN，适配保留 101 个 actor、227 个道路对象及 SDC 身份。连续运行 920 步，观测和奖励均有限。真实采样进入原有 FastDSAC replay 后完成一次共享网络更新，编码器、LSTM、Actor 和双 Critic 的参数均发生变化。该次检查使用 CPU、关闭编译和 AMP，并临时关闭 BC anchor；正式启动配置保留原设置。AutoDL 上的 351 张地图和长期学习效果仍需正式运行确认。

另经实际训练入口完成 2048 个 agent 步，PER 开启，执行 66 次 Critic 更新及 33 次 Actor 更新，replay/nonfinite_updates=0。此检查同样临时缩小并行数、buffer 和 batch，并关闭 CPU 上的 AMP／编译与 BC anchor。

## 奖励系数观测

`reward_mode=opengigaflow` 时，自车输入为 23 维，总观测为 1136 维。原碰撞、出界条件槽使用实际基础系数 -1.5，另增加碰撞速度项、红灯、停车标志、车道、舒适度、前进、时间、倒车、超速和车道速度对齐系数，完整下标见 README。观测与奖励计算共用同一份系数定义。

旧 BC 文件经输入投影后仍读取 1125 维，并使用其原训练条件。以生成的旧格式 BC 文件检查，投影后的输出与原格式输入调用结果一致；开启 anchor 后完成一次共享网络更新，结果均为有限值。该检查不涉及用户尚未提供的实际 BC 权重。

新观测经完整训练入口完成 2048 个 agent 步，PER 与生成的旧格式 BC anchor 同时开启，执行 66 次 Critic 更新、33 次 Actor 更新，replay/nonfinite_updates=0。
