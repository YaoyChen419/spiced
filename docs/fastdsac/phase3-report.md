# FastDSAC 第三阶段报告：Drive + LSTM 接入

日期：2026-10-27；分支：`fastdsac`；阶段起点：`4f6a6d83`；实现审查截止：`ee779744`。

第三阶段的代码接线和静态审查已完成。现有 `native_mlp`、`drive` 继续保留，新增 `drive_lstm`。原生 FastDSAC 的 Gaussian 计算、损失、alpha、Q std EMA、优化器和更新规则保留；新增的是经确认的 Drive/LSTM 表示及 SPiCED 历史、边界和生命周期接口。

本报告不代表运行验收：未导入项目模块、构造模型、执行张量计算、运行测试、编译、模拟器、评估或训练。没有测得学习效果、吞吐、显存占用或数值一致性。

## 1. 来源与阶段记录

| 来源 | 固定版本 / 用途 |
|---|---|
| SPiCED main | `c8ea358305e76615018d7adf1f82a886450f09c5`，平台与组件来源 |
| FastDSAC main | `7c916b430d474ee80df0dc391ddfd1c90c50bbe0`，算法来源 |
| ftlstm-sharedQ | `0a9ffcefee3ee0f2893967b96ad323356e5ca3ec`，参考已核对的记忆和超时经验；不是继承起点 |

| 步骤 | 提交 | 内容 |
|---|---|---|
| 3A | `31e28528` | 冻结结构、记忆、超时与回放契约 |
| 3B | `03e63c75` | 提取 observation-only LSTM/Cell 组件 |
| 3C | `3c574ce9` | 稳定 agent ID 采集记忆与窗口边界 |
| 3D | `578a8c5c` | 原始历史与学习位置回放 |
| 3E | `449780fa` | 循环 Actor、Q、目标 Q 接入原生学习计算 |
| 3F | `ee779744` | 配置、保存加载、恢复及评估接口 |
| 3G | 本报告所在提交 | 最终静态审查与阶段收尾 |

## 2. 最终网络和初始化

```text
Actor：独立 DriveEncoder → Actor LSTM → 原生 fc_mu / fc_log
Q：共享 DriveEncoder → 共享 Q LSTM → 拼接动作 → 两套独立原生 GaussianQNetwork
目标 Q：独立目标 DriveEncoder + LSTM + 两套目标 GaussianQNetwork
```

| 项目 | 当前配置及规则 |
|---|---|
| Drive 对象分支宽度 | 读取平台 policy.input_size，现有 64 |
| Actor 编码输出 / LSTM 宽度 | 原生 actor_hidden_dim//2，现有 512 派生为 256 |
| Actor 输出分支 | 保留原生 Ha//2→Ha//4→动作维数，现有 256→128→3 |
| Q 编码输出 / LSTM 宽度 | 读取平台 policy.hidden_size，现有 256 |
| Q 后续网络 | 保留原生 critic_hidden_dim，现有 1024；没有压成 256 |
| 记忆权重 | Actor、在线 Q、目标 Q 分开；Q1/Q2 只共享 Q 表示部分 |
| 单步 / 序列 | LSTMCell 与 nn.LSTM 的四个 Parameter 直接绑定 |
| Drive/LSTM 归一化 | 必须显式 obs_normalization=False；保留环境缩放和编码器 LayerNorm |

循环编码器的矩阵使用与平台 LSTM 有效初始化一致的 orthogonal gain=1，bias=0，LayerNorm 一维尺度保持原值。nn.LSTM 保留默认初始化；原生 Gaussian Actor 输出头与 Gaussian Q 不被 PPO Wrapper 的批量初始化覆盖。

循环采集使用在线 Actor，在 no_grad 下调用原生动作采样方法，避免向第二个循环模块注入参数而拆开 LSTM/Cell 绑定。非循环分支继续采用原生 actor_detach 数据共享路径。这里没有引入目标 Actor。

代码入口：[observation_memory.py](../../pufferlib/observation_memory.py)、[recurrent_networks.py](../../pufferlib/fast_dsac/recurrent_networks.py)、[learner.py](../../pufferlib/fast_dsac/learner.py)。

## 3. 采集与训练记忆

- 当前 BPTT 读取平台 `train.rollout_horizon=32`；采集窗口阈值读取平台 `train.batch_size=524288` 个观测槽。它们独立于原生 FastDSAC 的 batch_size、learning_starts、num_updates 和总预算。
- 采集 h/c 从零开始，按稳定 agent ID 读写；所有实际观测槽推进记忆，包括不能计算 loss 的死亡/无效上下文。
- terminal/truncation 不单独清空采集记忆。每完成一个 32 步行，累计 N×32 个观测槽；达到阈值后关闭窗口。因此实际窗口槽数可能超过阈值，并单独记录。
- 旧窗口最后一个动作的 transition、有效性和边界先写好，再清空 h/c 与 Python dead 记账；不修改 C 实体 removed 状态，不把 memory_end 伪造成 episode 终止。
- 完整向量窗口必须满足 W>=N×T，不满足时报错，不自动降低并行、序列长度或窗口阈值。
- 训练每个学习位置从其所属 32 步片段起点以零状态展开，不使用采集旧 h/c，不增加 burn-in。采集可以跨多个 32 步行携带记忆；这项采集/训练初始化差异按已确认的平台协议保留。

代码入口：[recurrent_collector.py](../../pufferlib/fast_dsac/recurrent_collector.py)、[drive_adapter.py](../../pufferlib/fast_dsac/drive_adapter.py)。

## 4. 超时与窗口边界

设 A 为动作前观测，B 为动作后、reset 前真实最终观测，C 为 reset 后观测。

| 情况 | TD 后继历史 |
|---|---|
| 普通过渡 | 当前片段前缀追加真实下一观测 |
| 普通过渡且采集窗口结束 | 下一观测从零状态开始；memory_end 不关闭 bootstrap |
| 纯 timeout，ppo_proxy | 使用包含 A 的当前前缀，不重复输入 A，不用 C |
| 纯 timeout 且采集窗口结束，ppo_proxy | 仍使用旧窗口包含 A 的当前前缀 |
| 纯 timeout，final_observation | 旧前缀追加 B；即使窗口同时结束也保留旧前缀 |
| 真实 terminal，含与 timeout 同时出现 | terminal 优先；沿用原生 bootstrap 规则，终止目标不 bootstrap |

新实验的各网络变体默认 `ppo_proxy`；`final_observation` 保留为显式选择。投影只改变回放的纯超时后继，不修改实际采集下一观测、奖励或事件。没有复制 PPO 的 reward bootstrap 修补，也没有重复加 bootstrap。原生 disable_bootstrap 开关继续生效。

第一、二阶段检查点没有记录模式，按当时实现固定解释为 final_observation。其历史报告不因第三阶段默认值改变而重写。

## 5. 回放和原生学习边界

回放存原始观测及独立的时间、窗口、片段元数据，不存可训练特征或旧隐藏状态。每次完整采集返回都写入，包括没有有效 loss 的上下文包。

保持每 agent 均匀时间提案；每次名义位置数仍为 N×max(1,floor(batch_size/N))。仅抽中的有效学习位置参与 loss；上下文和目标尾部不增加学习样本，也不形成 32 步回报。重复提案保留原生有放回计数。

历史经 PackedSequence 组织，只编码真实 token；current_indices / successor_indices 定位输出。当前历史最多 T=32，普通目标可能需要 T+1=33 个 token；目标分支不反向传播。环形覆盖造成前缀缺失时过滤该位置并统计，不跨代拼接，不重采样补满；空 batch 跳过并记录。

**保留原生的是提案分布和名义预算。** 历史资格筛选会改变实际可学习集合，不能声称最终有效样本分布或实际 UTD 与原生完全相同。训练日志区分 replay_draws、learned_samples、history_rejected、历史 token 数和 empty_batches。

Q 更新时，在线 Actor 和目标 Q 分别用自己的参数从原始后继历史计算目标；当前 Q 用当前历史计算 loss。Q optimizer 更新后，为 Actor loss 重新展开 Actor 和当前 Q 历史，不复用更新前特征，不截断动作至 Q 的原生梯度路径。目标编码器/LSTM 与目标 Q 一起进入原生 Polyak 更新。

未改 Gaussian 采样、目标动作变换与 log-prob、Q/Actor/alpha loss、Q std EMA、AdamW、学习率、scheduler、AMP/compile 配置或原生延迟更新条件。

代码入口：[recurrent_replay.py](../../pufferlib/fast_dsac/recurrent_replay.py)、[replay_adapter.py](../../pufferlib/fast_dsac/replay_adapter.py)。

## 6. 配置、检查点与评估

`--fastdsac-network` 支持 native_mlp / drive / drive_lstm；`--fastdsac-timeout-bootstrap` 支持 ppo_proxy / final_observation。未指定架构/模式时，新训练采用 native_mlp / ppo_proxy，加载采用检查点记录或历史推断；显式冲突拒绝加载。

| 检查点格式 | 处理 |
|---|---|
| schema 1 | 保留第一阶段原生 MLP 读取；超时模式推断为 final_observation |
| schema 2 | 保留原生 MLP / Drive 读取；超时模式推断为 final_observation |
| schema 3 | 保存网络与 collection_spec；循环网络记录宽度、初始化、Parameter 共享规格及记忆设置 |

恢复继续保存/加载网络、优化器、scheduler、alpha、EMA、scaler、RNG 与累计计数。环境、replay 和 h/c 重新建立，记忆窗口从零开始并重新采集预热；collection_progress 只描述保存时进度，不用于续接新环境，不能声称逐步精确续跑。

评估包装器在调用者的 state 字典中维护 h/c。人类回放、自博弈、WOSAC 每次重复 rollout 和逐地图脚本均新建状态；rollout 内不按 BPTT、训练窗口或 episode 标志自动清零。随机采样 stochastic 与均值 mean 继续分开记录。没有改指标公式。

代码入口：[architecture.py](../../pufferlib/fast_dsac/architecture.py)、[train.py](../../pufferlib/fast_dsac/train.py)、[checkpoint.py](../../pufferlib/fast_dsac/checkpoint.py)、[policy.py](../../pufferlib/fast_dsac/policy.py)。

## 7. 静态证据及未验证项

| 源码对照组 | 本轮结果 |
|---|---|
| 锁定的原生 FastDSAC | 20 项相符：网络字节、BaseArgs、normalizer/replay、构造、数学片段、更新与来源哈希 |
| 平台及参考记忆组件 | 11 项相符：LSTM/Cell 绑定、单步/序列、编码初始化、编译边界 |
| 采集接口 | 13 项相符：ID 映射、完整行计数、窗口/超时、有效性记账 |
| 历史回放 | 16 项相符：原生提案、完整历史、打包索引、边界与样本计数 |
| 循环学习接口 | 28 项相符：数学主体、梯度调用位置、头初始化、优化器与更新顺序 |
| 生命周期 | 32 项相符：恢复主体、训练采样预算、预热条件、评估状态与旧模式推断 |

这些对照有范围重叠，不是独立运行测试。数学对照在移除明确的历史接口分支/参数后比较 AST；不将改动过的 learner 宣称为全文逐字相同。原生 networks.py 仍与锁定上游逐字节相同。

16 个 FastDSAC Python 文件与登记接口合计 25 个源文件完成 AST 解析，包内相对导入目标存在。相对第二阶段，本阶段未改 C 物理、环境奖励/动作映射、vector、公共配置、原 Drive 编码器或 PPO LSTMWrapper；公共评估只扩展记忆状态选择。Git 差异格式检查无问题。

审查辅助脚本保留在工作区 `work/fastdsac_plan_20261026/`，不作为项目测试加入仓库。包括 review_3g_native.py、review_3b_source.py、review_3g_collection.py、review_3d_source.py、review_3e_source.py、review_3f_source.py。

尚未验证：运行依赖/API 兼容性，PackedSequence 数值与索引行为，LSTM/Cell 数值一致性及参数共享实测，梯度和目标更新实测，AMP/compile/CUDA 图兼容性，检查点往返及旧格式加载实测，真实环境/评估/训练效果与资源消耗。源码解析不能替代这些结果。

现有限制仍为单设备、完整向量返回、对称观测、零观测噪声、固定 lambda=0、单步回放、reward_normalization=False。不新增 partial async、DDP、多步、PER、辅助损失或训练频率。export/profile/sanity/sweep 不在本轮兼容性声明内。

第三阶段到此完成静态交付。后续运行验证及正式 benchmark 配置须另行确定；本轮未启动，也未代调原生算法参数。
