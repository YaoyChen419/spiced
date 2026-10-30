# 配置与项目接口

唯一日常参数文件：`pufferlib/config/ocean/drive.ini`。启动时选 `--agent fastdsac` 后按需读取，不再要求分开的 native/PER JSON 或带参数的专用脚本。

| 配置区 | 职责 |
|---|---|
| env / vec | 原仿真、动作、奖励、地图、并行采集 |
| policy / rnn | 共用 Drive 和 LSTM 宽度 |
| train | 共享 seed、agentstep 总预算、采集窗口/BPTT、保存周期 |
| eval | 原平台评估、视频、WOSAC 及指标 |
| fastdsac | 原生算法学习参数；保留用户批准的覆盖 |
| fastdsac_per | PER 优先级及 IS 权重 |
| fastdsac_adapter | 选择 drive_lstm，映射平台字段，按总 agent 槽预算结束 |

PPO 仍读取原配置区，忽略 FastDSAC 专属区。FastDSAC 不自动接收 PPO 的 optimizer、GAE、clip、熵系数、学习率等设置。只有 adapter.platform_keys 列出的通用字段以及显式 CLI 映射进入原生参数；避免同名字段含义混淆。

## 优先级与旧输入

无外部 JSON：原生 BaseArgs → INI fastdsac 区 → 显式算法 CLI/程序覆盖 → 显式平台字段映射。平台映射与显式算法覆盖控制同一字段时仍报冲突，不随意选赢家。

指定 `--fastdsac-config` 时，原生 JSON 替代 INI 算法默认值，保留原先的 native_mlp/原生向量预算语义；不把平台默认预算隐式覆盖到旧 JSON。CLI 明确指定的平台覆盖仍有效。PER 优先读取外部 PER JSON，其次 checkpoint 继承，最后才是新项目运行的 INI 默认值；显式 PER CLI 最后覆盖。

INI 默认值单独记录在 `_fastdsac_defaults`、`_fastdsac_per_defaults`、`_fastdsac_adapter_defaults`，不会伪装成 CLI 显式值。config.json 同时记录原始配置、原生覆盖、CLI 覆盖、参数来源和 fastdsac_effective。调参以实际生效值为准。

旧 JSON/直接程序调用仍须明确提供 seed、回放深度和原生或平台预算；只是不再强制要求这些值来自外部文件。

## 单位与组件规则

- train.total_timesteps：agentstep；fastdsac 原生 total_timesteps：累计 N 个接收槽的逻辑步，N为总agent数。平台 `ceil` 取整保留完整逻辑步并记录越界步数；外部原生预算不换单位。
- train.batch_size：采集记忆/周期换算窗口；fastdsac.batch_size：学习 batch，不能混用。
- 共享 Drive 64→256、LSTM256、BPTT32；Actor保留256→128→3双高斯头。架构/恢复检查集中在 settings.py，不改模型内部公式。
- 学习 batch 继续按原生 N*K 生成并执行既有 PER 整除检查；不自动补样本或改采样概率。
- JSON旧参数、原检查点推理及恢复接口保留；内部控制模块已归并，详见 README 的目录和 sources.json 映射。
- sweep/controlled_exp 继续使用项目 INI 的相应配置区，也保留可选实验空间 JSON。搜索空间仍必须使用当前算法实际支持的参数，原 PPO 专用默认轴不会被偷偷转成 FastDSAC 参数或自动展开新实验。

完整学习、回放、记忆、日志及评估语义见保留的历史合同与 logging-contract.md；这些内容没有因入口归并而重写。

## Worker 返回接口更新

训练保留 SPiCED 的 `vec.num_workers=8`、`vec.batch_size=4`，不再强制每次返回全部 worker。
每次收到 4 个 worker 后，按稳定 agent ID 配对其此前发出的动作与观测；
首次 reset 返回且尚无对应动作的行不写入 replay。下一次动作仅针对当前收到的 worker。
各 worker 复用同一个原始回放池的切片，独立推进环形指针、BPTT 时钟和 PER 段；
PER 仍对所有 worker 的有效段统一抽样，保持优先级与 IS 规则。

原生 `num_envs=N` 仍为总 agent 数。每累计收到 N 个 agent 槽执行一次原生训练块，
不要求这 N 个槽来自全部不同 worker；默认对应两次 4-worker 返回。
每块仍为 2 次 Q 更新，学习 batch、Actor/alpha 延迟、warmup、scheduler、beta、
生命周期周期和总预算沿用原有 N 槽单位，避免把接收次数翻倍变成 UTD 翻倍。
日志横轴仍按每次实际返回的 mask 累加。

记忆窗口按完成的 worker BPTT 行累计，达到平台阈值后清零 h/c；
迟到 worker 的最后一个待完成动作仍归属旧窗口，在收到该动作结果后才关闭其旧段。
因此窗口末尾允许短段，不能把旧动作写入新窗口。历史合同中的“仅完整向量返回”限制
由本节替代；网络、算法损失、终止与超时 bootstrap 规则不变。
本轮只做静态审查，未运行测试、编译或训练，异步运行与吞吐尚未验证。

worker 时钟通过 CPU 上的 `(step, window, position, end, timeout_mode)` 元组传递，
每个到达的 worker 一份，不再为全部 agent 构造同值 GPU 元数据再读回 CPU。
回放只保留历史查询需要的 GPU 时钟副本；旧的 TensorDict 元数据输入作为兼容路径保留。
有效采集样本计数复用 CPU validity，不再为统计执行 `valid.sum().item()`。
PER 反馈的索引范围、代次、有效位置及非有限值计数合并为一次 CPU 读回，
在修改优先级前仍检查并拒绝非法反馈；非有限值回退、优先级公式及 IS 权重规则不变。
采样阶段的权重与候选有效性检查仍保留，不能据此宣称已消除所有 CPU/GPU 同步。

## PER 历史预处理更新

### PER 数据搬运与采集元数据整改

循环 PER 的 loss batch 仅展开动作、奖励、终止及步长等字段，原始观测仍由唯一历史池提供。
唯一学习位置的中间数据也不再保存当前观测或整批后继观测；历史尾部及 reset/final 分支
直接按同一 agent/slot 从 replay.next_observations 读取，普通内部后继继续使用历史池中的
下一实际采集观测。非循环 PER 仍提供原有 current/next observations 输入。
该路径要求原有 Drive/LSTM 的 obs_normalization=False；均匀回放及非循环网络保留原输入方式。
PER 的 owners、starts、lengths、learning_counts、ready/generation 控制副本保留在 CPU，
直接接收采集时已有的 CPU valid/end 标记。仅实际新增、完成、过期的段更新 GPU 元数据和 mass；
采样与反馈仍在 GPU，原优先级、随机采样、IS 权重及非有限值回退规则不变。
旧 record 调用仍可使用 GPU 事件输入，但兼容路径需要读回 CPU，正式训练入口不走该路径。

通过 `--train.train-interval-agent-steps 16384` 累计采集槽后触发原生训练块，
每块仍按 num_updates=2 更新，保留超额采集额度；warmup/重建 replay 后重新累计额度。
默认0保留原调度。N=8192、学习batch32768时，16384对应名义UTD4；
日志 q_sample_utd 仍按实际有效采集样本统计。LR调度、beta和保存周期继续使用原环境采集时钟。
此处仅源码与AST静态审查，未运行测试、编译或训练，不宣称数值和SPS收益已验收。

默认 `ppo_proxy` 按已去重的 BPTT 段直接组织序列，参考 FastTD3 的整段训练路径。
等长历史直接构造 dense LSTM 输入，短段和不同长度历史使用 `pack_padded_sequence`，
一次集中读取各序列的长度；不再逐时间层执行 GPU unique，也不读取父节点后用 Python
逐节点重建连续段。编码仍只处理各角色实际需要的唯一观测，不编码 padding。
记忆清零后的单观测根与下一已采样段的零状态根保持合并，避免重复执行相同历史。

current、successor、Actor 联合历史在长度相同时复用同一份索引计划；
Actor 不更新时不构造联合计划。复用的是原始序列与索引，各网络仍用自己的参数计算，
不缓存可训练特征或 h/c。重复抽样的损失次数、独立随机动作、IS 权重及 TD 反馈不变。
显式选择 `final_observation` 且实际存在最终观测分叉时，保留原通用历史树路径，
从旧历史计算 bootstrap，保持共享前缀的梯度语义；无此分叉时也使用直接序列路径。
均匀回放的历史接口保留，本次优化针对当前默认开启的 PER 路径。

本轮仅做源码及 AST 静态审查，未运行测试、编译或训练，不代表数值或吞吐已通过运行验收。

## 循环训练执行整改

训练历史仍由回放提供原始观测、零状态起点、查询索引与必要的bootstrap尾部；
训练前向已从按时间层调用LSTMCell改回融合nn.LSTM整段执行，采集仍用共享参数的LSTMCell。
计划在采样时构造并复用，只包含token/节点/父段索引，不缓存可训练特征或h/c。
普通无分叉历史为一次packed LSTM调用。真实分叉切分为不重复的连续段，
子段从父段末尾h/c继续，梯度不detach；每个历史节点仅计算一次。
输出按原节点顺序恢复，故PER重复位置的权重、独立随机采样和损失次数不变。
BPTT32及原先允许的bootstrap尾部、窗口清零、ppo_proxy/final_observation语义不变。
参数名/形状及LSTM/Cell四项Parameter别名不变，未更改checkpoint schema或算法更新逻辑。

此整改仅经过源码与AST静态检查，按用户要求未运行测试、编译或训练。
不能据此宣称GPU运行、数值梯度或SPS改善已验证。服务器先前OOM对应的编译模式覆盖
`--fastdsac.compile-mode default`仍应保留；本轮没有修改其他训练参数。


### 固定段学习批次

循环 PER 训练入口保留 `batch_size / per_sequence_length` 次段抽样和固定
`batch_size` 个学习槽，用 mask 排除短段/无效槽；不补采、不改变 PER 概率和
原始 IS 权重。Q/Actor/alpha loss 的分母仍是有效位置数，Q std EMA、统计和
优先级反馈也排除占位。`learned_samples`、UTD 继续计真实有效抽样位置。
`replay/learning_batch_positions` 和 `replay/valid_learning_fraction` 单独记录
名义大小和有效占比。观测与历史仍去重，LSTM 不为占位推进额外时间步。

固定的是段学习槽及其 loss 张量；唯一历史、编码器输入和部分去重头计算
仍可变长，不保证整条更新成为一个 CUDA Graph，也不预设 SPS 收益。
占位会增加低维逐位置计算和随机数消耗，因此不保证与压缩路径逐位/同轨迹一致；
有效位置仍独立调用原生高斯采样，loss、更新次数与采样概率定义不变。
