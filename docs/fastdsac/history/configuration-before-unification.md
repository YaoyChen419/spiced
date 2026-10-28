# FastDSAC 1A：参数来源与差异表

> 以下保留 1A/1C 历史记录。原生 MLP 接入见 [第一阶段报告](phase1-report.md)，Drive 接入与当前架构/检查点约定见 [第二阶段报告](phase2-report.md)。

本文件是静态配置契约，不是可执行配置。以两个main的锁定SHA为依据。算法特征/参数各自保留，环境与组件最终用于公平对照。

## 1. 平台保留与显式接口差异

| 项目 | SPiCED main | 原生FastDSAC接入契约 |
|---|---|---|
| dynamics_model | delta_local | 保持，用户已确定 |
| action_type | discrete | continuous，原生算法需要；不改变C物理映射 |
| continuous delta_local维数 | Python声明2，C读取3 | 修复到3维；当前仅登记，尚未改代码 |
| rnn_name/policy | Recurrent/Drive | 阶段1原生MLP，不构造Drive/LSTM；以后分阶段加入 |
| reward/goal/碰撞/越界 | +1/-1/-1 | 保持 |
| goal_radius/episode_length/dt | 2.5/110/.1 | 保持，禁止带入旧版本150/2.0 |
| lambda_value | 0 | 不增加anchor loss；保留平台功能 |
| 训练reward预处理 | clip[-1,1] | 平台边界保留，再按原生算法设置normalization |
| 执行动作 | 原生连续策略在send前clip到空间界 | 保留；replay/概率采用原Gaussian提案 |
| 评估 | 原生sample_logits随机采样 | 同协议；确定性均值另设显式模式 |
| 地图/控制器/reset/观测 | drive.ini及原生实现 | 无算法专属改动；数据存在性尚未运行核验 |

其余env/vec/eval字段以锁定main为来源，不在1A逐项重新调参。并行数是任务资源配置，算法网络参数不随PPO设置覆盖。

## 2. 原生BaseArgs与代码生效行为

以下以hyperparams.py的BaseArgs为来源；不自动套用Humanoid或Playground任务覆盖。SPiCED独立配置从这些值显式构造，运行配置仍须后续审核。

| 参数/行为 | 原生值/单位 | 处置 |
|---|---|---|
| actor_hidden_dim/critic_hidden_dim | 512/1024 | 保留原生宽度，不用参考分支256 |
| actor/critic lr与end | 均3e-4 | 保留，不用PPO学习率 |
| AdamW weight_decay | .1（含alpha optimizer） | 保留 |
| gamma/tau | .99/.1 | 保留 |
| policy_noise | .001，目标动作均值中心变换尺度c | 保留，不能解释为TD3采集噪声 |
| std_min/std_max | .001/.4，代码裁log_std后exp | 保留实际语义 |
| log_std_init | BaseArgs=0 | 保留该基础值；Humanoid=-2不是SPiCED默认 |
| alpha初值 | 1e-4，代码常量 | 保留 |
| target_entropy | BaseArgs声明0；代码实际=-n_act | 实际3维动作时为-3，记录生效值 |
| Q均值范围 | [-250,250] | 保留基础值；不套C51的±100，也不按reward界忽略熵项 |
| bias/use_cdq | .1/True | 保留 |
| Q std EMA | tau_b=.005，代码常量 | 保留 |
| Q采样与target bound | 采样z限±3；bound为3×EMA std | 保留 |
| num_steps | 1 | 保留，阶段1不加多步 |
| num_updates/policy_frequency | 2/2 | 保留原生块内条件，默认一块2Q/1Actor/1alpha |
| batch_size | 32768，名义值 | 记录实际采样量；原代码floor按agent均分，不悄悄换精确全局抽样 |
| obs_normalization/reward_normalization | True/False | 保留原实现与默认；不继承Drive分支关闭obs normalization |
| use_grad_norm_clipping/max_grad_norm | False/0 | 保留，不继承PPO grad clip=1 |
| disable_bootstrap | False | 保留；平台需提供准确终止/超时和final obs |
| amp/amp_dtype | True/bf16 | 原生配置，不在1A执行或为了检查改默认 |
| compile/compile_mode | True/reduce-overhead | 原生配置，不在1A执行编译 |

原生normalizer在采集和回放obs/next_obs调用中会更新统计，评估update=False。不得未经审核改成另一种统计更新频率。原生scheduler按外层global_step调用，不能简单改成每次gradient update调用。

## 3. 参数单位：已识别、尚未冻结的运行映射

| 参数 | 原生基础值与单位 | 后续必须明确 |
|---|---|---|
| num_envs | 128，同步向量槽 | 从实际SPiCED vector元数据派生，区分总agent/worker/本次返回 |
| learning_starts | 10，代码global_step>10 | 不能变成10条transition或>=10；异步等价单位需在1C/1D明确 |
| buffer_size | 51200，每agent时间深度 | 总容量=num_agents×深度；必须先算显存，未经审核不直接分配 |
| total_timesteps | 100000，外层向量循环 | SPiCED的20B是agent步，不可同名照搬；正式预算另审 |
| eval/render/save_interval | 1000/5000/20000，原生循环单位 | 平台功能保留，触发单位明确，不能照搬PPO epoch |
| seed | FastDSAC=1；SPiCED=42 | 运行种子属实验配置，首跑前明确记录；1A不自行选定 |

原生rb.sample每agent抽max(1,floor(batch_size/num_envs))；实际batch=num_envs×该数量。名义Q sample-based UTD=2×实际batch/一次逻辑采集新增量。对异步返回、无效槽和就绪worker的处理必须独立审查，不能从FastTD3借一个train_interval改变原生预算。

本节未冻结的只是运行/资源映射；算法原生值、单位、禁止隐式覆盖的边界已经列明。不在1A编写可执行启动命令，不承诺已有运行兼容性。

## 4. 当前明确不继承

不继承PPO的GAE、V-trace、clip loss、value loss、Adam配置、更新epoch、BPTT批量；不继承FastTD3的C51、sharedQ、Q256、TD3噪声、PER、回放容量、学习间隔或timeout proxy。
原生SPiCED输入/执行边界是平台契约，保留它们的依据已在1A-contract.md逐项定位。

## 1C接口状态补充（2026-10-26）

- CLI增加--agent fastdsac与--fastdsac-config；算法参数通过独立JSON提供，不从PPO train参数继承。
- 资源/实验字段buffer_size、total_timesteps、seed必须显式指定；未替用户选正式首跑值。
- 1C有效vec.batch_size为vec.num_envs，逻辑step为完整向量返回；原main批次保留在日志元数据，partial async待1D。
- 构造阶段从实际vector派生算法num_envs；rnn_name/use_rnn关闭，env使用已有continuous delta_local，启用转移旁路，lambda必须为0。
- 当前必须显式关闭eval/render/save间隔和use_wandb；可选reward normalization、checkpoint/外部日志/DDP/多步等尚未对接的请求明确报错，不静默改变其行为。
- 核心原生BaseArgs及算法代码不变；这些限制属于1C临时接口能力，不是正式benchmark配置。完整详情见1C-review.md。

## 第三阶段当前接口补充（3F，2026-10-27）

- 新增 `--fastdsac-network drive_lstm`，Actor/Q 各有独立编码器和记忆；Q1/Q2 共享 Q 编码器/LSTM。JSON 仍只接收原生 BaseArgs，Drive 两种变体要求显式 `obs_normalization=false`。
- 循环组件读取平台 `train.rollout_horizon=32` 与 `train.batch_size=524288` 作为 BPTT 和采集记忆窗口阈值；它们不覆盖 JSON 中 FastDSAC 的 batch_size、并行数或更新预算。值须为正整数，完整向量窗口至少容纳每 agent 一个 BPTT 行。主动覆盖组件设置会记录为不同组件规格。
- `--fastdsac-timeout-bootstrap` 提供 `ppo_proxy` / `final_observation`。新实验各架构默认 ppo_proxy，只投影 replay 的纯 timeout 后继，不改奖励、真实事件或采集下一观测。历史第一、二阶段报告中采用真实最终观测的描述继续作为当时记录。
- 未显式指定架构或 timeout 模式时，加载沿用检查点的值；显式冲突拒绝。schema 1/2 固定按 final_observation 解释；新保存 schema 3，增加 collection_spec，循环网络记录宽度、初始化和参数共享规格。
- resume 保留原有学习状态、RNG 和累计计数；环境、回放、h/c 及记忆窗口进度从新窗口重建并重新预热。collection_progress 仅作保存时的描述，不能据此宣称环境逐步精确续跑。
- 标准评估、人类回放、自博弈、WOSAC 和逐地图脚本通过同一 act(observations, state) 接口逐步维护记忆，每次 rollout 新建 state；不按训练窗口、BPTT 或 episode 事件自动清零。stochastic/mean 继续显式区分。
- 当前仅完成源码接线及静态审查；未运行测试、编译、模拟器、评估或训练，不构成运行验收。


## 第四阶段训练接口补充（4F，2026-10-27）

- `--fastdsac-config` 仍只接受原生 BaseArgs。新增独立 `--fastdsac-per-config <JSON路径>`，不读取 PPO 的 prio 参数，不改原生算法参数。新运行不提供 PER 文件时保留旧无 PER 路径；加载时不提供则继承检查点的回放设置。
- 开启 PER 的 JSON 必须显式包含且只包含：`prioritized_replay=true`、`per_alpha`（0..1）、`per_beta0`（0..1）、`per_beta_enabled`（布尔）、`per_eps`（正 normal FP32 数）、`per_sequence_length`（正整数）。不替用户选择 alpha/beta0/eps 的实验值。关闭文件只写 `{"prioritized_replay": false}`，避免遗留未生效参数。
- 本阶段循环路径要求 `per_sequence_length == train.rollout_horizon`（当前原项目为 32）；原生每 agent 时间容量必须至少容纳一段，原生实际学习预算 `N*max(1,floor(batch_size/N))` 必须被段长整除。不自动修改 batch_size、容量或段长来通过校验；这些检查在网络/replay 分配前完成。
- 开启后选择对应 flat/recurrent 优先回放；每次收到完整向量只存一次经验。warmup 条件不变，尚无 ready 段时跳过学习；每次学习只抽一次，更新反馈复用该次学习 TD 误差。关闭时沿用原均匀回放 sample 与 learner.update，不创建 PER 回放或回调。
- beta 在每个完整向量返回后计算一次，分母为 `total_timesteps*num_agents`，分子为累计 `received` agent slots，含无效槽；各次梯度更新使用该值。`per_beta_enabled=false` 传入 None，跳过权重；`per_beta0=0` 仍会退火。
- 新保存 schema 4：记录 `replay_spec` 中的参数、采样/评分/归约版本及 beta 计数来源，累计计数继续存于 counters。schema 1/2/3 解释为无 PER；schema 4 的模型和 collection_spec 沿用原规则，评估无需创建回放。
- resume 要求回放设置完全相同且进度计数一致；weights 允许显式改 PER 设置并从新实验计数开始。两者仍重建环境、空 replay、零采集记忆，并重新预热。旧段/优先级不恢复，覆盖/非有限反馈等 replay 会话计数从零开始；不声称精确续跑。
- `replay/*` 日志增加 ready 段数、beta/计数、历史最大 mass、覆盖失效/过期反馈/非有限回退；有当前学习批次时记录最后一次抽样的段数、重复数、唯一/有效学习位置、抽样时概率及原始 IS 权重 min/mean/max。摘要只在日志输出时归约已存在的小型抽样元数据，不扫描全部候选或增加网络前向。beta 关闭时记录 beta=0 及 enabled=false，不记录虚构权重；无当前批次不沿用旧概率摘要。
- 启动接口元数据另记录 PER 名义学习位置/段数和固定元数据张量字节数；原有 replay_storage_bytes 为原始回放及循环元数据，不含 PER 元数据、临时采样树、模型或优化器内存。

目前仅源码接线和静态审查；尚未运行 PER 测试、编译、模拟器、评估或训练。该接口不代表实验参数已冻结或运行验收已完成。


## 平台日志适配补充（2026-10-27）

日志字段及横轴以 SPiCED 原生指标契约为准，详见 [logging-contract.md](logging-contract.md)。W&B step/agent_steps 改为返回环境 mask 累计；received 全槽计数继续只承担原生预算/PER 进度等职责，不改变学习。公共 SPS、uptime、learning_rate、ent_coef 和环境/评估命名继承平台；多优化器与 PER 等算法字段单列。原无前缀 FastDSAC 字段归入 losses/、fastdsac/ 或 replay/；日志消费者应使用这些新键。

没有 KL/anchor 正则，不输出虚构的 PPO 专属指标。新检查点保存真实 mask 计数；旧检查点缺少该计数时，新的 logger run 明确从零起轴并记录范围，不能用 received 近似。仅静态核查，未创建或上传 W&B run。


## 统一平台配置入口（修复 1，2026-10-27）

只有显式选择的字段才投影到 FastDSAC，优先级为：显式平台值 > 原生 JSON > 原生默认值。PPO INI 默认值不会自动覆盖原生算法参数。CLI 的显式字段自动记录于 `_explicit_config_keys`；使用已有 INI 值时，可通过 `--fastdsac-platform-keys train.seed train.learning_rate ...` 逐项选择。程序化调用可设置该列表，或 `_explicit_config_keys`；套件在后续修复中负责登记其动态修改。

| 平台字段 | 原生/接口投影 |
|---|---|
| train.seed / torch_deterministic | seed / torch_deterministic |
| train.learning_rate | Actor 和 critic 初始学习率；alpha 沿用原生 critic LR 关系；两个原生 end 学习率保留，不自动替换 |
| train.gamma | 原生 gamma |
| train.minibatch_size | 原生 batch_size；必须精确等于实际 N*K 学习预算，不允许悄悄向下取整 |
| train.compile / compile_mode | 原生 compile / compile_mode |
| train.precision | float32→amp=False；bfloat16→amp=True,bf16；float16→amp=True,fp16 |
| train.max_grad_norm | 正阈值，并显式开启原生可选梯度裁剪；不读取默认 PPO 阈值 |
| train.total_timesteps | 平台 agent 步预算除以实际稳定 ID 数 N，得到原生向量迭代预算 |
| train.checkpoint_interval | 平台轮次 × train.batch_size / N，得到原生 save_interval |
| eval.eval_interval | 同样换算，设置 eval_interval 和 render_interval；是否实际渲染仍由平台 render 开关控制 |

train.batch_size 继续表示平台采集窗口，train.rollout_horizon 继续表示 BPTT，不拿这两个参数改原生学习 batch/UTD。train.device、train.data_dir、env/vec 和 Drive policy 参数继续由原有平台接口读取。

预算/周期必须精确整除 N，在构造 learner、scheduler 和 replay 前解析，不使用名义 env.num_agents 猜测实际 agent 数。启用平台预算或周期投影时，要求每次返回的环境 mask 全部有效，保证 agent 步/平台采集行与完整向量时钟精确对应；不支持的 mask/单位组合明确拒绝。0 周期仍表示关闭。未显式选择这些字段时，原生 JSON 的向量单位和参数保持不变。

JSON 仍须显式提供 buffer_size；seed 与 total_timesteps 可以分别由显式平台 train.seed、train.total_timesteps 提供。完整配置保存 fastdsac_native_overrides（原 JSON）、fastdsac_platform_projection（显式值、原生字段赋值、实际 N、换算结果），以及 fastdsac_effective（最终生效 BaseArgs）；requested 是换算前快照，不能拿它当最终向量预算。恢复继续检查最终原生参数一致性，不绕过既有 resume 校验。使用平台 agent 单位恢复时，还要求保存的 mask agent_steps 与 received 一致；缺失历史 mask 计数或不一致时拒绝近似恢复，可继续原生向量单位或用 weights 开新实验。

显式设置 PPO-only 的 optimizer、GAE、update_epochs、clip/value/V-trace、Adam 配置、entropy/anneal 开关、PPO prio 参数、CPU offload、compile_fullgraph 等会报错，防止把无效参数实验当作生效。请使用对应原生/PER JSON；原生参数没有同义项时不伪造映射。新接口没有改变算法公式、默认学习率、网络宽度或初始化。

当前仅完成统一配置基础和静态审查；LSTM 的 rnn.* 参数、WOSAC 日志/触发、周期 artifact 和通用套件仍按审查清单后续处理，不能据此宣称全部缺口已修复。


## LSTM 平台配置接线（修复 2，2026-10-27）

- `drive_lstm` 新实验实际读取平台 `rnn.input_size` 和 `rnn.hidden_size`，分别构造 LSTM/Cell 输入和隐藏维度，不再把两者绑定为编码输出宽度。默认 256→256 结构及原生 Actor/Q 头不变；没有额外线性投影层。
- Drive 编码输出必须与 `rnn.input_size` 一致，即平台 `policy.hidden_size == rnn.input_size`。该约束与原 LSTMWrapper 的编码输出/输入接口一致；编码器对象分支宽度仍由 policy.input_size 控制。
- Actor 的 LSTM hidden_size 必须等于原生 actor_hidden_dim//2，才能接原生 fc_mu/fc_log；不匹配在构造 learner 前报错，不自动改原生参数、压缩输出头或插入投影。Q 的原生 Gaussian 网络读取实际 LSTM hidden_size，原生 critic_hidden_dim 和两套独立 Q 网络保留。输入宽度可以与隐藏宽度不同，但须满足上述接口约束。
- 显式 `--rnn-name Recurrent` 可选择 drive_lstm；与显式 FastDSAC network 冲突时报错。未显式指定时继续保持原有新实验默认 native_mlp / 加载继承保存架构规则，不能因为 PPO INI 默认含 Recurrent 而自动换算法基线。显式设置 rnn.* 却选择非循环网络时明确报错。
- `--fastdsac-platform-keys` 支持选择 rnn_name、rnn.input_size、rnn.hidden_size 及 policy 的两个宽度，用于 INI/程序化调用。原 BPTT、记忆窗口、终止和超时、PER 段约束不变。训练配置中的 rnn_name/use_rnn 与实际选择一致。
- 完整配置记录 `fastdsac_rnn_spec` 中 Actor/Q 的实际 input_size/hidden_size，以及来源 `fastdsac_rnn_source`。训练工厂、Actor、在线 Q、目标 Q 和推理包装均由同一份规格构造，采集 h/c 按真实 Actor hidden_size 分配。
- 新检查点 schema 5 显式记录两类尺寸；1/2/3/4 继续可识别。旧循环检查点按照当时编码输出推导输入宽度，并保留其 Actor/Q 各自的隐藏宽度，而不是用当前 INI 默认值猜测。未显式覆盖的编码器、LSTM 宽度加载时继承检查点；显式冲突仍由严格模型/权重校验拒绝。
- 旧规格只在元数据中补全输入维度，不改旧权重或增加参数；新 schema 对模型规格和保存的实际配置作一致性检查。仅推理时从保存规格重建 Actor，不依赖本机 rnn 默认值。

本步仅静态审查。原生 BaseArgs、Gaussian 网络文件、学习更新表达式、优化器、随机动作、历史递推及 LSTM/Cell 参数别名均未改；没有运行测试、编译、训练或检查点往返实测。


## WOSAC 字段和生命周期（修复 3，2026-10-27）

- PPO 原生 `run_wosac_eval_in_subprocess` 的七字段字典提取为 `pufferlib.utils.wosac_log_metrics`，PPO 和 FastDSAC 共同调用。保留 `eval/wosac_realism_meta_score_mean`、`eval/wosac_realism_meta_score_std`、`eval/wosac_kinematic_metrics`、`eval/wosac_interactive_metrics`、`eval/wosac_map_based_metrics`、`eval/wosac_ade`、`eval/wosac_min_ade`；不再输出另一套 eval/wosac/... 面板字段。mean 动作模式继续单列 eval/mean/...，不混入随机策略曲线。
- 训练中 WOSAC 仅在 wosac_realism_eval=True 且周期或最终检查点保存时触发，与平台的保存事件对齐。标准评估/视频所需的临时快照不额外触发 WOSAC；实际周期仍读取已生效的 save_interval，不更改其向量/平台配置换算。
- 标准评估和 WOSAC 分别通过 child request 的 standard/wosac 选择。仅保存触发 WOSAC 时不额外跑人类回放、自博弈或视频；保存与标准评估重合时只有一次子进程、一次 WOSAC。WOSAC 关闭时不执行它。结果在当前 agent_steps 强制记录，避免快速评估后未到普通日志间隔而丢失。
- 每个协议在子进程中分别设置同一保存种子的 Python/NumPy/Torch 随机源；WOSAC 不沿用先前标准评估耗用后的流。仿真构造种子和原生 reset 约定保留，不触及训练进程 RNG。
- WOSAC 的场景、轨迹、指标计算类、场景均值、标准差和计数表达式保留。result.json 另存完整原始 wosac_metrics 及本次 protocols，不为额外面板重算指标。独立 CLI 评估仍根据配置决定是否包含 WOSAC，原请求缺少选择字段时保留原有默认解释。

仅完成静态接线与 32 项源码/AST 对照；未运行 WOSAC、模拟器、测试、编译、训练或在线 W&B。评估失败仍按现有 FastDSAC 子进程接口显式传播，不新增随机策略回退或伪造分数。周期 checkpoint artifact 上传留待下一项修复。


## 周期 checkpoint artifact（修复 4，2026-10-27）

- 周期/最终检查点完成原子本地保存后，才通过现有 SPiCED W&B logger 的 SDK 提交 artifact；评估用临时快照正常情况下不上传。保存与评估重合仍只保存、提交一次，不改变上一步 WOSAC 调度。
- 周期 artifact 使用原生 `checkpoint` 类型和 `checkpoint-<run_id>-step<向量步>` 命名。向量步骤不是 PPO epoch，不伪造 epoch。最终只提交一次 `<run_id>`、`model` 类型的完整检查点，保留原 WandbLogger.download 使用的 `<run_id>:latest` 入口；不再为同一个最终文件另发一份重复 checkpoint/model 载荷。
- metadata 记录保存时的 mask `global_step`、计数范围、独立 vector_steps/agent_slots、Q/Actor 更新计数、schema、模型规格、文件名和“只恢复 learner，环境/replay/采集记忆重建”的契约。不用退出时已前进的循环计数标注旧快照。
- FastDSAC 的一个 .pt 已含权重、全部优化器、scheduler、alpha/EMA/scaler、配置和 RNG；不另复制 trainer_state.pt，不为上传 torch.load 或重新 torch.save。每次提交只附加已有的这一份文件。
- 成功提交过或已经尝试提交的同一路径，finally 不再提交；上传调用失败直接传播，不自动重复尝试。异常时如果最后留下的是尚未提交的评估快照，可用它保存时的 metadata 一次性登记为 interrupted model。已登记的周期检查点不会在异常退出时再复制成 model；因此失败运行不保证存在 run_id:model 别名，仍可取已登记的 checkpoint。
- 正常完成和异常退出分别设置 W&B finish 的退出码；拥有的环境关闭失败或收尾上传失败也标记非零。调用者提供 logger 时，训练不会替调用者 finish/close。NoLogger/Neptune 路径保留原行为，不初始化新 W&B 客户端。

本步只做 37 项源码/AST 对照，未导入项目/SDK、创建 run、提交 artifact、运行测试、编译或训练。在线上传完成、下载往返和恢复仍未验收。CLI load_id 直接下载仍属于后续套件适配，不能把保留原下载命名入口视为该 CLI 已完成。


## sweep / controlled_exp 套件（修复 5A，2026-10-27）

- 新增 `--fastdsac-experiments-config`，读取与 SPiCED 相同结构的 JSON：顶层为 sweep / controlled_exp，可只提供本次使用的一项。所选空间整体替换本次套件配置，不与 PPO 默认空间残留轴合并，不改动原 drive.ini。sweep 参数仍使用 distribution/min/mean/max/scale，grid 参数仍使用非空 values 列表；method、metric、goal、downsample 等沿用平台定义。
- 支持原生 Random、ParetoGenetic、Protein 搜索器，搜索器代码不改。Carbs 的另一套接口本轮未适配，会明确拒绝。默认 PPO 空间含熵系数、非零 lambda 和噪声等当前不适用项，必须显式提供兼容空间；不自动过滤参数、不替用户挑范围或追加实验。

| 参数命名空间 | 实际去向 |
|---|---|
| train.* | 修复 1 已支持的平台映射及 device/data_dir/BPTT/采集窗口；声明即登记为显式参数，即使值等于默认值 |
| policy.* / rnn.* | 已接入的 Drive/LSTM 组件参数，继续检查维度约束 |
| env.* / vec.* / eval.* | 原平台参数；拒绝会被适配器覆盖的派生字段及不受支持的候选值 |
| base.*（rnn_name、fastdsac_network、fastdsac_timeout_bootstrap、fastdsac_eval_mode） | 写入实际顶层选择字段，处理架构与检查点冲突 |
| fastdsac.* | 原生 BaseArgs 的有效可调字段，作为内存中的显式覆盖，不重写原 JSON |
| fastdsac_per.* | PER 的六个配置字段，合并到已有 PER 规格后再次作完整校验 |

原生内存覆盖优先于原 JSON；与平台别名控制同一原生字段时明确报错，不任意选一个生效。num_envs/device 等由平台派生的字段、原生代码未实际读取的 target_entropy/use_nact 等声明字段不能作为实验旋钮；原 JSON 中这些声明保留原行为。布尔/整数严格校验，搜索产生的 NumPy 标量先转为 Python 标量，声明为浮点的内存覆盖按浮点传入。fastdsac_native_overrides、fastdsac_inline_overrides、fastdsac_effective 分别记录原 JSON、显式覆盖和最终值。

PER 内存覆盖继续使用原 replay_spec 校验，不改评分/IS 规则。修改 beta 开关仍只影响 IS；不因扫描 per_alpha 而自动启用 PER。只显式设 prioritized_replay=False 时可关闭已有 PER，并移除继承的闲置字段；同时显式提供无效字段仍会报错。PPO prio_* 不被偷偷解释成同义参数。

每次 trial 从同一模板复制配置，保留用户给出的算法种子和原生默认参数。搜索空间按声明路径登记，不靠“建议值与默认值是否相同”判断。仅训练一次、提议一次；grid 继续用原平台的笛卡尔积和命名流程，不增加任何隐含 ablation。

搜索使用平台的固定种子 42 初始化一次；训练前保存、训练后 finally 恢复 Python/NumPy/Torch CPU 搜索随机状态，不让原生训练的种子和随机数消耗改变下一次提议，也不把 Random 每轮重置成同一个点。训练内部仍自行使用其配置种子，未修改学习计算。

score、uptime、agent_steps 和 vector_steps 从同一批含目标指标的最后五条日志取值，再用原 downsample 工具同步处理，避免观察值错位。观察只改配置副本：平台预算使用 agent_steps，显式原生预算使用向量步；不回写下一次 trial 模板。目标指标缺失或非有限时明确报错，不伪造分数。自动观察的下采样资源坐标可为均值，仅供原搜索器建模，不拿它重新训练或宣称是新 checkpoint。

套件要求独立 weights 运行，不允许把 resume 状态在不同配置之间串用。不兼容的模型、PER、整向量预算及未支持的非零 lambda/噪声等仍明确拒绝；不自动缩短序列、改原生网络或加入 KL。完整配置记录 fastdsac_experiment 的套件类型与本次声明参数，便于与最终生效配置核对。

本步仅静态审查，未启动搜索、网格实验、测试、编译、训练或 W&B。profile/export/autotune/sanity、Carbs 及远程 load_id 的剩余适配不在本步宣称完成。

对不含 Drive 的 native_mlp，显式编码器宽度会报错；非循环网络不接受 BPTT 参数。train.batch_size 仅在循环采集或显式平台周期换算中生效，不把它当作学习 batch；需要学习 batch 时使用 fastdsac.batch_size 或已支持的 train.minibatch_size。这样不会把根本不进入当前架构的旋钮记录成有效实验。


## profile 套件（修复 5B，2026-10-28）

FastDSAC 的 profile 入口调用现有 FastDSAC train，不再构造 PPO 训练器；原 PPO profile 主体保留，只修正入口忽略传入 args/env_name 的问题。新增 --fastdsac-profile-steps，默认最多采集 10 个完整向量步，包含原配置的 warmup；达到上限或原预算结束就退出，不修改 total_timesteps、scheduler、PER beta 的原始进度分母、batch、网络、AMP 或 compile 配置。resume 仍按原接口恢复 learner 并重建空 replay，采样上限按本次进程完成的向量步计数。

只有显式 profile 模式使用本地 NoLogger，关闭周期/最终 checkpoint、标准评估、WOSAC、视频与 artifact 上传；普通 train 的生命周期保持不变。仍保存本次有效配置及正常触发的本地指标，config.fastdsac_profiling 记录上限和模式语义。已有外部环境由调用者拥有，工具创建的环境按训练原有 finally 规则关闭。

Torch profiler 在 learner、replay、环境及初始观测构造后启动，记录实际训练循环和环境收尾；CPU 总是采集，只有实际 CUDA 设备才加入 CUDA activity。trace.json 放在本次独立 artifacts 目录，退出时停止并导出一次；输出本次完成的向量步数和 learner 调用数。若未执行更新，明确提示增加 profile 步数以覆盖 warmup 和 replay 就绪，不能把此 trace 当作学习吞吐结果。若循环中途异常，仍执行环境退出清理和 profiler 收尾；调用数只统计已完成并通知 profiler 的迭代。

此入口是性能采样工具，执行它会真实采集并更新模型；本轮仅完成 41 项源码/AST 对照，没有启动 profile、测试、编译、训练或在线日志。未保证 profiler 与所有 Torch/CUDA/compile 组合的运行兼容性，仍需后续运行验收。export/autotune/sanity、可选 Carbs 和远程 load_id 留待后续项。


## 剩余工具与最小运行验收（2026-10-28）

本轮经用户明确授权解除静态限制，完成最小测试、当前分支 Drive 绑定编译、短程仿真、评估和离线日志检查；不做长训练。完整结果及边界见 acceptance-report.md 和 acceptance-evidence.json。历史各阶段的 static_only 结论不替代本轮运行证据。

- export：FastDSAC 从可信检查点导出字节一致的 .pt，保留观测归一化、Drive/LSTM 元数据和原生权重，复用 FastDSACPolicy/eval；不创建多余环境或重算模型。已有目标文件不覆盖。浏览器的固定 C DriveNet 只有原策略布局，不能接收高斯/LSTM .bin；明确拒绝该格式，Python 评估与视频渲染可用。
- autotune：使用已投影的原生环境 kwargs，保持 vec.num_envs，候选只保留完整同步返回的 Serial/Multiprocessing，复用原采样动作和计时方法。full_batch 默认为 False，不改变其他算法候选；此开关仅由 FastDSAC 使用并去除重复候选。无显式 reset 的异步环境 reset_times 为空时报告 0，不再对空列表计算均值。
- sanity：继续使用原项目地图转换、逐图训练及 environment/score 清单；FastDSAC 标准评估同步指向当前 sanity 地图，num_eval_maps=1。WOSAC 需要另选有效多场景数据，不在单 sanity 图上伪造可用性；同时启用时明确拒绝。原 sanity JSON 的整数 scenario_id 在写入时转为字符串。
- load_id：W&B 使用只读 Public API 下载 model artifact，不为下载创建或恢复远端 run。短 ID 使用 wandb_project，完整 entity/project/name:version 原样保留；要求唯一统一 .pt。Neptune 沿用原 read-only logger/download 并停止句柄。远端来源与本地路径冲突时拒绝，训练保存下载来源与已解析路径；后续评估不重复下载。线上读写本轮未执行。
- Carbs：通过可逆的参数槽映射接原生 train/env 接口，支持各命名空间，minimize 目标转换符号；不改原优化器。映射通过小型测试；本机未装可选 carbs，未启动原生 Carbs 优化。
- FastDSAC 导入不再强制加载仅 PPO 使用的 _C advantage kernel；PPO 构造器仍保留原依赖检查。没有用伪内核替代它。
- WOSAC 两入口统一读取原生 91 帧时域；原默认训练 episode_length=110 不能直接当成 WOSAC 参考轨迹长度。计分函数、最后场景丢弃、场景均值/标准差及七个面板字段保持原语义。无有效场景时显式报错，不记录整组 NaN；单个有效场景的样本标准差仍为原生 NaN。标准评估无完成回合时也明确报错，避免空列表越界或伪造指标。
- eval.num_eval_maps 新增可配置入口，默认仍为原值 200，PPO/FastDSAC 共用。最小验收只用一张标准评估测试图。

W&B 只读 API 依据：https://docs.wandb.ai/ref/python/public-api/api/ 。


## 用户指定的运行前配置（2026-10-28）

见 training-preset.md、configs/fastdsac/ 与 scripts/train_fastdsac_spiced.sh：seed42、200亿agentstep、PER alpha/beta0=.4、每agent回放深度64、Critic宽256、Q均值边界±2，Actor仍为LSTM256后的原生256→128→3双输出头；Drive和LSTM宽度64/256、256/256不变。其他原生算法默认值不改。

--fastdsac-platform-rounding 默认 exact，保留此前精确整除检查；该脚本显式选 ceil，允许预算与平台周期在下一个完整向量批次结束。使用整数除法，记录请求/计划/越界agent步数；不截断向量、改学习batch或伪造横轴。旧原生向量单位预算不受影响。
