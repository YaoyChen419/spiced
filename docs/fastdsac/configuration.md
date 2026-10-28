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
| fastdsac_adapter | 选择 drive_lstm，映射平台字段，按完整向量结束 |

PPO 仍读取原配置区，忽略 FastDSAC 专属区。FastDSAC 不自动接收 PPO 的 optimizer、GAE、clip、熵系数、学习率等设置。只有 adapter.platform_keys 列出的通用字段以及显式 CLI 映射进入原生参数；避免同名字段含义混淆。

## 优先级与旧输入

无外部 JSON：原生 BaseArgs → INI fastdsac 区 → 显式算法 CLI/程序覆盖 → 显式平台字段映射。平台映射与显式算法覆盖控制同一字段时仍报冲突，不随意选赢家。

指定 `--fastdsac-config` 时，原生 JSON 替代 INI 算法默认值，保留原先的 native_mlp/原生向量预算语义；不把平台默认预算隐式覆盖到旧 JSON。CLI 明确指定的平台覆盖仍有效。PER 优先读取外部 PER JSON，其次 checkpoint 继承，最后才是新项目运行的 INI 默认值；显式 PER CLI 最后覆盖。

INI 默认值单独记录在 `_fastdsac_defaults`、`_fastdsac_per_defaults`、`_fastdsac_adapter_defaults`，不会伪装成 CLI 显式值。config.json 同时记录原始配置、原生覆盖、CLI 覆盖、参数来源和 fastdsac_effective。调参以实际生效值为准。

旧 JSON/直接程序调用仍须明确提供 seed、回放深度和原生或平台预算；只是不再强制要求这些值来自外部文件。

## 单位与组件规则

- train.total_timesteps：agentstep；fastdsac 原生 total_timesteps：完整向量迭代。平台 `ceil` 取整保留完整批次并记录越界步数；外部原生预算不换单位。
- train.batch_size：采集记忆/周期换算窗口；fastdsac.batch_size：学习 batch，不能混用。
- 共享 Drive 64→256、LSTM256、BPTT32；Actor保留256→128→3双高斯头。架构/恢复检查集中在 settings.py，不改模型内部公式。
- 学习 batch 继续按原生 N*K 生成并执行既有 PER 整除检查；不自动补样本或改采样概率。
- JSON旧参数、原检查点推理及恢复接口保留；内部控制模块已归并，详见 README 的目录和 sources.json 映射。
- sweep/controlled_exp 继续使用项目 INI 的相应配置区，也保留可选实验空间 JSON。搜索空间仍必须使用当前算法实际支持的参数，原 PPO 专用默认轴不会被偷偷转成 FastDSAC 参数或自动展开新实验。

完整学习、回放、记忆、日志及评估语义见保留的历史合同与 logging-contract.md；这些内容没有因入口归并而重写。
