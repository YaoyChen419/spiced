# FastDSAC 第二阶段：Drive 编码器接入与静态审查报告

日期：2026-10-26；分支：`fastdsac`；代码审查落点：`efa9ab23`。

**第二阶段代码接线与静态审查完成，尚未做运行验收。** 当前有 `native_mlp` 和 `drive` 两个明确区分的变体；Drive 已进入 Actor、双 Q、target Q、采集、回放学习、检查点及评估构造路径。没有接入 LSTM，没有调整 FastDSAC 自带参数。

本阶段未导入/执行项目模块、实例化模型、运行测试、项目字节码/Torch/C 编译、模拟器、保存加载实验、评估或训练；未安装依赖或推送远端。因此不能宣称数值/梯度等价、运行兼容、训练收敛或性能改善。第一阶段未执行的真实闭环验收也没有被本阶段静态结果替代。

## 1. 来源与变更范围

- 起点为第一阶段收尾 `bda8d575`，未从 FastTD3 分支继承实现。
- 编码组件依据 SPiCED main `c8ea358305e76615018d7adf1f82a886450f09c5` 的 `pufferlib/ocean/torch.py::Drive`。
- FastDSAC 依据 main `7c916b430d474ee80df0dc391ddfd1c90c50bbe0`；原生网络文件、BaseArgs 和算法计算片段继续保留。
- `ftlstm-sharedQ@0a9ffcefee3ee0f2893967b96ad323356e5ca3ec` 只参考原始观测输入、Actor 主干替换及双 Q 共享表示的连接方式。不继承 LSTM、C51、Tanh Actor、256 算法网络宽度、回放参数或 timeout proxy。

提交顺序：2A `79c1a7fd` → 2B `7615804d` → 2C `7aeea260` → 2D `99d33007` → 2E `efa9ab23`。本报告及状态记录为 2F 收尾，不再逐步另写报告。来源记录见 [sources.json](sources.json)，结构约定见 [phase2-contract.md](phase2-contract.md)。

相对第一阶段，本阶段没有改变环境/C 动力学、奖励、控制器、终止/最终观测旁路、vector 采集协议、回放存储/抽样、评估指标公式、环境配置文件或 LSTMWrapper。

## 2. 最终网络结构

用 Ha/Hq 表示 FastDSAC 原生 Actor/Critic 隐藏宽度，I/Eq 表示 SPiCED policy.input_size/policy.hidden_size。

```text
Actor：
raw obs → Actor 独立 DriveEncoder(output=Ha//2)
                         ├→ 原生 fc_mu  → 原生均值裁剪
                         └→ 原生 fc_log → 原生 log_std 裁剪与 exp
                                            ↓
                           原生 Gaussian 采样 / 目标变换 / log-prob

Critic：
raw obs → Q1/Q2 共用一个 DriveEncoder(output=Eq)
                         ├→ 与动作拼接 → 原生 GaussianQNetwork #1
                         └→ 与动作拼接 → 原生 GaussianQNetwork #2

target Critic：
独立目标 DriveEncoder + 独立目标 Q1/Q2，使用原生初始化复制和 Polyak 路径
```

| 项目 | 当前基础维度及处理 |
|---|---|
| 观测/动作 | 默认 C 常量下 O=1125，A=3；从环境取得，不写死 O |
| 编码器对象分支 I | 原生平台配置 64 |
| Actor 编码输出 | Ha//2；Ha=512 时为 256，不回写 Ha |
| Actor 输出分支 | 两套原生 `256→128→3`，保留 GELU、均值/log_std 分支和初始化 |
| Q 编码输出 Eq | 原生平台 policy.hidden_size=256 |
| Q 主干 | 输入 Eq+A=259，之后保留 Hq=1024、512 隐藏层 |
| Q 均值/std 分支 | 每个 Q 各自保留 `512→256→1`，保留 clamp/softplus |

Actor 的原生 `O→Ha→Ha//2` 主干已被替换，没有再经过这段 MLP，也没有新增桥接压缩层；输出分支自身的原生隐藏层保留。Actor 与 Critic 不共享编码器。Q1/Q2 仅共享编码器，下游 Gaussian Q 网络参数独立，因此不再是第一阶段的全网络独立双 Q。

用户调整 Ha 时，Actor 编码输出跟随 Ha//2，输出分支按原生整数除法公式构造；调整 Hq 不会偷偷改 Eq。Ha 在 Drive 变体中的作用与完整原生 MLP 不完全相同，不能以“Ha 值未改”声称网络容量不变。所有宽度和学习参数仍由用户控制，没有为跑通网络自动改成 FastTD3 的 256。

## 3. 原生 Drive 组件及 PPO 保留

[pufferlib/drive_encoder.py](../../pufferlib/drive_encoder.py) 提取原生编码器；PPO 的 `Drive` 通过继承复用，编码计算只有一份实现。

- 保留 ego/partner/road 原始字段切片，road 最后一维七类 one-hot。
- 保留三支 `Linear→LayerNorm→Linear`、对象 max pooling，以及 ego/road/partner 拼接顺序。
- 保留最终 `GELU→Linear→ReLU`，没有增加 padding mask、raw-state 捷径、额外特征或归一化层。
- 保留 Linear 的 orthogonal gain=sqrt(2)、bias=0，以及 LayerNorm 默认尺度/偏置。不应用参考分支为 LSTMWrapper 对齐而做的 gain=1 再初始化。
- 直接构造器的默认值仍是原 Drive API 的 128/128；项目训练显式传入已有 policy 配置 64/256。这没有修改平台默认配置。

PPO 继续使用原来的 `ego_encoder.*`、`road_encoder.*`、`partner_encoder.*`、`shared_embedding.*`、`actor.*`、`value_fn.*` 权重路径，没有新增 `encoder.` 前缀。构造顺序、初始化语句、forward/forward_train/forward_eval/decode_actions 的源码对照一致。LSTMWrapper 源码未改，其遍历的参数路径也保持原结构。以上是静态兼容依据，旧 PPO 检查点尚未实际加载验证。

## 4. 归一化与算法保留边界

| 项目 | native_mlp | drive |
|---|---|---|
| 额外运行观测归一化 | 按原生配置，基础值 True | 要求 JSON 显式 `obs_normalization=false` |
| 原始环境缩放 | 保留 | 保留 |
| Drive 内部 LayerNorm | 无 Drive 编码器 | 保留原组件 |
| 编码后新增 running normalization | 不新增 | 不新增 |
| Replay 内容 | 原始环境观测 | 原始环境观测，不缓存过期编码特征 |

选择 drive 但保留 True 会报错，不静默覆盖用户设置，也没有修改 BaseArgs 默认值。关闭外部归一化是已确认的组件输入约定，避免改变道路类别和占位语义；不是对原生 normalizer 数学实现做修正。

FastDSAC 的 Gaussian 分布、目标动作变换及 Jacobian/log-prob、Gaussian Q 输出、Q/Actor/alpha 损失、Q std EMA、目标熵、优化器/学习率/weight_decay、gamma/tau、更新频率、scheduler、AMP/compile 规则没有改写。学习率等自带参数没有主动调整。

这仍然是**表示结构和共享关系发生变化的 FastDSAC 变体**；共享编码器会接收两个 Q 损失的梯度，不能把整个网络称作未改变的原生 FastDSAC。

## 5. 实际构造与参数归属

训练入口根据 `--fastdsac-network` 决定是否传入环境编码规格。`build_fastdsac` 默认仍选择原生 Actor/Critic；drive 分支选择 DriveActor/DriveCritic。

| 路径 | 静态接线 |
|---|---|
| 采集 | 原始观测 → Identity → actor_detach.get_actions → DriveEncoder → 原生 Gaussian 输出 |
| Q 学习 | replay 原始 obs/next_obs → Identity → 在线/目标 DriveCritic |
| Actor 学习 | 当前 Actor 输出 → 当前在线 Q 重新 forward，不复用 Q 更新前特征 |
| actor_optimizer | 遍历 Actor 参数，包含 Actor 编码器和原生输出分支 |
| q_optimizer | 遍历 Q 参数，包含一套共享编码器及两个独立 Gaussian Q 网络 |
| alpha_optimizer | 原生 log_alpha，归属不变 |
| actor_detach | 同一类和规格构造，再沿用原生 from_module 数据共享路径；没有目标 Actor |
| target Q | 同一 Critic 类和规格另行构造，load_state_dict 初始化；原生递归参数遍历包含目标编码器 |

没有额外编码器 optimizer、重复注册编码器、detach 动作或更改策略梯度。Actor 更新中 Q 路径可能产生梯度，但该步不执行 q_optimizer，保持原生处理。target 更新时序与 tau 不变。源对照可以核查注册/遍历路径，不能替代实际梯度、张量别名或 Polyak 数值验证。

## 6. 参数量与比较含义

按 O=1125、A=3、I=64、Ea=Eq=256、Ha=512、Hq=1024，使用 Linear/LayerNorm 的参数公式计算；没有实例化模型。

| 范围 | native_mlp | drive |
|---|---:|---:|
| 单个 DriveEncoder | 不适用 | 64,512 |
| Actor | 774,406 | 131,078 |
| 在线双 Q，含对应编码器 | 3,888,132 | 2,172,932 |
| Actor + 在线双 Q | 4,662,538 | 2,304,010 |
| 再计入目标 Q 和 alpha | 8,550,671 | 4,476,943 |

actor_detach 按共享关系不重复计数；不含 optimizer 状态、normalizer buffer、replay 或临时量。实际注册数量尚未运行核验。

参数量下降来自 Actor 主干替换、Q 输入压缩及编码共享，不是主动调小原生 Ha/Hq。Drive 组件也改变了表示和归一化条件，不能把性能差异全部解释成算法能力。结构变化会改变随机数消费和初始化取样，保留初始化规则不等于两个变体在同种子下参数逐值相同。

Replay 仍存完整原始观测，本阶段没有降低其容量需求；第一阶段的每 agent 深度、显存公式和首跑配置审核要求继续有效。

## 7. 配置、检查点及评估

| 选择 | 行为 |
|---|---|
| 训练不指定 network | native_mlp，保留第一阶段默认 |
| `--fastdsac-network native_mlp` | 显式原生网络 |
| `--fastdsac-network drive` | Drive 变体；JSON 必须显式关闭运行观测归一化 |
| 推理不指定 network | 从检查点架构和编码规格重建模型 |
| 推理显式指定 network | 必须与检查点一致，不允许混载 |

新保存格式为 schema=2，架构标识为 `native_mlp_v1` 或 `drive_shared_q_v1`。model_spec 记录 Actor/Q 两套编码规格和归一化约定；同时保存原生 args、平台/算法基线 SHA、空间/特征布局及第一阶段已有的学习状态。

读取路径保留 schema=1 的第一阶段原生格式。schema=2 检查架构、编码宽度、原生参数派生关系、归一化和环境特征布局是否一致，随后执行严格 state_dict 加载。原生 checkpoint 不能被当成 Drive checkpoint，也没有自动部分迁移旧 Actor/Q 权重。

恢复学习保留原来的预算、配置和计数校验；环境与 replay 仍重新建立并预热，不是逐步精确续跑。optimizer、scheduler、alpha、EMA 等恢复逻辑在新增架构校验之后保持原样。

新训练产物目录含 native_mlp/drive 标识；latest 在显式选择变体时按目录类型筛选，加载时继续验证文件内元数据。需要准确定位实验时，应使用显式检查点路径。

推理只构造对应 Actor 和 normalizer，编码宽度来自保存规格，不用当前 PPO 默认宽度猜测。自博弈、人类回放、WOSAC、渲染和按地图数据集脚本继续走第一阶段的平台推理接口，评估结果新增 model_spec。随机/均值模式和指标公式没有改变。保存、恢复、旧格式兼容、评估及视频功能均未实际运行验证。

## 8. 静态证据与验收状态

本轮重查三组源码证据：

| 对照组 | 结果 | 证据范围 |
|---|---|---|
| 原生 FastDSAC | 20 项片段对照相符 | 网络字节、BaseArgs、normalizer/replay、原生构造/更新/损失/compile/scheduler 片段 |
| 原生 Drive / PPO | 10 项对照相符 | 参数化元数据展开后的构造顺序、编码 AST、继承及 PPO 输出方法 |
| 2E 接线 | 17 项对照相符 | 学习闭包、完整采集循环、架构校验后的恢复体、推理采样方法及原生/组件文件字节 |

13 个 FastDSAC Python 文件和登记接口完成 AST 解析。相对第一阶段的环境、C、vector、指标实现、PPO LSTM、原生算法参数与网络文件无额外差异。Git 差异格式检查通过。这些是源码审查，不是测试通过、编译通过或运行证据。

审查辅助脚本位于工作区 `work/fastdsac_plan_20261026/`，包括 final_source_audit.py、review_2b_source.py、review_2e_source.py；未作为项目测试加入仓库。

| 项目 | 当前状态 |
|---|---|
| 2A 结构约定 | 已实现对应结构 |
| 2B 原生编码器提取 / PPO 接口保留 | 代码及静态对照完成 |
| 2C Actor / 2D 共享 Q 与 target 接线 | 代码及静态对照完成 |
| 2E 配置 / 保存加载 / 评估构造 | 代码及静态对照完成 |
| 导入、数值、梯度、参数共享、目标更新实测 | 未执行 |
| 保存加载往返、旧 PPO/原生 checkpoint 实测 | 未执行 |
| 真实环境、AMP/compile、短评估或训练 | 未执行 |
| 第三阶段 LSTM | 未开始 |

第一阶段的限制继续有效：单设备、完整向量采集、对称观测、零观测噪声、固定 lambda=0、单步回放、reward_normalization=False；不支持 partial async、DDP、多步或远程 load_id 直接下载。其他平台 export/profile/sanity/sweep 工具没有因新增 Drive 自动获得兼容性声明。

## 9. 使用形式及后续

以下仅为命令形式，本轮没有执行，也没有替用户确定硬件、数据、容量、预算或算法参数：

```text
python -m pufferlib.pufferl train puffer_drive --agent fastdsac --fastdsac-network drive --fastdsac-config <已审核配置.json> --train.device <设备>
python -m pufferlib.pufferl eval puffer_drive --agent fastdsac --fastdsac-network drive --load-model-path <Drive检查点.pt> --train.device <设备>
python -m pufferlib.pufferl train puffer_drive --agent fastdsac --fastdsac-network drive --fastdsac-config <同预算配置.json> --load-model-path <未完成预算的Drive检查点.pt> --fastdsac-load-mode resume --train.device <设备>
python scripts/evaluate_drive_policy_dataset.py --agent fastdsac --policy-path <Drive检查点.pt> --map-dir <地图目录>
```

Drive 的已审核 JSON 必须显式包含 `obs_normalization=false`，并保留第一阶段要求显式给定的 buffer_size、total_timesteps、seed。更换为 native_mlp 时沿用该变体自己的原生归一化设置，不复制 Drive 的关闭要求。

正式运行仍需另行授权小规模验收，先核查原生/Drive/PPO 构造和权重兼容、类别字段、梯度与目标更新，再完成采集→更新→保存→加载→评估闭环及 AMP/compile 检查。第三阶段 LSTM 应先另定结构和记忆语义，不能直接把参考分支的 recurrent replay、重置规则或超时近似带入。

第二阶段在此完成静态收尾。没有性能结果，没有对算法参数调优；完整 benchmark 还需固定本分支提交、构建、数据、种子、环境协议、评估模式与实际样本/时间预算。
