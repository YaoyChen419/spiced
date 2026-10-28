# FastDSAC 第一阶段接入与静态审查报告

日期：2026-10-26；分支：`fastdsac`。

**结论：原生 FastDSAC 接入代码和本轮静态审查已完成，真实环境验收尚未完成。** 未运行测试、目标模块导入、字节码/Torch/C 编译、模拟器、评估或训练；未安装依赖、下载地图或推送分支。因此不能据此宣称运行兼容、数值等价、学习有效，或第一阶段的全部验收通过。

原方案 1F 是真实环境的小规模闭环。当前“只静态审查”的限制继续有效，1F 的运行部分保留待授权。本报告统一整理第一阶段已完成内容，不新增分步报告，不进入编码器或 LSTM 阶段。

## 1. 起点和实现边界

| 项目 | 固定依据 | 本次用途 |
|---|---|---|
| SPiCED | `YaoyChen419/spiced` main：`c8ea358305e76615018d7adf1f82a886450f09c5` | 工作分支起点、环境与平台语义 |
| FastDSAC | `luge66/FastDSAC` main：`7c916b430d474ee80df0dc391ddfd1c90c50bbe0` | 原生网络、计算与基础参数 |
| FastTD3 参考 | `ftlstm-sharedQ`：`0a9ffcefee3ee0f2893967b96ad323356e5ca3ec` | 仅参考集成经验，没有继承其实现和参数 |

这里的 main 指接入时锁定的提交，不表示远端当前最新状态。来源和文件校验值见 [sources.json](sources.json)。1A、1B、1C 的已有文档是历史记录；当前能力以本报告为准，尤其是 1C 的“暂不支持保存、评估、外部日志”已由 1E 接口实现取代。

提交路径：1A `59585984` → 1B `02f748e3` → 1C `1db61535` → 1D `6ee1af79` → 1E `a3010d33`，之后为本报告及最终接口收尾。

## 2. 已完成的实现

| 模块 | 内容 |
|---|---|
| `pufferlib/fast_dsac/networks.py` | 原生 Actor、独立双 Gaussian Q；网络文件与锁定上游逐字节一致 |
| `config.py`、`utils.py` | 提取原生 BaseArgs、回放存储、normalizer 和 mark_step |
| `learner.py` | 原生网络/优化器构造、目标、损失、alpha、EMA、Polyak、AMP 和 compile 封装为工厂 |
| `drive_adapter.py` | 向量收发、稳定 agent ID、共享缓冲复制、终止/超时、最终观测、有效槽接口 |
| `replay_adapter.py` | 原生单步均匀时间提案抽样，随后移除平台无效占位；不补采样、不加 PER |
| `train.py` | 独立算法参数、采集/更新循环、实际样本计数、保存和评估触发、日志与关闭 |
| `checkpoint.py`、`policy.py` | 版本化检查点、状态恢复、仅构造原生 Actor 的推理包装 |
| `evaluate.py` | 独立进程复用平台自博弈、人类回放、WOSAC 评估和渲染 |
| 公共入口和数据集脚本 | `--agent fastdsac` 分发、原生动作推理协议；PPO 保留原入口 |

保留上游 LICENSE，新增独立依赖清单 `requirements-fastdsac.txt`，锁定 torch 2.6.0、tensordict 0.7.2；未安装或验证这些依赖。需要 Python ≥ 3.10，平台 C/渲染功能仍依赖原项目运行条件。

## 3. 算法保真及实际参数

本轮对锁定上游做了 **20 项源码/AST 对照，全部相符**：网络与 LICENSE 字节、BaseArgs、原生 replay/normalizer/mark_step 定义、6 个更新相关函数、批次归一化及更新顺序、构造语句、compile 配置和 scheduler 顺序等。AST 对照只消除格式/注释差异；这不是数值或梯度验证。

| 项目 | 保留的基础行为 |
|---|---|
| Actor / Critic 宽度 | 512 / 1024；原生 MLP 与输出分支 |
| 优化器 | AdamW，actor/Q/alpha 的 weight_decay 均为 0.1 |
| 初始及最终学习率 | 基础值均 3e-4；原生余弦调度每完整向量迭代调用一次 |
| gamma / tau | 0.99 / 0.1 |
| alpha / target entropy | 初始 alpha=1e-4；代码实际 target_entropy=-n_act，3 维时为 -3 |
| Q | 独立双 Gaussian Q，均值范围 [-250,250]；保留 Q std EMA 和原生损失 |
| 目标策略约束 | policy_noise=0.001，保持均值中心变换与对应 log-prob，不当作 TD3 采集噪声 |
| 更新 | num_updates=2、policy_frequency=2；默认每块 2 Q / 1 Actor / 1 alpha |
| 归一化 | 原生 obs normalization=True，reward normalization=False；统计更新实现和调用顺序保留 |
| 单步回放 | num_steps=1；不加 n-step、PER 或 recurrent replay |
| AMP / compile | 原生 True/bf16、True/reduce-overhead；本阶段未执行 |

必须区分配置声明和代码实际行为：

- `exp(clamp(log_std, 0.001, 0.4))` 的 std 约为 1.001–1.492，保留原运算，没有改成对 std 本身裁剪。
- 原生 normalizer 使用更新均值后的差值合并方差，未修正其数学实现。
- `target_entropy`、`use_nact` 的声明没有取代代码中的 `-n_act`。
- 多更新块内 Actor 条件仍为 `update_index % policy_frequency == 1`；单更新时仍使用原生 global_step 条件。

上述原生疑点只记录，没有作为“接口修复”改变算法。

## 4. SPiCED 接口与语义

| 边界 | 当前实现 |
|---|---|
| 动作 | continuous `delta_local`，float32 三维 `(dx,dy,dyaw)`；修复 Python 的二维空间声明，C 物理映射和约束公式保持原样 |
| 提案与执行 | replay 存原生 Gaussian 提案；执行时 clip 到环境空间。目标动作/log-prob 仍由原生 learner 计算 |
| 训练奖励 | SPiCED 的 reward clip[-1,1] 保留；未改变碰撞/越界/目标奖励公式 |
| 完整向量迭代 | `vec.batch_size=vec.num_envs`，算法 num_envs 从实际总 agent 槽数派生；不是 PPO epoch 或单条 transition |
| ID 与缓冲 | 对照前后 agent ID 配对，按稳定 ID 写入 replay；复制跨 send/recv 存活的共享数组 |
| terminal | 终止当步有效，终止后占位不参与学习；世界 reset 后重新激活 |
| timeout / 地图替换 | bootstrap 使用 reset/地图替换前的最终观测；新场景观测留给下一次采集 |
| 同步 terminal+timeout | terminal 优先；原生 bootstrap 表达式不变，通过输入 truncation 排除真实 terminal |
| lambda / anchor | 当前要求固定 lambda=0，reg_mode=None；没有加入 anchor loss |

终止/最终观测旁路是可选输出接口：`capture_transitions` 默认 False，FastDSAC 训练启用。C 在 reset 前另存事件和最终观测，Python 在地图替换前保存旧场景 successor，vector 层只传递保留字段和全局 offset。它没有修改环境的 reset 判定或动力学。

当前旁路只支持零观测噪声和 async_resets=True。静态确认额外观测计算使用原生函数；零噪声路径在 gaussian_noise 中提前返回，不调用 rand，邻域查询只读缓存。该分析不能代替 C 内存安全和运行时随机流验证。

共享修复包括：初始构造的 `fix_reward` 错名改为 `fix_rewards`，与 C 绑定和地图重采样一致；显式 False 现在也会传入。它影响共同环境接口，不能只给 FastDSAC 使用修复版、再拿其他算法旧版做公平比较。

## 5. 采样量、预算和资源

设 N 为实际总 agent 槽数，B 为原生 batch_size，D 为每 agent 的 replay 时间深度：

- 每轮新增 N 个时间槽，其中有效 transition 数另行累计。
- 每 agent 抽取 k=max(1,floor(B/N))；提案总数为 N×k。
- 无效占位在抽样后删除，有效 batch 长度可能变化；不拒绝重抽、不填满固定 batch。有效 batch 为空时跳过该次学习调用。
- 默认每轮名义 Q 样本量为 2×N×k，Actor 样本量为 N×k；有效样本 UTD 使用实际训练样本数/累计有效 transition 数，不把配置中的 num_updates 直接称作样本 UTD。
- 从零训练仍使用零基 global_step>learning_starts。基础 learning_starts=10 时，第一次可学习发生在第 12 次采集返回之后。
- total_timesteps、eval/render/save_interval 的单位都是完整向量迭代；间隔为 0 关闭周期任务，结束时仍保存最终检查点。

必须显式提供 `buffer_size`、`total_timesteps`、`seed`；没有替用户选正式首跑配置，没有继承 FastTD3 replay/UTD 或 PPO 的训练预算。

当前对称单步回放的主要张量估算为：

`N × D × [4 × (2 × obs_dim + act_dim + 1) + 8 + 8 + 1]` 字节。

这不含模型、优化器、采样临时量和分配器开销。按默认 C 常量 obs_dim=1125、act_dim=3，假设实际 N=8192、照搬原生 D=51200，仅这些张量就约 **3.45 TiB**。这是规格计算，不是内存实测；实际 N 要从环境派生。正式配置必须单独审核，不能直接运行基础容量。

## 6. 保存、恢复、评估和日志

检查点保存算法/平台基线 SHA、schema、native_mlp_v1、空间及特征布局、生效配置、Actor/Q/target-Q、normalizer、log_alpha、Q std EMA、3 个 optimizer/scheduler、scaler、下一逻辑步、计数和 Python/NumPy/Torch RNG。原子替换目标文件。

| 加载方式 | 当前含义 |
|---|---|
| 推理 | 重建原生 Actor 和冻结 normalizer，不分配 critic/replay |
| `--fastdsac-load-mode weights`，默认 | 载入 Actor/Q/target-Q 和观测归一化状态；重新开始 optimizer、alpha、EMA、调度与计数 |
| `--fastdsac-load-mode resume` | 恢复已保存的学习状态与计数；要求相同训练预算和环境配置，重新建立环境与空 replay，并重新采集预热 |

没有序列化 replay、C 模拟器、libc RNG 或 pending 收发状态，resume **不是逐步精确续跑**。学习状态恢复通过原对象原位更新 log_alpha、meanstd 和网络内容，避免断开 learner 闭包/参数共享；optimizer/scheduler 的张量学习率按设备恢复。这些路径均未进行保存加载实测。

检查算法/schema/来源、观测与动作维数、dtype、动作边界、特征布局和动力学；旧二维 checkpoint 不补零兼容。远程 load_id 当前明确拒绝，需要先下载为本地文件；`latest` 只搜索 FastDSAC 自有目录。

评估复用 SPiCED 的自博弈、人类回放和 WOSAC 指标实现。训练期间在独立进程内评估，以隔离 C 全局 RNG；失败报错并保留日志，不静默退化成随机策略。当前评估后端为 PufferEnv。

默认随机模式直接调用原生 `Actor.get_actions`，不构造伪 PPO value/distribution；均值模式显式选择 `--fastdsac-eval-mode mean`。默认保留 `eval/sp_score` 等指标键，均值模式单独命名。评估固定 normalizer，不更新其统计；输出模式、种子和 checkpoint 路径。环境构造种子显式传给 env，reset 保持原评估器的默认 0，并在结果中记录。

视频按评估/模式目录保留，使用原生渲染资源和 recorder；没有调用会删除工作目录所有 mp4 的旧清理函数。支持本地 config.json、metrics.jsonl、评估 result.json/evaluation.log，以及平台 W&B/Neptune logger。日志上传和外部服务没有在本阶段实际调用。

必要的评估接口修复：补齐预选场景 rollout 的 mode 参数；无渲染时不以 None 索引 terminals；WOSAC 在退出批次循环后统一合并结果，包含最后一批。这些不改指标计算公式，其他算法后续应使用同一公共修复。

## 7. 静态证据和功能状态

本轮只读取文件、对照源码/AST、检查差异和提交 Git；没有导入目标模块或运行任何项目验证命令。审查辅助脚本位于工作区 `work/fastdsac_plan_20261026/final_source_audit.py`，没有作为测试加入项目。

- 11 个 FastDSAC Python 源文件及登记的 Python 接口文件完成 AST 解析；上游 20 项源对照无不匹配。
- `pufferlib/config/default.ini`、`config/ocean/drive.ini`、`models.py`、`ocean/torch.py` 相对平台基线无差异，Drive/LSTM 组件仍在原处。
- `PuffeRL` 训练类和原 `sample_logits` 定义的 AST 保持不变；公共入口新增算法分发。
- 原评估器的指标计算和 collect_stats 定义保持不变；动作协议和必要循环/参数接口修复单列。
- C 差异仅涉及可选转移输出字段、初始化和 c_step 中输出采集；没有修改动作/动力学/奖励函数公式。
- Git 差异格式检查通过；这不是编译或运行检查。

| 功能 | 源码状态 | 运行证据 |
|---|---|---|
| 原生 MLP、Gaussian 策略/Q、更新内核 | 已接入并完成源码对照 | 无 |
| 三维 delta_local、转移旁路、有效槽回放 | 已接入，限定零噪声/完整向量采集 | 无 |
| 保存、权重初始化、学习状态恢复 | 已接入；恢复需重新预热 | 无 |
| 自博弈、人类回放、WOSAC、渲染 | 已接入平台路径 | 无 |
| 本地日志、W&B、Neptune | 已接入生命周期 | 无 |
| 按地图数据集脚本评估 | 增加 FastDSAC 入口，保留 PPO 分支 | 无 |
| 原生 Drive 编码器 / LSTM | 平台源码保留，尚未加入 FastDSAC 网络 | 后续阶段 |
| 非零观测噪声、partial async、reward normalization=True、多步、DDP | 当前明确拒绝，未静默替代 | 不支持 |
| 原项目导出/profile/sanity/sweep 等其他工具 | 本轮没有逐项适配或验收 FastDSAC | 不承诺支持 |

平台功能源码保留，不等于所有工具已经能处理 FastDSAC 模型；当前能力以本表为限。

## 8. 后续验收与命令模板

下面是待审核的使用形式，**本轮未执行**。`<已审核配置.json>` 必须明确 replay 深度、逻辑迭代预算、种子及日志/评估选择；并行数、数据集、硬件和比较协议也须先固定。

```text
python -m pufferlib.pufferl train puffer_drive --agent fastdsac --fastdsac-config <已审核配置.json> --train.device <设备>
python -m pufferlib.pufferl eval puffer_drive --agent fastdsac --load-model-path <本地检查点.pt> --fastdsac-eval-mode stochastic --train.device <设备>
python -m pufferlib.pufferl train puffer_drive --agent fastdsac --fastdsac-config <同预算配置.json> --load-model-path <未完成预算的检查点.pt> --fastdsac-load-mode resume --train.device <设备>
python scripts/evaluate_drive_policy_dataset.py --agent fastdsac --policy-path <本地检查点.pt> --map-dir <地图目录>
```

下一步仍是 1F 的真实小规模闭环：在另行授权运行后，检查环境构造、动作三维贯通、终止/最终观测、采集→更新→保存→新进程加载→短评估，并检查数值与梯度；再分别确认 AMP/compile。失败应先定位接口，不能为了跑通改动原生算法公式。正式长训练及 Drive/LSTM 阶段分别审核。

Benchmark 合并 main 时，各算法保留独立 learner/配置/模型标识，共用环境修复、动作协议和评估；冻结地图、奖励、控制模式、噪声、种子、评估模式，并报告实际样本和时间预算。原生 MLP、Drive、Drive+LSTM 应分别比较，不能把容量或历史信息差异归为纯算法收益。
