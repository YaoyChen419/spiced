# FastDSAC 接入与最小运行验收（2026-10-28）

结论：FastDSAC 的原生模式及 Drive / Drive+LSTM / PER 组合已通过本机最小训练验收。SPiCED 仿真、观测编码、采集记忆、回放、评估、指标、检查点及本地套件链路可运行。结论仅覆盖下面实际执行的范围，不等于所有外部服务、所有依赖版本、生产规模或长期学习效果都已验收。

本轮用户明确授权最小测试、编译和短程仿真；没有进行长训练。未加入 KL/anchor 正则，未修改原生学习参数默认值。

## 算法与组件

- 上游基准：FastDSAC `7c916b430d474ee80df0dc391ddfd1c90c50bbe0`；平台基准：SPiCED `c8ea358305e76615018d7adf1f82a886450f09c5`。
- native_mlp 的网络文件与上游逐字节相同，BaseArgs AST 相同。本次修复没有改 learner.py、networks.py、config.py。将上游 Q/Actor/alpha/目标计算函数原始函数体装入数值参照，分别在 CDQ 开/关、固定 RNG 下比较两次 Q 和一次 Actor/alpha 更新：损失最大差 0，更新后模型参数逐项完全相同。范围是 CPU FP32、4 个合成转换，不外推为所有设备的数值等价证明。
- Drive 的观测计算、初始化顺序与原 PPO 源码对照一致。Drive/LSTM 模式是已批准的前端扩展：替换观测表示部分，保留原生高斯输出分支和学习公式；不能称其整个网络与原生 MLP 相同。Actor/Q 观察记忆独立，双 Q 共用 Q 观察前端，target 独立。
- LSTM 的 step/sequence 输出、Cell/LSTM 参数别名、编码器/记忆梯度、目标 Polyak 更新通过数值检查。BPTT 仍为 32；默认超时使用已批准的 ppo_proxy。记忆不按单 agent done 清零，而按采集窗口清零；恢复时环境/replay/采集记忆重建并重新 warmup。
- PER 是批准加入的扩展，原生 FastDSAC 自身没有 PER。实际验证了 Q、Actor、alpha 更新，概率、原始 IS 权重、按有效位置数归约、重复反馈取新值最大值、旧优先级可降低及覆盖后的过期反馈拒绝。关闭 IS 与关闭优先采样是两个开关。

## 实际运行结果

| 组合 | 向量步 | Q 更新 | Actor/alpha 更新 | 结果 |
|---|---:|---:|---:|---|
| native_mlp / uniform | 14 | 6 | 3 | 通过 |
| Drive / uniform | 14 | 6 | 3 | 通过 |
| Drive+LSTM / uniform | 14 | 6 | 3 | 通过 |
| native_mlp / PER | 34 | 6 | 3 | 通过 |
| Drive / PER | 34 | 6 | 3 | 通过 |
| Drive+LSTM / PER | 34 | 6 | 3 | 通过 |

六组均使用当前分支编译的真实 Drive 绑定，检查损失有限、检查点可读取、策略可推理及 .pt 导出逐字节相同。测试专用覆盖：CPU、AMP/compile 关闭、1 张 sanity 图、请求 1 agent、replay 深度 64、学习 batch 32、采集记忆窗口 32；Actor 512 / Critic 1024 保留原生宽度，BPTT 32。没有把这些小配置写回项目默认值。

另在 RTX 4060 Laptop GPU、BF16、完整 Drive+LSTM+PER 下执行 32 个向量步、2 次 Q / 1 次 Actor+alpha 更新：eager 和原生 `compile=True, compile_mode=reduce-overhead` 均通过，损失有限。首次冷编译超过 180 秒上限，保留缓存后一次重试在约 57 秒完成；这不是训练吞吐测量。

CPU 的 18 项数值/梯度检查、5 项回归测试通过；最终 25 项源码/AST 对照和 10 项 Drive 组件对照一致。运行环境是 Python 3.11.15、Torch 2.13.0+cu130、TensorDict 0.10.0；未在声明的上游 Torch 2.6.0 / TensorDict 0.7.2 组合运行。

## 平台功能与日志

| 功能 | 本轮证据 |
|---|---|
| 保存、完整 learner 恢复、weights 推理 | 模块张量完全一致、三套优化器状态恢复、公开 resume 入口继续到剩余预算并保持 fresh warmup |
| 标准 HR/SP 评估 | 原 Evaluator.collect_stats 计算与字段不改；测试完成回合后输出原生七项指标 |
| WOSAC | 原计分函数、场景聚合、最后场景丢弃与七个面板字段保留；最小有效输入下产出有限均值 |
| 视频 | 原 renderer 实际生成非空 MP4 |
| profile | 真实 FastDSAC 两步 trace；未到 warmup 明确报告零次学习，不改原生预算或调度 |
| Random / ParetoGenetic / Protein、controlled_exp | 各一次实际两步 trial，配置进入实际训练；不做超参效果判断 |
| sanity / autotune | 原地图转换、score 清单及完整同步向量候选实际跑通 |
| export | 完整 .pt 字节一致；用原 FastDSACPolicy / Python eval 加载 |
| W&B | 实际 SDK 强制 offline 跑通两步日志及一次 periodic / 一次 final artifact；每次只附加现有统一检查点 |
| load_id / artifact 契约 | SDK mock 验证只读下载不创建 run、唯一 .pt 解析、单载荷 metadata；未联网上传/下载 |
| Carbs | 参数路径/目标方向映射测试通过；本机缺可选依赖，原生优化器未运行 |

环境/评估指标来自 SPiCED，算法特性单列 fastdsac/* 与 losses/*；没有接入 FastDSAC 仓库的环境评分。全局步为接收 mask 的 agent_steps，向量步/采样量/更新次数单独记录。标准评估测试人为放大 goal_radius 以快速产生已完成回合，score=1 只验证指标链路，不代表能力。WOSAC 验收使用一张本地真实地图转换成当前格式，并赋三个显式测试场景 ID；几何相同，不是三个独立性能样本。原生丢弃规则后仅保留一个场景，其样本标准差为 NaN；没有替换为 0。证据 JSON 将非有限值表示为 null，原始结果和日志未改。

本轮公共接口修复：sanity 的整数 scenario_id 转字符串；标准评估地图数可配置、默认仍为 200；WOSAC 两入口统一为原 91 帧时域，避免训练默认 110 帧造成轨迹错位；空评估明确报错；autotune 对空 reset_times 不求均值；FastDSAC 导入不再要求仅 PPO 使用的 advantage kernel，PPO 构造时仍检查它。

## 明确保留的边界

1. KL/anchor 正则按要求未加入。浏览器的固定 C DriveNet 不支持 FastDSAC 高斯/LSTM `.bin`，因此该格式明确拒绝；Python 评估、渲染和完整 `.pt` 导出已验证。这项不能表述为 C 浏览器功能已对齐。
2. W&B/Neptune 线上上传下载、Neptune 实际服务、可选 Carbs 原生优化器未验收；不将 mock/offline 写成在线通过。
3. PPO 当前计算的 PER 权重没有进入损失，FastTD3/FastDSAC 则使用 IS。本轮不修改 PPO；严格 benchmark 仍需明确这一对比条件。`per_beta0=0` 仍可能随进度退火，完全关闭 IS 应用 `per_beta_enabled=False`。
4. 仿真输入必须由当前原生转换器生成。本地旧图只有 8 组轨迹数组，当前 delta_local 读取 13 组；旧二进制直接输入会造成原生构造异常，不能当成算法故障。本轮只转换验收副本，不修改旧数据，不承诺旧格式兼容。生产数据需要用原 JSON 重新转换。
5. 本轮为短程正确性验收，没有检验长期收敛、最终能力、大规模内存/吞吐或其他硬件/依赖版本。单设备、完整稳定 ID 向量、零观测噪声等既定接口限制继续保留。

可复查的机器证据及源码 SHA256 见 [acceptance-evidence.json](acceptance-evidence.json)。最小 CPU 回归入口：`python -m unittest tests.test_fastdsac_acceptance -v`。本地详细运行脚本和原始产物保存在工作区的 `work/fastdsac_plan_20261026/`、`work/fastdsac_acceptance_20261028/`；二进制、地图副本、编译缓存和训练产物不提交 Git。


## 后续去冗余复核

本报告及 acceptance-evidence.json 对应基准提交 6b82ee64，源码哈希保留为该次验收快照。之后对学习公共目标、无用 Q 标准差/梯度及普通 LSTM 历史进行了等价计算优化，当前结果见 computation-review.md 与 computation-evidence.json；不把历史“learner 字节未变”的陈述套用到后续重构版本。
