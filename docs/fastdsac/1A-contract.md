# FastDSAC 1A：起点、范围与接口契约

日期：2026-10-26。状态：1A静态审查完成，待审核进入1B。

## 1. 已确认的起点与授权

| 仓库 | 分支 | 锁定SHA |
|---|---|---|
| https://github.com/YaoyChen419/spiced | main | c8ea358305e76615018d7adf1f82a886450f09c5 |
| https://github.com/luge66/FastDSAC | main | 7c916b430d474ee80df0dc391ddfd1c90c50bbe0 |

两项均在本轮通过远端git ls-remote核对；SPiCED已fetch origin main。
新分支为fastdsac，从上述SPiCED main创建；不是从ftlstm-sharedQ或作者旧Release创建。
FastDSAC按SHA锁定，原始文件指纹见sources.json；不把会移动的main名字当成可复现版本。

用户已确定delta_local，允许必要接口修复。原生FastDSAC需要连续动作，因此使用SPiCED已有continuous delta_local路径；它与原main默认discrete配置的差异须显式记录。后续PPO/FastTD3比较以统一平台、组件与任务协议为准；算法各自参数与特征不强行一致。

当前仅1A：源码、配置、Git和文档静态审查。没有导入运行、测试、编译、模拟器或训练。本文的接口约束与验收项不表示已实现或已验证运行。

## 2. 接入原则

- SPiCED main决定平台环境、组件、功能和语义；FastDSAC main决定算法计算。
- 第一阶段保留原生MLP、Gaussian策略、独立双Gaussian Q、目标动作变换、概率修正、loss、温度、normalization、优化器及更新顺序。
- FastTD3分支只作为经验参考，不搬其trainer、replay、参数、sharedQ、timeout proxy或旁路实现。
- 后续分别接入原生Drive编码器、原生LSTM。每一阶段独立记录变化；不把组件差异隐藏为纯算法差异。
- 算法疑点仅报告。包路径/构造入口可修；任何数学行为纠正须另审。

## 3. 本轮确认的源码事实与后续修复边界

| 项目 | 证据 | 接入要求 |
|---|---|---|
| 动作维数 | SPiCED drive.py:217-218声明continuous为2维；drive.h:1941-1943的delta_local读取3维 | 修正空间、缓冲及所有相关连续动作调用的一致性；delta_local为3维，其他动力学维持自身规格 |
| 动作含义 | drive.h:165-167、1941-1943：dx、dy、dyaw乘既有常量 | 保留单位、顺序、映射、clip和物理约束 |
| 动作边界 | pufferl.py:325保存未裁策略动作，364-366裁执行动作 | 回放保存FastDSAC原始Gaussian提案；平台送环境前clip；不改策略分布或target action |
| 训练reward | pufferl.py:309裁到[-1,1] | 将其作为平台训练预处理显式保留；原C reward/score不变，随后执行原生FastDSAC reward normalization选项 |
| reset | drive.h:2792-2813，世界结束设truncation，async时调用c_reset | 新算法需要真实事件和重置前最终观测；不得用重置后obs充当TD后继 |
| 地图重采样 | drive.py:405-407、409-432设置标志/执行resample | 分别核对时间截断、地图更换、agent移除和真正terminal；不能一律按同一种done处理 |
| RNN选择 | pufferl.py:1855由rnn_name派生use_rnn；drive.ini:8默认Recurrent | 原生MLP变体显式无RNN，不隐式构造Drive/LSTM |
| 原评估 | evaluator.py:239-244、959-965调用sample_logits并裁连续动作 | 保留原随机评估协议及指标；均值评估单独命名，normalizer冻结 |
| 原正则 | drive.ini的lambda=0、reg_mode=kl_anchor | 保留平台功能；原生算法基线不加入anchor loss、不强制加载无效anchor；非零正则请求不得静默忽略 |

不得只修一处shape就宣称连续delta_local全接口兼容；专家动作、数据回放、评估、渲染和绑定缓冲需在对应任务逐项静态检查。

## 4. 转移与推理契约

转移记录的逻辑字段：agent_id、obs、policy_action、reward_raw、reward_train、next_obs、terminated、truncated、valid。实现时不要求为每一逻辑字段重复分配完整存储。

- agent_id与worker拥有连续轨迹；配对依据返回IDs及pending动作，不能按上次send与当前recv行号直接配对。
- 初次回包没有上一动作，不生成transition。共享缓冲不能覆盖尚未写入回放的数据。
- removed后占位经验不训练；terminal当步的真实奖励与转移保留。normalization不吸收无效占位样本。
- policy_action供原生Q/replay使用；env_action仅是平台clip后的执行值。log-prob按原生分布计算，不把执行裁剪误写进Actor。
- next_obs是该动作导致的状态。重置后观测供下一次采集；需要bootstrap的timeout取得真正final observation。
- 原生FastDSAC bootstrap公式保持不变。原始平台标志必须适配成准确terminated/truncated；同一步真实终止与世界reset不能因标志覆盖而丢失事件。
- 平台若缺数据，可加入可关闭的只读旁路。不改变C事件、动力学、reward、reset顺序或RNG消耗。
- 地图重采样时reward和obs是否仍属于同一transition，需要沿实际调用路径确认；未确认不得声称语义完成。
- 推理包装只向平台返回动作和可选state；训练log-prob留在算法内。原生MLP的state为空。

Replay保持原生逐agent时间抽样，不换成FastTD3片段PER或全局转移采样。有效性过滤对抽样分布的影响须在1D说明；各worker就绪不齐时不能无提示改变worker权重。

## 5. 原生实现问题登记

| 编号 | 静态事实 | 分类与处置 |
|---|---|---|
| F01 | fastdsac.py:25引用fast_td3_utils，但仓库提供fast_dsac_utils.py | 入口/包适配，1B修复 |
| F02 | fastdsac.py:48无参get_args，hyperparams.py:81要求method；args.agent未在BaseArgs定义 | 参数/构造入口适配，1B直接选FastDSAC类 |
| F03 | fastdsac.py:151-186引用dsactclip_net、fast_td4_simbav2等旧名字 | 指向原生fastdsac_net，不移植残留算法分支 |
| A01 | fastdsac_net.py:181、197：exp(clamp(log_std,.001,.4))，实际std约1.001-1.492 | 保留原计算与默认值，不自行改成std clamp或负log边界 |
| A02 | fast_dsac_utils.py方差合并使用更新均值后的delta2 | 保留原实现，纠正另审 |
| A03 | 训练代码target_entropy=-n_act，与BaseArgs声明的0不同；use_nact未体现为该规则的开关 | 记录实际生效行为，不按参数名猜测 |
| A04 | Actor/alpha更新条件：多更新块内i%policy_frequency==1；单更新时用global_step条件 | 按原代码保留，不能顺手改为另一种全局延迟调度 |
| I01 | 原checkpoint未保存alpha/optimizer/EMA等全部学习状态 | 后续扩展序列化；不改从头训练数学行为，不声称完整续训 |

本轮没有执行或验证这些修复。

## 6. 配置隔离与状态

见configuration.md。不要将SPiCED的PPO train节直接传给FastDSAC，也不要借ftlstm-sharedQ配置覆盖。
阶段1的网络原生；平台训练reward处理和执行动作边界按原生SPiCED契约显式适配。所有生效值记录来源与单位。
资源性参数（实际并行、replay深度、预算、warmup/异步步数映射）在后续实际配置审核时确定；未定不等于默认使用PPO或FastTD3值，也不妨碍1B静态移植原生计算内核。

## 7. 后续任务与当前停止点

- 1B：原生计算模块与入口整理，仍须遵守用户当前静态审查要求；未授权前不运行任何测试或训练。
- 1C：平台最小训练接口；1D：经验指导下的完整语义审计；1E：保存、加载、评估、日志与渲染。
- 任何运行验证、编译、模拟器和训练，需用户后续明确授权，不能以旧方案中的测试项作为授权。

本轮只提交本目录的文档和来源锁，不修改Python/C/配置实现。当前分支不推送。1A完毕后停下，等待审核。
