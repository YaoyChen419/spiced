# FastDSAC 1B：原生计算内核整理与静态审查

日期：2026-10-26。分支：fastdsac。基于1A提交59585984开展。
当前只完成1B。未接入环境采集、SPiCED CLI或评估器，未开始1C。

## 1. 本次新增与改变

| 文件 | 内容 | 与原生源码关系 |
|---|---|---|
| pufferlib/fast_dsac/networks.py | Gaussian策略、Actor、独立双Gaussian Q | 原fastdsac_net.py字节一致 |
| pufferlib/fast_dsac/config.py | BaseArgs原生基础参数 | 原BaseArgs类语法树一致，去掉环境专属CLI路由和tyro依赖 |
| pufferlib/fast_dsac/utils.py | 原生Replay、obs/reward normalization、mark_step | 所选类/函数语法树一致；未加入平台过滤或旧FastTD3实现 |
| pufferlib/fast_dsac/learner.py | 构造、normalizer、optimizer、目标、loss、温度、Polyak及调用包装 | 原计算函数直接提取，修包导入与网络选择入口 |
| pufferlib/fast_dsac/__init__.py | 显式导出构造与原生类 | 新增包入口 |
| pufferlib/fast_dsac/LICENSE | 完整原生版权与第三方许可 | 原LICENSE全文保留 |
| requirements-fastdsac.txt | 原生参考依赖torch==2.6.0、tensordict==0.7.2 | 独立依赖文件，未安装，未改变全项目默认依赖 |
| MANIFEST.in | 打包包含新包LICENSE | 一行打包元数据，不涉及算法 |

包使用原生Python>=3.10语法，不修改整个SPiCED的Python兼容范围。实际安装/导入兼容性未验证。
未引入Humanoid/MuJoCo/JAX环境或旧算法残留模块；原生平台环境、PPO、编码器、LSTM及drive.ini均未改动。

## 2. 构造与调用契约（供后续1C使用，当前未执行）

构造入口：build_fastdsac(args, n_obs, n_act, device, n_critic_obs=None)。
args采用原生BaseArgs，不从PPO train字典隐式覆盖；num_envs、设备标志与total_timesteps单位由1C/1D按1A契约映射。
n_critic_obs未提供时使用对称观测；提供时保留原生非对称分支。第一阶段SPiCED计划使用对称观测。

构造返回网络、normalizer、三个optimizer、三个scheduler、GradScaler、log_alpha、EMA状态及以下函数：

- policy：原生actor_detach.get_actions返回(action, log_prob)，参数共享路径沿原生from_module(...).data.to_module(...)保留。
- normalize_obs / normalize_critic_obs / normalize_reward：原生处理，仍会按原语义更新统计。
- update_stats：仅reward_normalization开启时提供，采集侧负责按原时点调用。
- update(data, global_step, update_index, logs_dict=None)：一个原生replay更新。内部保留采样数据normalization、Q更新、到期Actor/alpha更新、Polyak的顺序；会原位替换batch归一化字段。
- step_schedulers：外层逻辑vector iteration末尾调用一次，不是每次gradient update调用。
- mark_step：原生CUDA graph标记由包导出，后续外层循环在原时点调用。

采集侧还需按原生顺序设置seed/确定性、no_grad/autocast上下文并更新normalizer，处理原生warmup条件global_step>learning_starts，以及replay抽样和外层num_updates循环。构造函数不创建环境或分配巨大replay。
update_index是当前num_updates块内从0开始的索引，原i%policy_frequency==1条件原样保留；单更新块仍看global_step。调用方传入有效学习样本，不把占位槽交给loss/normalizer。

返回的meanstd和log_alpha与闭包是同一对象。后续保存恢复必须恢复这些对象内容，而不是只替换namespace字段；完整checkpoint在1E实现。

## 3. 算法行为保持情况

- 原生Actor512/Critic1024、独立双Q、初始化及所有BaseArgs默认值保留。
- 普通Gaussian采样、均值中心target action、Jacobian概率修正保留。
- Q样本噪声限制、clipped double-Q样本选择、EMA std、target bound、bias和detach保留。
- 原生Q/Actor/alpha目标、梯度和optimizer/GradScaler调用顺序保留。
- alpha初值1e-4，target_entropy实际为-action_dim，三个AdamW和三个CosineAnnealingLR保留。
- 原生compile选项及配置保留；构造时按选项包装，当前审查没有执行构造或torch.compile。
- log-std默认范围、normalizer方差公式、原始更新频率条件等疑点不修正。
- 不新增squash、外部噪声、C51、sharedQ、PER、anchor或辅助loss。

1A中的入口问题F01/F02/F03通过独立包导入与显式Actor/Critic构造避开：不再调用破损的get_args()/args.agent旧路由。这里只是算法构造入口，SPiCED命令行分发属于1C。

## 4. 本次静态审查证据

机器记录：1B-static-review.json。
仅用标准库读取源码、解析AST、比较源码/语法树及来源SHA256，没有导入目标模块、实例化张量/网络或执行算法。

- 5个新增Python文件可被AST解析。
- networks.py与锁定fastdsac_net.py字节相同。
- BaseArgs、SimpleReplayBuffer、EmpiricalNormalization、RewardNormalizer、mark_step的AST与原生一致。
- q_evaluate、compute_target_q、ema_update_tensor、update_main、update_pol、soft_update的AST与原生一致。
- update包装中的batch预处理/调用序列，与原外层循环提取段落一致，仅i改名update_index。
- 原native optimizer/网络构造语句和compile配置被保留。
- 锁定上游源文件SHA256与1A sources.json一致。

这不能证明导入成功、PyTorch/TensorDict版本兼容、数值等价、运行可用、环境兼容或学习性能。没有测试、字节码编译、模型执行、模拟器或训练。

## 5. 停止点

1B只交付原生计算内核；delta_local三维修复、异步经验、final-observation旁路、配置/CLI分发、评估、保存恢复和运行预算映射尚未接入。
用户审核后再进入1C；任何测试、编译、模拟器或训练都等待明确授权。
