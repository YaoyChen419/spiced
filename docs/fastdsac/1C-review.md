# FastDSAC 1C：SPiCED最小训练接口与静态审查

日期：2026-10-26。分支fastdsac；本阶段起点02f748e3。
范围：写入最小训练入口、平台转移接口、有效性回放包装、必要的C输出旁路。仅静态审查，没有导入目标模块、运行测试、编译、模拟器或训练。未进入1D的完整语义审计或1E的功能闭环。

## 1. 入口与配置

原pufferl训练入口增加--agent选择，默认ppo；只有--agent fastdsac进入新trainer。通过--fastdsac-config指定独立JSON，字段限原生BaseArgs；不把PPO train节当算法配置。

必须显式提供buffer_size（每agent深度）、total_timesteps（原生向量循环次数）、seed。其他算法计算参数沿1B原生默认。
1C尚无评估/保存/外部日志生命周期，因此JSON必须显式eval_interval=0、render_interval=0、save_interval=0、use_wandb=false；这些是临时I/O边界，不是算法调参。checkpoint、外部日志、DDP、多步、reward_normalization=True和Humanoid/Playground环境专属开关明确报未支持，不能静默忽略。

未生成已批准的正式运行配置或启动命令，也未安装依赖。新代码需要新的Drive扩展接口；旧二进制在打开旁路时明确拒绝，当前没有重编译。

## 2. 原生计算内核保持

1B的networks.py、learner.py、config.py、utils.py、__init__.py和LICENSE字节均未改变。log-std、normalizer公式、loss、温度、频率及optimizer疑点没有修正。
新增train.py调用既有build_fastdsac/update/step_schedulers。warmup仍为global_step>learning_starts；每次逻辑向量step最多原生num_updates次；Actor/alpha沿原条件，scheduler每外层step一次。

本阶段没有借用ftlstm-sharedQ实现或参数，没有加入Drive/LSTM、C51、sharedQ、PER、TD3噪声或额外loss。

## 3. 平台适配与差异

| 接口 | 实现 | 边界 |
|---|---|---|
| continuous delta_local | Python空间修为3维，其他动力学仍2维 | C映射和物理约束不变 |
| vector批次 | FastDSAC有效配置将vec.batch_size投影为vec.num_envs，逐次完整返回所有agent | 保留并行worker和场景async_resets；部分批次返回的预算映射待1D，不声称已支持 |
| seed/设备 | seed来自显式FastDSAC配置；设备来自平台train.device；num_envs来自实际vector总槽数 | 不继承PPO lr、loss或更新预算；有效配置与接口投影会输出 |
| 观测 | 拷贝recv共享缓冲，按稳定agent IDs配对和写回放 | 首次reset不构造经验；normalization不吸收已终止占位行 |
| 动作 | policy_action保留原Gaussian提案；仅执行前按空间clip | 不改Actor采样、target action或概率公式 |
| reward | 保留原生SPiCED训练clip[-1,1]，原raw reward由adapter保留 | C reward/score不变；开启可选reward normalization的状态映射待1D |
| 终止 | C在原reset前提供terminal/removed事件；Python区分world truncation | 同步真实终止优先，映射成原生bootstrap公式所需字段 |
| next_obs | 时间截断使用C旁路final observation；地图更换前保存旧场景后继 | 重置后常规观测只作下次采集 |
| 元数据 | Serial与Multiprocessing仅对保留字段_spiced_transition补充agent偏移 | 原统计dict不改；元数据不参与Serial统计平均 |

完整批次是显式的1C接口选择，不是默认main的partial batch=4。effective配置会记录来源批次和有效批次。由调用方传入的vecenv也必须真正完整返回全体agent，不能只改配置字样。

## 4. C旁路的静态边界

Drive增加默认NULL的Python-owned输出指针，初始化为NULL；capture_transitions默认False，关闭时不调用新binding。输出buffer由Drive Python对象持有，C不拥有、不释放。

开启时：binding核对NumPy dtype、shape、对齐、可写连续存储和active_agent_count；旧扩展没有set_transition_buffers时明确报错。每step清理输出标记；真实终止在reset/地图更换前保存。

原生C在world timeout分支不会计算最终观测。为提供正确后继，旁路在reset前临时将观测输出指针指向独立buffer，调用原compute_observations后恢复。只允许obs_partner_noise_pos/speed均为0，Python与C均拒绝非零噪声。该条件下gaussian_noise不调用rand，邻域查询只读缓存；不改原观察buffer、不改原事件或reset路径。

地图重采样可能紧接C内部reset：Python先保存C final obs覆盖过的旧场景后继，再执行原resample_maps，避免把已经重置的obs作为旧动作结果。

这是静态路径判断，未运行开关配对验证，不能据此宣称物理/RNG/日志运行等价已被证明。非零观测噪声的旁路、其他复杂控制组合和完整语义审计待1D。

## 5. 回放有效性：适配而非算法替换

DriveReplay继承原生存储/extend，另存valid矩阵。sample中逐agent均匀时间索引及obs/action/reward/done/truncation gather与原生one-step分支AST一致。

在原生proposal抽样后按相同索引取valid并剔除占位行。不重抽、不补齐、不设priority或importance权重；最终有效batch可小于名义batch，全部无效时不更新learner。记录抽取量、有效学习样本、Q/Actor/alpha更新数及接收slots。

过滤对agent权重、有效sample-based UTD与动态batch编译行为的影响仍需1D审计；当前不宣称等同一个重新设计的逐agent有效经验均匀采样器。

## 6. 静态审查证据

见1C-static-review.json。仅标准库读取源码、AST解析、字节对比与C函数文本检查；没有执行目标函数或编译C/Python字节码。

- 11个相关Python文件可AST解析。
- 1B全部原生计算模块字节保持，drive.ini未改。
- 原生one-step draw/gather与新replay包装对应语句AST一致。
- C的move_dynamics、compute_agent_metrics、compute_observations、c_reset、add_log、gaussian_noise与邻域读取函数未变。
- 从c_step移除新增的可选输出块后，与1B原函数文本一致。
- 去除显式新算法分发/拒绝加载guard后，PPO train和load_policy函数AST与1B一致。
- binding中Python.h在PyObject前置声明之前；NumPy输出的dtype/shape/连续性检查已静态核对。

不能由上述结果推断编译、导入、数值、模拟器或学习运行成功。

## 7. 交付与停止点

新增：drive_adapter.py、replay_adapter.py、train.py。修改：pufferl分发/参数/拒绝误加载、vector保留元数据偏移、Drive空间/旁路、binding注册旁路；原生算法模块与平台配置不变。

后续1D重点：部分异步批次预算、占位过滤的抽样分布、noise final-state方案、地图重采样/终止所有组合、normalizer状态与计数。1E再接评估、保存恢复、外部日志、渲染等完整功能。
当前不推送，保存本地提交后等待审核。继续执行任何测试、编译或训练均需用户明确授权。
