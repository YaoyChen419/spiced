# FlashSAC 本地运行与指标核对（2026-10-22）

测试基于 flashSAC@4817bd71，另包含本次仅日志相关的修正；官方算法源自
Holiday-Robot/FlashSAC@87edc9061150ae9e962dd84e6544e27a1554b3ab。
使用现有 Python 3.11、PyTorch 2.13.0+cu130、RTX 4060 Laptop 8GB；未安装或升级依赖。

## 实际通过的检查

| 检查 | 本次结果 |
| --- | --- |
| 原有采集/回放测试 | 12项通过；异步配对、final_obs、真实terminal、原始奖励、失效位置和回绕均覆盖 |
| 与独立加载的官方原始update.py对照 | 同一输入、参数和随机种子，连续2次更新；损失、参数及BN状态最大差异0 |
| checkpoint恢复 | 相同经验和RNG下，learner恢复后的下一次更新完全一致；不代表仿真/回放精确续训 |
| 共同Drive/LSTM | 使用原Drive及LSTMWrapper；逐步核对32步current/next同一历史分支；terminal不清零，只按采集标记清零；异步ID配对正确 |
| PER | 概率、未归一化IS权重、采样频率和独立均匀actor批次均核对；关闭时走官方原始CE.mean |
| GPU AMP＋PER | 16次调用通过；本次actor/critic成功优化步数6/14；末轮critic梯度有限 |
| GPU compile＋AMP＋PER | 16次调用通过；本次actor/critic成功优化步数7/16；末轮critic梯度有限 |
| 实际CLI＋CPU＋Multiprocessing＋PER＋离线W&B | 512车辆步、15次critic调用；9条history与终端逐项一致 |
| 实际CLI＋GPU compile＋AMP＋Multiprocessing＋PER＋离线W&B | 512车辆步、15次critic调用；actor/critic/温度成功步数5/15/8；8条history与终端逐项一致 |
| 原SP/HR评估器 | 实际actor的确定性动作可复现；无结算不造分数；目标位于初始位置的独立夹具输出SP/HR score=1 |
| W&B评估/视频 | 同一个agent_steps=512的2条记录保留，视频与评估合并未丢失；视频说明使用agent_steps而非epoch |
| 保存artifact | 文件中的车辆步、更新调用数与真实checkpoint一致 |

训练日志检查将真实采集的infos、valid计数、官方更新返回值和实际优化器逐项对照；
不是仅检查字段存在。随后读取W&B离线二进制记录，核对数值、横轴定义及artifact元数据。
官方源码AST复核再次通过，接口/PER差异以外没有改写算法函数体。

## 指标定义

| 字段 | 当前含义 |
| --- | --- |
| agent_steps | 完成动作收发的车辆交互槽位数；不是网络update数，初始化空返回不算经验 |
| SPS | 上次训练日志后车辆步增量/实际耗时；包含学习和编译等待，不是仅有效样本吞吐 |
| epoch | 完成的采集窗口数；不冒充SAC更新次数 |
| environment/perc_transitions_used | 当前日志区间内采集位置的有效比例，0到1；不是经验回放重复使用次数 |
| environment/score | 原C计分器的安全达标比例；默认单目标要求达标且此前无failure_before_goal |
| environment/completion_rate | 原公共聚合器的达成目标数/采样目标数，不等于安全score |
| environment/route_progress | 原几何路线进度，不能代替安全成功率 |
| environment/episode_return | 平台原始回报统计，不是归一化学习奖励 |
| eval/sp_*、eval/hr_* | 原Evaluator对已结算场景的统计；没有有效结算时不伪造0分 |
| eval/sp_num_agents | 原评估器报告的场景代理数均值，不是全评估集代理数之和 |
| losses/policy_loss | 官方SAC actor目标，不是PPO裁剪目标，不能直接按loss大小比较算法优劣 |
| losses/critic_loss | 原分类CE；PER开启时乘IS权重，不是PPO value loss |
| losses/entropy | 官方采样估计-mean(log pi(a\|s))；连续策略的值可以为负 |
| ent_coef | 当前学到的SAC温度alpha，不是PPO的固定熵系数 |
| learning_rate | critic当前学习率；actor/温度各自遵循官方scheduler |
| data/critic_updates | 更新调用数；AMP溢出可使成功优化步数更少，另有*_optimizer_steps和amp_scale |
| data/*_target_utd | 配置的名义样本UTD，默认critic/actor为4/2；默认每完整recv4096条做8/4次调用 |
| data/*_sample_utd | 累计有效学习位置/累计车辆步；包含预热影响、排除padding/失效位置，不冒充目标UTD |
| data/per_beta | 按当前车辆步计算的beta调度值 |
| performance/env | 环境send/recv耗时；前向、数据处理、学习和benchmark分别记录 |

environment指标沿用SPiCED的“对每次上报值求均值”口径；eval指标对有效场景求均值。
用n=10和n=1000的不同场景夹具核对：score为场景均值0.5，而非按n加权的0.794；
这是项目原有定义，不是FlashSAC新引入的统计规则。

## 原项目已有的口径限制

原C add_log及公共env_binding.h聚合代码与main基线完全一致，但
environment/delta_v_max先在场景内取max，再经公共聚合器累加并除以n，随后Python求上报均值。
因此它不是全局最大Delta-V，不能直接用于“最大碰撞严重程度”结论。
本次未修改平台计分、奖励、物理或这些公共统计；不能笼统声称所有历史字段都与字面名字严格一致。

## 本次修正及验证边界

- 日志数值转换先detach，避免带梯度张量转float的警告。
- performance/env不再混入策略前向及回放/归一化处理；benchmark耗时随对应评估行发出，避免最后一轮不显示。
- FlashSAC视频说明中的单位从epoch修正为agent_steps；原PPO仍使用epoch。

这些变动不涉及官方损失、优化器、探索、TD目标或网络更新。
W&B仅离线运行，没有上传本次夹具结果到线上项目。

本地旧地图格式与正式项目不同，测试仅在独立目录内使用添加专家动作占位数组的副本；
原地图未改。短训使用8车辆/worker、sample batch64及缩短窗口，覆盖异步、partial padding和结束边界；
正式训练参数未改。score=1来自目标位置夹具，不是学习成绩。
本机GPU联合短测冷编译约4分钟，后续更新完成；不能据此承诺AutoDL的大批次编译耗时或吞吐。
本次不证明正式数据集上的收敛、性能提升或长期训练稳定性。

运行脚本与离线记录位于当前Windows项目的work/flashsac_migration_20261021/validation，
以及独立WSL工作树的experiments/flashsac_direct_validation_20261022和wandb/offline-run-*。
