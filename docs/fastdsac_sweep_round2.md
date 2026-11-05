# FastDSAC第一轮候选配置与第二轮搜索方案

数据来源：已完成trial的SwanLab最终生效配置与评估记录；每个trial实际200,007,680 agent steps，seed42。

| 参数 | trial-002 | trial-006 | trial-007 |
|---|---:|---:|---:|
| actor_learning_rate | 0.0002097643040981409 | 9.777162168810082e-05 | 0.0001564519856822459 |
| critic_learning_rate | 0.001084821412491566 | 0.002712125221249977 | 0.003000000000000001 |
| actor_learning_rate_end | 0.0002097643040981409 | 9.777162168810082e-05 | 0.0001564519856822459 |
| critic_learning_rate_end | 0.001084821412491566 | 0.002712125221249977 | 0.003000000000000001 |
| log_std_init | -1.53601211637719 | -2.117935711382161 | -2.077791169318883 |
| weight_decay | 0.1147987726295555 | 0.131730523158611 | 0.1421528650113801 |
| eval/sp_score | 0.96260393006461 | 0.959630913393838 | 0.971987907375608 |
| eval/hr_score | 0.8872340425531915 | 0.8142292490118577 | 0.8562753036437247 |
| eval/sp_mean_did_collide | 0.021069539285131864 | 0.027445200724261147 | 0.024185563836778914 |
| eval/hr_mean_did_collide | 0.08297872340425531 | 0.14624505928853754 | 0.1214574898785425 |

## 三者共同配置

算法FastDSAC；Critic独占共享Drive-LSTM主干；Drive输出/LSTM隐藏维度256；Actor/Critic hidden_dim参数512/256；dense history；BPTT与PER片段长度32；BF16 AMP，LSTM为FP32；compile_mode=default。

| 项目 | 数值 |
|---|---|
| 学习batch / 每轮Q更新 | 32768 / 2 |
| Actor更新 | 每2次Q更新更新1次 |
| 采集更新间隔 / 名义Q采样UTD | 16384 / 4 |
| buffer | 每agent深度128，共8192个agent位置 |
| PER | alpha=0.4，beta0=0.4，beta退火开启，eps=1e-6 |
| 梯度裁剪 | 开启，max_grad_norm=1 |
| gamma / tau / bias | 0.99 / 0.1 / 0.1 |
| std范围 / target policy_noise | [-5,0.4] / 0.001 |
| Q范围 / 双Q取小 | [-2,2] / 开启 |
| 观测和奖励归一化 | 关闭 |
| warmup | learning_starts=10，保持原入口语义 |
| 环境 | 5万张训练地图，连续delta_local，无KL，周车观测噪声为0 |
| vec | 8 workers，8 envs，batch_size=4 |
| 评估 | stochastic，200地图，512 agents，self-play和human-replay均开启 |
| seed / 代码提交 | 42 / 4eebe10e51039532574e3aff5dcf1d83627b461e |

以上为配置还原，不是多seed稳定性证据。002人类回放得分最高；007的self-play略高。按用户选择，第二轮采用002参数，不继承其训练权重。

## 第二轮：以002为基线

固定002的两项学习率及其结束值、log_std_init和weight_decay，固定UTD4、beta退火开启、PER片段长度32；只搜索以下4项：

| 参数 | 搜索边界/候选 | 首个trial基线 |
|---|---|---|
| PER alpha | [0,1]，连续线性空间 | 0.4 |
| PER beta0 | [0,1]，连续线性空间 | 0.4 |
| buffer_size | {64,128,256}，2的幂离散空间 | 128 |
| max_grad_norm | [0.5,5]，对数空间，裁剪保持开启 | 1 |

Protein局部采样规则保持不变；候选边界不代表8次搜索会覆盖全部范围。alpha=0表示片段均匀采样，仍走相同PER回放接口。buffer为每agent深度，不是transition总数；256会明显增加显存占用，尚无服务器峰值显存验证。

沿用8个trial、每个约2亿步（8192-agent布局下200,007,680步）。trial-001重新训练002配置；后续trial从头训练，不加载上一trial的模型。

评分仍使用末次eval/sp_score，与第一轮一致。但第一轮004出现sp=1.0、hr=0.466、训练score约0.166的不一致，故不得只按最高sp自动认定最佳。需同时查看训练曲线、hr、碰撞与评估覆盖；本次不修改评估器。

启动：激活venv、设置GPU/代理和SWANLAB_MODE=cloud后执行 `bash scripts/fastdsac_shared_sweep_round2.sh`。参数文件见configs/fastdsac/shared_sweep_round2_base.json与shared_sweep_round2_space.json。无需重编译C。

## 实验对应关系

- FastDSAC-shared-dense-default-sweep-round1-trial-002；云端ID `4eulwsckbgx6xb9aidyr2`；本地日志 `/home2T/cyy/spiced/swanlog/run-20261104_230117-5inx1anx`。
- FastDSAC-shared-dense-default-sweep-round1-trial-006；云端ID `708m8bjiwda1irihc4ka2`；本地日志 `/home2T/cyy/spiced/swanlog/run-20261105_011002-fn3dkvfs`。
- FastDSAC-shared-dense-default-sweep-round1-trial-007；云端ID `kws0rnf87ohts251bnc6v`；本地日志 `/home2T/cyy/spiced/swanlog/run-20261105_014213-btp5q9w7`。

本轮标准评估使用地图构造seed=1、reset seed=0、动作采样seed=42，与第一轮地图seed42不同。trial-001将重新训练002参数作为本轮基线；跨轮最终评估不能不加区分地直接排序。保留作者90步评分机制，不宣称已修复完整覆盖问题。
