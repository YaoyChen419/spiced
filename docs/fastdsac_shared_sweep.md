# FastDSAC共享主干：第一轮自动调参

正式搜索由用户在实验室4090服务器启动。本地只做配置与模拟流程测试。

第一轮：8个trial（含基线），每个2亿agent steps，总计16亿步；串行运行，固定seed42、dense history与compile_mode=default。UTD、buffer和PER不搜索。

## 固定组件

使用fastdsac-shared的Critic独占Drive-LSTM256版本。地图、观测、连续delta_local动作、固定奖励、无KL正则和32步BPTT不变。PPO与FastDSAC的Actor/Q头、采样算法和优化器仍有区别，不能宣称网络参数量完全一致。机器人域随机化、推力随机化和专用奖励未启用。

基础参数：configs/fastdsac/shared_sweep_base.json；搜索空间：configs/fastdsac/shared_sweep_space.json。

## 搜索规则

- 本地Protein搜索器提出参数，SwanLab记录各trial；不是调用W&B在线Sweep服务。
- 搜索Actor LR、Critic LR、初始log_std、weight decay。其余参数固定。
- 搜索起始LR时，未显式指定或搜索的结束LR自动与起始LR相同，保持恒定。若通过CLI显式指定结束LR，则尊重该值。
- Critic LR同时影响Q头、共享主干和alpha；weight decay应用到现有各优化器。这些耦合保留，不能把它们描述成只调一个头。
- 当前target_entropy/use_nact不是可调有效字段，不纳入搜索；不删除FastDSAC目标动作变换、双Q或分布式回报损失。
- 指标为固定预算末次eval/sp_score（downsample=0），每trial只向搜索器反馈一次。不是优化单点训练score，也不是声称直接优化整条学习曲线面积。阈值达成步数与eval/hr_score作为辅助分析。
- 固定seed42筛选，优胜配置再独立多seed验证，不能把调参中最佳单seed成绩当作最终算法结论。
- Protein首个trial使用搜索中心，即当前基线参数。
- 运行前必须显式提供trial数量和每trial训练预算，避免继承默认200次或20B步。参数文件不包含预算。

## 服务器启动

激活venv，设置CUDA_VISIBLE_DEVICES和17898代理后，在仓库执行：

```bash
bash scripts/fastdsac_shared_sweep_round1.sh
```

脚本固定dense history、ppo_proxy、stochastic评估、原采集/更新间隔与PER设置；基础JSON固定default编译模式。trial-001使用当前基线，trial-002起由Protein建议参数。各trial均重新训练，不接续上一trial。

沿用已确认的GPU分配与17898代理方式。不加载checkpoint，从头独立训练；启动前核对分支、基础组件和实际配置。修改C源码/切分支涉及C差异时需在服务器当前venv重编译；只改本次Python调度及JSON无需重新编译。

## 搜索范围与验证

| 参数 | 范围 | 首个trial基线 |
|---|---|---|
| Actor学习率 | 1e-5 至 3e-3（对数空间） | 3e-4 |
| Critic学习率 | 1e-5 至 3e-3（对数空间） | 3e-4 |
| 初始log_std | -4 至 0 | -2 |
| weight decay | 0 至 0.3 | 0.1 |

这是四参数联合搜索，不能用trial间差异作单因素因果结论。范围是首轮搜索设计，不是已经验证的最优区间。

仓库模拟测试：`python -m unittest discover -s tests -p 'test_fastdsac_sweep_preparation.py'`。覆盖预算缺失拦截、SwanLab调度、trial隔离、学习率联动、显式结束学习率优先、参数映射、末次评估反馈和真实Protein首个建议。测试不启动模拟器、在线日志或训练，不能证明服务器端GPU训练兼容性。

评估间隔为正时，现有训练循环在trial结束时触发评估；按实际记录的agent_steps比较，预算换算可能有向量步粒度误差。各trial串行运行；当前入口没有搜索状态持久化或断点恢复能力，重启会重新开始搜索。

预算换算：启动脚本显式使用 `--fastdsac-platform-rounding ceil`。
外部JSON默认exact，2亿不能整除8192；ceil只将末尾补足到完整向量步，
实际预算及差额会记录在配置的agent_unit_resolution中，最多额外8191步。
评估间隔500按平台rollout预算换算，trial结束时仍执行末次评估。

2亿步上限依据此前Critic独占共享版训练score的1.5亿至2亿步爬升窗口，
用于初筛，不代表所有候选都会在此前起势，也不是对最终收敛效果的排名。
1亿步可能在主要爬升之前结束。Protein保留原auto局部采样规则，
终端Min/Max random sample显示初始中心附近采样范围，并非JSON完整边界。
放宽范围不保证8个trial覆盖全部边界；更宽搜索也可能产生不稳定配置。
