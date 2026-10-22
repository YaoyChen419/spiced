# FlashSAC 第三步交付：共同 Drive/LSTM 下的算法接入

基线 main：c8ea358305e76615018d7adf1f82a886450f09c5。
工作树：/home/cyy/projects/spiced-flashSAC，分支 flashSAC。
原 ftLSTM 工作树未改。没有安装、升级依赖或修改原地图。

## 接入边界

这是“SPiCED 共同 Drive/LSTM + 直接迁入的官方 FlashSAC 源码 + 可关闭 PER”，
不是官方无记忆版本的逐位复现，也不是等参数量实验。

| 部分 | 实际接法与公平边界 |
| --- | --- |
| 共同组件 | 直接复用 main Drive 和 LSTMWrapper；编码器64/256，LSTM256单层；删掉不用的PPO输出头 |
| 独立参数 | actor、Q1、Q2各有独立Drive/LSTM，用户已批准；target完整复制两个Q |
| 原生后端 | actor128、双Q256、两层残差块、BN/RMSNorm、101个分类桶[-5,5]；无raw-state旁路 |
| 动作 | ppo-continue的三维连续delta_local；动作缩放和物理约束不变 |
| 记忆 | 采集仅按原524288车辆步窗口清零；训练32步零初态；评估每次rollout零初态后持续携带 |
| 下一状态 | 从当前位置的同一历史分支计算final_obs；不能把next_obs另从零展开 |
| 失效数据 | 真实失效观测仍参与历史展开；padding/失效位置不进入原生BN或学习loss |
| 环境 | main的奖励、动力学、场景、终止/换图条件不变；原始奖励直接进入官方奖励归一化，不额外clip |

可训练参数：actor889734，双Q3475158，温度1，共4364893；
PPO共享组件版本592647。独立双Q与原生后端属于算法结构差异，不宣称等容量公平。

## 官方算法及明确确认过的扩展

来源：Holiday-Robot/FlashSAC@87edc9061150ae9e962dd84e6544e27a1554b3ab。
native/直接迁入官方更新函数、初始化/探索函数、Network容器、网络层、分布、奖励归一化和调度源码，
保留MIT许可证；除导入路径、共同组件接口和已批准PER外不改写函数体。
完整来源及允许差异见 [flashsac_upstream.md](flashsac_upstream.md)，逐行差异见 flashsac_upstream.patch。
旧的自写loss/backward/优化器/EMA更新器已经删除，不再以“公式一致”代替直接迁移。

### 原生性复核（2026-10-22）

此前接入还有两处超出组件适配的差异，现已纠正：

- 删除采集器额外的[-1,1]奖励裁剪；仿真奖励不改，保留官方RewardNormalizer。
- 探索噪声重复周期恢复官方的全批共享标量count/n，按一次向量交互推进；
  异步接口只按车辆ID保存噪声值，周期切换时所有车辆的缓存一起刷新，避免未返回车辆保留旧周期噪声。

当前进一步直接迁入并调用官方update.py、初始化和探索函数、Network容器。
静态AST对照覆盖8份官方来源文件：仅剥离逐项列明的接口和PER差异后函数体一致。
learner.py只打包数据、配置、计数、checkpoint和日志，不包含自写损失或优化步骤。
详见flashsac_upstream.md；此前仅比较部分数值核不足以证明满足“直接迁移”的要求。

检查点格式为v3；旧v1/v2不是直接官方源码版本，不能静默续训为新实验。
新版本应使用新run和新的checkpoint路径。
此次仅静态检查，旧短测不覆盖当前直接迁移，不声称运行数值或收敛已经验证。

- 保留tanh Gaussian及其Jacobian、双categorical Q的CE、含entropy的一阶TD投影。
- 保留actor → temperature → critic → target EMA的顺序；actor每2次critic更新一次。
- 温度目标来自sigma=.15，初值.01；Adam3e-4，cosine末值1.5e-4，tau=.01。
- 保持此前确认的一阶TD；默认--utd 4，按用户口径“更新次数*batch size/新增车辆经验数”对齐官方并行脚本。
  官方IsaacLab为2*2048/1024=4；本项目默认每recv4096条，因而做8次critic、4次actor更新。
- 旧的每recv仅更新1次对应0.5/0.25，没有完成并行尺度换算，现已纠正。
- 日志区分target UTD与有效采样位置/真实车辆步的sample UTD；padding、失效位置与warmup会令后者低于目标。
  更新额度仅在回放就绪后积累，不追补warmup；不足一次更新的余数保留并随checkpoint保存。
  学习率warmup/decay时长按新的总更新数重算，学习率端点不变。
  data/critic_updates为更新调用数，另记录Adam成功step计数及AMP scale，区分overflow跳步。
- 奖励归一化按在线有效车辆ID维护discounted return，统计只更新一次；回放采样不重复更新统计。
- target的EMA仅更新参数；target BN在自身current+next交叉批次前向更新，与官方一致。
- 权重投影仅作用于原生FlashSAC层，绝不投影Drive/LSTM。

用户确认的PER扩展：

- 保留上下文的32步片段；done不切断共同LSTM记忆。
- 优先级为片段有效位置的双Q平均KL(target||prediction)之和。
- 比例采样(alpha=.4)，critic CE乘(N*P)^(-beta)，beta从.4按车辆步退火到1。
- 采用未归一化IS权重，重复索引回写取最大值；新片段用历史最大优先级。
- actor/temperature独立均匀采样；--per False可关闭扩展，此时使用同一个均匀批次。
- IS不能消除PER造成的BN批次统计偏移，不能宣称beta=1使整个更新完全无偏。
- PPO的advantage/GAE优先级没有搬进SAC。

## 入口、日志和保存

原PPO默认入口仍可用。FlashSAC在导入PPO advantage CUDA内核前分流：

    python -m pufferlib.pufferl train puffer_drive --algorithm flashsac

也可直接使用：

    python -m pufferlib.flash_sac_train train puffer_drive

正式数据齐全后再运行以上20B默认预算命令。可用--help查看实际有效选项。
默认开启AMP、torch.compile；--amp False --compile False提供eager FP32核查路径。
编译边界适配了循环表示，未改变原生数值函数；不承诺上游整网融合的吞吐。

- 主任务、并发、seed、gamma和预算从原config继承，只有连续动作、reg_mode和可选数据导出作必要切换。
- PPO独有的GAE、clip、value系数、旧PPO学习率等不会作为可调FlashSAC参数暴露或写进日志。
- --wandb启用日志；算法名、来源commit、真实配置和车辆步均记录。
- environment/*仍为原仿真统计；eval/*仍由原Evaluator.collect_stats生成。
- 公共指标采用SPiCED的SPS、uptime、epoch、learning_rate、ent_coef；
  actor损失写入losses/policy_loss，Q的CE写入losses/critic_loss，熵与温度损失写入losses/*。
  SAC/PER诊断写入data/*，不伪造PPO的KL、clipfrac或value loss。
  losses按日志区间汇总，避免最后一次critic更新覆盖actor指标；epoch只计采集窗口。
- 评估/保存间隔从原epoch间隔换算为相同车辆步阈值；确定性评估采用tanh(mean)。
- 可用--eval-interval-agent-steps、--checkpoint-interval-agent-steps直接指定车辆步间隔。
  未指定时两者继承main的500*524288=262144000车辆步；不会把SAC更新次数当PPO epoch。
- W&B内部row使用自动递增，所有曲线和视频通过agent_steps指定横轴；同一步的训练、评估和视频不会因旧step被丢弃。
- 评估仅添加动作获取接口和无结算时的空结果保护；90步、SP/HR控制模式、地图池和计分不变。
- --load-model-path PATH支持本格式评估和learner继续训练。
- 检查点包含actor/双Q/target/温度、优化器、scheduler、AMP scaler、归一化、
  update/sample计数、运行状态、RNG和完整配置。
- 仿真/回放未序列化。继续训练会明确重置环境、replay和轨迹return；
  这不是逐步精确恢复，不能与不中断训练宣称完全相同。
- WOSAC专用评估与PPO二进制导出尚未接入FlashSAC；当前支持共同SP/HR Python评估和渲染入口。

## 资源与验证边界

2026-10-22已对直接迁入官方源码的v3版本完成本地运行及指标核对；
最新结果、真实指标定义和原项目Delta-V口径限制见[flashsac_validation.md](flashsac_validation.md)。
下方“此前步骤”的结果保留作历史记录，不能代替v3验证。

回放默认目标容量1,000,000条；按车辆数向上取整为每车容量，且不少于32。
1125维双观测float32约需9GB内存，另加模型、优化器、批次及其他开销。
--replay-steps可显式控制每车容量；不能把训练内存占用当作算法性能结论。

本机原地图只有旧8组轨迹数组；main加载器需要13组。验证只使用独立副本补5组专家动作数组；
原数据未改。正式训练需要格式匹配的数据，当前没有完成正式数据集或长程学习验证。
正观测噪声目前不支持final_obs导出：额外取观测会消耗随机数，因此显式报错。

已通过的验证：

1. 21项定向测试：Drive/LSTM初始化/别名/参数投影、同前缀next-state、mask/BN、
   原生critic前向与BN状态逐位对齐、TD边界、梯度、EMA、延迟、checkpoint、PER及回绕。
2. CPU Serial + PER +离线W&B：512车辆步、56次critic update、28次actor update调用。
3. GPU AMP + Multiprocessing + PER关闭：512车辆步、55次critic update调用。
4. GPU AMP连续16次更新：初始overflow由原生GradScaler降低scale后恢复有限梯度，Adam实际执行；
   不能把update调用数当作AMP实际成功optimizer步数。
5. 共同评估器：未完成场景返回空统计；独立“初始位置即目标”的完成夹具输出原SP/HR字段。
   夹具score=1仅验证统计出口，不是学习效果。
6. compiled FP32已跑通两个更新；compiled+AMP的推理和连续16次更新通过，末轮梯度有限且Adam实际执行。
7. 默认compile+AMP+PER与Multiprocessing合用：256车辆步、23次更新调用，成功actor/critic步数7/22；
   公共eval命令也能读取本格式checkpoint输出原SP/HR字段。

以上运行验证属于此前步骤；v3最新运行与指标验证见本文上方flashsac_validation.md。
此前验证脚本/日志保存在Windows项目目录work/flashsac_migration_20261021/validation。

## AutoDL 正式训练

在已经能训练前面算法的AutoDL仓库目录内，保持现有PPO Python环境和正式地图：

    git fetch origin
    git switch flashSAC
    git pull --ff-only origin flashSAC
    python tools/build_flashsac_drive.py

最后一步只重编译本分支的Drive绑定，复用已有raylib/inih，不安装依赖、不改环境版本。
若依赖放在其他位置，显式加--deps-root已有依赖目录；不要沿用其他分支旧.so，
也不要将本机测试地图或补零专家数组用于正式PK。

    python -m pufferlib.pufferl train puffer_drive --algorithm flashsac \\
      --wandb --wandb-project spiced_self_play --wandb-group flashSAC \\
      --tag flashSAC_PER_DriveLSTM_UTD4_seed42 \\
      --device cuda --amp True --compile True \\
      --utd 4 \\
      --per True --per-alpha 0.4 --per-beta0 0.4 \\
      --checkpoint-interval-agent-steps 200000 \\
      --checkpoint-path experiments/flashSAC_direct_v3_PER_UTD4_seed42/latest.pt

Drive/LSTM默认且强制共同结构，无需--rnn-name。容量1M、warmup10000、sample batch2048、
名义critic/actor样本UTD=4/2、actor每2次critic更新、Adam3e-4→1.5e-4、一阶TD、gamma=.99、
奖励归一化、tau=.01、compile_mode=auto保持当前配置。此次仅对齐官方并行UTD，
没有把IsaacLab脚本的三步TD或10M回放等其他参数一并带入。20B预算、seed42及任务设置继承main。
PER开启为用户确认的扩展；主机numpy序列回放的数据放置与官方GPU replay不同，数学目标未因此更换。
保存间隔200000车辆步沿用用户部署模板；达到阈值后的第一个完整向量批次保存，所以可略超过阈值。
评估周期保持原PPO的262144000车辆步。不要带入旧FT的num-updates、train-interval、
policy-frequency、buffer-size或batch-size参数。公平动作基线为ppo-continue；不能宣称等参数量。

UTD=4已通过本次v3有界短测；上文旧调度结果不能替代v3验证，也不代表正式20B预算的学习结果。
已经运行的进程不会随git pull改变更新频率；此次应重新启动新run，勿把旧UTD曲线当作UTD=4。
