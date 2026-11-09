# 连续PPO的BC anchor30

分支ppo-continue。复用作者无记忆BC编码器（input128、hidden512），输出三维对角高斯；不是FastDSAC网络，也没有LSTM。训练50k包前200编号地图的SDC数据；独立validation包num_maps=10000。前N编号池有放回抽样，不保证论文原始相同场景ID。

连续标签直接读取expert_delta_x/y/yaw并归一化为3.5、0.1、pi/6；不是离散bin中心。保留原专家观测重放、静态/ADE筛选，连续无效位置用NaN再过滤，合法-1动作不得误判为无效。

沿用作者Adam lr1e-4、batch2048、最多5000epochs、每2epochs重采样、每100epochs验证及patience3。BC loss沿用作者每维平均log概率的归约（Gaussian三维求和后再除3），不要把日志尺度当三维总NLL。连续分布对齐作者ocean/torch.py中PPO Drive：单个6输出头，orthogonal gain=0.01、bias=0；前三维为无额外clamp的mu，后三维为scale，std=softplus(scale)+1e-4。不使用FastDSAC的log_std_init、exp/clamp范围或mu限制。

先在当前venv重新编译C数据导出接口：python setup.py build_ext --inplace --force。仅本次新C接口必须编译，之前纯Pythonsweep不同。再运行bash scripts/train_ppo_continuous_anchor30.sh。

SwanLab项目delta_bc_corl_26。权重models/anchors/bc_delta_local_200maps_<runid>_gaussian.pt，含action_type与action_schema，不能与原离散anchor混用。当前脚本保留作者周期/最终保存行为；最终文件不保证恰为验证集最优epoch，需结合记录选择checkpoint。

连续Gaussian anchor现已接通：环境按continuous加载BC，PPO使用解析KL(BC || 当前策略)，三维求和，沿用作者逐样本lambda加权和batch mean。离散KL路径保留。

本地验证仅包含高斯loss/梯度与checkpoint保存加载；不代表服务器数据闭环和长期BC效果已验证。运行前由用户确认GPU空闲、training/validation指向正确的50k/10k包；助手不操作服务器。

修正说明：50939818及之前的连续高斯适配曾误借FastDSAC头配置；新版本改用PPO参数化，并用distribution_parameterization=ppo_softplus_scale_v1标记权重。旧连续Gaussian checkpoint不能当作新PPO BC权重续用，应重新训练；原离散模型不受影响。

日志隔离：SwanLab连接、step计数、视频转码与本地备份均放在examples/bc_swanlab.py；train_bc_policy.py只调用日志接口。它不参与动作生成、loss、optimizer或数据筛选。此次隔离不改变已有日志载荷和训练计算。
