# 参数来源与接口

日常编辑`pufferlib/config/ocean/drive.ini`，不修改third_party算法源码。

| 配置区 | 用途 |
|---|---|
| env / vec | 原仿真、地图、动作、奖励、并行采集 |
| policy / rnn | 原Drive/LSTM宽度；只对显式drive-lstm架构生效 |
| train | seed、agentstep预算、采集窗口、32步horizon、device、保存周期 |
| eval | 原平台评估/视频/WOSAC开关和参数 |
| flashsac_adapter | recipe、network、updates_per_receive |
| flashsac | 原生学习参数、容量及编译模式 |
| flashsac_per | enabled、length、alpha、beta0、epsilon |

PPO忽略后三个专属区。FlashSAC仅接收TRAIN_KEYS列出的平台train字段，
不会把PPO的学习率、gamma、GAE、clip、熵系数或prio参数隐式映射进算法。

## 优先级

固定官方YAML → 所选官方脚本配方 → 项目INI的非None覆盖 → 显式CLI覆盖。
seed/总预算/实际recv宽度/device仍由平台拥有；学习率warmup/decay步数、
目标熵等仍通过原生公式派生，不添加另一套计算公式。

INI中的`None`不是停用算法功能，而是继承所选recipe。
默认isaaclab因此仍为batch2048、warmup100000、n_step3、gamma0.99。
切换base/mujoco时不会把IsaacLab的学习参数默认值强灌进去。
`normalized_g_max`在INI/CLI中采用小写，在构造官方配方时映射回`normalized_G_max`。

两次配置构造（describe/reference与实际recv确定后的training）使用同一份原生覆盖，
运行时才重新计算依赖实际recv宽度的原生调度公式。
`full_args.configuration_source`记录来源及非None原生覆盖，
`native_reference`/`native_training`继续保存解析后的官方配方；真实训练配置以native_training为准。
加入INI不会改旧checkpoint格式；旧文件缺少的新来源说明不影响原有读取。

平台总预算按原有完整recv结束，保存/评估周期仍为采集窗口数；
本轮没有引入FastDSAC的向量取整配置或改计数。

## 旧CLI与统一命名

```bash
# 原有部署覆盖，参数含义保持一致
python -m pufferlib.pufferl train puffer_drive --agent flashsac \
  --buffer-max-transitions 131072 --sample-batch-size 4096 \
  --updates-per-receive 2 --per True --per-sequence-length 1

# 对应的新命名；同一个argparse action，不是第二份参数
python -m pufferlib.pufferl train puffer_drive --agent flashsac \
  --flashsac.buffer-max-length 131072 --flashsac.sample-batch-size 4096 \
  --flashsac-adapter.updates-per-receive 2 \
  --flashsac-per.enabled True --flashsac-per.length 1

# 原生算法参数示例（只是展示覆盖方法，并非新的批准配置）
python -m pufferlib.pufferl train puffer_drive --agent flashsac \
  --flashsac.actor-hidden-dim 128 --flashsac.use-amp False --describe
```

同一参数的两个CLI别名若同时提供，遵循argparse原有规则：最后一个生效。
未传开关时，PER仍按网络选择默认值：native=False/1、drive-lstm或drive-lstm-shared-q=True/32。
PER已存在的采样、IS权重、KL优先级与Actor独立均匀采样规则没有重写。

`--load-mode`、`--save-replay`、`--restore-replay`等仍为原有操作参数。
当前仍拒绝load-id；搜索/profile/export等套件属于第5步，并未因出现统一入口而自动支持。
使用`--describe`不会运行仿真，但需要配置解析依赖。本轮没有实际执行CLI或进行运行验收。

第4步默认选择`network=drive-lstm-shared-q`，区分于历史`drive-lstm`的每Q独立前端。
该模式仍按原有循环规则处理PER和BPTT32，原生网络参数未自动修改；
Actor保留完整官方Embedder/Block/归一化/高斯头，Q1/Q2共享一套Drive/LSTM并保留独立原生Q参数，
target前端独立。原生裸观测基线仍可通过`--network native`选择；加载旧检查点必须选择其原network。
当前默认循环路径自动启用PER，容量262144、batch2048、warmup100000、3-step及每recv更新2次不变。
