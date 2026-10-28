# SPiCED 对齐训练配置（2026-10-28）

本配置按用户要求准备，尚未启动正式训练。Actor 保留当前原生高斯输出头，只缩窄 Critic；没有修改 BaseArgs 或 networks.py 的原生默认值。使用独立配置文件，避免把一次实验选择变成所有算法/架构的隐含默认。

## 当前配置

| 项目 | 设置 |
|---|---|
| 平台 seed | 42 |
| 平台预算 | 20,000,000,000 agentstep，达到预算后的首个完整向量批次结束 |
| 网络 | drive_lstm |
| Drive 对象中间宽度 / 融合输出 | 64 / 256，与原 SPiCED 相同 |
| LSTM 输入 / 记忆宽度 | 256 / 256，与原 SPiCED 相同 |
| BPTT / 采集记忆窗口 | 32 / 524288 agent 槽位 |
| Actor | Drive→LSTM256→两个原生 256→128→3 高斯头；不改为单层256→3 |
| Actor 原生 actor_hidden_dim 字段 | 保留512，接入后没有额外512宽的前置主干；该字段决定原生输出头尺寸 |
| Critic | 共享 Drive+LSTM256，Q1/Q2 各有独立高斯网络；target Q 另有独立前端与参数 |
| Q1 / Q2 主干 | 256维记忆+3维动作→256→128 |
| 各 Q 的均值 / 标准差分支 | 128→64→1；保留原高斯 Q、std softplus 和 FastDSAC 损失 |
| critic_hidden_dim | 1024→256，参考 ftlstm-sharedQ 的256宽度配置 |
| v_min / v_max | -2 / +2，控制原生 Q 均值边界；不是 FastTD3 的离散分布支撑点 |
| 每 agent buffer | 64 个时间位置 |
| PER | 开启；alpha=0.4，beta0=0.4，IS开启，保留退火到1 |
| PER eps / 序列长度 | 1e-6 / 32；eps 沿用此前接入验收配置 |
| 学习 batch / num_updates / policy_frequency | 保留原生32768 / 2 / 2 |
| 其余算法参数 | 保留原生学习率、gamma、tau、weight_decay、AMP、compile等默认值 |
| 观测归一化 / 奖励归一化 | False / False，保留 Drive 类别输入与已批准接口约束 |
| KL / anchor | 不加入，lambda=0 |
| 平台保存 / 评估间隔 | 原 SPiCED 的500个采集窗口，即名义262144000 agentstep；视频沿用平台评估配置 |

原生 Actor 均值边界和 log_std→exp 处理不改，不复制 FastTD3 的确定性动作/Tanh 规则；双 Q 只参考共享观察前端及独立 Q 的结构，不改用 FastTD3 的离散分布式 Q。

## UTD 的两种口径

当前与原生默认都保留 num_updates=2，即每个完整向量步最多两次 Q 更新。稳态全有效样本口径为：

`Q样本UTD = num_updates × [N × max(1, floor(batch_size/N))] / N`

原生 BaseArgs 的 N=128、batch=32768、num_updates=2 对应512；SPiCED 若实际 N=8192，则为8，Actor样本UTD约4。参考 FastTD3 分支的 train_interval_agent_steps=65536、batch32768、num_updates2 对应1；本配置没有把该额外更新间隔移植到 FastDSAC，也没有为了得到1而改动算法更新频率。

以上是名义稳态口径。实际 N、有效掩码、PER 短片段及 warmup 会影响日志中的实际比值。PER 需先完成可用32步片段；learning_starts 仍为原生10。学习预算继续使用原生 N*K 并执行既有 PER 整除检查，不自动扩大学习 batch 或重采样补齐。

## 预算与周期换算

新增平台选项 --fastdsac-platform-rounding=exact|ceil，默认 exact 保留已有严格整除行为。本启动脚本明确使用 ceil，仅对显式平台 agent 单位预算/周期向上取完整向量；不改原生 JSON 中 total_timesteps 的向量单位。请求步数、实际计划步数与越界步数保存于 fastdsac_platform_projection.agent_unit_resolution。

例如 N=8192 时，200亿目标映射为2441407个完整向量步，计划实际记录20,000,006,144 agentstep，最多多6144步；不会丢弃最后一批的部分 agent 或伪造横轴。若实际 N 不同，会在环境构造后重新换算。保存/评估周期同样按完整向量向上取整；实际周期记录在配置中。平台 agent 单位映射仍要求所有接收 mask 有效。

## 文件与启动

- configs/fastdsac/spiced_native.json：用户指定的原生参数覆盖。
- configs/fastdsac/spiced_per.json：独立 PER 配置。
- scripts/train_fastdsac_spiced.sh：显式平台 seed/预算、组件宽度和原平台周期。

从仓库根目录执行 `bash scripts/train_fastdsac_spiced.sh`。先激活正确 Python 环境；也可用 `PYTHON=/path/to/venv/bin/python bash scripts/train_fastdsac_spiced.sh`。额外 CLI 参数放最后可覆盖平台设置，例如地图路径、训练设备及 W&B 项目。算法参数在该独立 native JSON 中调节。

脚本采用原 SPiCED 默认地图池/并行设置，实际数据需要匹配当前原生转换格式；本次没有加载正式地图或分配正式 replay，也没有证明生产规模显存适配。架构变窄后不能直接 resume 之前1024宽 Q 的 checkpoint，应开启新实验。

验证：bash语法检查、CLI配置解析、200亿预算精确/向上取整、原生预算不受影响、Actor头尺寸/共享Q前端/高斯Q输出等5项测试通过。只做小型配置与模型前向检查，未启动训练。回归入口：`python -m unittest tests.test_fastdsac_training_config -v`。
