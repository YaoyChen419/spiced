# 当前批准的训练参数

参数已统一到 `pufferlib/config/ocean/drive.ini`，无需修改算法源码或启动脚本。

循环 PER 的 `ppo_proxy` 后继存储：普通后继从下一原始观测槽读取；未落入原始环的最新后继由各 worker/agent 的 frontier 保存，记忆重置仍按原拓扑处理。终止及 proxy 超时的目标继续使用当前历史；真实最终观测模式、非 PER 和非循环回放保留完整后继环。8192 agents、容量64、1125维FP32时，后继字段约节省2.16 GiB；这是存储复用，不改变采样分布或环境转移。IS有限性与有效学习位点检查合并为一次读回，异常检测及先后顺序保留。

PER 数据准备：普通 `ppo_proxy` 历史直接按段内位置构造，只对后继尾部和记忆重置边界做别名映射；真实最终观测分叉仍使用原处理路径。固定偏移复用，只在内部使用可写的 lookup/反馈临时缓冲，已返回批次的观测、索引和历史计划不复用可写存储。采样概率、IS 权重、有效学习位点和优先级聚合不变；不缓存网络特征。

循环执行精度：Drive 编码器和 Actor/Q 输出头沿用配置的 AMP；LSTM/Cell 与 h/c 状态统一 FP32，并在循环算子内部关闭 autocast。Torch 2.6 下 BF16 输入会绕过融合 cuDNN LSTM；仅提升输入但保持 autocast 还可能进入 FP16，因此采集、dense/packed 序列与分叉历史均显式采用同一 FP32 约定。该调整保留参数共享、历史拓扑和梯度连接，但会改变浮点执行路径，不保证与旧 BF16 运行逐位一致。无需修改启动参数或重编译 C。

| 参数 | 值与配置区 |
|---|---|
| seed / 总预算 | train：42 / 200亿 agentstep |
| 批次结束 | fastdsac_adapter：ceil，按累计 N 个 agent 槽的逻辑步结束；N为总agent数 |
| Worker 返回 | vec：8 个 worker，每次返回 4 个；按稳定 ID 配对待完成动作 |
| Drive / LSTM | policy：64→256；rnn：256→256 |
| BPTT / 采集窗口 | train：32 / 524288 |
| Actor | 原生双头256→128→3，actor_hidden_dim字段仍512；没有额外512宽前置层 |
| Critic | fastdsac：hidden_dim256；共享Drive+LSTM，Q1/Q2独立高斯网络 |
| Q主干 / 两输出分支 | 259→256→128；均值和标准差各128→64→1 |
| v_min / v_max | fastdsac：-2 / +2，控制Q均值边界 |
| 每agent回放深度 | fastdsac.buffer_size：64 |
| 学习batch / 更新次数 / 策略频率 | fastdsac：32768 / 2 / 2 |
| AdamW 执行后端 | CUDA 使用 fused，CPU/MPS 使用非 fused；学习率、betas、eps、weight_decay 和更新顺序不变 |
| PER | fastdsac_per：开启；alpha=.4，beta0=.4，IS开启并退火到1 |
| PER长度 / eps | 32 / 1e-6 |
| 观测 / 奖励归一化 | fastdsac：False / False |
| 梯度裁剪 | fastdsac：use_grad_norm_clipping=True，max_grad_norm=1.0；Actor、Critic和熵温度各自裁剪 |
| 奖励裁剪 | 原SPiCED的单步clip[-1,1]，FastDSAC在写入回放前已执行；环境原始日志不裁剪 |
| 保存 / 评估 | 原SPiCED的500个采集窗口 |
| KL/anchor | 不加入，lambda=0 |
| 其余算法参数 | INI按原生默认声明：学习率3e-4、gamma .99、tau .1、AdamW weight_decay .1、BF16及reduce-overhead编译等 |

UTD维持每累计N个接收槽2次Q更新，不随worker返回批次减半而翻倍。按样本量口径，名义稳态为 `num_updates × N*max(1,floor(batch_size/N)) / N`；N=8192时为8，原生默认N=128时为512。没有加入参考FastTD3分支的额外65536 agentstep学习间隔。实际比值仍受有效位置、warmup和实际N影响。

正常启动：`python -m pufferlib.pufferl train puffer_drive --agent fastdsac`。map_dir、设备、W&B等可通过原项目CLI覆盖。可选快捷方式 `bash scripts/train_fastdsac_spiced.sh` 不再存储参数。

配置解析测试与整理前快照确认全部原生生效字段、PER、记忆尺寸及平台周期一致。本轮只做小型运行检查，未启动正式长训练；生产规模地图、实际N、内存与吞吐仍需运行时确认。不能直接resume旧的1024宽Critic检查点作为256宽新实验。
