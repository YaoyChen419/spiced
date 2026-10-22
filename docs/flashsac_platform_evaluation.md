# 3.2：接入原 SPiCED 评估器

> 当前更新：已接入32步片段PER并将容量设为262144；最新参数、修改边界及未验证项见 [flashsac_per.md](flashsac_per.md)。下文含该阶段的历史记录。

## 实际调用

`FlashSACTraining._evaluate → evaluate_platform → spawn 子进程 → 原 Evaluator.rollout`

父进程仅传实验配置与 actor 的 CPU 权重快照，不传训练环境、collector、回放、
优化器、探索噪声或奖励归一化器。子进程使用与训练相同的 build_actor 工厂，
原 Drive＋LSTM＋官方 FlashSAC actor head，严格加载整个 actor state_dict。
没有额外训练、BC、critic 或温度更新。

## 原评估规则

- 使用原 Evaluator._unpack_eval_configs、collect_stats，不重写指标计算。
- 保留原 map_dir、200 地图池、num_eval_agents、90 步 rollout、130 episode_length、
  termination_mode、fixed rewards/lambdas、零观测噪声及 async_resets=False 规则。
- human-replay 保留 control_sdc_only 和 goal_behavior=0；self-play 保留 control_agents。
- 原评估器每次 rollout 开始从零初始化 LSTM，此后按原循环持续推进，不额外按 32 步或 done 清零。
- eval_interval 继续按平台采集窗口计数，不按 SAC 更新数解释。0 表示关闭周期评估，
  训练结束仍评估一次；周期评估恰好发生在结束步时不重复执行。
- 不执行官方 FlashRL 的 initial evaluation 或其自带 MuJoCo/IsaacLab evaluator。

## 策略接口

原 Evaluator 增加可选 sample_eval_actions 接口。未提供该方法的 PPO 仍走原来的
forward_eval → sample_logits 分支。
FlashSACEvalPolicy 用私有 LSTM state 推进 actor backbone，随后直接调用官方
_sample_flashsac_actions(temperature=0)，执行 tanh(mean)，不添加采样噪声、不裁剪成 PPO 动作分布。
原生 head 的 training=False，快照参数禁止梯度。

注意：**原 PPO 评估仍使用采样动作，而 FlashSAC 按已批准方案使用官方确定性动作。**
本步对齐任务、组件记忆和指标，不能据此宣称两者动作选择协议完全一致。
若后续要统一 PPO 的评估动作方式，需要单独明确修改范围；本步不擅改它。

## 状态与输出隔离

使用 spawn 而非 fork，隔离底层 C 的进程级 rand/srand，避免评估环境初始化改变训练随机数。
父进程的 Python、NumPy、Torch CPU/所用 CUDA device 的 RNG 也在评估入口保存恢复。
评估不会调用训练 collector.reset/begin_collection，不能改训练 LSTM 状态或奖励统计。

视频写到独立临时目录，resources 使用只读访问用途的项目资源符号链接，数据集路径转成绝对路径。
没有复制或改动地图。原 log_videos 增加可选 video_dir 和 step，默认行为保留；
新路径只处理本次评估目录里的 mp4，按 agent_steps 上传至原 render/* 名称，不扫描训练目录。
子进程错误会传回并报错，不将缺失统计伪装成 0 分，不用“录像失败”吞掉全部评估异常。

## 最小修正

原 Evaluator 的两处已有错误一并修复：

1. 选择 worst 类渲染场景的预跑缺少必需 mode 参数，现补传原 mode。
2. human-replay 关闭渲染时 render_env_idx=None，原判断会索引 terminals[None]；
   现先检查 index 不是 None，关闭渲染时不调用 render。

这两处不改变仿真、指标或 PPO 动作算法，只使原渲染开关正确工作。

## 日志与边界

原 collect_stats 返回 eval/hr_score、eval/sp_score、碰撞等键，原样交给 3.1 的发布路径；
W&B step 仍为 agent_steps。终端显示同一份结果；performance/benchmark 单独计评估耗时。
评估耗时计入整体 uptime/SPS，与原平台墙钟统计口径一致。

若原评估规则未产出有效日志（例如结束时没有 populated 场景），现在明确报错；
本步没有擅自延长 rollout、改 episode_length 或补造场景统计。

WOSAC realism 的原路径依赖 checkpoint 子进程传输，留到 3.3；开启该选项仍明确报错。
checkpoint 加载/保存尚未接好，已知 JAX 依赖、子进程 CUDA/显存及运行兼容性未验证。
没有运行模型、仿真、评估、W&B 或测试；只有源码比较、AST、官方哈希和 diff --check。
没有提交或推送。本步不能作为训练已成功运行的证明。


3.3 更新：checkpoint-backed WOSAC 与策略加载现已接通，见 flashsac_checkpoint.md；运行验证仍未执行。
