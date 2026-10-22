# 2.6：官方更新与平台训练循环

> 当前更新：已接入32步片段PER并将容量设为262144；最新参数、修改边界及未验证项见 [flashsac_per.md](flashsac_per.md)。下文含该阶段的历史记录。

## 实际调用路径

`flashsac_train.main → flashsac_loop.run_training → FlashSACTraining.run`

每轮先由 `FlashSACCollection.step` 收集并写回放，再按更新额度调用
`FlashSACLearner.update → 官方 FlashSACAgent.update → 官方 _update_networks`。
官方 update.py、agent.py 及其余固定来源文件均未修改。

## 保留的算法计算

- 官方采样后的 reward normalization，同一份采集统计，不重复统计。无效 done 占位行仅通过官方 helper 更新 G_r 状态，不计入统计矩；详见 flashsac_integration_audit.md。
- 官方 actor 延迟规则：`update_step % actor_update_period == 0`，第一次更新即更新 actor。
- 顺序为 actor（到期时）→ temperature（到期时）→ critic → target EMA。
- 官方分类 TD 目标、交叉熵、熵目标、BC 项、Adam、学习率调度、FP16 AMP/GradScaler、权重归一化和 EMA。
- 不引入 PPO 的 GAE、奖励裁剪、价值损失、梯度裁剪或优化器参数。不加入 PER。

## 必要的接口适配

`flashsac_learning.py` 为已建好的 Drive＋LSTM＋原生 head 创建官方 `Network` 包装和优化器。
优化器包含对应的整个组件实例，不遗漏 Drive/LSTM 参数；actor、两路 critic 的参数独立。
目标网络 EMA 包含其 Drive/LSTM 参数。官方归一化操作只作用于原生提供该方法的模块。

官方更新函数不会传入 LSTM state，因此 `_RecurrentNetwork` 在调用边界补充原始历史：

| 官方调用 | 接入的上下文 |
| --- | --- |
| actor，2B | 当前＋下一观测，保持原顺序 |
| actor，B | 下一观测（critic target 的动作） |
| critic，B | 当前观测（actor objective） |
| online/target critic，2B | 当前＋下一观测 |

该路由以固定官方版本的调用结构为前提，不用 tensor 值或缓存 latent 猜测状态。
最终只有真实查询位置的特征进入原生 head/BatchNorm/loss；填充仅用于历史展开。
每次官方更新结束清除绑定，不跨优化步骤复用特征图。

## 交互次数和配置

`--recipe` 在 3.4 经用户选择，默认设为 isaaclab。用户已确认：一次向量 recv 对应一次官方交互，
默认每 recv 更新次数取所选官方配方的 `updates_per_interaction_step`。
`--updates-per-receive` 仅作为显式覆盖选项，来源记录在 `update_frequency_source`。
官方 `train.py` 的小数更新额度累加方式保持原样：ready 后，每个 recv 增加指定额度，
额度满 1 执行一次官方更新。

运行时把官方配置中的 `num_train_envs` 映射为实际 `agents_per_batch`，
把 `updates_per_interaction_step` 映射为每 recv 更新次数（默认沿用官方值）；随后重新组合原始 YAML。
因此学习率的 warmup/decay 步数仍由官方公式得到，避免误用 MuJoCo 单环境的总更新步数。
学习率起点/终点、batch size、n-step、预热条数、回放容量和存储设备保持所选配方。
模型计算设备遵循平台显式 device，回放设备仍遵循所选官方配方，不暗中回退。

名义 critic 采样 UTD = `updates_per_receive × sample_batch_size / agents_per_batch`。
这与按有效经验数计算的实际比值不同：场景中 done 后的无效位置不进入回放。
原始参考配置保留在 `native_reference`，运行映射结果另存 `native_training`。

## 平台采集和终端显示

- 保留原始 Drive、LSTMWrapper 的结构和记忆功能，不在 agent done 时重置记忆。
- 按原 PPO 的每 agent rollout_horizon 满段计数，累计到 collection batch 的段数后清零整窗记忆。
  collection batch 只控制平台记忆窗口，不替代原生学习 batch。
- Steps 统计 recv 的 mask.sum，包含首次 reset recv；有效经验和网络更新分别统计。
- 复用原 PufferLib 表格、资源监控及 Profile。该路径的性能栏显示 Collect，避免误叫确定性评估。
- 终端环境统计来自原 infos；loss 暂显示官方更新返回值。W&B 的 SPiCED 指标映射留待第三阶段。

## 当前边界

本步不接评估、W&B、checkpoint 或回放恢复；入口对尚未支持的这些请求明确报错，
不会接受开关后静默忽略。当前默认评估开关仍开启，故默认配置也会被此边界拦下。
这不是正式训练发布版。官方类型模块对 JAX 的依赖仍未处理，不安装依赖、不改环境。

仅进行 AST、调用路径和固定源文件哈希的静态检查，以及 git diff --check。
不导入训练模块、不构造模型/回放/仿真器、不执行配置、不运行测试。
尚不能据此确认运行正确性、AMP/compile 兼容性、显存/速度或学习性能。


3.1 更新：W&B/平台日志现已接通，原先日志拦截已移除；评估与保存仍待接入。详见 flashsac_platform_logging.md。
