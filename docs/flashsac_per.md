# FlashSAC：32步片段 PER（当前配置）

本次为用户授权的额外 PER 扩展，不是 FlashSAC 官方内置实现。
官方固定源码31个文件及原始 Drive/LSTM 文件保持原样；仿真、奖励、动作与记忆边界本轮不改。

## 默认参数及入口

| 选项 | 默认 | 语义 |
| --- | --- | --- |
| `--buffer-max-transitions` | 262144 | 成熟有效经验的环形容量；LSTM历史引用另计 |
| `--per` | True | critic使用片段优先采样；False直接调用官方update |
| `--per-sequence-length` | 32 | 与原平台训练片段边界一致，本版本固定32 |
| `--per-alpha` | 0.4 | 片段采样概率指数，0是均匀片段采样，不等于关闭PER |
| `--per-beta0` | 0.4 | 重要性权重起点，按agent_steps/total_timesteps线性增加到1 |
| `--per-eps` | 1e-6 | 保证零误差片段仍有非零采样概率 |
| `--recipe` | isaaclab | 继续读取固定官方脚本/YAML；容量额外覆盖 |

原生预热100000、学习batch2048、n_step=3、每recv更新2次不变。
alpha/beta是本项目扩展的初始选择，不能称为官方FlashSAC推荐值。

仅参数写法示例，尚未实际启动验证：

```bash
python -m pufferlib.flashsac_train train puffer_drive \
  --recipe isaaclab \
  --buffer-max-transitions 262144 \
  --per True \
  --per-sequence-length 32 \
  --per-alpha 0.4 \
  --per-beta0 0.4 \
  --per-eps 1e-6 \
  --updates-per-receive 2 \
  --wandb --wandb-project spiced_self_play \
  --wandb-group flashSAC-manual \
  --rnn-name Recurrent --train.seed 42 \
  --env.render-mode 1 \
  --eval.render-self-play-eval False \
  --eval.render-human-replay-eval False
```

平台其他参数按default.ini→drive.ini→CLI加载。不开PER用`--per False`；
`--utd`、`--sample-batch-size`及PPO优化参数仍不属于这个入口。
上述关闭评估录像的参数适用于本工作树已修复的评估接口，不应照搬到未修复的ppo-continue。

## 片段与记忆

片段键为 `(global_agent_id, collection_id, prefix_end // 32)`，不混agent或采集窗口。
成熟有效3-step记录仍由原native n-step函数聚合，环形覆盖仍按成熟记录发生。
片段引用这些记录；无效、尚未成熟、片段尾部空位和已覆盖位置都不参与采样损失或优先级。
部分成熟片段也可采样，避免额外延长官方100000条预热。

每次选64个片段（有放回），共2048个名义位置。空位先剔除，真实M个位置才进入所有网络，
包括原生head BatchNorm；不会用复制观测充当padding参与统计。
每个真实位置仍用原始观测历史从该训练片段零状态边界重算Drive/LSTM，
bootstrap位置使用自己的真实上下文，不使用过期h/c、不跨片段拼接记忆。
实现复用原逐查询上下文展开，可能重复计算前缀；没有另写LSTM或改变反向传播历史。

32是上下文/采样片段长度，TD仍是官方3-step。

## 优先级和重要性权重

使用两路分类Q对官方投影TD目标的KL误差均值作为每个有效位置的误差：

`e_t = mean_Q KL(target_probs || predicted_probs_Q)`

`p_i = sum_{live positions t} e_t`，`P(i) = (p_i+eps)^alpha / sum_j(p_j+eps)^alpha`。
新增或增加新成熟记录的片段将整体优先级初始化为历史最大值。
重复抽到同一位置时，用该批次最大KL反馈，避免写回顺序影响结果。

`w_i = (N * P(i))^(-beta)`，用所有可采片段中的最大IS权重归一化。
为不让不等长片段改变“每条成熟记录”的损失尺度，再乘 `N*M/(K*T)`：
N为可采片段数，M为该批真实位置数，K=64为抽样片段数，T为可采有效记录数。
critic仍按原CE逐位置计算，最后仅将原`ce_loss.mean()`替换为带此权重的mean。
beta=1时，其期望对应均匀有效记录目标（差一个标准最大IS归一化的共同因子）。
未成熟/无效位置既不作为零误差样本混入，也不计入T。

参考：Schaul et al. [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952)。
分布式误差优先级参考 [Rainbow](https://arxiv.org/abs/1710.02298)；双Q均值和片段求和是本项目扩展。

## 原生计算保留范围

`flashsac_per_learning.py` 的critic函数来自固定官方 `update.py:update_critic`，
只增加IS加权、detach KL计算和优先级反馈；目标投影、gamma**n_step、熵、
AMP、优化器、学习率调度和权重归一化语句保持一致。

官方agent.update及_update_networks的code对象在每个learner独立globals字典中复用，
只注入actor均匀采样包装和加权critic函数，不修改任何官方模块全局变量。
因此官方actor→温度→critic→target顺序、奖励归一化和actor延迟规则沿用原代码。
actor/温度只接收独立均匀2048条样本；critic/target使用PER样本及其对应历史。
PER关闭时不创建优先级树、不引入额外actor采样，直接调用super().update()。

## 保存、计数与限制

`--save-replay`在原contexts.pt中附带优先级、片段槽位、beta和最大优先级；
加载校验PER配置与每条记录归属。沿用现有恢复约定：不恢复仿真、未成熟n-step队列或进行中的采集状态，
缺失位置封口为部分片段，只恢复成熟记录及其历史；不是逐位连续恢复。
普通checkpoint记录PER配置和累计真实critic样本数；不保存回放时不声称恢复了优先级分布。

日志新增 `flashsac/per/*` 的beta、可采片段/位置数、有效batch、采样概率及权重范围、KL均值。
`flashsac/critic_samples`累计真实M，`critic_sample_positions`累计名义2048位置。
`nominal_sample_utd`仍为2*2048/实际recv行数；`samples_per_valid_transition`使用真实样本数。
AMP可能跳过参数更新，network_updates/actor_update_calls均是调用次数。

仅做AST、源码差异和哈希等静态检查；没有运行测试、训练、配置导入、保存恢复或显存测量。
4090容量是否合适、数值稳定性和性能仍需后续运行验证；不能用静态检查证明收敛。
