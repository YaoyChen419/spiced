# 2.2 独立入口与 PPO 平台路径审计

> 当前更新：已接入32步片段PER并将容量设为262144；最新参数、修改边界及未验证项见 [flashsac_per.md](flashsac_per.md)。下文含该阶段的历史记录。

## 范围与当前状态

已建立 `python -m pufferlib.flashsac_train train puffer_drive` 的独立入口。
3.4 用户已选定默认 `--recipe isaaclab`；仍可显式选择 base/mujoco/isaaclab。
当前支持准备配置和 `--describe`，尚不允许正式训练。
后续 2.3 共同 Drive/LSTM、2.5 循环回放、2.6 原生更新完成后再启用训练。
没有先用官方普通 MLP 跑起来，也没有拿旧迁移实现替代官方源码。
本轮没有运行入口、配置解析、面板、仿真或算法测试。

## main 基线中 PPO 的实际路径

1. `pufferl.main()` 选择 train；`load_config()` 合并 default.ini 与 drive.ini，并解析平台命令行。
2. `train()` 根据 rnn_name 设置 uses_memory 和 memory_size，然后调用 load_env()。
3. `load_env()` 经 ocean.env_creator 和 vector.make 创建原有 Drive/Serial/Multiprocessing。
4. `load_policy()` 创建 Drive 策略与 Recurrent 包装；`PuffeRL.__init__()` 分配 PPO 缓冲、优化器与状态。
5. `PuffeRL.evaluate()` 是训练采集：在采集窗口开头清零 LSTM h/c，recv→策略前向→send；统计 mask.sum() 环境步数。
6. `PuffeRL.train()` 完成优势、PPO 更新，并根据平台窗口触发日志、终端刷新、评估和保存。
7. `mean_and_log()` 聚合环境统计，建立 environment/losses/performance 等指标。
8. `print_dashboard()` 显示 PufferLib Rich 面板；Profile 统计耗时，Utilization 监控资源。
9. 正式 SP/HR 评估使用原 Evaluator，与第 5 项中的训练采集不是同一件事。
10. `save_checkpoint()` 与最终 close() 处理保存和资源关闭。

## 分离方式

新增 `pufferlib/training_runtime.py`，从原入口迁出：

- `load_config`、`load_env`：原平台配置和环境工厂。
- `TrainingDashboard.print_dashboard`：原 PufferLib Rich 面板。
- `Profile`、`Utilization`：原耗时与资源监控。
- `abbreviate`、`duration`、`fmt_perf`、`dist_sum`、`dist_mean`：原显示及统计工具。

PPO 同样复用上述模块；其采集、优化、损失、评估、保存和控制方法不变。
原方法名、pufferl 模块公开工具名称仍可访问。
load_config 新增可选 argv/parser/section/train-key 参数；默认调用仍解析原平台完整配置。
FlashSAC 只接收平台预算、采集窗口、记忆、设备等训练键，不把 PPO learning_rate/GAE/clip 等当作自己的参数。

FlashSAC 独立入口不导入 pufferl/PuffeRL，不依赖 PPO C/CUDA 优势核。
当前原 `puffer train` 路径仍指向 PPO，没有修改默认算法或替换原 CLI 分派。

## 终端面板保留规则

| 原面板部分 | FlashSAC 要求 |
|---|---|
| PufferLib 标题、CPU/GPU、DRAM/VRAM | 复用同一显示与监控代码 |
| Env、Params、Steps、SPS、Uptime、Remaining | 保留，接真实平台计数和实际网络规模 |
| Epoch | PPO 保持 Epoch；FlashSAC 使用 Collect，表示采集窗口，不冒充 SAC 更新数 |
| Performance | 保留各区域；采集前向、环境交互、复制和学习要分别计时 |
| Losses | 接官方 FlashSAC 实际输出，不展示伪造的 PPO loss/KL/clip fraction |
| User Stats | 保留 Drive 原始环境指标及聚合口径 |

面板共享代码已抽出；FlashSAC 的实际数据填充和刷新将在训练循环、第三步日志接入中完成。
不能把当前“代码可复用”描述为已经看到正式训练面板。

## 配方与平台配置的关系

- 只从固定版本的原 YAML 和所选官方脚本读取原生配方，不编辑 third_party 源码。
- 使用官方 Hydra/OmegaConf 合成机制与 eval resolver；不运行 shell 脚本或官方仿真。
- 脚本里的 shell 变量 env_name/seed 不执行；参考任务名称保留原环境 YAML 默认值。
- 实验 seed 与 num_env_steps 映射为平台 seed 和总训练预算；官方学习率调度公式不重写。
- num_train_envs、batch、n-step、每交互更新次数等仍为官方参考配方值。
- `native_reference` 明确标记为参考配置，不冒充已映射到 SPiCED 的最终运行配置。
- 参考 UTD 按原配方的 batch×更新次数/环境数计算；实际 recv 到更新次数的映射尚未选择。
- 不提供固定 UTD=4 的隐含默认，不将 CPU/GPU 配方混合。
- 平台 Drive/LSTM、连续 delta_local、reg_mode=None 和最终观测导出在独立配置中明确校验/设置。
- PER 本轮没有接入。

## 只查看配置的命令形式（本轮未执行）

```bash
python -m pufferlib.flashsac_train train puffer_drive \
  --recipe <base或mujoco或isaaclab> \
  --describe
```

上面的尖括号需要替换，不能原样执行。它不是正式训练命令。
不带 --describe 的训练请求会明确停止，防止在共同组件未接好时启动另一套架构。
JAX 类型依赖及已有环境版本差异仍按 2.1 清单待处理；未安装或升级任何包。

## 下一步

2.3 明确并接入共同 Drive/LSTM 的网络输入边界、独立参数及记忆规则。
原生更新、回放与面板刷新在后续步骤接通；正式日志、评估和保存语义在第三步统一完成。
