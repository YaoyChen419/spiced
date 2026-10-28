# FlashSAC 接入：当前入口与基线

本轮完成方案第1、2步：固定 `flashSAC-manual@bcaffcd0` 基线，统一启动入口与参数来源。
没有调整网络结构、损失、优化器、更新顺序、PER规则、终止/超时、记忆或评估语义。
只做静态审查，没有运行测试、编译、仿真或训练。

## 当前使用入口

```bash
python -m pufferlib.pufferl train puffer_drive --agent flashsac --describe
python -m pufferlib.pufferl train puffer_drive --agent flashsac
python -m pufferlib.pufferl eval puffer_drive --agent flashsac --load-model-path /path/to/model.pt
```

`--describe` 只解析配置，不构造环境或模型；仍需要原有 Hydra/OmegaConf 等配置依赖。
省略 `--agent` 或指定 `--agent ppo` 仍进入原 PPO 路径。
原 `python -m pufferlib.flashsac_train {train,eval} puffer_drive ...` 入口和旧CLI参数继续有效，
两种入口调用同一个解析器与训练/评估实现，没有第二套学习循环。

日常参数统一放在 `pufferlib/config/ocean/drive.ini`，优先级和用法见 [configuration.md](configuration.md)。
官方固定版本的 YAML/脚本保留为配方来源，未复制或改写算法默认公式。

## 冻结的事实

| 项目 | 本轮保留的实际默认值/行为 |
|---|---|
| 官方来源 | Holiday-Robot/FlashSAC@87edc9061150ae9e962dd84e6544e27a1554b3ab，31个文件哈希一致 |
| 默认架构 | native，原始观测进入原生Actor/双Q；Drive/LSTM不启用 |
| 官方配方 | isaaclab，warmup100000、batch2048、3-step、每recv更新2次 |
| 项目覆盖 | 容量262144个成熟transition、compile_mode=default |
| 平台 | seed42、200亿agentstep、continuous delta_local三维动作 |
| PER默认 | native关闭且长度1；drive-lstm开启且长度32，保留原有随架构选择的规则 |
| 可选循环路径 | 原组件Drive/LSTM；Actor一套、Q1/Q2各一套、target独立；没有改为共享Q骨干 |
| 记忆 | 采集窗口清零，done不清零；训练按32步片段重建原始历史 |
| 奖励 | 单步clip[-1,1]，再执行原生3-step与奖励归一化 |
| 超时 | 真实最终观测和原场景历史，未改为PPO近似 |
| 指标横轴 | recv mask.sum()，含初始化recv；保留原有平台字段与算法专属字段 |
| 检查点 | format_version=1，原生状态sidecar与可选回放；恢复会重启仿真，不是无缝续跑 |

部署文档中的容量131072、batch4096、PER开启是另一套**显式覆盖**，不是本轮默认值。
本轮没有替用户在这两套配置之间重新选择，也没有套用FastDSAC的参数。
机器可读基线、原始源码哈希和待办在 [baseline.json](baseline.json)。

## 后续阶段边界

- 第3步：环境/公共语义与统一评估协议；当前超时和评估特殊行为均保留。
- 第4步：组件路径完善和双Q骨干共享方案；需按审核后的架构执行。
- 第5步：公共搜索、受控实验、profile、导出、下载及远程完整恢复等套件。
- 第6步：原生数值对照、组件与边界检查、最小运行验收。

当前统一入口仅承接train/eval；FlashSAC的其他模式明确拒绝，不转入PPO执行。
W&B/Neptune在线接收、最终模型artifact是否完整可恢复等限制没有在本轮解决。

## 文件职责

```text
pufferlib/
├── pufferl.py                    # 公共算法选择入口
├── training_runtime.py           # 共用配置、环境加载、终端与计时
├── training_logging.py           # 共用日志器
├── config/ocean/drive.ini        # 原平台区 + FlashSAC三个专属区
├── flashsac_train.py             # 统一参数解析和原生配方构造；兼容旧入口
├── flashsac_loop.py              # 原有采集/学习调度
├── flashsac_native*.py           # 原生网络与回放适配
├── flashsac_models.py            # 可选Drive/LSTM网络接线
├── flashsac_learning.py          # 可选循环学习接线
├── flashsac_collection.py        # 采集与原生探索/归一化接线
├── flashsac_replay.py            # 循环历史与原生3-step回放
├── flashsac_per*.py              # PER扩展
└── flashsac_{checkpoint,evaluation,logging,wosac}.py
third_party/flashsac/             # 固定官方源码与配方，保持原样
docs/flashsac/                   # 本轮起的当前操作说明、基线、审查证据
```

现有`docs/flashsac_*.md`保留历史原文，以各自提交/日期为准。
其中旧native_baseline关于“native必须关闭PER”的说法已被后续可选PER实现取代；
旧final_review中的容量/默认路径和依赖验收结论不能替代当前配置或新的运行验收。
涉及当前入口与参数时以本目录为准，历史记录不冒充最新生效配置。

静态检查证据见 [source-review.json](source-review.json)。源码一致性不等于运行或学习效果已验收。
