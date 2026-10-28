# FlashSAC 接入：当前入口与基线

已完成方案第1、2步及第4步：固定 `flashSAC-manual@bcaffcd0` 基线，统一启动入口与参数来源，
并接通共享双Q前端。第3步尚未执行。
第4步调整组件架构，没有改原生损失、优化器、更新顺序、PER规则、终止/超时、记忆或评估语义。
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

## 第1、2步冻结的历史基线

| 项目 | 第1、2步基线值/行为（不是第4步的新架构选择） |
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

部署文档中的容量131072、batch4096、PER开启是另一套**显式覆盖**，没有替换容量262144和batch2048。
没有套用FastDSAC的算法参数。第4步启用循环组件后PER的默认变化见下文。
机器可读基线、原始源码哈希和待办在 [baseline.json](baseline.json)。

## 第4步组件接线（已完成静态审查）

当前INI默认`network=drive-lstm-shared-q`：Actor使用独立Drive/LSTM，在线双Q共用一套Drive/LSTM，
target双Q共用另一套独立Drive/LSTM。共享分支直接调用官方FlashSACDoubleCritic，
每次Critic前向只提取一次前端特征，Q1/Q2仍保持独立的原生ensemble参数。
旧`drive-lstm`继续表示每Q独立前端，`native`继续表示原生裸观测路径；
检查点沿用原network标识校验，跨结构加载明确拒绝，不做权重平均或猜测迁移。

Actor按用户确认保留完整官方网络：Drive/LSTM → Embedder → 2个Block → UnitRMSNorm → 原生高斯输出头。
Drive对象编码宽度64、输出256，LSTM输入/记忆宽度256；Actor原生隐藏宽度128、Critic256、
分布101bins、取值范围由原配方normalized_G_max派生（默认±5），均未套用FastDSAC的调整。
三套前端分别属于Actor、online Critic和target Critic，无跨网络参数/状态共享。
单次Critic前向由原来的两个前端调用减为一个；不缓存已计算特征，不跨更新复用计算图。

INI的PER enabled/length仍为None，按已有循环规则自动生效为True/32；alpha=beta0=0.4不变。
默认项目配置因此使用循环PER；`--network native`仍恢复原生裸观测架构和PER默认False/1，
`--per False`可显式关闭循环PER。容量262144、batch2048、warmup100000、n_step3、每recv更新2次不变。
本轮复用了原有记忆边界与32步历史重建，没有执行第3步的终止/评估语义调整。
同一回放样本的current/next上下文只拼接一次，Actor/online/target复用只读上下文；
各自前向仍生成独立h/c与计算图，未缓存旧特征或跨优化器步骤复用梯度图。
静态证据见 [components-review.json](components-review.json)；运行验收仍留第6步，不宣称已通过运行或学习效果验收。

## 后续阶段边界

- 第3步：环境/公共语义与统一评估协议；当前超时和评估特殊行为均保留。
- 第4步已完成：共享双Q前端，Actor保留完整原生网络；运行验证留第6步。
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
