# 第二阶段结构契约：2A

状态：本文件保留 2A 的结构约定；当前实现与审查状态见 [第二阶段统一报告](phase2-report.md)。2A 起点：`fastdsac` 分支 `bda8d575`。本步只阅读源码、计算层维度/参数量和编写契约；没有修改实现、导入项目模块、实例化网络、运行测试、编译或训练。

第二阶段接入 SPiCED 原生 Drive 编码器，不加入 LSTM。`ftlstm-sharedQ@0a9ffcefee3ee0f2893967b96ad323356e5ca3ec` 仅用于参考连接方式，不作为移植基底。原生 FastDSAC 来源及第一阶段状态继续以 [来源锁](sources.json) 和 [第一阶段报告](phase1-report.md) 为准。

## 1. 固定边界

- 原生 `native_mlp` 变体保留；新增 `drive` 变体，不能把组件扩展后的网络称为完整原生网络。
- 不调 FastDSAC 的 actor_hidden_dim、critic_hidden_dim、学习率、gamma/tau、std、alpha、Q 范围、更新频率、AMP/compile 或回放/训练预算等参数。现有值和后续用户显式值都不得被适配器改写。
- 用户已确认的表示变化：Drive 替换 Actor 原生 MLP 主干；Q1/Q2 共享 Drive 编码器；Actor 与 Q 不共享编码器；Q 后续网络独立。
- 用户已确认的归一化变化：Drive 使用环境已缩放观测及内部 LayerNorm，关闭额外的运行观测归一化；原生 MLP 的设置不变。
- 不引入 FastTD3 的 Tanh Actor、C51、SimNorm、参数宽度、目标 Actor、探索噪声或经验回放配置。
- 第二阶段继续只做静态审查。第一阶段 1F 的运行验收未执行，不能用本阶段的静态完成状态替代。

## 2. 维度与参数的来源

用 O 表示环境观测宽度，A 表示动作宽度，Ha/Hq 分别表示 FastDSAC 的 actor_hidden_dim/critic_hidden_dim，I/Eq 分别表示 SPiCED policy.input_size/policy.hidden_size。

| 符号 | 来源 | 当前基础值 |
|---|---|---|
| O | 运行时环境空间及 C 特征布局 | 默认 C 常量下 1125，不硬编码 |
| A | 环境 continuous delta_local 空间 | 3 |
| Ha | FastDSAC 原生 actor_hidden_dim | 512 |
| Hq | FastDSAC 原生 critic_hidden_dim | 1024 |
| I | SPiCED 原生 policy.input_size | 64 |
| Eq | SPiCED 原生 policy.hidden_size | 256 |
| Ea | 原生 Actor 输出分支要求的输入宽度，派生为 Ha//2 | 256 |

Ha、Hq 是保留的原生算法参数；I、Eq 是已有平台组件参数。Ea 是接口派生维度，不新增待调超参数，也不倒过来修改 Ha。若用户以后调整 Ha，Actor 编码器最终投影输出随之变为 Ha//2；若调整 Hq，Q 隐藏层按原公式变化，Eq 不随之偷偷改变。Actor/Q 编码器输出宽度可以不同，生效配置要分别记录。

Ha 在 Drive 变体中仍决定原生输出分支的输入和中间宽度，但原先 O→Ha→Ha//2 的 Actor 主干已被替换；不能把“Ha 配置值未改”解释成网络整体容量未改。

## 3. Actor 的逐层结构

```text
原生：obs[O] → Linear(O,Ha) → GELU → Linear(Ha,Ha//2) → GELU
                                              ├→ fc_mu  → mu
                                              └→ fc_log → log_std

Drive：obs[O] → Actor 独立 DriveEncoder(I, output=Ha//2)
                                              ├→ 原生 fc_mu
                                              └→ 原生 fc_log
```

两个输出分支都保持原生形式：

`Linear(Ha//2,Ha//4) → GELU → Linear(Ha//4,A)`。

当前即 `256→128→3`，两个分支参数独立。不再经过原 Actor 的 1125→512→256 主干；不新增 256→512→256 桥接或 raw-state 残差。保留均值裁剪、log_std 裁剪再 exp、原生 Gaussian 分布、采集/目标动作变换和 log-prob。

Actor 主干替换不等于删除输出分支内部的原生隐藏层；保留它们是为了沿用 FastDSAC 自己的输出参数化，而不是照搬 FastTD3 的单层动作头。

## 4. Critic 与目标网络

```text
obs[O] → Q 共享 DriveEncoder(I, output=Eq) → feature[Eq]
                                               ├→ concat(action[A]) → GaussianQNetwork #1
                                               └→ concat(action[A]) → GaussianQNetwork #2
```

每个 GaussianQNetwork 都保留原生结构：

```text
Linear(Eq+A,Hq) → GELU → Linear(Hq,Hq//2) → GELU
  ├→ Linear(Hq//2,Hq//4) → GELU → Linear(Hq//4,1) → 原生 mu clamp
  └→ Linear(Hq//2,Hq//4) → GELU → Linear(Hq//4,1) → 原生 softplus std
```

当前 Q 输入为 259，后续宽度为 1024→512，均值/std 分支为 512→256→1。Q1/Q2 只共享观测编码器，后续所有 Q 网络参数独立；因此整个双 Q 不再具有第一阶段的全网络独立性，这是已确认的组件架构变化。

动作不进入 DriveEncoder，只在 Q 网络入口拼接。一次双 Q forward 先编码一次，再供两个 Q 使用；Actor 更新阶段使用当前 Q 参数重新 forward，不复用 Q optimizer 更新前缓存的编码结果。

目标 Critic 拥有一套独立目标编码器和两个目标 Q；初始化内容对应在线 Critic，所有参数按原生 tau 和更新时序进行 Polyak 更新，不与在线 Critic 共享可变参数。FastDSAC 不增加目标 Actor；原生 actor_detach 仍与在线 Actor 共享参数数据，不能当作延迟目标策略。

## 5. Drive 组件语义和初始化

编码器唯一依据是本分支的 SPiCED main `pufferlib/ocean/torch.py::Drive`：

- ego、partner、road 字段按原始顺序切片；维度来自环境元数据。
- road 最后一维保持原始整数类别并做 7 类 one-hot；不对类别字段运行标准化。
- ego/road/partner 各支保留 `Linear→LayerNorm→Linear`，对象支按原生方式 max pooling。
- 拼接顺序固定为 ego、road、partner；保留 `GELU→Linear→ReLU` 的最终投影。
- 保留原生 padding 处理，不额外增加 mask、额外输入或残差分支。
- Linear 使用原生 layer_init：orthogonal gain=sqrt(2)、bias=0；LayerNorm 的默认 weight=1、bias=0 保留。

本阶段没有 LSTM，不应用参考分支 drive_memory 中为对齐 LSTMWrapper 而执行的 gain=1 再初始化。第三阶段再核对这个差异。

FastDSAC 输出分支和 Q 网络的构造/初始化规则保持原生；Actor 最后层的 uniform(-0.001,0.001)、均值 bias=0、log_std bias=原生 log_std_init 不变。不将 Drive 的初始化规则批量应用到算法输出头。

2B 拟将编码部分提取为可复用基类，供原 PPO Drive 继承。必须保留旧的 ego_encoder/road_encoder/partner_encoder/shared_embedding 扁平 state_dict 键、参数构造顺序和 PPO actor/value 输出层，避免仅因组件整理破坏已有 PPO 检查点。不得在 PPO 中额外嵌套一层 encoder 前缀或重复注册同一组件。

## 6. 归一化和优化归属

`native_mlp` 继续使用原设置。`drive` 变体要求配置显式设置 `obs_normalization=False`；不修改 BaseArgs 默认值，也不把用户的 True 静默覆盖成 False。配置冲突应报错。这里是已确认的组件输入要求，不是对原生 normalizer 数学实现做修正。

编码器前不加 running normalization，编码器后也不新增 running normalization。原生 LayerNorm 正常保留。Replay 继续存原始环境观测；不能预存编码特征，否则编码器更新后回放会使用过期表示。

| 参数组 | 所属 optimizer / 更新 |
|---|---|
| Actor DriveEncoder + fc_mu + fc_log | 原生 actor_optimizer；lr、weight_decay 和更新频率不改 |
| Q 共享 DriveEncoder + Q1 + Q2 | 原生 q_optimizer；编码器只注册和优化一次，接收两个 Q 损失的梯度 |
| log_alpha | 原生 alpha_optimizer，不归编码器所有 |
| target 编码器 + target Q1/Q2 | 不进入 optimizer，按原生 Polyak 更新 |
| actor_detach | 继续原生参数共享方式，不能另建一套独立学习参数 |

Actor 更新需要保留动作经过 Q 的梯度。Q 路径可能产生梯度，但该步不执行 q_optimizer；不擅自 detach Q 输出/动作，也不为“隔离编码器”改变原生策略梯度。学习目标、损失、Q std EMA、温度和调度顺序保持原生。

## 7. 静态参数量

按默认 O=1125、A=3、I=64、Ea=Eq=256、Ha=512、Hq=1024，使用 `Linear=in×out+out`、`LayerNorm=2×width` 计算：

| 部分 | native_mlp | drive |
|---|---:|---:|
| 一个 DriveEncoder | 不适用 | 64,512 |
| Actor | 774,406 | 131,078 |
| 在线双 Q，含其编码器 | 3,888,132 | 2,172,932 |
| Actor + 在线双 Q | 4,662,538 | 2,304,010 |

此表不计目标 Critic、alpha、buffer 或 optimizer 状态；actor_detach 的共享参数不重复计数。目标 Critic 的参数量分别与对应在线 Critic 相同。数字来自层规格算术，没有实例化模型；实现后还需静态核对参数注册路径。

网络参数量会降低，这是主干替换与 Q 编码共享的直接结果；没有通过修改 Ha/Hq 压缩原生算法参数。Benchmark 必须报告这个容量差异，不能单凭训练结果归因于算法本身。

## 8. 后续步骤和停止点

- 2B：整理原生编码器，保留 PPO 接口、权重键和初始化。
- 2C：接入上述 Actor，核对 forward/get_actions、输出分支及 actor_detach 共享。
- 2D：接入上述共享 Q 编码器及目标网络，核对梯度/optimizer/Polyak。
- 2E：显式区分 native_mlp/drive；补齐架构、两个编码器规格及归一化契约的序列化和校验，接通训练/评估重建。
- 2F：统一静态审查，并编写第二阶段统一报告。运行验证仍需另行授权。

本步只交付这份结构契约，不宣称以上网络已实现，不新增分步审查报告；停止在 2A，等待进入 2B 的指示。
