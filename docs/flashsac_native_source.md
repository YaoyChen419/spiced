# FlashSAC 官方源码固定与配置来源

> 当前更新：已接入32步片段PER并将容量设为262144；最新参数、修改边界及未验证项见 [flashsac_per.md](flashsac_per.md)。下文含该阶段的历史记录。

本文件只记录第二步的 2.1：官方源码来源、依赖、配置和后续适配边界。
尚未接入训练入口、Drive/LSTM 或 PER；不代表仿真接口或训练已经通过运行验证。

## 固定版本与目录

- 仓库：https://github.com/Holiday-Robot/FlashSAC
- 固定提交：`87edc9061150ae9e962dd84e6544e27a1554b3ab`
- 本地原样保存位置：`third_party/flashsac/`
- `UPSTREAM.json` 记录每个官方文件的路径、Git blob SHA 和 SHA-256。
- 文件内容通过 GitHub 插件取得，保持官方内容和原相对目录，包括原换行。
- MIT 许可证、版权声明和 README 一并保存。
- 本轮不改任何官方文件，也不复制旧 flashSAC 分支的实现。
- 这是算法模块及配置参考的子集，不是完整仿真框架。官方 `train.py` 只作交互顺序参考，不能直接作为 SPiCED 入口运行。
- 未引入 IsaacLab/MuJoCo 环境实现、日志后端、仿真依赖安装或上游 uv 锁文件。
- 原始文件内的环境名称、W&B entity/project 等保持原文，只是来源记录，不作为 SPiCED 运行设置。

## 模块职责

| 原始路径（均位于 third_party/flashsac 下） | 职责 | 后续接入边界 |
|---|---|---|
| `flash_rl/agents/flashSAC/agent.py` | 初始化、探索、奖励统计、回放调用、更新调度、保存恢复 | 调用官方实现；固定环境行与异步 agent ID 的映射必须显式处理 |
| `flash_rl/agents/flashSAC/update.py` | critic、actor、温度的原生计算 | 不重写损失、目标、反向传播或更新顺序 |
| `flash_rl/agents/flashSAC/network.py` | actor、双 critic、温度网络 | 共同 Drive/LSTM 的必要输入适配另列差异 |
| `flash_rl/agents/flashSAC/layer.py` | FlashSAC 网络层 | 原样保留 |
| `flash_rl/agents/utils/network.py` | 优化器包装、权重归一化、EMA、调度 | 原样调用；共同组件参数必须纳入对应优化及目标网络 |
| `flash_rl/agents/utils/distribution.py` | 分布函数 | 原样保留 |
| `flash_rl/agents/utils/reward_normalization.py` | 官方奖励归一化 | 不在外层额外裁剪或缩放奖励 |
| `flash_rl/agents/utils/scheduler.py` | 学习率调度 | 使用官方公式；调度总更新数的映射需记录 |
| `flash_rl/agents/utils/metric.py`, `tree.py` | 算法指标及树结构工具 | 保留调用依赖，不替代 SPiCED 环境指标 |
| `flash_rl/buffers/torch_buffer.py` | Torch 均匀经验回放 | LSTM 上下文另行适配，不能宣称原 buffer 已支持循环回放 |
| `flash_rl/buffers/base_buffer.py`, `numpy_buffer.py`, `utils.py` | buffer 基类、类型和包内依赖 | 原样保存 |
| `flash_rl/agents/__init__.py`, `base_agent.py`, `random_agent.py` | agent 工厂、基类及工厂依赖 | 原样保存，不引入第二个训练框架 |
| `flash_rl/types.py` | NumPy/JAX/Torch 类型别名 | 见依赖差异，尚未作兼容改动 |
| `configs/flashSAC_base.yaml`, `configs/agent/flashSAC.yaml` | 基础训练配置和算法配置 | 原样保存，不直接覆盖 SPiCED 配置 |
| `scripts/run_mujoco.sh`, `scripts/run_isaaclab.sh` | 官方不同仿真配方的覆盖项 | 作为来源，不执行或混合覆盖项 |
| `configs/env/mujoco.yaml`, `configs/env/isaaclab.yaml` | 官方环境配置参考 | 不将这些仿真任务接到 SPiCED |
| `train.py` | 官方采集、更新、评估的调用顺序参考 | 后续用 SPiCED 独立入口桥接 |

## 原生配置：必须区分三个来源

下表逐项取自固定提交，未为 SPiCED 合成一套新配置。

| 参数 | 基础 YAML 组合 | 官方 MuJoCo 脚本覆盖后 | 官方 IsaacLab 脚本覆盖后 |
|---|---:|---:|---:|
| `num_train_envs` | 1 | 1 | 1024 |
| `num_env_steps` | 1,000,000 | 1,000,000 | 50,000,896 |
| `buffer_max_length` | 1,000,000 | 1,000,000 | 10,000,000 |
| `buffer_min_length` | 10,000 | 10,000 | 100,000 |
| `buffer_device_type` | cuda | cpu | cuda |
| `sample_batch_size` | 2048 | 512 | 2048 |
| `updates_per_interaction_step` | 1 | 1 | 2 |
| `actor_update_period` | 2 | 2 | 2 |
| `gamma` | 0.99 | 0.99 | 0.99 |
| `n_step` | 1 | 1 | 3 |
| `use_amp` | true | false | true |
| `use_compile` | true | true | true |
| 名义 critic 样本 UTD（含 batch size） | 2048 | 512 | 4 |

公式：`sample_batch_size × updates_per_interaction_step / num_train_envs`。
actor 每两次更新调用执行一次，长期名义样本 UTD 约为 critic 的一半。
这些比例不计预热、AMP 跳步或平台无效经验；实际统计必须另记。

SPiCED 是 CPU 仿真、多 worker 并行、GPU 学习，不能仅因学习器在 GPU 就称其为官方 GPU 仿真任务。
官方没有 SPiCED 专用配方。必须明确选择和映射，不能把各来源拼成配置后称为原生默认。

特别说明：旧命令的 buffer 1,000,000 / warmup 10,000 / n_step 1 / UTD 4 是不同来源的组合，
不等于完整的官方 IsaacLab 配方。本轮没有继承或启动这套组合。

在现有 8 环境、每环境 1024 个槽位、每批返回 4 环境时，一次 recv 对应 4096 个槽位：

- 若简单照搬“每次 recv 更新 2 次、batch 2048”，名义 UTD 是 1。
- 若要求名义 UTD 4，则需要每完整 recv 更新 8 次；这是明确的交互单位映射，不能隐去。
- actor/critic 更新比例、batch 大小和总更新次数不可被 PPO epoch 或采集窗口替代。
- `n_step=3` 需要按同一 agent 的时间顺序构造，不能跨异步批次按行号拼接。

**当前配方状态：未选择，未生成运行覆盖配置。**选择和映射需在训练入口实现前明确。

## 官方算法共同参数

来源：`configs/agent/flashSAC.yaml`；优化器见 `agent.py`。

| 项目 | 原生值 |
|---|---|
| 优化器 | Adam，CUDA 可用时 fused；未显式覆盖的参数使用 PyTorch 默认值 |
| 学习率 init / peak / end | 3e-4 / 3e-4 / 1.5e-4 |
| 调度 | 官方 warmup + cosine；warmup 步数为 int(1e-6 × 总交互数 × 每次交互更新数) |
| decay 步数 | int(1.0 × 总交互数 × 每次交互更新数) |
| actor blocks / hidden | 2 / 128 |
| critic blocks / hidden | 2 / 256 |
| 分布 bins / support | 101 / [-5, 5] |
| target tau | 0.01 |
| 初始温度 | 0.01 |
| target sigma / target entropy | 0.15 / null（交由官方代码解析） |
| actor BC 系数 | 0.0 |
| 探索 zeta mu / max | 2.0 / 16 |
| 奖励归一化 / normalized G max | true / 5.0 |
| asymmetric observation | false |
| compile mode | auto，由官方代码按版本解析 |
| 恢复 optimizer / reward normalizer | true / true |

128/256 是官方网络内部宽度，不是共同 Drive/LSTM 的宽度。
共同组件的接入范围、独立参数和记忆规则在 2.3 单独列出，不在此更改网络。
PER 不是上述官方均匀回放的一部分，本轮没有加入。

## 依赖记录（元数据读取，不是运行兼容性验证）

固定提交的 `pyproject.toml` 声明 Python >=3.10,<3.12，Gymnasium >=1.1.1；
Python 3.11 对应的上游 Torch 固定为 2.9.1。
这里保存 pyproject 仅作来源，不运行 uv sync、pip install 或替换现有环境。

现有 WSL 环境 `/home/cyy/projects/PufferDrive/.venv/bin/python` 的元数据：

| 项目 | 已有值 |
|---|---|
| Python | 3.11.15 |
| Torch | 2.13.0 |
| NumPy | 1.26.4 |
| Gymnasium | 0.29.1 |
| hydra-core | 1.3.2 |
| OmegaConf | 2.3.1 |
| JAX | 未安装 |

实际问题：官方 `flash_rl/types.py` 顶层导入 `jax.numpy`；原样导入 agent 会经过该文件。
即使不用 JAX 仿真，也存在此导入依赖。本轮不安装 JAX、不修改官方类型文件，
后续需要单列必要的类型兼容适配或其他明确选择，不能伪称当前可直接运行。
Torch/Gymnasium 与上游声明的差异也尚未做运行兼容性验证。
AutoDL 的实际环境需另行核对，不能用这份 WSL 元数据代替。

## 本轮完成边界

- 完成：原始源码固定、版权保留、来源指纹、依赖与配置清单。
- 仅做：内容哈希核对和静态依赖检查；没有运行算法或仿真测试。
- 未做：环境安装、入口连接、网络适配、循环回放、PER、日志评估保存接入。
- 下一步：2.2 前明确配方及交互单位映射、JAX 类型依赖的处理；不擅自混用原生参数。
