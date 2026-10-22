# 3.4：最终静态审查与参数清单

> 当前更新：已接入32步片段PER并将容量设为262144；最新参数、修改边界及未验证项见 [flashsac_per.md](flashsac_per.md)。下文含该阶段的历史记录。

## 交付状态

工作树 `/home/cyy/projects/spiced-flashSAC-manual`，分支 `flashSAC-manual`。
基线 HEAD 为 `c8ea358305e76615018d7adf1f82a886450f09c5`；改动尚未提交或推送。
原先 `flashSAC` 分支不在本轮修改范围。
固定算法来源为 Holiday-Robot/FlashSAC@`87edc9061150ae9e962dd84e6544e27a1554b3ab`。

最终选择：**用户确认默认 IsaacLab 官方配方**，仍可显式 `--recipe` 切换。
这里的 IsaacLab 仅指算法超参数来源，不会启动 IsaacLab 或替换 SPiCED 仿真。

当前是源码接入和静态审查完成，**不是运行验证完成，也不能宣称已经可正式训练**。

## 默认算法参数：按官方 IsaacLab 脚本

| 参数 | 当前值 | 来源/含义 |
| --- | --- | --- |
| sample_batch_size | 2048 | 原生每次学习采样量，不等于平台 collection batch |
| updates_per_interaction_step | 2 | 用户同意映射为每次向量 recv 的更新额度 |
| n_step / gamma | 3 / 0.99 | 原生 n-step 聚合与 TD 目标，未换成 PPO GAE |
| buffer_max_length / min_length | 262144 / 100000 | 容量按用户批准覆盖；预热保留官方值，按有效成熟记录判定 |
| buffer_device_type | cuda | 原生 GPU 回放；没有自动 CPU 回退 |
| normalize_reward / normalized_G_max | True / 5 | 原生归一化公式与统计 |
| learning_rate_init / peak / end | 3e-4 / 3e-4 / 1.5e-4 | 原生 Adam 与调度函数 |
| learning_rate_warmup_rate / decay_rate | 1e-6 / 1.0 | 步数用原公式按实际 recv 数映射 |
| actor_hidden_dim / num_blocks | 128 / 2 | 原生 head；前接共同的 Drive＋LSTM |
| actor_update_period / bc_alpha | 2 / 0 | 原生延迟与 BC 系数；不加平台 PPO anchor |
| actor_noise_zeta_mu / max | 2 / 16 | 原生探索重复规则，计数按 recv 推进 |
| critic_hidden_dim / num_blocks | 256 / 2 | 原生融合双 Q head；每 Q 前接独立的共同组件 |
| critic_num_bins / min_v / max_v | 101 / -5 / 5 | 原生分类 critic |
| critic_target_update_tau | 0.01 | 原生 EMA，包括接入后的目标 Drive/LSTM 参数 |
| temp_initial_value / target_sigma | 0.01 / 0.15 | 原生温度；target_entropy 按原公式用 3 维动作计算 |
| use_amp / use_compile | True / True | 沿用官方；运行兼容性未测 |
| compile_mode | auto | 沿用官方解析：Torch≥2.9 为 max-autotune，否则 reduce-overhead |
| load_optimizer / load_reward_normalizer | True / True | 原生加载规则 |
| PER | 默认开启 | 32步片段，alpha=0.4、beta0=0.4；critic加权，actor/温度独立均匀采样；详见flashsac_per.md |

原生 actor/temperature 调度器只在各自实际更新调用时 step；没有自行按延迟频率补乘步数。
end 是官方调度参数，不能据此断言三个优化器都在同一环境步抵达相同终值。

## 平台参数与必要适配

| 项目 | 当前配置/边界 |
| --- | --- |
| 平台采集 | 默认 8 env、8 workers、每 recv 4 env；每个 Drive 配置 num_agents=1024 |
| 平台 collection batch | 524288，仅控制原采集/记忆窗口，不覆盖原生学习 batch 2048 |
| Drive/LSTM | 原 Drive 编码流 input_size=64、输出256；原 Recurrent/LSTMWrapper 输入/隐藏均256 |
| 训练记忆 | rollout_horizon=32 的原训练片段规则；采集仍按原整窗清零，不因 done 清零 |
| 实验 seed / budget | 平台 seed=42、20,000,000,000 agent_steps，覆盖官方环境专用种子/预算 |
| 动作 | continuous delta_local；Box 的维数修正为 C 实际读取的3，动力学和缩放不变 |
| 原 PPO 正则 | reg_mode=None，不混入 PPO anchor 目标 |
| final observation | 重置前只读状态导出到独立数组；当前要求 partner 观测噪声为0 |
| 参数独立 | actor、两路 Q 各有同结构 Drive/LSTM，用户已允许独立参数；不宣称与 PPO 同参数量 |
| 评估 | 原 self-play/human-replay/WOSAC 任务及指标；FlashSAC 原生确定性动作，PPO 原路径仍采样 |
| 评估/保存间隔 | 当前均500个采集窗口，非500次 SAC 更新，也非500个 agent_steps |
| WOSAC | 默认关闭；打开时从当前 checkpoint 在子进程调用原公式 |
| 回放落盘/恢复 | 默认不落盘；--save-replay / --restore-replay 显式控制，原始历史随索引保存 |

名义采样 UTD = `每 recv 更新额度 × 学习 batch / 实际 agents_per_batch`。
若实际宽度为 4×1024=4096，当前为 `2×2048/4096=1`。
官方 IsaacLab 原任务宽度1024时为4。**本接入没有把每 recv 的更新次数从2改成8来凑 UTD4。**
实际宽度以构造后的 vecenv 为准；按有效经验计的累计比值另记，不与名义 UTD 混淆。

## 实际原生复用与改动范围

- 学习直接调用官方 FlashSACAgent.update/_update_networks；loss、TD、温度、Adam、AMP、归一化和 EMA 未重写。
- 原31个固定来源文件逐项 SHA256 一致。
- 唯一算法类接口副本为 flashsac_native_critic：接受每 Q 独立特征的输入拼接；constructor 和后续计算与官方一致。
- 原 Drive 与 LSTMWrapper 文件未修改；actor/critic 路径实际使用它们，不缓存旧 latent 代替重算。
- 终端与 W&B 共用平台 logger 与实际 info 汇总；不伪造 PPO loss、eval 指标或 anchor 值。
- checkpoint 复用官方 save/load，外层只管理平台元数据、原始回放历史、发布目录和恢复边界。
- 修复原评估器的关闭渲染空索引、预跑缺 mode、WOSAC 首批/末批合并位置；指标公式不变。
  跨分支比较须统一评估器修正版本和动作评估协议，不能称为所有细节均已完全公平。

另经 GitHub 核对，当前 drive.ini 与 ppo-continue 的配置 blob 完全一致（bfe422a6027cc1282ade76d4401201f6d2ab97ed），该分支的 continuous delta_local Box 也是3维。这只证明配置及该动作接口对齐，不等于已证明所有跨分支代码和评估协议相同。

## 尚未解决的运行边界

本轮仅读取 WSL 现有 Python 环境的安装元数据：Torch2.13.0、NumPy1.26.4、
Gymnasium0.29.1、Hydra1.3.2、OmegaConf2.3.1、**JAX未安装**。
官方 types.py 直接导入 jax.numpy，因此当前 WSL 环境存在明确导入阻塞。
官方 pyproject 对 Python3.11 声明 Torch2.9.1、Gymnasium≥1.1.1；这些版本差异尚未验证。
没有执行 pip/uv 安装或改项目环境；也没有检查 AutoDL 当前环境，不能把 WSL 元数据当作 AutoDL 事实。

容量边界：默认观测1125维，1000万条当前观测的 float32 元素量本身为450亿字节，约41.9 GiB。
这不含下一观测、保留的原始历史、对象元数据、模型、优化器或训练激活；记录还可能保留整批底层 storage。
回放逐渐填满时占用会增长，不能用开始时未 OOM 证明可支撑全预算。
保留官方容量/设备，不擅自缩小 batch、容量或换存储设备；运行前必须据硬件确认可承载方案。

源码检查不能证明 CUDA/compile、实际梯度、子进程、日志联网、保存恢复或学习收敛正确。
恢复学习会重启仿真，清零采集记忆和旧场景 G_r；没有实体/C rand/worker 状态的无缝恢复。

## 静态核对后的命令模板（尚未运行验证）

独立入口必须是下列 module；旧 puffer train 路径、旧 flashSAC 分支和旧参数模板不能替代它。

```bash
cd ~/projects/spiced-flashSAC-manual
python -m pufferlib.flashsac_train train puffer_drive \
  --recipe isaaclab \
  --wandb \
  --wandb-project "spiced_self_play" \
  --wandb-group "flashSAC-manual" \
  --tag "flashSAC_manual_isaaclab_seed42" \
  --rnn-name Recurrent \
  --train.seed 42 \
  --env.render-mode 1 \
  --eval.render-self-play-eval False \
  --eval.render-human-replay-eval False
```

原生 batch/n-step/AMP 等由已选配方载入；回放容量明确覆盖为262144，PER为单独扩展。
需要回放落盘时追加 `--save-replay`，不是 `--save-replay True`。
学习恢复追加 `--load-model-path <本版model文件> --load-mode learning`，
若已保存回放且要恢复，再追加 `--restore-replay`。
actor warm start 用 `--load-mode policy`；独立评估将 train 改成 eval，并仅指定 load-model-path。

本轮未提交推送，因此没有与这份工作树对应的 AutoDL git 拉取指令。
上述是源码参数核对模板，**不是让当前缺依赖/容量未确认的环境直接开始20B训练的指令**。

## 完成的检查

18个相关 Python 文件的 AST；31个来源文件的 SHA256；
PPO 原方法与公共 logger 方法的源代码比较；Drive/LSTM 文件与基线一致；
原指标公式比较；保存加载调用链；命令选项与源码声明/ini允许项的静态匹配；git diff --check。

没有调用训练 CLI/配置 resolver，没有构造模型、回放或仿真，没有联网 W&B，没有保存加载试验，
没有运行测试、训练或评估，没有提交推送。

来源：[官方 IsaacLab 脚本](https://github.com/Holiday-Robot/FlashSAC/blob/87edc9061150ae9e962dd84e6544e27a1554b3ab/scripts/run_isaaclab.sh)、
[原生配置](https://github.com/Holiday-Robot/FlashSAC/blob/87edc9061150ae9e962dd84e6544e27a1554b3ab/configs/agent/flashSAC.yaml)、
[依赖声明](https://github.com/Holiday-Robot/FlashSAC/blob/87edc9061150ae9e962dd84e6544e27a1554b3ab/pyproject.toml)。
