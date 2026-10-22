# 2.3 共同 Drive / LSTM 的网络输入适配

> 当前更新：已接入32步片段PER并将容量设为262144；最新参数、修改边界及未验证项见 [flashsac_per.md](flashsac_per.md)。下文含该阶段的历史记录。

## 当前边界

本轮接通入口的 create_models() 到实际网络工厂，新增共同组件与原生网络的组合。
没有开始训练；采集状态管理、循环回放、官方更新调用将在 2.4—2.6 接通。
没有运行测试、模型构造、前向或梯度检查，不能据此声称已验证训练正确。
默认参数仍留待最终确定，本轮没有选择配方或修改配置值。

## 实际模型路径

```text
actor: raw observation -> original Drive encoder -> original LSTMWrapper -> official FlashSACActor
Q1:    raw observation -> independent original Drive/LSTM -> Q1 of native fused critic
Q2:    raw observation -> independent original Drive/LSTM -> Q2 of native fused critic
action: ------------------------------------------------> concat after each Q's recurrent features
target Q1/Q2: same component structure, independent modules, initialized from online critic state_dict
temperature: official FlashSACTemperature
```

不存在 raw observation 直达算法网络的额外旁路。
actor、Q1、Q2 以及 target 的共同组件分别构造，不共用训练参数。
目标参数初始化覆盖整个 critic，包括 Drive/LSTM；后续优化器和 EMA 必须覆盖相应完整网络。
本轮没有编写这些优化/EMA 规则，它们仍由后续官方更新包装接入。

## 平台组件如何复用

- 直接继承 `pufferlib.ocean.torch.Drive`，不复制或改写 encode_observations()。
- ego/partner/road 编码、道路类别 one-hot、max pooling、共享 embedding 等全部走原函数。
- 使用原 `pufferlib.ocean.torch.Recurrent`，即 `pufferlib.models.LSTMWrapper`。
- 训练使用原 LSTM 序列前向，采集使用原 LSTMCell 前向及其共享权重；没有另写循环单元。
- 先执行原 Drive 和 LSTMWrapper 初始化，再删除不参与 FlashSAC 的 PPO actor/value 输出层。
- decode_actions() 仅把 LSTM 隐特征返回给算法头；附带零向量只满足原 wrapper 的 values.reshape 协议，不参与 loss。
- 所有宽度读取 platform policy/rnn config 与显式选择后的 native config，没有新增隐藏默认值。
- 官方 actor 与 critic 网络保留在共同组件之后，官方 128/256 内部宽度不会覆盖共同组件宽度。

## 记忆接口与限制

- state 必须显式传入，包含 lstm_h / lstm_c；不根据 terminal/truncated 自动清零。
- 采集使用的 state 是 (batch, hidden)，训练使用原 wrapper 要求的 (layers, batch, hidden)。
- 采集仅在真实采集窗口开始清零；训练按原 PPO 的 rollout_horizon 对齐片段从 None/None 开始，不能把任意采样位置当成片段起点。
- training_features() 与 step_features() 返回原 wrapper 产生的新状态；采集端须按全局 agent ID 保存。
- PPO 在采集窗口开始清 h/c，训练 BPTT 使用 rollout_horizon。不能仅因 rollout_horizon=32 就推断整次采集只保留 32 步记忆。
- 当前观测与下一观测必须使用各自正确的历史。尤其在自动重置/换地图处，不能把新场景观测当作旧场景 bootstrap。
- 本轮不实现 prefix/burn-in 采样、不冻结缓存的旧 latent，也不自行改变记忆长度或增加 terminal reset。

## 原生网络与必要接口差异

`third_party/flashsac` 下 31 个文件仍保持原样。
actor 和 temperature 直接使用该固定版本的原始类。
`pufferlib/flashsac_native_critic.py` 保存官方 FlashSACDoubleCritic 类的直接副本，
只有 forward() 开头的输入拼接增加 per-Q latent 支持，具体差异见下方。

原接口把同一 observation 展开给两个 Q；新增接口接受 (2, batch, latent)，
将同一 action 拼到各 Q 独立的 Drive/LSTM 特征之后。
原来的二维 observation 接口继续保留；num_qs、层、归一化、分布输出和后续 fused 运算原样保留。
没有把两个原生 Q 改成两个手写 MLP，也没有重写 Bellman、actor/critic loss 或温度计算。

组合模型的 forward() 额外要求显式 state/states。
官方 update.py 当前仍未改动，不能直接调用它而缺失这些上下文。
后续只允许在必要的模型调用边界补上下文，更新计算必须继续直接来自官方源码。

distribution_step() 只输出原生 mean/std 和新的共同 LSTM 状态，未自行实现探索。
官方 zeta 重复噪声逻辑留到 2.4 接入；不能用另写的高斯探索替代。

## 尚未解决的运行依赖

原始 flash_rl.agents 包会经 flash_rl.types 导入 JAX；现有 WSL 环境未安装。
工厂对此明确报告依赖问题，不安装包、不注入假的类型模块、不静默换用其他实现。
也会检查实际导入的官方 network.py 路径，防止其他 FlashSAC 安装覆盖固定版本。

## 官方 critic 唯一接口差异

```diff
--- official/FlashSACDoubleCritic
+++ platform/FlashSACDoubleCritic
@@ -37,8 +37,14 @@
         actions: torch.Tensor,
         training: bool,
     ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
-        x = torch.cat((observations, actions), dim=-1)  # [B, in_dim]
-        x = x.unsqueeze(0).expand(self.num_qs, -1, -1)  # [num_qs, B, in_dim]
+        if observations.ndim == 3:
+            if observations.shape[0] != self.num_qs:
+                raise ValueError("Independent features must have one leading row per Q")
+            action_rows = actions.unsqueeze(0).expand(self.num_qs, -1, -1)
+            x = torch.cat((observations, action_rows), dim=-1)
+        else:
+            x = torch.cat((observations, actions), dim=-1)  # [B, in_dim]
+            x = x.unsqueeze(0).expand(self.num_qs, -1, -1)  # [num_qs, B, in_dim]
         x = self.embedder(x, training)
         for block in self.encoder:
             x = block(x, training)
```
