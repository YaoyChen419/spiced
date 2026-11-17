# fastdsac-idm 当前状态

更新：2026-11-17。每次改动后同步本文件；只保留相对基线的实际差异、验证及下一步。
基线：`fastdsac-bcanchor@3a66a279e714072b8493b6ef08cf20e6bf0bedd9`。本分支未推送，未启动训练。

## 已实现
- `docs/fastdsac_idm_implementation.md`：实施清单、接口设计与边界。
- `tools/waymo_task_clustering/enhanced_bin.py`：旧载荷＋完整 WOMD 消息＋版本/长度/SHA256 尾段；一份 bin 保留原始中心线/拓扑/邻道与边界区段/信号。旧几何段不变，不重采样原始元数据。
- `observation_schema.py` / `observation_geometry.py`：draft3 契约、原始 12 个自车通道、mask、坐标变换、有效位和截断计数。
- `pufferlib/ocean/drive/binding.c`：只读 env_get 导出当前创建者（含背景）、速度/尺寸/移除状态、当前帧与地图路径；不读专家轨迹，不改动力学。
- `idm_observations.py` / `idm_drive.py`：独立 opt-in IDMDrive.reset/step 返回 float32[agents,1648]；地图缓存移除全部车辆轨迹，只用当前信号帧。当前自车/局部周车/候选车道点/边界/交通控制已产生。

## 固定边界
- 默认 Drive、训练工厂、编码器、FastDSAC 损失/更新、PER/dense history/ppo_proxy、奖励及精度后端未改。新布局尚不能直接训练。
- 目标：IDM 纵向＋中心线横向均值软正则替代 BC KL；编码器/LSTM 保持 critic-only。不加 MOBIL、VAE、独立经验池、专家 Q 或梯度投影。
- 旧归一化 12 通道原样保留；新增量为物理单位；上一动作为有界归一化命令。mask 区分合法零值和空槽。
- 当前局部窗口 50m/高差2m，无遮挡模型；容量31周车/4车道×20点/32边界/16控制，有截断诊断，未做全量覆盖率或吞吐验收。
- 车道角色/宽度/曲率/前车摘要/参考模式尚未计算，有效位为零。capture_transitions、旧追加 memory、传感器噪声模式显式拒绝；终止前新观测/回放未接通。
- 三维道路保持原转换器过滤；f741b7cfc3ae75a8 的 xy 距离0.08034m/高差5.81796m触发条件已复现，不声称支持多层道路。

## 已验证（仅 CPU，本地测试不提交）
- 3 个真实场景的元数据完整还原；旧载荷和增强 bin 的原生 reset＋3步观测一致。
- 三图 IDMDrive 新观测有限且契约往返正确；同动作下内部 native 与普通 Drive 的观测/奖励/终止标记逐元素一致；修改未来信号帧不影响当前几何/控制输出。
- 小用例通过：坐标/相对速度旋转、角度跨界、空槽/合法零值/非前缀mask、截断、缺失控制位置、重置/短回合超时、重复同帧读取、移除车辆、只读导出和错误输入保护。

## 下一步
1. 步骤2：可靠车道/邻道/连接匹配、角色与宽度、曲率、相关前车及摘要；继续 CPU 小验证。
2. 步骤3：参考状态机与纵横向参考。本步均值只更新下一步意图，环境重置与 LSTM 窗口重置分开。
3. 后续再接分类编码器＋LSTM＋摘要直达 Actor/双Q，并贯通工厂/回放/target/eval/checkpoint，最后替换正则。新布局拒绝旧 checkpoint 直接 resume。

依据：详细需求在 Windows 工作区 `IDM_MOBIL方案.md` 和“11.16-11.21”聊天；3.0参考固定为 `Emerge-Lab/PufferDrive@73ffdcbbe8e0c37ad82e4785af84f42daba828be` 的 torch.py、drive.h、map_data.h。静态审核、CPU接口验证和训练效果必须分开陈述。
