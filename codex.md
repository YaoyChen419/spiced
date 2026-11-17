# fastdsac-idm 当前状态

更新：2026-11-17。每次改动后同步本文件，只保留当前差异、验证及下一步。

## 基线与进度
- 基线：`fastdsac-bcanchor@3a66a279e714072b8493b6ef08cf20e6bf0bedd9`。
- 相对基线新增本文件、`docs/fastdsac_idm_implementation.md`、`tools/waymo_task_clustering/{enhanced_bin,observation_schema,observation_geometry}.py`。训练算法、环境生产路径、编码器、配置未修改。
- 步骤 1 已开始：增强 bin 的版本化读写与结构化观测契约初版已实现；尚未接通新增字段到 C 观测/策略。地图聚类仍在服务器独立推进。
- 本地 3 张真实场景：元数据完整还原；同种子/同动作下 baseline 与 enhanced 的 reset＋3 步原生观测逐元素相同；部分当前帧字段的 schema pack/unpack 通过。测试数据和脚本不提交，未启动训练。
- 增强格式借鉴 3.0 尾部扩展：旧载荷＋完整 Scenario protobuf＋版本/长度/SHA256 footer。原始中心线/区段未重采样；旧 C reader 仍忽略元数据尾段，不能宣称已支持新观测。

## 固定范围
- BC KL 替换为 IDM 纵向＋中心线横向的动作均值软正则，不加载冻结 BC anchor。
- 保留 FastDSAC Q/温度/采样/更新频率、PER、dense history、ppo_proxy、delta_local、环境奖励及现有执行精度/后端。
- 编码器/LSTM 继续仅由 critic 更新；参考与门控停止梯度，正则只进入 actor 头。不直接约束标准差。
- 第一版不加 MOBIL、VAE、独立经验池、专家 Q、梯度投影或额外平滑损失。

## 观测与网络审核结论
- 现有 DriveEncoder 是自车/周车/混合道路三分支，无有效槽位屏蔽，须扩展观测及工厂接口。
- 新结构：自车/目标、周车、中心线、边界、交通控制、参考上下文分支 → 融合 → 现有 LSTM → Actor/双 Q。
- 集合使用 masked pooling，空集合输出零；有效性由环境提供。只有连续前缀排列才能用 count 生成 mask；合法零值不是 padding，类别/有效标记不按连续量归一化。
- 关键车道前瞻点先按顺序编码，再融合当前/邻道/连接角色；不可把所有中心线点无序池化。分岔不确定时降低参考权重，不偷看专家未来路线。
- 归一化关键关系摘要直达 Actor/双 Q，首版不加独立可学习摘要编码器。采样、当前/后继/目标 Q、训练和评估都要接通对应时刻摘要。
- 当前观测/参考由当前状态和已有模式生成；本步策略均值更新下一步意图状态，避免循环依赖。参考动作及权重随 transition 保存，不用新策略重判历史意图。
- 参考状态随环境/车辆生命周期重置；LSTM 采集窗口重置不清空物理参考状态，两种 mask 分开，并沿用 ppo_proxy 的后继选择语义。
- IDM 加速度按实际 delta_local 公式转换成位移/转角参考；保留原生均值裁剪，不新增硬裁剪。

## CPU 接口预检（2026-11-17）
- 补齐基线 delta_local 原有 12 个自车通道（含 lambda、奖励条件、目标、尺寸、碰撞和类型），原样保存；旧通道已归一化，不重复归一化。为估计加速度/上一动作/车道角色/曲率补有效标记；schema 为 idm_obs_v1_draft2。
- 三张真实增强地图各 reset＋3 步：原生当前观测通道 pack/unpack 完全一致；当前 C 状态对应静态几何变换有限；独立解析案例通过位置/相对速度旋转、角度跨界、空槽/合法零值/非前缀 mask/容量与截断校验。CPU，无 GPU/训练，测试不提交。
- f741b7cfc3ae75a8 被过滤条件已复现：道路边缘点 xy 距离 0.08034m、高差 5.81796m。保留现有拒绝规则；未实现多层道路支持，也不改变服务器正在进行的聚类。
- 此验证不是新增观测生产器或网络验证；尚未接通可见参与者选择、车道匹配、信号当前状态和完整新观测到 C/策略，容量值也未做全量覆盖率验收。

## 下一步
- 完成观测 schema 字段与现有目标/奖励条件的逐项映射；实现新增地图元数据的运行时读取，再测试新字段的产生、坐标变换和有效性。当前 schema 容量为初版设计值，尚未做覆盖率验收。

## 实施顺序与验收
1. 固定增强地图/观测 schema：单位、坐标系、槽位/排序、mask、ID/区段及版本；保留现有目标/奖励条件信息。
2. 实现匹配、前车关系、参考模式及纵横向参考；只用当前可见状态和历史，不接管 RL 动作。
3. 接入新编码器与关键摘要，贯通环境、工厂/settings、collection/replay、target/eval/checkpoint。
4. 用归一化带容忍区间 Smooth L1 替换 BC KL；纵横独立系数，沿用样本有效 mask/PER 约定，不重复加权。
5. 验证空槽/顺序/单位/重置/回放对齐与 critic-only 梯度，再单场景闭环。测试仅留本地，不提交；新布局不允许旧 checkpoint 直接 resume。
6. 同一新网络/观测比较无正则、仅纵向、仅横向、两者联合；旧网络单列基线。未经批准不启动训练。

## 代码与需求入口
- 当前：`pufferlib/drive_encoder.py`、`observation_memory.py`；`fast_dsac/{models,settings,learner,collection,replay_adapter,dense_history,checkpoint}.py`；`ocean/drive/{drive.h,drive.py,binding.c}`。
- 3.0 参考：`Emerge-Lab/PufferDrive@73ffdcbbe8e0c37ad82e4785af84f42daba828be` 的 `pufferlib/ocean/torch.py`、`drive/drive.h`。借鉴分类编码/masking，不移植其动作头或动力学。
- 详细需求：Windows 工作区 `IDM_MOBIL方案.md`；本聊天及“11.16-11.21”。本文件必须区分计划、已实现、已验证。
