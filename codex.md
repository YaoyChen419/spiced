# fastdsac-idm 当前状态

更新：2026-11-17。每次改动后同步本文件，只保留当前差异、验证及下一步。

## 基线与进度
- 基线：`fastdsac-bcanchor@3a66a279e714072b8493b6ef08cf20e6bf0bedd9`。
- 相对基线仅新增 `codex.md`；算法、环境、编码器、配置均未修改。未启动新结构测试或训练。
- 已完成观测/网络方案静态审核，不能据此宣称运行正确。地图聚类正在服务器推进，增强 bin/观测接口尚未交付。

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
