# FastDSAC IDM 实施清单

基线 fastdsac-bcanchor@3a66a279；目标分支 fastdsac-idm。只在本地验证，测试不提交，不启动训练。

1. 地图与观测接口：保留现有动力学载荷，在同一 bin 添加版本化地图信息；定义坐标、单位、槽位、mask、类别、关键摘要及状态时序。
2. 当前车道/邻道匹配、曲率、限速、前车净距和接近速度；歧义显式标记，不读取专家未来轨迹。
3. 保持/左右换道与跟车/自由/停车参考状态；本步均值只更新下一步意图，环境重置与 LSTM 窗口重置分离。
4. IDM 与中心线参考转换为真实 delta_local 位移/转角，加入可达性和有效性权重。
5. 分类编码＋masked pooling＋有序车道前瞻＋现有 LSTM；摘要同时直达 Actor/双 Q，critic-only 不变。
6. 贯通工厂、采样、当前/目标 Q、回放、PER、dense history、ppo_proxy、评估与 checkpoint。
7. BC KL 替换为纵横向独立系数、归一化带容忍区间 Smooth L1；参考停止梯度，保留原 FastDSAC 主目标与标准差学习。
8. 单元/单场景闭环/梯度验证后再批准小训练；同结构比较无正则/仅纵/仅横/联合，新布局拒绝旧 checkpoint 直接 resume。

## 地图 ABI 与当前边界

借鉴 PufferDrive 3.0 固定提交 73ffdcbbe8e0c37ad82e4785af84f42daba828be 中 map_data.h 的 tagged tail sections；不直接套用其不同版本的场景载荷。
当前增强 bin = 原 writer 生成的完整载荷＋原始 WOMD Scenario protobuf＋固定 footer（SPIDM001、载荷长度、消息长度、SHA256）。一份文件保留完整中心线、ID、连接、邻道/边界原始区段、信号状态和原始轨迹。原始中心线不简化，不需要重映射原始区段索引；旧几何段仍遵循基线简化方式。
原始消息仅作为地图/日志存储，不是策略输入。未来观测生产器只允许静态地图、当前可见参与者、当前信号与历史状态；禁止直接暴露未来轨迹/信号。
旧 C loader 会忽略尾部，新元数据由 Python 校验读取；这不等于增强字段已经接入 C 观测。后续需明确新增地图字段的运行时读取和生命周期管理。
观测 schema 当前为第 1 步初版结构化接口，容量和字段须在接通生产器时验收；暂不替换训练观测或网络。

## CPU 预检更新
初版漏项已修正：保留原始 delta_local 的 12 个归一化自车通道（包括 lambda 和全部奖励条件），新估计值补充有效位。当前时刻几何原语不接受未来轨迹，位置/相对速度同坐标变换；mask 与合法零值分离，截断返回计数，不静默丢弃。
三图 reset＋3 步及小型解析边界案例通过，尚不构成完整新增观测或网络运行验证。三维道路规则继续拒绝不支持场景；不通过删除检查假装完成支持。

## 第一步：可运行环境观测适配器

入口 `pufferlib.ocean.drive.idm_drive.IDMDrive`，需重编译 drive binding。构造参数沿用 Drive；仅支持连续 delta_local、零传感器噪声，无旧追加 memory。默认训练工厂仍使用原 Drive。
`reset/step` 返回结构化契约展平后的 1648 维观测，版本 idm_obs_v1_draft3。只读 C env_get 提供当前实际创建者（含背景）的位置、速度、类型、尺寸、控制器和移除状态；Python 读取经过校验的增强尾段，缓存移除全部车辆轨迹。当前帧交通控制允许使用记录信号，超出记录范围则无效。
距离 50m/高差 2m 是当前适配器的显式可调窗口，不声称已实现遮挡。4 条候选车道、每道 20 点、32 边界段、16 控制对象为当前设计容量；诊断返回 available/kept/truncated。窗口内中心线只取包含最近点的连续原始区段，不把断开的区段拼成路径；未计算的角色/宽度等有效位为零。
旧自车通道原样保留；新增几何与速度为自车坐标系物理量，前一动作保存裁剪后的归一化命令。当前车道匹配/曲率/参考模式尚未实现，相关分支有效位为零。
回放阶段才实现终止前新观测保存；现阶段拒绝 capture_transitions，不会静默把重置后的观测当作终止前观测。实际网络、工厂和 checkpoint 尚未使用新布局。
CPU 验证范围：3 张真实增强地图 reset＋3 步、原 Drive 对照、未来信号隔离，以及短回合重置/超时/重复读/移除车辆/控制位置缺失等边界。测试只留本地，未启动训练或验证吞吐。

## 第二步：复用来源与适配差异

道路几何来自同一固定3.0提交 drive.h：compute_lane_progress / lane_segment_distance_sq / find_lane_and_offroad / compute_lane_curvature；评分0.7距离/4m＋0.3航向/pi，换道滞回0.05。Python double与上游float不是位级等同；100个原C几何函数对照最大误差约1.4e-6，仅证明核心公式一致，非整套3.0行为等同。
WOMD边界宽度与 self/neighbor 区段、crossability 适配由本项目补充；左右边界都有效才给宽度，不把3.0缺失宽度默认值当作测量。源头是WOMD原始点序号，未重采样。匹配歧义新增保守无效门控，同侧多合法候选不任选。
前方查询借鉴 idm.h 的沿路径采样和 drive.h 的SAT框重叠；只用当前可见创建者，不加载3.0/旧环境里的专家/既定路线，不移植其 limited-sample预测、车辆未来投影或红灯接管。仅沿无歧义、端点相接的 exit 延伸；分岔/断路令 search_valid=0。距离为1m采样接触估计，不宣称精确净距。
新增 lane_summaries 的固定三槽：当前/已确认可跨越左/右；summary复制当前槽。每槽记录偏差、航向误差、曲率、限速、前方距离和接近速度及各有效位，新增 lead_search_valid 区分查询不完整与未见前方对象。横向误差沿3.0符号：左负右正；航向误差=自车-车道；曲率左转为正。契约 draft5，1765维。
白虚线以外的跨越语义尚未细分，不自动视作允许；整体check只登记这项覆盖限制及1m距离估计的下游尺度核对，不凭空添加问题。其余待实现模块按原清单推进。测试均仅留本地，不提交、不训练。

车道点保留 WOMD lane.type 原始类别（0未知/1高速/2地面机动车道/3自行车道），供后续分类编码；不会仅凭几何将自行车道当机动车道。宽度按中心线法向与关联边界有限线段求交，正确处理最后一点；斜边与终点有解析用例。诊断中保留选中 lane_ids 以便整体check溯源，不进入策略数值输入。

## 第三步：参考生成（不执行、不加损失）

复用固定3.0 idm.h 的 idm_compute_acceleration、idm_limit_pose_toward_target：默认 a=1m/s²、b=3m/s²、s0=1m、T=1.5s，横移0.5m/s、航向0.5rad/s及其速度相关包络。新配套状态机/曲率上限/停止标志放行是工程适配，不声称3.0原有该软正则设计。
IDMDrive.step(actions, policy_mean=...)仍执行actions；均值仅在下一帧与已发生的横移共同确认意图，连续3帧确认合法邻道后锁定目标。反向证据或长时间未完成时平滑返回原车道。过渡时长至少3s，并按横移上限延长；平滑目标随已观察进度前移，不反向拉回正常换道。没有均值输入时不从采样噪声猜意图。
stop_sign当前关联车道与位置生成虚拟前车，低速近停车点停等1s后标记已服务并解除阻挡；离开10m后允许下一次重新识别。当前红/黄信号按3.0停车偏好处理，闪烁/未知信号降权，不提供完整路口让行判断。换道中原/目标道路约束合并；同一标志每帧只计时一次，reset首帧不虚计停等。
限速未知以10m/s参考并降权；曲率前瞻只沿唯一连接。参考通过delta_local原生dx/dy/dyaw尺度、上一执行dx、8m/s²纵向限制和tan(0.7)横移包络转换。长/横向权重独立，路径不明不关闭已知纵向停车约束；不可达项降权，倒行状态关闭参考。默认不确定性因子0.25是工程值。
参考不是执行器；reference_snapshot()返回目标/权重/帧的副本。回放/终止前观测、actor正则损失仍未接入。新增可观察目标摘要、模式、目标角色/进度/停车阶段/期望速度，版本draft6，1778维；动作目标本身不拼入策略观测。未知角色的锁定目标使用角色5并优先保留几何。
CPU验证：IDM与有限位姿各100个原C对照；连续确认/完成/撤回、未给均值、当前红转绿、停止标志释放、未知让行、弯道降速、纵横独立有效性、同帧幂等和重置小例。三图288次命令解码与真实C执行量误差<3e-6；附加均值不改变执行动作、原观测、奖励或终止。未训练、未用GPU、测试不提交。
最终验收仅保留实际边界：原1m前车估计及标线覆盖限制；新增阈值尚未闭环/训练验收，不把未验证写成已发现缺陷。

## 网络组件：3.0分类编码＋既有循环内存

IDMEncoder适配3.0 DriveBackbone._create_encoder/_encode_and_pool：Linear→LayerNorm→ReLU→Linear；显式洞mask替代prefix count，编码前屏蔽无效行、pool后空集合归零，首版不引入Triton fused kernel。六分支为自车/目标、周车、车道、边界、交通控制、参考上下文；融合遵循现有Drive的GELU/Linear/ReLU风格。
有序车道点按每道原始顺序展平并带逐点mask编码，再在车道间masked pooling；不能把点本身无序max。类别以one-hot编码：车道type4类/角色6类、周车type4类、边界类型映射11类、控制类型3类/状态9类，合法零值不当padding。
旧12通道保持原尺度；新坐标/周车距离除50m、速度约30至35m/s、角度pi、宽度4至5m；摘要横偏4m、曲率0.1/m、间距50m、接近速度30m/s；无硬裁剪。该定标是工程设计，未做训练最优性声明。
关键直连为当前/左右邻道摘要33维＋参考目标摘要11维＋3个邻道有效位=47维，无独立可学习编码器；融合256→现有LSTM256→拼47→303维原Gaussian头输入。Actor两条首层显式适配303，其128隐藏/输出、均值/标准差规则不变；双高斯Q隐藏维度仍取原配置。结构容量扩展须用相同新网络的无正则对照，不作为算法收益证明。
IDMObservationMemory复用原step/dense/packed/ObservationHistory unroll。摘要按状态节点token映射，不能把唯一raw token直接等同于分叉后的状态节点；重复token、多parent和重排direct plan已验证。target deepcopy保持LSTM/Cell权重别名，online/target参数独立。
CPU验证：真实1778维观测、填充/空集合/排列与顺序、各序列路径和分叉/重排、target Q、摘要对Actor/Q的数值影响、既有no_grad边界下actor不更新memory及critic能更新memory、CPU BF16状态FP32、默认旧Actor头初始化一致。仅前向/反向检查，无optimizer训练更新，测试不提交。
模型组件可独立构造；build_fastdsac/配置架构校验/collector均值传递/终止前新观测回放/评估/checkpoint尚未接通。不能宣称完整训练或CUDA兼容已验证。下一阶段按原清单逐项接入，继续先复用已有实现。


## 计算工厂接入（未启用训练入口）

build_fastdsac新增显式idm_layout参数，要求shared/recurrent、布局与三维动作匹配，禁用整体观测/奖励归一化、n_step>1及BC anchor配置，拒绝混入旧Drive编码器/内存配置或非对称观测。独立idm_model_spec记录draft6布局、物理定标、宽度和critic梯度归属；不复用旧Drive的字段/维数公式。
复用既有共享learner的优化器分区、Gaussian损失、actor no_grad边界和target软更新。collect_actions_with_mean在一次LSTM和头前向后，复用_actor_parameters/sample_actor取得动作和均值，不额外抽样；原collect_actions仍返回动作/状态两项。工厂暴露policy_with_mean，并沿既有compile开关包装；CPU验证未覆盖torch.compile/CUDA运行。
本地CPU：4条真实观测、两帧因果上下文的一次更新，验证在线干路/Actor/双Q及target参数变化，actor阶段干路梯度清空、target冻结、损失有限；采样动作和RNG推进与原接口完全一致，确定性接口不抽样，错误配置明确拒绝，默认MLP构造通过。测试未提交。环境终止快照、异步worker均值通道、训练CLI、新checkpoint保存/评估重建及IDM损失仍待接通；不能启动完整训练。


## 终止观测和异步均值采集接入

继续复用现有C transition_observations捕获时点与Drive地图替换流程：IDM显式启用时分配scalar-only终止状态，自动reset前复制现有导出的创建者状态/帧，不复制轨迹指针，不改模拟器计算与随机流；close释放，显式reset清除。Python在旧handle关闭前复制终止状态、原基线和槽偏移，支持地图替换后槽分组变化。IDMDrive先用旧世界生成终止1778维观测，再生成当前reset/新地图观测；无终止索引的普通帧只编码一次。
Serial.send/step、Multiprocessing.send/worker增加可选policy_mean通道，执行动作shape仍为3。仅支持该通道的环境分配均值共享内存与worker有效位；每次send更新有效位，未传均值不能读取旧值。RecurrentCollector.step(...,with_policy_mean=True)接三返回值策略并传给DriveTransitions，默认两返回值调用保留。未改现有one-step回放存储、稳定ID/历史窗口或ppo_proxy语义；参考目标/权重的回放仍待接入。
CPU验证：三图短回合终止快照与未reset长回合镜像逐项一致，地图替换保存旧世界下一观测、显式reset清除旧快照；Serial/两种多进程布局的worker路由、交替有无均值、无效输入与默认环境调用通过。真实地图Serial/Multiprocessing各验证final_observation和ppo_proxy，数据经既有RecurrentReplay分区写入/采样，current/successor历史可重建有限303维网络特征；前一步factory小更新仍通过。仅本地CPU小验证；编译产物和测试未提交，未验证CUDA/吞吐或训练效果。
训练CLI、新checkpoint保存/重建、评估工厂、参考目标/权重回放及actor正则仍待实现，不能据本步宣称训练入口已可用。


## 训练入口、schema7与评估重建

显式idm_drive_lstm_shared选择独立IDMDrive布局、共享模型和三返回值均值采集接口；复用既有PER/dense history/周期预算/保存生命周期，不修改FastDSAC损失。首版CLI校验policy 64/256、rnn 256/256，不静默忽略宽度配置；拒绝BC配置。参考目标/权重回放及actor软正则尚未接入，当前仅新网络无正则流程。
schema7记录typed schema/容量及物理定标、共享模型/target、共享优化器/scheduler，复用原始weights/resume恢复流程及新模拟器/空回放/零采集记忆重启约定。校验模型、环境布局及full_args一致；不能将旧架构checkpoint直接恢复为新架构。旧schema6路径仍保留。推理构造仅IDM memory和actor，不分配Q/target；工厂从保存布局恢复容量。
HR/SP及WOSAC策略轨迹采样在原有step调用上附加当前策略均值，动作仍按原三维连续空间裁剪执行。包装器补原Drive的诊断/渲染委托及per_env_logs，并将无参数reset默认seed对齐0。生产评估90步、episode_length130、仅有统计的场景聚合保持原实现。
CPU小验证：实际CLI配置16 agent-slot入口，PER两帧分段＋dense history，真实地图采集/更新/周期及最终保存完成；schema7读取、weights/resume、四优化器状态和动作/h/c/均值一致，版本/布局/定标篡改拒绝。旧共享schema6保存和推理一致通过。HR/SP使用短回合fixture验证原rollout调用及均值传递，WOSAC仅两步策略轨迹采样；未运行完整评分、WOSAC真实度指标、GPU/compile或正式训练。所有测试和产物仅本地，不提交。


## 均值正则的选择与证据边界（2026-11-18确认）

当前决定：先采用Actor分布均值正则。环境执行仍为采样后裁剪的动作；回放保留采集动作与源状态对应的参考目标/权重；训练正则使用当前Actor重新计算的均值，不使用采集时旧均值。原FastDSAC的Q/熵主目标及标准差学习保留。均值结合已发生横移判别换道意图，仅影响下一帧上下文。
这不是成熟RL工作的统一做法：SAC主目标使用重参数化采样动作优化Q与熵；TD3+BC对确定性Actor输出施加动作回归，其没有可学习动作方差，不能直接作为随机策略只约束均值的证据；AWAC采用加权最大似然，作用于数据动作的策略概率。
来源：SAC原作者实现 https://github.com/haarnoja/sac/blob/master/sac/algos/sac.py ；TD3+BC原作者实现 https://github.com/sfujim/TD3_BC/blob/main/TD3_BC.py ；AWAC论文 https://arxiv.org/abs/2006.09359 。这些来源说明不同优化方式，不证明本项目的IDM均值正则优越。
采用均值正则的工程动机是使平均输出接近IDM/中心线参考，同时不给标准差额外增加直接惩罚；正则梯度不直接进入标准差头，但共享Actor参数与后续RL更新仍可能间接改变方差。均值接近参考不保证每次采样动作接近参考，也不构成安全保证。期望动作偏差或分布KL是其他设计，会影响分布/方差，当前不实施。
此选择已获用户同意先行保留，属于待实验验证的工程设计，不声称学界统一惯例、最优性或安全性。尺度和容忍值尚未确定，正则暂不启用；最终整体check保留这一证据边界。


## Actor正则配置与更新接入（2026-11-18）

通过fastdsac-idm-lambda-x/y独立控制纵横项，默认0；scales/tolerances各三个显式参数，采用归一化delta_local输入动作单位。非零系数缺少数值直接拒绝；用户尚未指定数值，因此默认关闭，不提供未经验证的推荐值。CLI配置与native BaseArgs分开记录，避免混入原算法参数。
共享Actor阶段复用现有no_grad历史特征和当前均值头输出，按原inverse扩展到学习位置，参考/权重从对应data字段读取。纵横误差在FP32计算后，分别沿原replay_mean做PER权重和有效mask归约，再按系数加入actor_loss；Q、alpha目标及更新频率不变。零系数不读取标签、不执行额外损失计算；门控、参考detach，损失不直接进入标准差头或共享编码器/LSTM。
checkpoint新增idm_regularization并核对full_args；旧无正则schema7按全0解释，加载默认继承保存值，显式覆盖后resume不一致拒绝，weights用于更改配置的新实验。当前采集/回放均显式携带参考；尚未将GPU/compile运行认定为已验证。
CPU验证包含uniform非零项、真实地图PER/dense history的16 agent-slot入口、正则配置保存和weights/resume、Actor共享干路梯度为0；显式全0与未配置更新的模型参数/alpha/RNG逐项一致。非法/负/NaN系数及非零缺尺度拒绝。所有非零数值仅为测试fixture；不是物理调参结论。整体check、物理尺度/容忍值候选验证和正式训练验收仍待进行。


## 整体check返修结论（2026-11-18）

对照基线与方案检查了地图/当前状态观测、编码与历史索引、参考因果时序、终止与换图、异步采集、回放标签、均值正则/PER归约、保存恢复和评估路径。发现并修复三项：换道的原/目标车道前车与停车约束原先按最近gap选择，会漏掉更远但相对速度要求更强制动的约束，现按IDM加速度更小者选择；同一采样接触距离的多车原先按ID选择，现优先更低前车速度；地图protobuf/拓扑缓存原先不淘汰，现每次build后只保留当前批次，峰值可含旧/新两批。
CPU定向检查通过：新增跨车道/更远停车/同距多车及缓存淘汰反例、既有参考C公式/状态机、三图终止/reset/换图、异步均值路由、源标签/环形覆盖、uniform/PER/dense Actor正则与零系数一致性、保存恢复/旧共享架构兼容、HR/SP短fixture和WOSAC短策略轨迹采样。新增fixture首次遗漏原生episode_length，补齐后单独重跑通过；没有把测试配置错误当作产品缺陷。
实现层CPU检查完成，仍保留白虚线规则覆盖、1m前车采样、工程阈值待闭环和容量截断等实际边界。未验证GPU/compile、吞吐、完整评分/真实度、全量地图或正式训练效果。用户尚未给定正则尺度/容忍值，默认系数仍0；下一步先确定物理误差候选并做闭环验证，再准备服务器小实验。测试与产物不提交。
