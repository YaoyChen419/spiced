# fastdsac-idm 当前状态

更新：2026-11-18。每次改动后同步；只保留实际差异、验证和下一步。所有后续步骤先查 3.0/现有实现，再做必要适配，不从头另写。
基线：`fastdsac-bcanchor@3a66a279e714072b8493b6ef08cf20e6bf0bedd9`。本分支未推送；仅做CPU短入口验证，未启动正式训练。

## 已实现
- `docs/fastdsac_idm_implementation.md`：实施清单、接口设计与边界。
- `tools/waymo_task_clustering/enhanced_bin.py`：旧载荷＋完整 WOMD 消息＋版本/长度/SHA256 尾段；一份 bin 保留原始中心线/拓扑/邻道与边界区段/信号。旧几何段不变，不重采样原始元数据。
- `observation_schema.py` / `observation_geometry.py`：观测契约、原始 12 个自车通道、mask、坐标变换、有效位和截断计数。
- `pufferlib/ocean/drive/binding.c`：只读 env_get 导出当前创建者（含背景）、速度/尺寸/移除状态、当前帧与地图路径；不读专家轨迹，不改动力学。
- `idm_observations.py` / `idm_drive.py`：独立 opt-in IDMDrive.reset/step 返回 float32[agents,1778]；地图缓存移除全部车辆轨迹，只用当前信号帧。当前自车/局部周车/候选车道点/边界/交通控制已产生。

## 固定边界
- 默认 Drive 行为、旧网络入口、FastDSAC 损失/更新、PER/dense history/ppo_proxy、奖励及精度后端未改。新增显式 `idm_drive_lstm_shared` 选择，CPU无正则短链路已贯通。
- 目标：IDM 纵向＋中心线横向均值软正则替代 BC KL；编码器/LSTM 保持 critic-only。不加 MOBIL、VAE、独立经验池、专家 Q 或梯度投影。
- 旧归一化 12 通道原样保留；新增量为物理单位；上一动作为有界归一化命令。mask 区分合法零值和空槽。
- 当前局部窗口 50m/高差2m，无遮挡模型；容量31周车/4车道×20点/32边界/16控制，有截断诊断，未做全量覆盖率或吞吐验收。
- 参考已生成，尚未接 actor loss/参考目标回放；旧追加 memory、传感器噪声模式仍显式拒绝。训练 CLI/checkpoint/评估重建已接入，仅验收CPU小流程。
- 三维道路保持原转换器过滤；f741b7cfc3ae75a8 的 xy 距离0.08034m/高差5.81796m触发条件已复现，不声称支持多层道路。

## 已验证（仅 CPU，本地测试不提交）
- 3 个真实场景的元数据完整还原；旧载荷和增强 bin 的原生 reset＋3步观测一致。
- 三图 IDMDrive 新观测有限且契约往返正确；同动作下内部 native 与普通 Drive 的观测/奖励/终止标记逐元素一致；修改未来信号帧不影响当前几何/控制输出。
- 小用例通过：坐标/相对速度旋转、角度跨界、空槽/合法零值/非前缀mask、截断、缺失控制位置、重置/短回合超时、重复同帧读取、移除车辆、只读导出和错误输入保护。

## 第二步已实现（CPU）
- `idm_relations.py`：适配 3.0 drive.h 的分段投影、航向评分/滞回、曲率和 SAT/path sampling 思路；保留来源与 MIT 许可。WOMD 宽度按左右边界和有效区段补充，缺失仍未知。
- 当前/已确认可跨越左邻道/右邻道各有摘要；车道/周车/控制对象填角色并保留原始车道类型，优先保留关键车道。契约 draft5，1765维，区分有前车与前向查询是否完整。
- 邻道同时校验 self/neighbor 有效区段；只确认虚白线可跨越，多候选/其他未知标线不擅自放行。分岔不选专家路线，只沿唯一连接查当前可见对象；前车距离为1m步长采样接触估计。
- 100个与原样提取3.0 C函数的几何对照通过，最大误差约1.4e-6；宽度/邻道区段/实线/前车/歧义和分岔小例通过。三图原环境对照和 reset/timeout 仍通过，真实摘要/宽度/前车已有效填入，不只是形状检查。

## 最终整体 check 留项
- 邻道跨越规则当前保守，只确认虚白线；黄色/混合标线语义未细分。最终检查实际覆盖损失，再决定是否扩展。
- 前车距离采用1m采样估计；IDM已按3.0最小间距处理、分岔查询不完整降权。最终近车闭环仍需验收，不能据CPU小例认定真实净距效果。
- 换道确认、舒适速度与停等阈值为工程默认，仅小例验证，最终按闭环行为验收；这是未验证范围，不是已发现缺陷。

## 第三步已实现（CPU）
- `idm_reference.py`：复用3.0 IDM公式和有限横移/航向调整；工程适配均值＋持续实测横移确认、锁定目标、平滑过渡/完成/撤回。无 policy_mean 时不猜换道；本步均值仅影响下一步上下文。
- 限速＋前瞻曲率舒适速度，当前红/黄灯虚拟前车、停止标志停等后放行；闪烁/未知让行降权。换道同时考虑原/目标车道前车与停车约束。
- C只读导出上一实际执行位移与原生尺度/包络；参考为有界输入命令，按真实delta_local预测执行并对不可达项降权，纵横有效性独立。
- 契约 draft6，1778维，包含模式/目标角色/进度/停车阶段/期望速度及目标摘要；锁定目标缺席当前邻道时仍保留其几何（角色5）。`reference_snapshot()`复制目标/权重/帧供后续回放对齐，不替换动作。
- 3.0 C对照：IDM100例＋有限位姿100例通过，位姿误差<5e-7；均值确认/完成/撤回、红绿/弯道/未知让行/停止标志放行及重置小例通过。三图288次真实动作解码及原环境对照通过，未训练，测试未提交。

## 网络组件已实现（CPU，训练入口未切换）
- `pufferlib/idm_encoder.py`：适配3.0两层分类MLP/显式mask/max pooling；车道内保留点序，车道间集合池化。新量按固定物理尺度归一化，类别one-hot、旧12通道不二次归一化。
- `fast_dsac/idm_models.py`：复用 ObservationMemory 的LSTM/Cell及原Gaussian Actor/双Q；256维状态＋47维无参数关键摘要→303维头输入，头隐藏宽度不变。原模型只新增可选输入维度，默认参数逐项相同。
- CPU真实观测检查通过：空槽/NaN填充、集合置换、有序点反转、step/dense/packed/历史分叉与重排对齐、target独立/数值一致、两类头实际使用摘要；按既有actor no_grad调用方式验证梯度不进共享编码器/LSTM。CPU BF16下h/c为FP32。
- actor梯度隔离继续由learner调用边界负责，不由模型隐式detach。

## 计算工厂已接入（CPU）
- `build_fastdsac(..., recurrent=True, shared=True, idm_layout=...)`显式选择新模型，复用既有共享优化器、损失、actor隔离与target软更新；不伪装成旧Drive布局。校验观测/动作维度、关闭整体归一化、单步回放、无BC配置和旧memory混用。
- `policy_with_mean`一次LSTM/头前向同时返回动作、状态、均值，复用原Gaussian采样；原两返回值policy继续可用。均值不替换动作。
- 真实4条观测、两帧上下文的一次CPU更新通过：Actor/双Q/共享干路更新、target软更新、actor阶段共享梯度清空；有限损失、默认MLP工厂、错误配置拒绝及采样/RNG一致通过。仅小验证，不是训练效果证明；测试未提交。

## 采集链路已接入（CPU）
- `drive.h/binding.c`：在现有终止捕获时点、自动reset前保存只读标量状态；仅IDM显式启用时分配，close释放，显式reset清除。`Drive`在地图替换前保留旧状态/基线/槽偏移。
- `IDMDrive(capture_transitions=True)`重建1778维终止观测，先推进旧世界参考上下文、再生成reset/新地图观测；普通帧不重复编码。原执行动作/奖励/终止规则不变。
- Serial/Multiprocessing的可选policy_mean侧通道和collector的with_policy_mean显式开关已接入；按当前worker切片传递，缺省帧不沿用旧均值；默认环境不分配均值共享内存、不接受均值。
- 三图终止前观测/标量状态与未reset长回合镜像一致，显式reset和强制地图替换通过。Serial、每worker一个/多个环境路由、交替有/无均值、错误输入及旧环境兼容通过；真实地图两种backend×两种timeout模式采集→既有回放→303维网络历史重建通过。factory小更新仍通过；测试/编译产物未提交，未训练。

## 训练入口/checkpoint/评估重建已接入（CPU）
- 显式 `--fastdsac-network idm_drive_lstm_shared` 选择IDMDrive/新模型，并启用均值采集；复用既有PER/dense history和生命周期。首版校验固定64/256编码宽度、256/256循环宽度及无BC配置。
- schema7保存typed布局/模型、共享干路/target、四组优化器与scheduler；weights/resume保持原有重启契约。布局/版本不一致拒绝；旧架构不能直接resume到新架构，旧schema6仍可保存/推理。
- 评估只构造memory/actor；从checkpoint恢复容量及权重，HR/SP和WOSAC策略轨迹采样继续传均值。包装器补原生诊断/渲染委托，reset默认seed=0对齐Drive。未改90步/130回合/有效场景统计。
- 实际CLI配置CPU16 agent-slot短入口通过（PER＋dense history），周期/最终保存、weights/resume、优化器状态和采样动作/h/c/均值重建一致；错误元数据拒绝、旧共享schema6往返通过。HR/SP短fixture与WOSAC两步轨迹采样通过，不是完整评分/真实度评估；未测GPU/compile或吞吐。测试/产物未提交。

## 下一步
1. 接IDM参考目标/权重的回放与均值软正则，再进行整体check。当前入口仅实现新网络无正则流程，不能当作完整IDM方案或效果验证。

依据：详细需求在 Windows 工作区 `IDM_MOBIL方案.md` 和“11.16-11.21”聊天；3.0参考固定为 `Emerge-Lab/PufferDrive@73ffdcbbe8e0c37ad82e4785af84f42daba828be` 的 torch.py、drive.h、map_data.h。静态审核、CPU接口验证和训练效果必须分开陈述。


## 均值正则损失组件（CPU）
- `fast_dsac/idm_loss.py`：按分量计算SmoothL1(max(|mu-ref|-容忍值,0)/尺度)，纵向一项、横移/朝向两项取均值；参考和门控detach，关闭项在运算前屏蔽（包括NaN填充）。后续沿既有replay_mean应用PER权重/有效mask及独立纵横系数。
- 尺度/容忍值必须显式给出，未擅设训练默认；已向用户核对。横向两分量取均值是当前实现的归约约定。
- 解析损失/梯度、容忍区间零梯度、参考/权重无梯度、关闭项NaN和非法尺度检查通过。测试仅本地。尚未接目标/权重回放和Actor更新，仍不能宣称完整正则流程完成。


## 参考标签回放已接入（CPU）
- IDMDrive在动作执行前复制当前参考目标/纵横权重/帧，随该动作的原transition返回；collector按已有稳定ID/offset映射写入当前观测的标签，不使用reset后参考。
- 回放显式enable_idm_references后才分配三类标签（每位置24字节），worker视图共享原存储；uniform/PER沿原agent/slot索引取标签，PER重复位置沿原learning_inverse展开，dense history不把目标拼进观测。旧网络不分配这些字段。
- Serial源快照逐值对照、Serial/Multiprocessing×两种timeout采集回放、四槽环形覆盖、PER/dense标签映射与16 agent-slot入口通过；测试仅本地。正则仍未接Actor更新，尺度/容忍值尚无用户指定数值。
- 下一步：接显式配置及Actor均值损失，零系数保持无正则；未确定尺度时禁止启用非零正则，再做整体check。


## 已确认设计决定（2026-11-18）
- 用户确认先保留均值正则：执行采样动作，正则用当前Actor均值；不是成熟RL统一惯例，也不是安全保证。均值接近参考不约束每次采样偏差；保留原Q/熵/标准差学习，可能存在间接方差影响。
- SAC/TD3+BC/AWAC区别、来源及证据边界已写入实施文档；不将确定性TD3+BC作为随机策略只约束均值的直接证明。尺度/容忍值仍待定，正则关闭；本次仅文档更新。


## Actor均值正则已接入（2026-11-18，CPU）
- `--fastdsac-idm-lambda-x/y`默认0；`--fastdsac-idm-scales`和`--fastdsac-idm-tolerances`各需3个显式值，非零系数缺失尺度/容忍值会在创建环境前拒绝。仅IDM网络接受；当前没有推荐数值。
- 正则用当前Actor重新计算的均值，沿原inverse对齐参考标签，按原replay_mean应用PER权重/learning_mask，纵横独立系数；FP32误差项，参考和门控detach，原Q/熵/alpha及标准差主目标不变，共享干路仍critic-only。
- checkpoint保存独立正则配置并与full_args核对；旧无正则schema7缺省按0解释；加载默认继承保存配置，resume变更拒绝，weights可用于新实验。
- CPU：uniform非零更新、PER/dense真实地图16 agent-slot入口和配置保存/恢复通过；Actor阶段共享梯度为0，显式0与未配置的参数/alpha/RNG逐项一致，非法系数和非零缺尺度拒绝。测试数值仅fixture，不是推荐训练值；测试/产物不提交。
- 当前实现链路已接通，默认仍无正则；下一步整体check/返修及物理尺度候选值验证，未做GPU/compile、长闭环或正式训练验收。
