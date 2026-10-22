# 2.5 均匀循环经验回放

> 当前更新：已接入32步片段PER并将容量设为262144；最新参数、修改边界及未验证项见 [flashsac_per.md](flashsac_per.md)。下文含该阶段的历史记录。

## 本轮边界

新增 `pufferlib/flashsac_replay.py`，入口提供 create_replay()。
create_collection(vecenv, models, args, replay) 显式接收同一个回放实例。
collection.step() 自己读取 replay.can_sample()，收集后先 replay.add，再更新官方奖励统计一次。
没有新增正式训练循环、损失、优化器、PER 或默认超参数。
只有静态代码检查，未导入算法、构造回放、运行仿真、前向、采样或测试。

## 原 PPO 记忆路径的源码事实

来源：main 的 pufferlib/pufferl.py。

- PuffeRL.evaluate() 在每个采集窗口开始清零采集 LSTM h/c。
- PuffeRL.train() 把 rollout_horizon 长度的片段送给 policy，state 显式为 lstm_h=None、lstm_c=None。
- 所以采集窗口和训练分段的记忆起点不同。rollout_horizon 默认 32，但不等于全局采集每 32 步清零。

本轮保留这种区别，不额外加入 burn-in、不把整个采集窗口改为一次长反传。
训练时对每个查询，从其所属的对齐训练片段起点重建前缀，以零状态走原 LSTMWrapper。
不会从随机采样位置直接清零，也不会使用旧参数产生的缓存 latent/h/c 代替当前网络前向。
当前观测和 bootstrap 查询分别定位自己的片段；跨片段时按相应片段的零状态起点处理。
重置前的虚拟最后观测沿旧场景的历史位置定位，不能改用新场景观测。

## 原生算法代码如何复用

直接调用固定版本的 TorchUniformBuffer：

1. 真实 n-step 运算调用原 `_get_n_step_prev_transition`。
   先按全局 ID 排好同一车辆的连续经验，再按时间位置组成张量批次。
   没有重写 reward discount、done 掩码、terminal/truncated 或 next_observation 选择的数学公式。
2. 原 TorchUniformBuffer 的环形写入、容量、预热门槛和 sample() 均匀采样继续使用。
   buffer_max_length / buffer_min_length / sample_batch_size / device_type 来自显式选择的官方配置。
3. 为避免把整段历史重复存进每个 TD 记录，原环形数组的 observation 字段存内部槽位索引。
   sample() 后立刻把索引还原为原始 observation/next_observation，并附加独立的循环上下文。
   索引不会进入网络、奖励统计或目标计算。

内部索引存储器使用 n_step=1，因为它接收的是已经由官方函数聚合过的 TD 记录。
**实际算法 n_step 仍是 RecurrentReplay.n_step / 原生配置值**，可能为 1 或 3。
后续官方 update_critic 的 gamma**n_step 必须读取真实原生配置，不能读取内部存储器的 1。
这是存储接口分层，不是把 3-step 算法降为 1-step。

官方 n-step 函数在调用后会修改首个输入字典，所以本适配先组成独立的批次字典，
不会污染仍被其他重叠历史引用的原始经验。

## 原始历史及生命周期

- 每个全局 ID 记录自己的 collection_id 和原始观测顺序。
- memory_start 只用于真实采集窗口切换；缺失开始标记时明确报错，不编造历史。
- 无效/已移除行仍可作为共同 LSTM 的上下文，因为采集 LSTM 也前向过这些位置。
- 这些行不会作为学习样本、奖励统计样本或 buffer 预热经验计数。
- native n-step 队列仍保持同一 ID 的时间顺序，done 的处理交给原函数。
- n-step 在首个 done 之前若遇到无效经验缺口，不产生学习样本；done 之后的占位尾部仍由原函数的 done 掩码切断。
- 采集端保留 context-only 的 masked 行，valid 明确同时受原 mask 与终止后占位规则约束。
- 环形槽位覆盖后，旧记录释放其历史引用；当前窗口及尚待成熟的 n-step 仍保留必要引用。
- 所以容量表示有效 TD 记录数，不是原始历史总字节上限。前缀和待成熟数据另有内存开销。

原始观测按显式 buffer_device_type 保存，没有自动把 GPU 配方转成 CPU 缓冲，
也没有因原观测维度大而偷偷降低回放容量或 batch。
实际内存和吞吐尚未测量，最终配置时需要计入这些接口成本。

## 当前/下一观测上下文

自然重置/换地图：next_observation 使用导出的旧场景最后观测，保留旧历史。
普通步骤：下一个同 ID 动作的发送元数据确认是否开始新采集窗口，随后确定 bootstrap 的历史位置。
因此普通步骤的 TD 记录可能额外等待一次同 ID 返回，才进入可采样区域。
这项接口延迟不改变 n-step 回报公式，预热计数只使用已成熟、上下文完整的真实记录。
训练结束时未完成的尾部不会伪造后续经验来填满 n-step 或上下文。

## 样本与模型接口

sample() 返回 RecurrentSample：

- batch：官方格式的原始 observation/action/reward/terminated/truncated/next_observation。
- current / next：按各自片段起点打包的 RecurrentContext。
- sample.to(device)：统一移动原始数据及上下文；没有在回放中提前编码。
- context.state()：给共同 LSTM 的零起点状态和上下文。
- RecurrentContext.concatenate(current, next)：对应官方当前+下一观测的联合前向顺序。

SharedDriveLSTM.training_features() 复用原 wrapper 前向，再只取各查询真实位置的 latent。
右侧 padding 不进入原生 actor/critic 头、BatchNorm、loss 或奖励统计。
上下文前向返回的 padded 最终 h/c 不用于下一个查询；每个查询独立重建自己的对齐前缀。
同一 raw context 交给 actor、两个 critic 和 target 的独立共同组件，用各自当前参数计算。

采样单元仍是均匀的有效 transition，sample_batch_size 保持原生值，不把它换成“片段数”。
辅助上下文长度不是 n-step 长度，也不是新增 UTD 参数。

## 使用顺序（后续循环接入时）

```python
models = create_models(vecenv, args)
replay = create_replay(vecenv, args)
collection = create_collection(vecenv, models, args, replay)
collection.reset(args['train']['seed'])
# 原平台采集窗口开始时调用 collection.begin_collection()；reset 已建立第一个窗口。
transition = collection.step()
if replay.can_sample():
    sample = replay.sample()
    # 2.6 接原生更新；这里不另写学习逻辑。
```

replay 不重复更新 reward normalizer，学习时仍需复用 collection.normalizer 调用官方 normalize_rewards。
不直接暴露内部索引存储器的 save/load；第三步保存恢复必须连同原始历史和索引关系一起设计。
JAX 导入依赖仍待处理，当前入口仍禁止正式训练。

## 静态检查与下一步

本轮检查：Python 语法、工厂与采集调用关系、原生函数调用和固定官方文件哈希。
未运行任何功能或性能测试，不能把代码接通等同于正确运行或公平性已验证。
下一步 2.6：在正确上下文输入边界调用原生 update，接官方优化器、温度/target 更新与原平台采集循环。
