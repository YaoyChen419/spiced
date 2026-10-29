# FastDSAC / SPiCED

当前操作入口和目录说明。分阶段记录原样归入 history/，不再与当前配置说明混排。

## 启动与调参

```bash
python -m pufferlib.pufferl train puffer_drive --agent fastdsac
```

平时只在 `pufferlib/config/ocean/drive.ini` 调整参数：

- `[env] [vec] [policy] [rnn] [train] [eval]`：复用原 SPiCED 环境、组件与平台设置。
- `[fastdsac]`：原生算法参数与用户批准的覆盖值。
- `[fastdsac_per]`：PER 参数。
- `[fastdsac_adapter]`：架构选择、平台单位映射和总 agent 槽预算取整规则。

仅选择 FastDSAC 时才读取后三个专属区；PPO 的配置及算法行为不受影响。`config.py` 继续保留原生 BaseArgs，日常调参无需改算法源文件。

### SwanLab

可选安装并登录 `swanlab` 后，用独立后端记录 FastDSAC：

```bash
python -u -m pufferlib.pufferl train puffer_drive --agent fastdsac \
  --train.device cuda --fastdsac.compile-mode default --eval.eval-interval 0 \
  --swanlab --swanlab-project spiced_self_play --swanlab-group fastdsac
```

与 `--wandb`、原生 `use_wandb=True` 和 `--neptune` 互斥，不初始化或同步到 W&B。
指标名、agentstep 横轴、日志计算和参数不变；本地 config.json、metrics.jsonl、原子检查点照常保存。
配置通过 SwanLab init 记录，指标通过 log(step=agent_steps) 上传，已有 .pt 通过 Run.save 上传，
不重新序列化模型。SwanLab SDK 须支持 Run.save 和 Run.finish(state=..., error=...)；
相关接口参考 https://docs.swanlab.cn/en/api/py-save.html 与官方 SDK Run.finish。
可用 `--swanlab-run-name` 指定新实验名称。当前只接通 FastDSAC train；
`--load-model-path` 继续读取本地模型，旧 `--load-id` 仍属于 W&B 下载接口，不能作为 SwanLab 实验 ID。
远程模型恢复需先下载 .pt，再使用原本地加载/恢复选项；不宣称 W&B artifact 版本管理已迁移。

启用视频评估时，保留 MP4，并生成 GIF 用于 SwanLab Video 展示（官方接口仅支持 GIF）。
正常结束或异常退出通过 SwanLab Run.finish 关闭；异常不标记为成功。
本轮仅源码与 AST 静态审查，未登录云端、运行测试、编译或训练，上传仍需服务器运行验证。

```bash
# 临时覆盖，仍由同一个项目入口处理
python -m pufferlib.pufferl train puffer_drive --agent fastdsac \
  --fastdsac.critic-hidden-dim 128 --fastdsac-per.per-beta-enabled False
```

`scripts/train_fastdsac_spiced.sh` 只是上述入口的兼容快捷方式，已不保存任何参数值。原两份固定 JSON 已并入 INI；用户自己提供的旧 `--fastdsac-config`、`--fastdsac-per-config` 仍可使用。

## 主要文件

```text
pufferlib/
├── pufferl.py                       # 统一 train/eval/sweep/grid/profile 等入口
├── config/ocean/drive.ini           # 平台、组件、算法及 PER 参数
├── drive_encoder.py                # 原 SPiCED Drive 编码器
├── observation_memory.py           # 公共 LSTM/Cell 组件
├── observation_history.py          # 公共历史树与前缀复用
├── ocean/
│   ├── drive/                      # 原生仿真、Python/C 绑定与渲染
│   └── benchmark/                  # 原生评估与指标计算
└── fast_dsac/
    ├── config.py                   # 原生参数声明
    ├── networks.py                 # 原生高斯 Actor / 双 Q
    ├── learner.py                  # 学习、优化器、目标更新
    ├── computation.py              # 回放计算与等价复用
    ├── models.py                   # Drive / LSTM 网络适配
    ├── collection.py               # transition / 循环采集适配
    ├── replay_adapter.py           # 原生回放接口
    ├── recurrent_replay.py          # 循环历史回放
    ├── prioritized_segments.py      # PER 片段与优先级
    ├── prioritized_replay.py        # PER 回放接线
    ├── settings.py                 # 参数映射、构造及恢复契约
    ├── train.py                    # FastDSAC 采集和学习调度
    ├── policy.py                   # 保存策略的推理接口
    ├── evaluate.py                 # 复用原评估器的隔离执行
    ├── checkpoint.py               # 完整保存与恢复
    └── tools.py                    # 原套件的算法适配
```

`utils.py` 另保留原生回放/归一化基础实现；算法包公开的 BaseArgs、build_fastdsac、Actor/Critic 等入口不变。

## 整理原则与兼容范围

- 把三份配置/架构控制模块归并到 settings.py；两份网络适配归并到 models.py；两份采集适配归并到 collection.py；实验/profile/工具适配归并到 tools.py；per_computation.py 改为 computation.py。
- 算法网络、损失、优化器、更新顺序、采样/记忆语义、原评估指标不改；当前批准参数保持不变。
- 统一 checkpoint schema 仍为5；旧受支持的 checkpoint、原生 JSON 和项目 CLI 保留。内部辅助模块的导入路径按上面的职责归并，不保留一组重复实现文件。
- Drive/LSTM/历史树、vector 后端、日志器、评估器、搜索器继续复用已有平台实现；不再复制另一套组件。
- 历史文档内容和校验和保留；当前使用说明见 [配置说明](configuration.md)、[训练参数](training-preset.md)、[日志语义](logging-contract.md)。来源及整理映射见 sources.json。

## 本轮验证

90 项函数体/类体与源码对照确认核心实现只调整导入位置；全部生效原生参数、PER、记忆和周期与整理前批准配置完全相同。20项小型回归通过；统一入口短程训练、旧策略加载/完整 learner 恢复、导出及 profile/sweep/grid/sanity 入口通过最小运行检查。没有启动200亿步正式训练或线上服务。

此前长训练、线上服务、可选 Carbs 原生优化器、C 浏览器 .bin 等未验收/不支持边界仍然保留，见 history/ 中的验收说明；整理没有把这些边界改写成已完成。

后续循环执行整改：训练改回整段融合nn.LSTM，采集保留共享参数LSTMCell；
无分叉历史一次packed调用，真实分叉通过不detach的末尾h/c连接非重复子段。
接口与静态核查边界见[配置说明](configuration.md#循环训练执行整改)。
此前运行验收针对整改前实现，不作为本次融合路径的运行证明；本次未跑测试、编译或训练。
