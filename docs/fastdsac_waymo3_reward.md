# SPiCED：3.0 BIN 与 OpenGigaFlow 奖励

以 `enhancedmap@30ea888a96b071f9208468e236764626d4be5a4c` 为起点。参数取自 SwanLab 实验 `FastDSAC-bcanchor30h-pa0.35-pb0.4-bu256-20261128-014402`。

## 启动

完整的拉取代码、依赖安装、编译和启动命令统一维护在 [README](../README.md#waymo-30-binfastdsac-使用步骤)。使用标准入口 `python -m pufferlib.pufferl train puffer_drive`，通过 `--env.map-dir`、`--env.num-maps`、`--fastdsac.anchor-path` 传入路径及地图数量。

正式配置保留 `anchor_lambda=0.001`。首次加载在原地图目录的 `.spiced_adapter` 中生成布局缓存，后续启动复用。评估地图通过 `--eval.map-dir` 独立传入，也需要使用 3.0 BIN。

## 当前实现

当前使用1661维分组观测，旧BC暂不处理，启动时关闭其正则。完整字段、地图转换与最小检查结果统一见 [分组观测说明](grouped_observations.md)。

动力学、选车、目标条件和FastDSAC更新配置沿用当前任务；奖励公式取自OpenGigaFlow d4e4d9e。交通控制奖励与观测共用受控车道关联。转换器保留原始Scenario和结构化JSON，STRIVE数据要求见 [数据说明](waymo_strive_data.md)。
