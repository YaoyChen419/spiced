# 面向 STRIVE 长尾任务的 Waymo 数据

## 数据组织

保持 Waymo 坐标、身份和时序可追溯，后续按本项目地图格式适配 STRIVE。原作使用 nuScenes 数据和地图；其训练代码、预训练权重及输入格式不等同于本项目的 Waymo 数据。参考 [官方仓库](https://github.com/nv-tlabs/STRIVE) 和 [项目页](https://research.nvidia.com/labs/toronto-ai/STRIVE/)。

转换产物分三层：

1. `source_scenarios/<split>/<scenario_id>.pb`：原始 Scenario。批量转换在训练筛选前保存 TFRecord 负载；读取后可获得源地图、全部 track、全部有效位、完整原始灯态与时间戳。训练筛选不删除这个归档。
2. `metadata/<split>/<scenario_id>/`：结构化地图、场景、身份映射、宽度来源、转换报告和 `source_scenario.pb`。当前只有成功发布训练 BIN 的场景具有完整这一组派生文件；被筛除场景可从第一层重新生成所需格式。
3. `<split>/<scenario_id>.bin`：SPiCED 训练用投影，继续沿用 3.0 格式和现有地图适配器。

发布 manifest 的 `source_scenarios` 记录原始归档路径、划分、来源记录和训练筛选状态。`splits` 中的训练地图清单独立保存。只有解析成功且有合法场景 ID 的源记录能进入归档；文件损坏、无法解析或跨划分重复仍在转换清单中报告。若没有任何可发布训练地图，publish 不生成训练发布目录，原始归档仍保留在转换工作目录。

## 已保留的源信息

| 信息 | 保存位置和语义 |
| --- | --- |
| 场景与参与者身份 | 源 Scenario ID、原始 Track ID、源 track index、SDC、预测目标及 BIN 对应关系 |
| 坐标 | 源坐标、局部原点、yaw、单位；位置、朝向和速度可转换回源坐标 |
| 轨迹 | 所有源参与者的完整记录，逐帧位置、高度、朝向、速度、车身尺寸和有效位，完整时间戳及 current_time_index |
| 车道 | 中心线、源类型、限速、前后继、左右邻接及关联范围、标线与边界引用 |
| 区域 | 人行横道、减速带和 driveway 原始多边形，完整保留于源文件和 canonical JSON |
| 交通控制 | 停止标志源位置和受控车道；信号原始 0～8 类、逐帧状态和停止点 |
| 派生几何 | BIN 中使用的宽度、停止线和简化结果，质量／省略原因记录于报告 |

场景归档保留全部参与者。SPiCED 的每场景 32 个参与者、策略车选择和训练窗口仅作用于训练加载，不限制后续 STRIVE 读取原始场景。原始有效位必须保留：缺失状态不应在场景生成前直接补零或解释为静止。

## 目标车道和路线

已核对本仓库固定版本的官方 Scenario protobuf：Track 仅包含 `id`、`object_type` 和 `states`；没有源 route 或源目标车道 ID。地图提供前后继、左右邻接和几何，轨迹提供位置及朝向。

后续可复用这些信息，在最后有效目标位置进行车道匹配，结合航向、高度、宽度和轨迹连续性排除错误车道；多候选、非车道终点或无法匹配时保留未知状态，并输出候选与原因。完整 route 若从记录轨迹推导，应标注为推导结果，并区分沿车道前进与横向换道。当前车道图距离仅沿前后继计算，不能把它直接当成包含换道的完整导航距离。

未来任务改变目标时，目标车道关联应重新计算；未来对抗轨迹应作为新场景产物保存，不覆盖原始轨迹。最终任务身份、父场景、ego／攻击者／背景角色、可修改时间窗、初始条件和生成参数应随任务输出一起保存。这里约定语义，尚未实现 STRIVE 任务导入导出接口。

## 仍需完成的适配

- 可行驶区域：保留真实边界及车道宽度依据，后续为 STRIVE 生成同坐标系的可行驶掩码或距离场，并记录像素分辨率、范围、原点、方向和高度层。WOMD 未提供完整的 nuScenes 同款道路面，基于车道推导的区域必须标明来源，避免在路口、路肩或多层道路上错误连通。
- 停止标志：补齐有依据的停止线和受控车道，恢复训练 BIN 中的控制对象。
- 区域对象：让多边形进入训练可读取的地图表示与对应观测。
- 信号：保留源细分类，另为训练提供简化映射。当前训练 BIN 的闪烁状态会变为 unknown，需后续明确其训练规则。
- 观测：相对速度、车道／边界分组、灯态和停止线输入尚未在本次字段读取改动中实现。旧 BC 按用户要求暂不适配。
- 生成结果：在同一地图、时间轴和对象身份下写回，并检查车辆间碰撞、越界、动力学合理性及目标可达性。能保存地图数据不代表已经完成 STRIVE 网络训练或长尾任务生成。

## 转换版本和使用

新版批量转换版本为 `structured-bin-v6/batch-v6`，使用新的工作目录，避免复用缺少源归档的旧缓存。

```bash
.venv-convert/bin/python -m data_utils.waymo_batch convert \
  /data/womd/training --split train --output /data/waymo-work-v6
python -m data_utils.waymo_batch publish \
  --output /data/waymo-work-v6 --destination /data/waymo3-published-v6
python -m data_utils.waymo_batch check /data/waymo3-published-v6/manifest.json
```

训练仍传入 `/data/waymo3-published-v6/train`。迁移数据时请整体保留发布目录，包括 `metadata`、`source_scenarios` 和 `manifest.json`。现有 351 张旧 BIN 不会自动获得源归档；需从保留的 TFRecord／Scenario 重新转换。

## SPiCED 运行时读取

C 端现保留实际宽度、车道长度及累计弧长、交通控制受控车道、junction／phase、速度分区、车道图索引及完整距离矩阵。缺少可选段时保留缺失状态，不生成虚构宽度或相位。这些字段已经进入运行时结构，观测端需要再显式接入。

读取结果已与独立 Python BIN 读取器逐值比较，覆盖有无可选段；真实地图连续运行 130 步，观测和奖励均为有限值。本地检查脚本不纳入提交。
