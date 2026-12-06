# Waymo 3.0 转换器

复用 `YaoyChen419/PufferDrive3.0_bm` 的 `debug/waymo@d4e4d9e`：`data_utils/womd_to_opengigaflow3_map.py`、`data_utils/waymo_batch.py`、`data_utils/mirror_map_bin.py`、`tools/waymo_converter` 和 `waymo/canonical_schema`。源项目采用 MIT 许可，与本仓库根目录 LICENSE 相同。官方 Waymo protobuf 描述符的来源和许可见 `proto/README.md` 与 `proto/LICENSE`。

仅将批量发布时的环境加载改为本仓库 SPiCED Drive，使用当前普通选车规则检查 BIN 能否进入训练。BIN 格式保持 3.0，训练仍通过现有 map adapter 读取。

## 依赖

在单独的 Python 3.11 转换环境安装，避免修改训练环境。几何处理沿用 py123d 0.7.0、提交 `2a75cb6`；`PY123D_ROOT` 指向已有的该版本源码目录。

```bash
python3.11 -m venv .venv-convert
.venv-convert/bin/python -m pip install -r data_utils/waymo-converter-requirements.txt
.venv-convert/bin/python -m pip install --no-deps /path/to/py123d
```

## 单场景转换

```bash
.venv-convert/bin/python -m data_utils.womd_to_opengigaflow3_map \
  /data/womd/training.tfrecord-00000-of-01000 \
  --records 3 --split train --output /data/waymo-one-scene
.venv-convert/bin/python -m data_utils.waymo_batch check /data/waymo-one-scene
```

`--records` 从 0 计数，输出目录必须尚不存在。

## 批量转换和发布

```bash
.venv-convert/bin/python -m data_utils.waymo_batch convert \
  /data/womd/training --split train --output /data/waymo-work-v6
# 在已编译 Drive 的训练环境执行发布。
python -m data_utils.waymo_batch publish \
  --output /data/waymo-work-v6 --destination /data/waymo3-published
python -m data_utils.waymo_batch check /data/waymo3-published/manifest.json
```

训练参数使用 `--env.map-format opengigaflow --env.map-dir /data/waymo3-published/train`。地图数量为该目录下的 BIN 文件数。发布目录还保存 `metadata` 中的完整 JSON 和转换报告，迁移时建议整体保留。

## 当前数据边界及训练影响

- 停止标志：parser 保留源位置和受控车道，但没有建立停止标志对应的停止线。BIN 导出要求有停止线及依据，故记录 `no_supported_stop_line` 并省略。当前地图中该处罚无法触发；这属于转换流程尚未补齐的运行信息。
- 人行横道、减速带和 driveway：完整多边形保留在 canonical JSON，BIN 投影主动记录 `polygon_preserved_in_canonical` 并跳过。3.0 BIN 读写器和 SPiCED 适配器已有这些类型的表示能力，因此这是导出范围的缺口。当前策略看不到这些区域，也无法学习区域相关规则；现有奖励没有单独的人行横道礼让或减速带项。
- 信号灯：保留逐帧灯态时间轴，将 Waymo 原始 0～8 类映射为 unknown、red、yellow、green。箭头灯与圆灯按颜色合并，`FLASHING_STOP=7` 和 `FLASHING_CAUTION=8` 均映射为 unknown，未观测帧同样为 unknown。因此闪烁停止状态无法触发当前红灯处罚，方向和闪烁规则也无法表达。停止线几何不可靠的灯会被省略，原因写入 `signal_omissions`。
- 当前 SPiCED 观测仍为自车、周车和道路三组，没有逐帧灯态或交通控制对象输入。新增的奖励系数只说明处罚有多重。红灯判定能读取 BIN 状态并扣分，但策略无法直接观察灯色；这是当前迁移与任务学习的限制。迁入转换器不会自动补上这组观测。

已有 351 张 BIN 不会因代码迁入而补回内容。停止标志和区域需补齐转换步骤后重新转换；原始灯态和多边形可从附带 JSON 或原始 TFRecord 获取，只有 BIN 时无法完整恢复。

## 本次本地运行

使用本地两个真实原始场景：一条单场景转换和检查通过；另一条经过 TFRecord 批量转换、SPiCED reset、发布、manifest 检查通过。未执行全数据集转换。

## STRIVE 数据准备

转换与发布现在保留完整源 Scenario，包括因训练条件被筛除的可解析场景。新版转换需使用新的 v6 工作目录。地图数据要求、已有字段、路线推导边界和待完成适配见 [STRIVE 数据说明](../../docs/waymo_strive_data.md)。
