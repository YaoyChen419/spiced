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
  /data/womd/training --split train --output /data/waymo-work-v7
# 在已编译 Drive 的训练环境执行发布。
python -m data_utils.waymo_batch publish \
  --output /data/waymo-work-v7 --destination /data/waymo3-published
python -m data_utils.waymo_batch check /data/waymo3-published/manifest.json
```

训练参数使用 `--env.map-format opengigaflow --env.map-dir /data/waymo3-published/train`。地图数量为该目录下的 BIN 文件数。发布目录还保存 `metadata` 中的完整 JSON 和转换报告，迁移时建议整体保留。

## 交通元素与目标关联

区域多边形已写入BIN，停止标志在源位置、受控车道和边界有依据时导出停止线，目标车道关联在最终BIN精度下离线计算。未确定的停止线和目标关联明确报告。具体字段、观测结构和兼容范围见 [分组观测说明](../../docs/grouped_observations.md)。

信号原始细分类仍保存在源Scenario和JSON；当前训练BIN沿用红／黄／绿映射，闪烁状态仍映射为unknown。只有旧BIN时，未导出的源信息无法完整恢复。

## 本次本地运行

使用本地两个真实原始场景：一条单场景转换和检查通过；另一条经过 TFRecord 批量转换、SPiCED reset、发布、manifest 检查通过。未执行全数据集转换。

## STRIVE 数据准备

转换与发布现在保留完整源 Scenario，包括因训练条件被筛除的可解析场景。新版转换需使用新的 v7 工作目录。地图数据要求、已有字段、路线推导边界和待完成适配见 [STRIVE 数据说明](../../docs/waymo_strive_data.md)。
