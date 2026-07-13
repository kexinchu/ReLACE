# 从1B数据集中下载额外的10M数据

本指南说明如何从text2image的1B数据集中下载额外的10M数据（索引10M到20M）。

## 方法1: 使用Python脚本（推荐）

```bash
cd /path/to/RoarGraph
python3 download_additional_10M.py
```

这将下载额外的10M向量并保存到 `data/t2i-10M/base.additional.10M.fbin`

### 可选：与现有10M数据合并

如果你想将额外的10M数据与现有的10M数据合并，创建一个20M的数据集：

```bash
python3 download_additional_10M.py --merge
```

这将创建 `data/t2i-10M/base.20M.fbin`，包含总共20M个向量。

## 方法2: 使用Shell脚本

```bash
cd /path/to/RoarGraph
bash download_additional_10M.sh
```

默认输出目录是 `data/t2i-10M`。如需指定位置：

```bash
OUTPUT_DIR=/path/to/t2i-10M python3 download_additional_10M.py
OUTPUT_DIR=/path/to/t2i-10M bash download_additional_10M.sh
```

## 数据格式

下载的文件遵循fbin格式：
- 前4字节：向量数量（uint32）
- 接下来4字节：向量维度（uint32）
- 后续数据：向量数据（float32数组）

每个向量的维度是200，每个向量占用800字节（200 * 4字节）。

## 下载的数据范围

- **起始索引**: 10,000,000（第10M个向量）
- **结束索引**: 20,000,000（第20M个向量）
- **向量数量**: 10,000,000
- **数据来源**: https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/base.1B.fbin

## 文件大小

- `base.additional.10M.fbin`: 约7.5GB（与现有的base.10M.fbin相同大小）

## 验证

下载完成后，脚本会自动验证：
- 向量数量是否正确（10,000,000）
- 维度是否正确（200）
- 文件大小是否正确

## 注意事项

1. 确保有足够的磁盘空间（至少8GB）
2. 下载时间取决于网络速度（文件约7.5GB）
3. 如果下载中断，可以重新运行脚本（会覆盖已存在的文件）
