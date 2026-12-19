# training — 后羿模型 LoRA 微调资料

本目录包含官方训练包（B02_Houyi_TrainPack）的源码部分与复现步骤：

```
training/
├── README_TRAIN.md        训练包说明（环境、数据、训练命令）
├── requirements.txt       训练环境 pip 依赖
├── 操作步骤.md            在 12 GB 显卡机器上的完整操作步骤
├── configs/
│   └── data_config_2000.json   补齐后的数据配置（sample_len=2000）
├── tools/
│   ├── check_env.py       环境自检（已修复 configs["0"] 层级）
│   ├── fix_env.py         环境修复（base64 解码 bert_based __init__.py）
│   ├── verify_pack.py     训练包完整性校验
│   └── unpack.py          解压器（支持 --check CRC 校验）
└── SHA256_trainpack.txt   官方训练包 SHA256
```

**不随仓库分发**：训练包完整压缩档（约 860 MB，含官方 HDF5 数据集/模型）、「后羿」基础模型权重。

## 模型与任务

- 模型：`model_association.point_cc.model.bert_based.PointClassifyAndClusterModel`（点云分类与聚类分支）。
- 数据：每个样本 `points_in_areas (n, 2000, 64) float32`、`area_ids (n,) int32`、`area_masks (n, 2000, 12) bool`。
- 训练集 56 574 样本 / 验证集 7 204 / 测试集 7 042。
- 结果：LoRA adapter（r=8，target_modules = key/query/value）训练 6 epoch；test `classify_accuracy 0.9986` / `classify_recall 0.9963`（见 `best_weight/metrics.json`）。注意：该指标是官方数据集的分类指标，不等于比赛跟踪总分，且模型"认快不认慢"，实盘增益有限（见 docs/01 与 docs/05）。

## 复现步骤

1. 向组委会获取官方训练包并解压到原工作区，或使用 `tools/unpack.py` 的 `--check` 校验 CRC 后解压。
2. 安装 Python 3.12 + PyTorch 2.8.0 (cu128) + 依赖：`pip install -r requirements.txt`。
3. 用 `tools/fix_env.py` 修复 `bert_based` 导入问题（把 base64 编码的 `__init__.py` 写回）。
4. `pip install -e houyi/model_association`；运行 `tools/check_env.py` 自检。
5. 按 `README_TRAIN.md` / `操作步骤.md` 的命令启动训练，保存 checkpoint。
6. 推理时使用 `best_weight/` 中的 LoRA adapter（`adapter_config.json` 中 `auto_mapping` 指向基础模型类）。

完整细节见 `docs/03_训练与后羿微调.md`。
