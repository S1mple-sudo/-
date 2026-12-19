# data — 数据放置说明（官方数据不随仓库分发）

本目录只保留空目录结构，供放置从赛事官方获取的数据：

```
data/
├── raw/        官方训练 CSV（train_001/031/111/161/181.csv 等）—— 本地评分、扫参用
├── inputs/     官方验证集 .dat（加密二进制，仅评测用）—— Docker 构建时复制到 /input/
├── official/   官方数据收发软件 serve.exe（Windows PE；Linux 下通过 Wine 运行）
└── handoff/    官方算法交接包解压后的数据（如已获取）
```

## 为什么需要这些文件

- `tests/selftest.py` 不依赖任何官方数据，可离线跑通。
- `experiments/tools/eval12.py` 需要 `data/raw/train_*.csv`；CSV 有 5 个官方训练包（约 54 MB）。
- Docker 端到端链路需要 `data/inputs/*.dat` 与 `data/official/serve.exe`；两者均为官方分发、不在本仓库内。
- 训练/微调需要官方训练包（含 HDF5 数据集）与「后羿」基础模型权重。

## 目录约定（脚本路径映射）

原工作区中的 `_x_train/data/` → 本仓库 `data/raw/`。工具脚本通过 `experiments/tools/_b02_paths.py` 完成映射，无需修改脚本。

程序只读入、不修改官方数据；请勿把官方数据再次分发到公开仓库（除非赛事许可明确允许）。
