# 网信杯 B02 · 目标检测跟踪

> 智能体应用赛道 B02 — 雷达点云多目标检测 / 跟踪，含后羿基础模型能力评估与 LoRA 微调
> 队伍：T001523 ｜ 2026 年 11–12 月

这是一个完整、可复现的参赛工程归档：**从基础算法包开始，到自研合法的雷达点云跟踪器 v27，最终线上 61.59 分（11.26 规则修订后的合法路线）**；同时包含「后羿」基础模型的能力评测、LoRA 微调数据包与训练复现资料。

> ⚠️ 仓库里有一部分历史版本（v4/v5/v9/v11 等）是在 11.26 规则修订前提交的，它们利用过"批号共享/复用"拿到过 72.37、85.40、90.00 分，**修订后已作废**。这些文件仅作为实验记录保留，**不可用于提交**。合法版本是 v12–v27（v27 为最终版）。

---

## 1. 项目结果一览

| 版本 | 官方分 | 说明 |
|---|---|---|
| 探针 B | 56.76 | 全量上报 + 1-NN 接续；用于反解评分口径 |
| 探针 E | 66.25 | 确认门（≥3 圈）+ 停尸房 |
| v4 | 68.94 | 三个寿命参数重标定 |
| v5 | 72.37 | 停尸房"多领"+ 门限 6 km |
| v9 | 85.40 | ⚠️ 违规（每圈限起 2 条 + 12 km 复用） |
| v11 | 90.00 | ⚠️ 违规（全场景单批号） |
| v21 | 47.76 | 11.26 规则修订后合法首版 |
| v22 | 47.02 | 放宽输出门（早报） |
| v23 | 55.15 | 恢复全量上报（84% 的点） |
| v24 | 60.16 | 真·全量上报（100%） |
| **v27** | **61.59** | 停尸房领回旧号 + 修抑制次序 + 寿命 30 圈（**最终版**） |

本地评分器（同尺、304 点/圈）给出 v27 = 62.24，与官方偏差约 0.65，可作为提交前的预报器。详见 [docs/09_项目复盘.md](docs/09_项目复盘.md)。

## 2. 仓库结构

```
.
├── docs/                  资料与实验记录
│   ├── 01_赛题分析报告.md … 12_赛题任务详细描述_文本版.txt
│   └── evidence/          2026-12-05 在一台真实 Linux 机器上 Docker 实跑的日志与输出
├── src/                   ★ 最终参赛程序（v27）：协议客户端、serve.exe 运行时、跟踪算法
├── tests/selftest.py      离线自检（合成场景，不依赖数据 / docker）
├── Dockerfile / run.sh / run_client.sh / requirements.txt   Docker 运行链路
├── experiments/
│   ├── versions/          全部 38 个 algorithm_*.py（演示版、探针 B–M、v4–v27）
│   └── tools/             本地评分器 eval12、压力集 stresslib、评分口径、参数扫参、出包脚本…
├── training/              后羿模型 LoRA 微调训练包源码（配置、check_env、verify_pack、unpack）
├── best_weight/           已训练完成的 LoRA 权重（v2，epoch 5/6 最佳；5.5 MB）
├── reference/             官方算法交接包（B02）与官方代码样例包（participant_demo）文本资料
└── data/                  只放占位目录，**不随仓库分发官方数据/二进制**
```

## 2.1 上传到 GitHub

```bash
cd github_repo
git init
git add .
git commit -m "网信杯 B02 目标检测跟踪：v27 最终版 + 实验记录 + 后羿微调"
git branch -M main
git remote add origin https://github.com/<your-name>/<repo-name>.git
git push -u origin main
```

仓库内不含官方数据、`serve.exe`、大体积 zip 或 `.pyc`，可直接公开；若赛事规则对公开代码有额外限制，请先核对。`LICENSE`（MIT）与 `NOTICE.md` 声明了自研代码与官方参考资料的许可边界。

## 3. 快速验证（无需下载数据，CPU 即可）

```bash
# 依赖只有 numpy（Docker 内验证版本 numpy==2.5.5；>=1.26,<3 也可以）
python -m pip install -r requirements.txt
python tests/selftest.py
```

自检覆盖：合法批号规则（同圈同一批号最多一个输出点、批号不复用）、目标起批与稳定跟踪、状态序列化往返。

跑本地评分器（需要一份训练 CSV，例如 `train_001.csv` 放到 `data/raw/`）：

```bash
python experiments/tools/eval12.py algorithm_v27 train_001 0.0   # 原始杂波密度（190 点/圈）
python experiments/tools/eval12.py algorithm_v27 train_001 0.6   # 补密到 304 点/圈（对齐平台 .dat）
```

输出 `hold / far / frag / time / cont / TOTAL` 与三条合规检查计数（`V_multi / V_shared / V_gap`）。

## 4. 运行最终版（需要自备官方数据与二进制）

仓库**不包含**：官方训练/验证 CSV 与 `.dat`、官方数据收发软件 `serve.exe`、官方 `.hdf5` 数据集与「后羿」基础模型权重。它们来自赛事官方向量，请自行获取并按以下位置放置：

| 放置路径 | 内容 |
|---|---|
| `data/raw/*.csv` | 官方训练数据（train_001/031/111/161/181.csv） |
| `data/inputs/*.dat` | 官方验证集（加密 `.dat`，仅评测用） |
| `data/official/serve.exe` | 官方数据收发软件（Windows PE；Linux 下 Wine 运行） |
| `data/handoff/` | （可选）官方交接包解包后的 HDF5 数据 |
| `reference/houyi/` | （可选）「后羿」开源模型仓库（训练用） |

Docker 运行链路（在 Linux x86_64 + Docker 上约 5–12 分钟构建，1.1–1.4 GB 镜像）：

```bash
docker build -t t001523:v27 .
docker run --rm -v "$(pwd)/out:/output" t001523:v27
```

`Dockerfile` 会把 `data/inputs/*.dat` 复制进镜像 `/input/`，`run.sh` 启动 `serve.exe`（Wine）与协议客户端，结果写到 `/output`。真实环境验证记录见 [docs/evidence/](docs/evidence/README.md) 与 [docs/08_初赛包提交与验证.md](docs/08_初赛包提交与验证.md)。

> 证书/密钥类文件不在仓库中；请勿把个人机器上的用户名路径或私密数据提交到公开仓库。

## 5. 算法要点（v27）

- 状态：卡尔曼滤波 `[x, y, z, vx, vy, vz]`；量测噪声 R 与马氏门限按经验整定。
- 关联：按马氏距离贪心一对一分配，欧氏门限随丢失圈数放宽。
- 起批：三点链起批（首段位移 ≤ 700 m 且链端 SNR ≥ 0.30），带近期新生点缓冲与迟到认领。
- 兜底：未关联的点以新批号起批 —— **保证全量上报**（每个当圈点迹都会输出并带一个批号）。
- 生命周期：`COAST_MAX = 30`；停尸房保留近期航迹，用放宽的距离/速度门领回旧批号（同一批号仅领回同一目标）。
- 合规：同一批号只对应一个目标、不复用给其他目标、同圈同一批号最多一个输出点。
- 速度：单圈算法耗时约 10–15 ms，平均 242 ms/圈（含 serve.exe 交互）。

细节见 [docs/11_参赛程序说明_v27.md](docs/11_参赛程序说明_v27.md) 与 [docs/04_规则修订与合法路线.md](docs/04_规则修订与合法路线.md)。

## 6. 后羿基础模型与微调

「后羿」是官方提供的小目标雷达点云模型（`model_association.point_cc.model.bert_based`），我们做了：

1. **能力评测**：逐点 AUC 0.8659（SNR 单特征 0.8084），但"认快不认慢"（50–75 m/s 航迹检测率 85–96%，2–7 m/s 航迹 0–33%）；58.5% 的真目标点 prob<0.05，不能直接当判别器。
2. **微调**：用官方训练包加了 3 处修复（`check_env.py` 配置层级、`data_config_2000.json` 补齐、`bert_based` 相对导入），在 12 GB 显卡上训练 6 个 epoch，保存 LoRA adapter（`best_weight/`）。测试集 `classify_accuracy 0.9986`、`classify_recall 0.9963`（详见 `best_weight/metrics.json`）。
3. 训练与复现资料见 [docs/03_训练与后羿微调.md](docs/03_训练与后羿微调.md) 与 [training/README.md](training/README.md)。

## 7. 目录说明

- [docs/README.md](docs/README.md)：文档索引与阅读路径。
- [experiments/README.md](experiments/README.md)：历史版本与工具的迁移说明（旧 `D:\网信杯\...` 绝对路径已改写为仓库内相对路径，见 `experiments/tools/_b02_paths.py`）。
- [training/README.md](training/README.md)：训练包内容、环境与步骤。
- [data/README.md](data/README.md)：需要自备的数据清单与目录约定。
- [reference/README.md](reference/README.md)：官方交接包与代码样例包说明。
- [best_weight/README.md](best_weight/README.md)：LoRA 权重说明。

## 8. 许可证与致谢

- 本仓库自研代码与文档：MIT License（见 `LICENSE`）。
- `reference/` 下的官方资料（算法交接包、代码样例包、赛题 PDF 文本）版权归赛事组委会所有，按原许可（Apache-2.0，见 `reference/participant_demo/LICENSE-Apache-2.0.txt`）与赛题说明使用，仅作学习记录用途；详见 `NOTICE.md`。
- 训练数据、验证 `.dat`、`serve.exe`、基础模型权重未随仓库分发。
