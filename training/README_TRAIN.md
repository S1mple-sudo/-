# B02 后羿微调训练包

用于把「后羿」基础模型（HouyiV2 / BERT-8 层）微调成 B02 赛题的点迹目标分类 + 点-点相关性模型。
目标机器：**NVIDIA 显卡，12 GB 显存**，Windows 或 Ubuntu 均可。

---

## 1. 包里有什么

| 路径 | 内容 | 说明 |
|---|---|---|
| `dataset/train.hdf5` | 766 MB，**56 574** 个样本 | 训练集（CSV 包 001–160） |
| `dataset/validate.hdf5` | 93.5 MB，**7 204** 个样本 | 验证集（包 161–180）。**训练器只读 `train.hdf5` 与 `test.hdf5`，不读这一份**，留给你自己离线评估用 |
| `dataset/test.hdf5` | 100 MB，**7 042** 个样本 | 测试集（包 181–200），最后看一次 |
| `dataset/collected_data_config.json` | 数据配置 | **训练时必须放在 dataset 目录里**，程序按文件名找它 |
| `dataset/split_manifest.csv` 等 | 切分清单 | 记录哪个 CSV 包分到哪一集 |
| `houyi/HouyiBypassV2/` | 基础模型 + 推理代码（86 MB） | `Model/model.pth`（73.7 MB，18.4 M 参数）就是要微调的预训练权重 |
| `houyi/model_association/` | 训练代码（0.6 MB） | `src/model_association/point_cc/train_model.py` 是训练入口 |
| `houyi/route_tools-0.3.1-py3-none-any.whl` | 依赖 wheel | 官方包里的本地 wheel，pip 源上没有 |
| `configs/model_config_12g.json` | 12 GB 显存用的模型配置 | 唯一的改动是 `batch_size: 3 → 1`，其余与官方一致 |
| `configs/data_config_2000.json` | 与 HDF5 匹配的推理用 data_config | `sample_len=2000, time_step=80, time=80, elev 0–90, az −180~180`；**训练不读它，部署推理时用** |
| `tools/check_env.py` | 环境自检 | 训练前先跑，确认 CUDA / 显存 / 磁盘 / 依赖都对 |

不需要再去找别的文件：数据、权重、代码、配置、依赖**四件套都在这里**。

---

## 2. 安装（约 20 分钟，主要是下载 torch）

```powershell
# 1) Python 3.12 虚拟环境（官方推荐 3.12；3.10/3.11 也能跑）
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) PyTorch 必须用 cu128 轮子（RTX 50 系没有别的选择）
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128

# 3) 其余依赖
pip install -r requirements.txt
pip install houyi\route_tools-0.3.1-py3-none-any.whl
pip install -e houyi\model_association

# 4) 自检
python tools\check_env.py
```

`check_env.py` 会打印：torch 版本 / CUDA 可用性 / 显卡型号与显存 / h5py 能否打开 train.hdf5 / 一条样本的形状。
**如果它报 “CUDA 不可用”，先别往下走**——训练代码默认 `cuda=True`，没有 GPU 会直接报错。

---

## 3. 数据契约（务必对齐，否则必踩坑）

每个样本的形状与官方模型一致：

```
points_in_areas : (n, 2000, 64)  float32   # 2000 = 一个时间窗内最多多少个点
area_ids        : (n,)           int32     # 空间扇区编号（30° 一个扇区）
area_masks      : (n, 2000, 12)  bool      # 12 段 × 每段是否有下一圈
```

- 2000 行里 **83.6 % 是 NaN 填充行**，有效行数与 `area_masks` 严格对应；
- 非零列位置：0 时间、1 方位角（弧度）、2 俯仰角、3 距离（归一化）、4 幅度、5 SNR、6 圈号、7 点号、8 批号（>0 为目标）、24/25 为 X/Y、42 径向速度、49–55 为后继点指针；
- 单样本最多 1308 个有效点（train）——**所以 `sample_len` 不能小于 2000**，这不是随便填的。

> ⚠️ **配置必须成对使用**：`dataset/collected_data_config.json` 里 `sample_len=2000, time_step=80（16 圈）, normalization_factor.time=80`，
> 与官方 `Model/data_config.json`（`sample_len=5000, time=100`）**不一样**。
> 训练和推理都必须用**同一份** data_config，否则会报 `must take value in range [0,1]`。
>
> 注意两个文件的层级不同，别读错键：
> - **训练**读 `dataset/collected_data_config.json`，`sample_len` 在 **`configs["0"]`** 里面（顶层没有这个键）；
> - **推理**读扁平的 `data_config.json`，本包给的是 `configs/data_config_2000.json`（顶层直接有 `sample_len: 2000`）。

---

## 4. 训练命令（12 GB 显存版）

```powershell
python -m model_association.point_cc.train_model `
  dataset `
  weights `
  --model-config configs\model_config_12g.json `
  --weight-ckpt-dir houyi\HouyiBypassV2\Model `
  --lora `
  --log-level INFO
```

参数含义：

| 参数 | 作用 |
|---|---|
| `dataset` | 数据目录（含 train/test.hdf5 与 collected_data_config.json） |
| `weights` | 输出目录，会自动建 `weights\model-YYmmdd_HHMMSS\` 子目录 |
| `--model-config` | 12 GB 版配置（batch_size=1）。不传就找 `weight-ckpt-dir` 上级目录的 `model_config.json` |
| `--weight-ckpt-dir` | 基础权重目录（`Model/model.pth` 所在目录），作为 LoRA 的底座 |
| `--lora` | 只训 LoRA 适配器 + 分类/回归头（配置里 `modules_to_save=[classify_branch, regress_branch]`） |

LoRA 配置写在 `model_config.json` 的 `lora` 段：`r=8, alpha=16, dropout=0.1`，`target_modules=[query,value,key]`，
`use_dora=true`，`rank_pattern={query:32, key:16, value:8}`。**不要自己改这些**——改了就与官方权重不匹配。

**轮数**：训练脚本是 `for epoch in range(model_config.stop_epoch)`，命令行**没有** `--epochs` 之类的参数，所以轮数只能改 `configs\model_config_12g.json` 里的 `stop_epoch`（当前 125，官方给多卡集群的值）。12 GB 单卡建议改成 8–10，然后一个进程跑到底，**不需要逐轮手动启动**。

---

## 5. 12 GB 显存的现实预期（重要）

官方数据：`sample_len=5000` 推理约 24 GB，`3000` 约 8 GB，`1000` 约 2 GB。
本包是 `sample_len=2000`，**单卡推理约 5–6 GB，训练（batch=1）约 9–11 GB**——贴着 12 GB 的线，能跑但没有余量。

因此：

| 情况 | 处理 |
|---|---|
| 正常 | batch_size=1 直接跑，另开一个窗口 `nvidia-smi -l 2` 盯显存 |
| OOM（CUDA out of memory） | ① `set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`；② 关掉浏览器/其他占显存程序；③ 仍不行就把 `dataset` 换成只含 100–160 包子集的版本，样本数减半（OOM 与样本数无关，但能缩短单轮时间） |
| 训练太慢 | 全量 56 574 样本、batch=1 → 一轮 5.6 万步，**单轮约 3–5 小时**。官方 125 轮是给多卡集群的 |

**在 12 GB 单卡上不要追官方 125 轮**。建议的务实方案：

```powershell
# 只训分类+相关性（关回归头），8–10 轮，先看有没有收益
python -m model_association.point_cc.train_model dataset weights `
  --model-config configs\model_config_12g.json `
  --weight-ckpt-dir houyi\HouyiBypassV2\Model `
  --lora --freeze-regress-head --log-level INFO
```

然后按 `weights\model-*\validate_metrics*`（或日志里的 val 指标）判断：**分类 AUC / 相关性指标比底座有提升才继续**。
预期：8–10 轮 ≈ 1–1.5 天（含每轮验证），得到的是 LoRA 适配器（几十 MB），不是整个模型。

---

## 6. 训练完怎么用

产物目录里应有 `adapter_config.json`、`adapter_model.safetensors`、`data_config.json`（LoRA 三件套）。

接回赛题程序（`houyi/HouyiBypassV2` 的 `PlaybackTrackerApp`）：

```powershell
python main.py run-playback-tracker <data_dir> <model_weight_path> `
  --num-point-features 72 `
  --lora-weight-path <weights\model-xxxx> `
  --log-level INFO --save-dir <输出目录>
```

要点：

1. **`model_config.json` 始终从 `Model/` 读**，`data_config.json` 则**从 LoRA 目录读**——别搞混；
2. 推理显存按 `sample_len=2000` 算，约 5–6 GB，12 GB 卡留足余量；
3. 输出是 `point_class_probs`（每点目标概率）+ `point_corr`（点-点相关矩阵），**没有航迹**；
   要用它们做关联似然，接法见 `B02_Handoff_包评估.md` 与 `B02_赛题分析报告.md` §4.7：
   `q_kj ← N(ν; 0, S) · (point_corr · point_prob)^γ`，γ 做成开关，默认 0（等价于现行几何关联，可随时回退）。

---

## 7. 验收标准（别只看 loss）

| 指标 | 怎么看 | 及格线 |
|---|---|---|
| 分类指标（每轮自动在 `test.hdf5` 上评估） | `test_metrics.txt` / 训练日志 | ≥ 0.85（当前仅用 SNR 单特征是 0.808） |
| 点-点相关性 | 同上 | 比底座有提升即可 |
| 端到端 | 把 f_θ 接进跟踪器，在 train_001 上跑本地评分（口径已对齐平台，误差 1 分） | 总分 > 70.7（当前最好探针 F 的分数），且 150/300 杂波档不降 |

**注意**：验证集是 CSV 包 161–180，不是打榜用的那 5 个加密 `.dat`，所以这里的指标只能证明“模型学到了东西”，不能直接换算成榜分。榜分要靠 `_tools\submit.py` 打榜（每天 1 次、共 15 次，已用 1 次）。

---

## 8. 常见错误

| 报错 | 原因 | 处理 |
|---|---|---|
| `No module named model_association.bert_base`（或 `point_cc.model`） | ① 没 `pip install -e houyi\model_association`；② 在 `houyi/` 或 `houyi/HouyiBypassV2/code/` 里运行，`model_association` 被解析到了**另一个同名包**（推理代码那份没有 `train_model.py`） | 先 `cd houyi\model_association && pip install -e .`；训练**只在这个目录下**用 `python -m model_association.point_cc.train_model ...` 跑。注意模块名是 `bert_based`（带 d），仓库里没有 `bert_base` |
| `check_env` 报 `sample_len 不是 2000` | `collected_data_config.json` 的结构是 `{"configs": {"0": {...sample_len: 2000...}}}`，**顶层没有 `sample_len` 键**；旧版自检脚本读错了层级 | 用本包这一版的 `tools/check_env.py`（已修正为读 `configs["0"]`）。训练代码自己也是按 `configs` 读的，数据本身没问题 |
| `must take value in range [0,1]` | data_config 的归一化系数与数据量程不匹配 | 训练用 `dataset/collected_data_config.json`，推理用 `configs/data_config_2000.json`，不要换成官方 `Model/data_config.json`（那份是 5000/100） |
| `CUDA out of memory` | 显存贴线 | 见第 5 节 |
| `No module named model_association` | 没做 `pip install -e houyi\model_association` | 补装 |
| `No module named route_tools` | wheel 没装 | `pip install houyi\route_tools-0.3.1-py3-none-any.whl` |
| 找不到 `collected_data_config.json` | 它必须在 dataset 目录里 | 本包已按此摆放，别移动 |
| 训练完推理报 shape 不匹配 | 训练/推理用了不同 data_config | 统一用 `configs/data_config_2000.json` |

---

*生成时间：2026-11-17 ｜ 数据来源：组委会 `B02_Handoff_v1.0_20261117` + 官方后羿发布包*
