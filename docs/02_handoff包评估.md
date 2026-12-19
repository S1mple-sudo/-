# B02_Handoff_v1.0 评估与使用说明

> 评估日期：2026-11-17　评估人：DSH 分析　对象：`B02_Handoff_v1.0_20261117.zip`（786.9 MB → 解压 961 MB，30 个条目）

## 0. 一句话结论

**这个包里真正值钱的是 `dataset/`（后羿可直接训练的 HDF5，省 2–3 天管线），不是 `code/` 里的 MATLAB 跟踪器**。MATLAB 版本在我们已经验证过的同一把尺子上只有 **66.6 分**，低于已备好的探针 E（**69.7**）——但它赢在关联质量（frag 55.7 / cont 57.0），这正是探针 E 的短板，可以嫁接。

## 1. 包内结构

| 目录 | 内容 | 体积 | 价值 |
|---|---|---|---|
| `dataset/` | `train.hdf5`（56 574 样本）/ `validate.hdf5`（7 204）/ `test.hdf5`（7 042）+ 三个 `*_files.txt` + `split_manifest.csv` | 960 MB | ★★★★★ |
| `code/` | `b02_imm.m`（主算法，IMM+匈牙利）、`b02_ca_one.m`（第一版对照）、`b02_export_protocol.m`、两个画图脚本 | 32 KB | ★★★ |
| `results/` | 10 个包的 RAW/FILT 五项指标、train_001 协议格式航迹 CSV、2 张 PNG | 1.4 MB | ★★★ |
| `docs/` | `MATLAB_ALGORITHM.md`、`HDF5_DATASET.md`、`PACKET_SPLIT.md`、两个 json | 18 KB | ★★★★ |
| 根 | `README_HANDOFF.md`、`VERSION.json`、`CHECKSUMS.sha256` | — | ★★ |

版本冻结于 2026-11-17T16:55，SHA-256 清单齐全。

## 2. 数据集（重点）

```
points_in_areas  (n, 2000, 64)  float32
area_ids         (n,)           int32     # 12 个 30° 扇区之一
area_masks       (n, 2000, 12)  bool      # 每行属于哪些扇区
```

实测（validate 前 20 样本）：**padding 行用 NaN 填充**（整行全 NaN 占 83.6%），有效行数与 `area_masks` 完全一致（402/470/207…）；非零列集中在 0(Time) 1(AZ,弧度) 2(EL) 3(R,归一化) 4(Amp) 5(SNR) 6(Circle) 7(PointID) 8(Batch_ID) 24/25(X/Y) 42(径向速度) 49/52/53/54/55(后继点) 56/59/60。与 `radar_definition.PointFeatureIndex` 对得上。

- 切分：train 001–160 / val 161–180 / test 181–200，**包级不交叉**，200 个文件 SHA-256 互不重复；
- 标签：目标点占 train 18.4% / val 19.6% / test 16.3%，`-1` 未定点已剔除；
- 后继覆盖率 91.5%，缺的 8.5% 是航迹终点（不是漏标）；
- 9 列适配已做完：`Pt_Azi×360→度`、`Pt_El×90→度`、`RADIAL_SPEED` 由同 `Batch_ID` 相邻圈 `dR/dt` 填第 42 列、`PLOT_TYPE=0`；
- 单样本最大点数 1308（train）/1197（val）/1163（test），远低于 2000 上限。

**分布差异（重要）**：test（181–200）目标更稀疏、杂波更强、SNR 略低，与 train 不同分布（`目标点占比 0.1298 vs 0.1498`）。所以 test 分数天然低于 val，比较不同版本时要在**同一子集**上比。

## 3. MATLAB 基线：复算验证

用他们 `b02_imm.m::score_tracks` 的口径（`TT=真值第3圈`，`MT=该批号在全部输出中首次出现的圈`，`cont=该批号匹配到的总点数/(真值点数-2)`）复算他们的 `b02_imm_protocol_tracks.csv`：

| | hold | far | frag | time | cont | TOTAL |
|---|---|---|---|---|---|---|
| 交接包自报 | 73.73 | 72.04 | 56.13 | 72.98 | 57.02 | **66.55** |
| 我方复算 | 73.74 | 72.05 | 55.73 | 73.79 | 57.02 | **66.63** |

差 0.08 分 → **复算实现可信**。再用同一把尺子量我们自己的两版：

| 策略 | hold | far | frag | time | cont | TOTAL | 平台实测 |
|---|---|---|---|---|---|---|---|
| 探针 B（已交） | 100 | 0 | 9.75 | 100 | 29.01 | 57.75 | **56.76** |
| 探针 E（待交 v3） | 100 | 0 | 31.72 | 100 | 66.64 | **69.67** | — |
| MATLAB IMM（交接包） | 73.74 | 72.05 | 55.73 | 73.79 | 57.02 | 66.63 | — |

**读法**：MATLAB 用 "少报 + 真关联" 换来 frag 55.7 与 far 72；探针 E 用 "全报 + 弱关联" 换来 hold 100 + time 100 + far 0。两者总分钟路相逢。**混合路线理论值**：`30 + 0 + 0.2×55.7 + 20 + 0.2×57.0 = 72.5`，比现在的 69.7 还高 3 分，且 frag/cont 若能做到 70/75，总分可到 **79**。

## 4. 值得抄的三件事

1. **IMM 双 CA 模型**（q=0.05 平滑 / q=0.2 机动，转移矩阵 0.9/0.1）与**球坐标误差传播 R**：`σr=80 m, σaz=0.35°, σel=0.50°, R = J·diag(σ²)·Jᵀ`（各向异性、随距离变化）。我们目前是等速两步外推 + 各向同性噪声，换成这套能直接降预测误差 → 批号更稳。
2. **双门限**：关联门限 `SNR≥0.18`、起批门限 `SNR≥0.30`、三点起批要求三点均值 `≥0.32`。这解释了为什么"低门限关联 + 高门限起批"能同时保 hold 与压假起批。
3. **断批重捕**：morgue + 6 km 预测门 + 45° 速度方向一致性 —— 和我们探针 E 的"停尸房"是同一个思路，他们给了可用的门限值。

## 5. 别抄的三件事（他们撞过的墙）

| 尝试 | 结果 | 对我们的意义 |
|---|---|---|
| PDA 软关联 | 航迹被杂波拉偏，hold/cont 大幅下降 | 与交接包 docs/02 的结论一致，**别碰软更新** |
| IMM + CT 转弯模型 | 单包 hold 86 / time 96，但 **far 掉到 2**，总分 63.7 | 强动机模型只在能约束起批时才加 |
| 自适应门限（miss 后放宽） | time 上升但假航迹暴增，**far 72→27~36** | 别用"漏检放宽门" |
| 幅度似然硬门限 | 弱目标被提前删，hold/time 下降 | 与交接包"质量分不可分"的结论一致 |
| n20 / n40 过滤 | n20 不够、n40 太晚 | **n30 + 平均 SNR≥0.32 是甜点** |

## 6. 缺什么

- **没有 Python 实现、没有协议层、没有 Docker**——`b02_imm.m` 是 MATLAB 脚本，入口靠 `B02_FILE` 环境变量；
- **n30 过滤是离线后视镜**（攒够 30 点才输出），在线严格实时会掉分；他们自己在 README §1 注明了；
- **没有训练好的后羿权重**，只有数据和配置；训练要 GPU（本机无 NVIDIA 卡）；
- 验证/测试是 **CSV 包（161–200）**，不是平台打榜用的 5 个加密 `.dat`，所以 67.83 不能当官方分。

## 7. 给训练组员的接手指令

```bash
# 环境：Python 3.12 + torch 2.8.0+cu128 + transformers 4.47.0 + peft 0.18.1 + h5py
python model_association/src/model_association/point_cc/train_model.py \
    B02_Handoff_v1.0_20261117/dataset \
    <weight_save_dir> \
    --model-config <HouyiV2>/Model/model_config.json \
    --weight-ckpt-dir <HouyiV2>/Model \
    --lora --log-level INFO
```

- `dataset/` 已含 `train.hdf5` / `validate.hdf5` / `test.hdf5` / `collected_data_config.json`，可直接当 `dataset_dir`；
- 注意 `collected_data_config.json` 的 `time=80`（时间窗 16 圈）、`sample_len=2000`，与官方 `data_config.json`（time=100、sample_len=5000）不同——**训完推理时要用同一份 data_config**，否则触发 `must take value in range [0,1]`；
- 样本 2000 点、显存约 8 GB 量级，24 GB 卡够用。

## 8. 下一步（本地，不花打榜配额）

写 `algorithm_probe_f.py` = 探针 E + 三条嫁接：

1. 瞬时速度改用 **IMM(CA q=0.05/0.2)** 预测（先只改预测，不引入完整滤波）；
2. 贴标签时对"年龄大的航迹"给距离折扣（`cost = d / (1 + 0.02×hits)`），压住"新生的杂波航迹抢批号"；
3. 抑制克隆：新航迹若诞生在既有确认航迹预测点 600 m 内，不新建而直接并入。

目标：本地 frag 31.7 → 50+、cont 66.6 → 75+，总分 69.7 → **76+** 后再考虑动用手里的 14 次配额。
