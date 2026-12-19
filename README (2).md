# Python 参考实现（numpy）

这是 `matlab/b02_stage2.m` 的逐模块等价实现，**不是最终提交代码**，用途有三：

1. 给 PyTorch 版提供可对照的算法基线；
2. 提供评测闭环（`b02.metrics` + `b02.selftest`），改一行就能看到五项指标变化；
3. 提供工程骨架（数据流、模块边界），往里换模型即可。

## 跑起来

```bash
pip install -r requirements.txt
python -m b02.selftest              # 4 档杂波
python -m b02.selftest --nc 300     # 单档
```

预期（与 MATLAB 同量级，场景独立采样所以不能逐位对比）：

```
nc     hold   far    frag   time   cont   TOTAL
10     73.8   100.0  87.5   65.0   77.0   78.0
60     70.0   68.1   87.5   90.0   72.4   77.8
150    49.4   0.0   100.0   35.0   52.0   52.2
300    55.0   0.0    83.3   72.5   54.6   58.6
```

## 模块对照

| Python | MATLAB | 说明 |
|---|---|---|
| `geometry.py` | `plots_to_cart` | 归一化极坐标 ↔ 直角坐标 |
| `filters.py` | `imm_predict` / `imm_combine` / `imm_update` | 两模型 IMM + CV 卡尔曼 |
| `association.py` | `jpda` / `gnn_match` | 门限、联合事件枚举、PDA 兜底 |
| `tracker.py` | `run_tracker` | 主流程 |
| `metrics.py` | `b02_score` | 官方五项指标 |
| `selftest.py` | `sim_scenario` | 场景仿真 + 一键评测 |

## 调参入口

`tracker.DEFAULTS` 里是全部参数，`run(plots, dict(...))` 可覆盖任意一项：

```python
out, info = run(plots, dict(gate=9, cap=10, rmax=rmax))
```

常用开关（目前**未实现**，需要时按 MATLAB 版补）：
- `qualify` 航迹质量分（实测对评分无影响，见 docs/03 第 4 节）
- `fastRe` morgue 断批重捕（实测触发 0 次，见 docs/03 第 5 节）
- `twoPoint` 两点起批（只在极高杂波有效，风险大）

## 已知差异

- 场景用 `numpy.default_rng`，与 MATLAB 的 `rng(20261112)` 不是同一批随机数。
- 簇杂波（雨/箔条）生成几何与 MATLAB 有差异，高杂波档分数偏低 10–15 分（**尚未对齐，待核对**）。
- **算法以 MATLAB 为准**；Python 版用于提供结构和闭环。

## 下一步接模型的位置

`association.gate_and_price()` 返回的 `q` 就是 JPDA 的几何似然。
把学习到的打分乘上去即可，例如：

```python
q = q * model.score(features)      # features: [Amp, SNR, 残差序列, 航迹命中率...]
```

详见 `../docs/04_PyTorch移植任务清单.md` 第 3 步。
