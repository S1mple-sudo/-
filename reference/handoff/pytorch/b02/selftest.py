"""仿真场景 + 自测入口。

跑法：
    python -m b02.selftest              # 默认 4 档杂波
    python -m b02.selftest --nc 300     # 只跑一档

生成的场景与 MATLAB 参考实现一致（同一套目标机动、杂波模型、检测概率），
用于在拿到官方数据集之前做算法回归。
"""
import argparse

import numpy as np

from .geometry import plots_to_cart
from .metrics import evaluate
from .tracker import run

# 目标初始状态 [x, y, z, vx, vy, vz]（米、米/秒）
TARGETS = [
    [9000, -7000, 1500, -90, 70, 1],
    [12000, 4000, 2200, 110, -45, 0],
    [-9000, 9000, 900, 70, -80, 2],
    [7000, -9000, 1300, 30, 120, 0],
]
PD = [0.92, 0.90, 0.55, 0.85]         # 检测概率（目标 3 是弱目标）
TURN_AT, TURN_RATE = 20, np.deg2rad(0.60)


def simulate(nc=10, T=40, dt=5.0, rmax=30000.0, seed=20261112,
             n_clusters=0, cluster_size=8):
    """返回 (plots_cart, truth(3,4T), rmax)。"""
    rng = np.random.default_rng(seed)
    X = [np.array(t, dtype=float) for t in TARGETS]
    truth = np.full((3, len(X), T), np.nan)
    sig_r, sig_az, sig_el = 60.0, np.deg2rad(0.30), np.deg2rad(0.50)

    plots = []
    for t in range(T):
        rows = []
        for i, x in enumerate(X):
            truth[:, i, t] = x[:3]
            if rng.random() < PD[i]:                     # 按 Pd 漏检
                p = x[:3]
                r = np.linalg.norm(p)
                az = np.arctan2(p[1], p[0]) + sig_az * rng.standard_normal()
                el = np.arcsin(np.clip(p[2] / r, -1, 1)) + sig_el * rng.standard_normal()
                rr = r + sig_r * rng.standard_normal()
                rows.append([np.mod(az, 2 * np.pi) / (2 * np.pi),
                             el / (np.pi / 2), rr / rmax])
        for _ in range(nc):                              # 均匀杂波
            rows.append([rng.random(),
                         rng.uniform(-2, 30) * np.pi / 180 / (np.pi / 2),
                         rng.uniform(0.05, 1.0)])
        for _ in range(n_clusters):                      # 簇杂波（雨/箔条）
            ca = rng.random()
            ce = rng.uniform(-2, 30) * np.pi / 180 / (np.pi / 2)
            cd = rng.uniform(0.1, 0.95)
            for _ in range(cluster_size):
                rows.append([np.mod(ca + np.deg2rad(0.6) / (2 * np.pi) * rng.standard_normal(), 1.0),
                             ce + np.deg2rad(0.6) * rng.standard_normal() / (np.pi / 2),
                             max(0.01, cd + 250 * rng.standard_normal() / rmax)])
        A = np.array(rows, dtype=float)
        plots.append(plots_to_cart(A[:, 0], A[:, 1], A[:, 2], rmax))

        # 目标运动：目标 2 在 TURN_AT 后开始盘旋
        for i, x in enumerate(X):
            if i == 1 and t >= TURN_AT:
                c, s = np.cos(TURN_RATE), np.sin(TURN_RATE)
                Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                x[3:] = Rz @ x[3:]
            x[:3] = x[:3] + dt * x[3:]
    return plots, truth, rmax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nc', type=int, default=None, help='单档杂波数；缺省跑 10/60/150/300')
    args = ap.parse_args()

    levels = [args.nc] if args.nc else [10, 60, 150, 300]
    print('%-6s %-6s %-6s %-6s %-6s %-6s %-6s' %
          ('nc', 'hold', 'far', 'frag', 'time', 'cont', 'TOTAL'))
    for nc in levels:
        ncl = 6 if nc >= 100 else 0
        plots, truth, rmax = simulate(nc=nc, n_clusters=ncl)
        out, info = run(plots, dict(rmax=rmax))
        m = evaluate(out, truth, len(plots))
        print('%-6d %-6.1f %-6.1f %-6.1f %-6.1f %-6.1f %-6.1f  (%.1f ms/scan, %d ids)'
              % (nc, m['hold'], m['far'], m['frag'], m['time'], m['cont'],
                 m['total'], info['ms_mean'], info['n_ids']))


if __name__ == '__main__':
    main()
