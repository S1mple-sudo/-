"""跟踪主流程：严格三点起批 + M/N 维持 + JPDA + IMM + 边界抑制 + 自适应候选数。

这是 MATLAB 参考实现 (matlab/b02_stage2.m) 的等价 Python 版本，
唯一的算法差异：默认不带 quality / reconnect 两个模块（实验证明在本题评分下无效，
见 docs/03_实验结果与结论.md），需要时可以按文档再加。

移植到 PyTorch 时，这个文件是"传统跟踪器"基线：神经网络检测/关联打分
应当作为 association 里 q 的额外因子接入（见 docs/04_PyTorch移植任务清单.md 第 3 步）。
"""
import time

import numpy as np

from .association import gate_and_price, greedy_match, jpda
from .filters import IMM
from .geometry import plots_to_cart

DEFAULTS = dict(
    dt=5.0, rmax=30000.0,
    gate=12.0,             # 卡方门（3 自由度），实验最优 12
    cap=5, cap_hi=25,      # 候选数上限；高杂波时放大到 cap_hi
    lam_cap=1.5e-11,       # 触发放大候选数的杂波密度门限
    s_r=60.0, s_xy=70.0, s_z=90.0,     # 量测噪声（米）
    confirm_hits=3, sustain_n=5, sustain_m=2, coast=5,
    init_gate=300.0, vmin=30.0, vmax=700.0,
    max_tracklets=300, max_tracks=20,
    boundary=True, pd=0.8, q_bank=(2.0, 60.0),
)


class Track(object):
    __slots__ = ('id', 'mu', 'xs', 'Ps', 'hh', 'miss', 'age', 't0', 'outc', 'nisE', 'tightE', 'qual')

    def __init__(self, tid, mu, xs, Ps, t):
        self.id, self.mu, self.xs, self.Ps = tid, mu, xs, Ps
        self.hh = [0, 0, 0, 0, 1]
        self.miss = 0
        self.age = 1
        self.t0 = t
        self.outc = 0
        self.nisE = 6.0        # 新息平方的滑动均值
        self.tightE = 0.35     # d²<4 的比例（关联紧密度）
        self.qual = 0.5        # 质量分，用于航迹表超限时淘汰


def run(plots, cfg=None, verbose=False):
    """plots: dict/list，逐圈的点迹。

    参数 plots: 序列，plots[t] 为 3 x n 的直角坐标量测（米）；长度 = 圈数。
    返回: (tracks_out, info)
        tracks_out: list of (circle_index, track_id, xyz(3,))
    """
    c = dict(DEFAULTS)
    if cfg:
        c.update(cfg)
    dt, R = c['dt'], np.diag([c['s_r'] ** 2, c['s_xy'] ** 2, c['s_z'] ** 2])
    imm = IMM(dt, c['q_bank'])
    T = len(plots)

    tracks = []
    tracklets = []           # 待验证的三点起批候选：pred / p1 / p3 / t
    next_id = 1
    out = []
    prevD = np.zeros((3, 0))

    ms = []
    for t in range(T):
        t0 = time.perf_counter()
        D = np.asarray(plots[t], dtype=float).reshape(3, -1)
        nD = D.shape[1]
        V = c['rmax'] ** 3 / 3.0 * 2 * np.pi * (np.cos(np.deg2rad(-2)) - np.cos(np.deg2rad(30)))
        lam = max(1e-14, (nD - len(tracks)) / V)
        cap_now = c['cap_hi'] if lam > c['lam_cap'] else c['cap']

        # ---- 预测 ----
        for trk in tracks:
            trk.mu, trk.xs, trk.Ps = imm.predict(trk.mu, trk.xs, trk.Ps)
            trk.age += 1

        nT = len(tracks)
        XC, PC = [], []
        for trk in tracks:
            xc, pc = imm.combine(trk.mu, trk.xs, trk.Ps)
            XC.append(xc)
            PC.append(pc)

        # ---- 门限 + 关联 ----
        cand, d2a, qa = [], [], []
        for k in range(nT):
            idx, d2, q, _ = gate_and_price(D, XC[k], PC[k], R, c['gate'], cap_now)
            cand.append(idx)
            d2a.append(d2)
            qa.append(q)

        if nT > 0 and nD > 0:
            beta, beta0 = jpda(cand, qa, nT, c['pd'], lam)
        else:
            beta = [np.zeros(len(x)) for x in cand]
            beta0 = np.ones(nT)

        if c.get('debug_range') and c['debug_range'][0] <= t <= c['debug_range'][1]:
            print('t=%2d nT=%d nD=%d lam=%.1e cap=%d | %s' % (
                t, nT, nD, lam, cap_now,
                ' '.join('[id%d n=%d b0=%.3f]' % (tracks[k].id, len(cand[k]), beta0[k])
                         for k in range(nT))))

        # ---- 更新 ----
        for k, trk in enumerate(tracks):
            hit = len(beta[k]) > 0 and beta[k].sum() > 0 and (1 - beta0[k]) > 0.5
            if not hit:
                trk.miss += 1
                trk.hh = trk.hh[1:] + [0]
            else:
                Z = D[:, cand[k]]
                trk.mu, trk.xs, trk.Ps = imm.update(trk.mu, trk.xs, trk.Ps, Z, R,
                                                    beta[k], beta0[k])
                trk.miss = 0
                trk.hh = trk.hh[1:] + [1]
                # 质量证据：用 β 最大的那个量测
                ip = int(np.argmax(beta[k]))
                dj = float(d2a[k][ip])
                trk.tightE = 0.8 * trk.tightE + 0.2 * (1.0 if dj < 4 else 0.0)
                trk.nisE = 0.8 * trk.nisE + 0.2 * min(dj, 40.0)

        # ---- 质量分（命中率 + 关联紧密度 + NIS）----
        for trk in tracks:
            nW = max(1, min(trk.age, c['sustain_n']))
            hit_rate = sum(trk.hh) / nW
            trk.qual = (0.30 * hit_rate + 0.25 * trk.tightE
                        + 0.25 * max(0.0, 1 - trk.nisE / 8.0)) / 0.80

        # ---- 生命周期 ----
        alive = []
        for trk in tracks:
            dead = False
            if trk.age >= c['sustain_n'] and sum(trk.hh) < c['sustain_m']:
                dead = True
            if trk.miss >= c['coast']:
                dead = True
            if c['boundary']:
                xc, _ = imm.combine(trk.mu, trk.xs, trk.Ps)
                if np.linalg.norm(xc[:3]) > 1.02 * c['rmax']:
                    trk.outc += 1
                    if trk.outc >= 2:
                        dead = True
                else:
                    trk.outc = 0
            if not dead:
                alive.append(trk)
        tracks = alive

        # ---- 三点起批 ----
        used = np.zeros(nD, dtype=bool)
        for k in range(len(tracks)):
            used[cand[k]] = True
        free = np.where(~used)[0]

        keep = []
        for tl in tracklets:
            if tl['t'] != t - 1:
                keep.append(tl)
                continue
            dd = np.linalg.norm(D - tl['pred'][:, None], axis=0)
            if dd.size == 0:
                keep.append(tl)
                continue
            jm = int(np.argmin(dd))
            if dd[jm] < c['init_gate'] and not used[jm]:
                v = np.linalg.norm(tl['p3'] - tl['p1']) / (2 * dt)
                if c['vmin'] <= v <= c['vmax']:
                    x0 = np.concatenate([D[:, jm], (D[:, jm] - tl['p1']) / (2 * dt)])
                    mu, xs, Ps = imm.init(x0[:3], x0[3:], 150.0, 120.0)
                    tracks.append(Track(next_id, mu, xs, Ps, t))
                    next_id += 1
                    used[jm] = True
                    continue
            keep.append(tl)
        tracklets = keep

        # ---- 生成新候选（两帧配对） ----
        free = np.where(~used)[0]
        if free.size and prevD.shape[1]:
            cands = []
            for jj in free:
                sp = np.linalg.norm(prevD - D[:, jj][:, None], axis=0) / dt
                for ii in np.where((sp >= c['vmin']) & (sp <= c['vmax']))[0]:
                    cands.append((jj, ii))
            if len(cands) > c['max_tracklets']:
                cands = cands[:c['max_tracklets']]
            for jj, ii in cands:
                p1, p3 = prevD[:, ii], D[:, jj]
                tracklets.append(dict(pred=2 * p3 - p1, p1=p1, p3=p3, t=t))
        tracklets = tracklets[-c['max_tracklets']:]
        prevD = D[:, free]

        # ---- 输出 ----
        if len(tracks) > c['max_tracks']:
            tracks.sort(key=lambda s: s.qual, reverse=True)   # 按质量分淘汰，避免假航迹挤掉真航迹
            tracks = tracks[:c['max_tracks']]
        for trk in tracks:
            xc, _ = imm.combine(trk.mu, trk.xs, trk.Ps)
            if c['boundary'] and np.linalg.norm(xc[:3]) > 1.02 * c['rmax']:
                continue
            out.append((t, trk.id, xc[:3]))
        ms.append(1000 * (time.perf_counter() - t0))

    info = dict(ms_mean=float(np.mean(ms)), ms_max=float(np.max(ms)),
                n_ids=len({o[1] for o in out}))
    if verbose:
        print('[tracker] %.1f ms/scan (max %.1f), %d tracks issued'
              % (info['ms_mean'], info['ms_max'], info['n_ids']))
    return out, info
