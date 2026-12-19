"""赛题五项指标的官方算法（与 docs/01 的公式一一对应）。

注意：这是"离线评测"用的，和跟踪器解耦；真实比赛由组委会的评估程序算。
"""
import numpy as np


def evaluate(out, truth, n_scans, dt=5.0, match_r=600.0):
    """out:   list of (circle, track_id, xyz)
    truth: array (3, n_targets, n_scans)
    返回 dict: hold / far / frag / time / cont / total 以及计数
    """
    nt = truth.shape[1]
    # 逐圈把真值点匹配到最近的输出点
    matched_id = np.zeros((nt, n_scans), dtype=int)
    by_scan = {}
    for (t, tid, p) in out:
        by_scan.setdefault(t, []).append((tid, p))

    for t in range(n_scans):
        items = by_scan.get(t, [])
        if not items:
            continue
        P = np.stack([it[1] for it in items], axis=1)
        ids = np.array([it[0] for it in items])
        for i in range(nt):
            d = np.linalg.norm(P - truth[:, i, t][:, None], axis=0)
            j = int(np.argmin(d))
            if d[j] < match_r:
                matched_id[i, t] = ids[j]

    hold_i, frag_i, time_i, cont_i = [], [], [], []
    TT = 3 * dt
    for i in range(nt):
        mv = matched_id[i]
        hit = mv > 0
        hold_i.append(hit.sum() / n_scans)
        ids_i = np.unique(mv[mv > 0])
        frag_i.append(1.0 / max(1, len(ids_i)))
        if len(ids_i) == 0:
            MT = TT + 50
        else:
            MT = min(min(o[0] for o in out if o[1] == k) for k in ids_i) * dt
        time_i.append(1 - max(min(MT - TT, 50), 0) / 50.0)
        if len(ids_i) == 0:
            mp = 0
        else:
            mp = max(int((mv == k).sum()) for k in ids_i)
        cont_i.append(min(1.0, mp / max(1, n_scans - 2)))

    truth_pts = nt * n_scans
    n_out = len(out)
    n_false = 0
    for (t, tid, p) in out:
        d = np.linalg.norm(truth[:, :, t] - p[:, None], axis=0)
        if d.min() >= match_r:
            n_false += 1

    m = dict(
        hold=100 * np.mean(hold_i),
        far=100 * max(0.0, 1 - n_false / truth_pts),
        frag=100 * np.mean(frag_i),
        time=100 * np.mean(time_i),
        cont=100 * np.mean(cont_i),
        n_out=n_out, n_false=n_false,
    )
    m['total'] = (0.3 * m['hold'] + 0.1 * m['far'] + 0.2 * m['frag']
                  + 0.2 * m['time'] + 0.2 * m['cont'])
    return m
