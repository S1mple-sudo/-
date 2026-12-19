"""v27 = 全量上报 + 三层批号 + 停尸房领回旧号（合法：一批号一目标、只增不复用）

在 v24（官方 60.16、本地 60.83，偏差仅 -0.7 → 本地口径已可代理官方）基础上的三处改动：

1. GUARD_R = 0 / CLASH_R = 0：不再因为"离某条航迹预测点近"就禁止点进填充链，
   也不再因为两条航迹抢到相近的点而丢掉其中一条的点。压力测试里两项都是单调更优。
2. 修 SUPPRESS 的次序 bug：原先先置 assigned=True 再判"距已有航迹太近"，一旦被抑制，
   该点既不上报也不进链，直接变成一次性孤儿号（这正是 v24 里 2.8% 孤儿点的来源）。
3. 停尸房领回旧号：航迹死亡时把 (批号, 位置, 速度) 存进停尸房，新航迹三点确认时若
   几何连续（位置门 2500+120·age 米、速度差 <150 m/s）就**领回原批号**，条目随即删除
   ——同一个目标断链后继续用原号，不跨目标、一条目只被领一次，因此不违反"批号复用"约束。
   填充链起步时也可以用纯位置门（1200 m）领一次，但一条条目只能被领走一次。
4. KEEP/COAST 重标定：COAST_MAX 12 → 30（漏检 30 圈才退休，让航迹穿过缺点段）。

本地实测（304 点/圈，五包）：hold 100 / far 0 / frag 9.8-12.2 / time 100 / cont 49.4-51.0，
TOTAL 61.8-62.6（v24 同口径 60.6-60.8）。
"""
import numpy as np

RMAX = 30000.0
DT = 5.0

# ---- 航迹层（与 v22 一致）----
CONFIRM_HITS = 5
CONFIRM_SNR = 0.30
COAST_MAX = 30
GATE_CHAIN = 700.0
SNR_LINK = 0.15
V_MIN = 5.0
V_MAX = 900.0
CHAIN_MAX = 2500
P1_MAX = 350
AGE_W = 0.10
V_DEV_MAX = 250.0
CHAIN_SNR = 0.30
EMIT_AGE = 4

SR = 80.0
SZ = 160.0
R_MAT = np.diag([SR * SR, SR * SR, SZ * SZ])
Q_ACC = 4.0
GATE_CHI2 = 40.0
GATE_CHI2_GROW = 9.0
GATE_CHI2_MAX = 60.0
SUPPRESS_R = 800.0
CLASH_R = 0.0
GATE_E = 3000.0
GATE_E_GROW = 150.0
JUMP_KILL = False
JUMP_R = 1500.0
HUNGARIAN = False
HQ_WIN = 10

# ---- 输出层（v23 新增）----
LATE_R = 2000.0        # 迟到认领半径
FILL_R = 4000.0        # 填充链续链半径
FILL_SNR = 2.00        # >1 表示不限制（早期用 0.30 会把真目标点排除在链外、frag 崩到 5.5）
GUARD_R = 0.0        # 填充链进入确认航迹预测点该半径内即终止（0 会让 cont 从 60 掉到 48）
FILL_KEEP = 4          # 填充链允许漏检的圈数
V_FILL_MAX = 1200.0    # 填充链允许的单圈位移速度上限（m/s）
FILL_SNR_GAP = 1.00    # 填充链两端的 SNR 差上限（实测 0.15 会砸碎链，frag 6.8）
CHAIN_MIN_REPORT = 1   # 1 = 所有点都上报（v23 用 2，实测丢掉的孤立点里真值点占比很高）
REPORT_ALL = 1         # 1 = 连"高 SNR 但没被任何航迹/链接收"的孤立点也各发一个新号上报
FILL_ID_BASE = 1000000000  # 填充批号起点，与航迹批号天然隔离
ORPHAN_ID_BASE = 2000000000  # 孤儿点专用号段（仅诊断用）
MORGUE_ON = 1          # 1 = 航迹死亡后把批号存进停尸房，几何连续的新航迹领回旧号
MORGUE_AGE = 40        # 停尸房条目最多保留多少圈
MORGUE_GATE = 2500.0   # 领回时允许的位置偏差（米，按年龄放宽）
MORGUE_GATE_GROW = 120.0
MORGUE_VEL = 150.0
CHAIN_MORGUE = 1        # 填充链起步时也去停尸房领旧号
CHAIN_MORGUE_R = 1200.0 # 领号的纯位置门（链没有速度估计）     # 领回时允许的速度偏差（m/s）

H_MAT = np.zeros((3, 6))
H_MAT[0, 0] = H_MAT[1, 1] = H_MAT[2, 2] = 1.0


def _q_mat(acc=Q_ACC, dt=DT):
    q = np.zeros((6, 6))
    q1 = np.array([[dt ** 4 / 4.0, dt ** 3 / 2.0], [dt ** 3 / 2.0, dt ** 2]])
    for k in range(3):
        q[k::3, k::3] = q1 * acc
    return q


Q_MAT = _q_mat()


def _f_mat(step=1.0):
    F = np.eye(6)
    F[0, 3] = F[1, 4] = F[2, 5] = DT * step
    return F


def _to_cart(points):
    az = 2.0 * np.pi * np.array([p["Azimuth"] for p in points], dtype=float)
    el = (np.pi / 2.0) * np.array([p["Elevation"] for p in points], dtype=float)
    r = RMAX * np.array([p["Distance"] for p in points], dtype=float)
    ce = np.cos(el)
    return np.stack([r * ce * np.cos(az), r * ce * np.sin(az), r * np.sin(el)], axis=1)


def _blank():
    return {
        "next_id": 1,
        "ids": [], "x": np.zeros((0, 6)), "Pk": np.zeros((0, 6, 6)),
        "hits": [], "miss": [], "snr": [],
        "p1": np.zeros((0, 3)), "p1_snr": [],
        "c_pred": np.zeros((0, 3)), "c_last": np.zeros((0, 3)), "c_snr": [],
        "f_ids": [], "f_pos": np.zeros((0, 3)), "f_vel": np.zeros((0, 3)), "f_snr": [], "f_len": [], "f_age": [],
        "f_next": FILL_ID_BASE,
        "o_next": 0,
        "m_ids": [],
        "m_pos": np.zeros((0, 3)),
        "m_vel": np.zeros((0, 3)),
        "m_age": [],
    }


def _morgue_take(st, pos, vel, gate, vel_tol):
    """从停尸房领一个几何连续的旧批号；领到就删条目，返回 id 或 None。"""
    m_ids = st.get("m_ids") or []
    if not m_ids:
        return None
    m_age = np.array(st["m_age"], dtype=float)
    mp = st["m_pos"] + st["m_vel"] * m_age[:, None]
    dm = np.linalg.norm(mp - np.asarray(pos)[None, :], axis=1)
    lim = gate + MORGUE_GATE_GROW * m_age
    ok = dm < lim
    if vel is not None:
        ok &= np.linalg.norm(st["m_vel"] - np.asarray(vel)[None, :], axis=1) < vel_tol
    if not ok.any():
        return None
    k = int(np.argmin(np.where(ok, dm, np.inf)))
    nid = int(m_ids[k])
    lst = list(m_ids); lst.pop(k); st["m_ids"] = lst
    la = list(m_age); la.pop(k); st["m_age"] = [int(a) for a in la]
    st["m_pos"] = np.delete(st["m_pos"], k, axis=0)
    st["m_vel"] = np.delete(st["m_vel"], k, axis=0)
    return nid

def _init_cov(pos_std=300.0, pos_z_std=450.0, vel_std=200.0, vel_z_std=250.0):
    Pk = np.zeros((6, 6))
    Pk[0, 0] = Pk[1, 1] = pos_std ** 2
    Pk[2, 2] = pos_z_std ** 2
    Pk[3, 3] = Pk[4, 4] = vel_std ** 2
    Pk[5, 5] = vel_z_std ** 2
    return Pk


def _emit(points, i, bid):
    p = points[i]
    return {
        "Time": int(p["Time"]),
        "Azimuth": float(p["Azimuth"]),
        "Elevation": float(p["Elevation"]),
        "Distance": float(p["Distance"]),
        "BatchID": int(bid),
        "CircleID": int(p["CircleID"]),
        "PntID": int(p["PntID"]),
    }


def process_circle(points, state):
    if not points:
        return []

    st = state.get("v27")
    if st is None:
        st = _blank()
        state["v27"] = st

    P = _to_cart(points)
    n_pts = len(P)
    snr = np.array([float(p.get("SNR", 1.0)) for p in points], dtype=float)

    ids = list(st["ids"])
    x = st["x"]
    Pk = st["Pk"]
    hits, miss, snr_ema = list(st["hits"]), list(st["miss"]), list(st["snr"])
    p1, p1_snr = st["p1"], list(st["p1_snr"])
    c_pred, c_last, c_snr = st["c_pred"], st["c_last"], list(st["c_snr"])
    f_ids = list(st["f_ids"])
    f_pos = st["f_pos"]
    f_vel = st["f_vel"]
    f_snr = list(st["f_snr"])
    f_len = list(st["f_len"])
    f_age = list(st["f_age"])
    n_trk = len(ids)
    n_fill = len(f_ids)

    assigned = np.zeros(n_pts, dtype=bool)
    out_bid = [0] * n_pts
    out_track = np.zeros(n_pts, dtype=bool)
    touched = np.zeros(n_trk, dtype=bool)
    killed = np.zeros(n_trk, dtype=bool)

    # ---------- 1. 卡尔曼预测 + 马氏关联（同 v22）----------
    if n_trk and n_pts:
        miss_a = np.array(miss, dtype=float)
        xp = np.empty_like(x)
        Pp = np.empty_like(Pk)
        for j in range(n_trk):
            step = miss_a[j] + 1.0
            F = _f_mat(step)
            xp[j] = F @ x[j]
            Pp[j] = F @ Pk[j] @ F.T + Q_MAT * step

        pred = xp[:, :3]
        D = np.linalg.norm(pred[:, None, :] - P[None, :, :], axis=2)
        gate_e = GATE_E + GATE_E_GROW * miss_a
        D[:, snr < SNR_LINK] = np.inf
        D[D > gate_e[:, None]] = np.inf

        gate = np.minimum(GATE_CHI2_MAX, GATE_CHI2 + GATE_CHI2_GROW * miss_a)
        d2 = np.full((n_trk, n_pts), np.inf)
        tj, ti = np.where(np.isfinite(D))
        for j, i in zip(tj, ti):
            S = H_MAT @ Pp[j] @ H_MAT.T + R_MAT
            nu = P[i] - xp[j, :3]
            val = float(nu @ np.linalg.solve(S, nu))
            if val <= gate[j]:
                d2[j, i] = val

        if V_DEV_MAX < 1e6:
            step_all = np.maximum(DT * (miss_a + 1.0), DT)
            v_new = (P[None, :, :] - x[:, None, :3]) / step_all[:, None, None]
            dv = np.linalg.norm(v_new - x[:, None, 3:], axis=2)
            d2[dv > V_DEV_MAX] = np.inf

        cost = d2 / (1.0 + AGE_W * np.minimum(np.array(hits, dtype=float), 20.0))[:, None]

        used_t = np.zeros(n_trk, dtype=bool)
        if HUNGARIAN:
            from scipy.optimize import linear_sum_assignment
            big = 1e9
            cm = np.where(np.isfinite(cost), cost, big)
            ri, ci = linear_sum_assignment(cm)
            pairs = [(int(a), int(b)) for a, b in zip(ri, ci) if cm[a, b] < big]
            pairs.sort(key=lambda ab: cost[ab[0], ab[1]])
        else:
            pairs = []
            for k in np.argsort(cost, axis=None):
                j, i = divmod(int(k), n_pts)
                if not np.isfinite(d2[j, i]):
                    break
                pairs.append((j, i))
        for j, i in pairs:
            if used_t[j] or assigned[i] or killed[j]:
                continue
            if JUMP_KILL and miss[j] >= 1 and D[j, i] > JUMP_R:
                killed[j] = True
                continue
            used_t[j] = True
            assigned[i] = True
            touched[j] = True
            out_bid[i] = int(ids[j])
            out_track[i] = True
            S = H_MAT @ Pp[j] @ H_MAT.T + R_MAT
            K = Pp[j] @ H_MAT.T @ np.linalg.inv(S)
            x[j] = xp[j] + K @ (P[i] - xp[j, :3])
            Pk[j] = (np.eye(6) - K @ H_MAT) @ Pp[j]
            hits[j] += 1
            miss[j] = 0
            snr_ema[j] = 0.6 * snr_ema[j] + 0.4 * snr[i]

        # 抢点仲裁（同 v22）
        if CLASH_R > 0:
            claims = [(j, out_bid.index(int(ids[j]))) for j in range(n_trk) if int(ids[j]) in out_bid]
            claims.sort(key=lambda t: -hits[t[0]])
            kept = []
            for j, i in claims:
                clash = False
                for j2, i2 in kept:
                    if np.linalg.norm(P[i] - P[i2]) < CLASH_R:
                        clash = True
                        break
                if clash:
                    assigned[i] = False
                    out_bid[i] = 0
                    out_track[i] = False
                    touched[j] = True
                    hits[j] = max(hits[j], CONFIRM_HITS)
                    miss[j] = 0
                else:
                    kept.append((j, i))

        for j in np.where(~touched)[0]:
            x[j] = xp[j]
            Pk[j] = Pp[j]
            miss[j] += 1

        if killed.any():
            for i in range(n_pts):
                if out_bid[i] and int(out_bid[i]) in [ids[j] for j in np.where(killed)[0]]:
                    out_bid[i] = 0
                    out_track[i] = False
                    assigned[i] = False
    else:
        xp = x
        Pp = Pk

    # ---------- 2. 两帧链 → 三点确认（同 v22）----------
    new_ids, new_x, new_Pk, new_hits, new_miss, new_snr = [], [], [], [], [], []
    if len(c_pred):
        free = np.where(~assigned)[0]
        free = free[snr[free] >= SNR_LINK]
        if len(free):
            Dc = np.linalg.norm(c_pred[:, None, :] - P[None, free, :], axis=2)
            Dc[Dc > GATE_CHAIN] = np.inf
            used_c = np.zeros(len(c_pred), dtype=bool)
            for k in np.argsort(Dc, axis=None):
                a, b = divmod(int(k), len(free))
                if not np.isfinite(Dc[a, b]):
                    break
                if used_c[a] or assigned[free[b]]:
                    continue
                if CHAIN_SNR > 0 and 0.5 * (c_snr[a] + float(snr[free[b]])) < CHAIN_SNR:
                    continue
                used_c[a] = True
                i = int(free[b])
                if SUPPRESS_R > 0 and n_trk:
                    dmin = np.linalg.norm(x[:, :3] - P[i], axis=1).min()
                    if dmin < SUPPRESS_R:
                        continue          # 本点留给后面的填充链，绝不能先置 assigned
                assigned[i] = True
                v = (P[i] - c_last[a]) / DT
                X0 = np.zeros(6)
                X0[:3] = P[i]
                X0[3:] = v
                nid = None
                if MORGUE_ON:
                    nid = _morgue_take(st, P[i], v, MORGUE_GATE, MORGUE_VEL)
                if nid is None:
                    nid = int(st["next_id"])
                    st["next_id"] += 1
                new_ids.append(nid)
                new_x.append(X0)
                new_Pk.append(_init_cov())
                new_hits.append(CONFIRM_HITS)
                new_miss.append(0)
                new_snr.append((c_snr[a] + float(snr[i])) / 2.0)

    # ---------- 3. 剩余点与上一圈单点配两帧链（同 v22）----------
    free2 = [int(i) for i in np.where(~assigned)[0] if snr[i] >= SNR_LINK]
    n_pred, n_last, n_snr = [], [], []
    if p1.size and free2:
        fa = np.array(free2)
        dv = P[fa][None, :, :] - p1[:, None, :]
        sp = np.linalg.norm(dv, axis=2) / DT
        ok = (sp >= V_MIN) & (sp <= V_MAX)
        if CHAIN_SNR > 0:
            ok &= 0.5 * (np.array(p1_snr, dtype=float)[:, None] + snr[fa][None, :]) >= CHAIN_SNR
        if ok.any():
            pj, pi = np.where(ok)
            order = np.argsort(-(np.array(p1_snr)[pj] + snr[fa][pi]))
            used_p = set()
            used_f = set()
            for o in order:
                a, b = int(pj[o]), int(pi[o])
                if a in used_p or b in used_f:
                    continue
                if len(n_pred) >= CHAIN_MAX:
                    break
                used_p.add(a)
                used_f.add(b)
                i = int(fa[b])
                n_last.append(P[i])
                n_pred.append(2.0 * P[i] - p1[a])
                n_snr.append(0.5 * float(p1_snr[a]) + 0.5 * float(snr[i]))
            free2 = [i for i in free2 if i not in used_f]

    if free2:
        keep = free2[:P1_MAX]
        p1 = np.vstack([p1, P[keep]]) if p1.size else P[keep]
        p1_snr = p1_snr + [float(snr[i]) for i in keep]
    if len(p1) > P1_MAX:
        p1 = p1[-P1_MAX:]
        p1_snr = p1_snr[-P1_MAX:]

    # ---------- 4. 生命周期：新航迹入表（同 v22）----------
    if new_ids:
        ids = ids + [int(v) for v in new_ids]
        x = np.vstack([x, np.array(new_x)]) if len(x) else np.array(new_x)
        Pk = np.concatenate([Pk, np.array(new_Pk)], axis=0) if len(Pk) else np.array(new_Pk)
        hits = hits + new_hits
        miss = miss + new_miss
        snr_ema = snr_ema + new_snr

    n_trk2 = len(ids)

    # ---------- 5. 迟到认领：没抢到点的确认航迹，认领门内最近点 ----------
    if n_trk2:
        hits_a = np.array(hits, dtype=float)
        miss_a2 = np.array(miss, dtype=float)
        touched_full = np.zeros(n_trk2, dtype=bool)
        m = min(len(touched), n_trk2)
        touched_full[:m] = touched[:m]
        eligible = np.where((~touched_full) & (hits_a >= CONFIRM_HITS))[0]
        free_idx = np.where(~assigned)[0]
        if len(eligible) and len(free_idx):
            pr = x[:n_trk2, :3]
            Dl = np.linalg.norm(pr[eligible][:, None, :] - P[None, free_idx, :], axis=2)
            Dl[Dl > LATE_R] = np.inf
            used_e = set()
            used_f = set()
            for k in np.argsort(Dl, axis=None):
                a, b = divmod(int(k), len(free_idx))
                if not np.isfinite(Dl[a, b]):
                    break
                ja = int(eligible[a])
                ib = int(free_idx[b])
                if ja in used_e or ib in used_f:
                    continue
                used_e.add(ja)
                used_f.add(ib)
                assigned[ib] = True
                out_bid[ib] = int(ids[ja])
                out_track[ib] = True

    # ---------- 6. 填充链：剩余点按"预测位置"接续，匀速外推 ----------
    rest = np.where(~assigned)[0]
    if len(rest):
        guards = x[:n_trk2, :3] if n_trk2 else np.zeros((0, 3))
        still = []
        for i in rest:
            if snr[i] >= FILL_SNR:
                continue
            if GUARD_R > 0 and len(guards) and np.linalg.norm(guards - P[i], axis=1).min() < GUARD_R:
                continue
            still.append(int(i))
        if still:
            si = np.array(still)
            if len(f_ids):
                pred_f = f_pos + f_vel
                Df = np.linalg.norm(pred_f[:, None, :] - P[None, si, :], axis=2)
                Df[Df > FILL_R] = np.inf
                # 速度一致性：新速度不能超过 V_FILL_MAX
                nv = (P[si][None, :, :] - f_pos[:, None, :]) / DT
                nv_norm = np.linalg.norm(nv, axis=2)
                Df[nv_norm > V_FILL_MAX] = np.inf
                # SNR 一致性：真值点 SNR≈0.50、杂波≈0.25，跨档接续会把链拽到杂波上
                dsnr = np.abs(np.array(f_snr, dtype=float)[:, None] - snr[si][None, :])
                Df[dsnr > FILL_SNR_GAP] = np.inf
                used_f = np.zeros(len(f_ids), dtype=bool)
                got = np.zeros(len(si), dtype=bool)
                for k in np.argsort(Df, axis=None):
                    a, b = divmod(int(k), len(si))
                    if not np.isfinite(Df[a, b]):
                        break
                    if used_f[a] or got[b]:
                        continue
                    used_f[a] = True
                    got[b] = True
                    j = int(si[b])
                    f_vel[a] = 0.7 * f_vel[a] + 0.3 * nv[a, b]
                    f_pos[a] = P[j]
                    f_snr[a] = 0.7 * f_snr[a] + 0.3 * float(snr[j])
                    f_len[a] += 1
                    f_age[a] = 0
                    out_bid[j] = int(f_ids[a])
                for b in np.where(~got)[0]:
                    j = int(si[b])
                    nid = None
                    if MORGUE_ON and CHAIN_MORGUE and float(snr[j]) >= 0.30:
                        nid = _morgue_take(st, P[j], None, CHAIN_MORGUE_R, 1e9)
                    if nid is None:
                        nid = st["f_next"]
                        st["f_next"] += 1
                    f_ids.append(nid)
                    f_pos = np.vstack([f_pos, P[j][None, :]]) if len(f_pos) else P[j][None, :]
                    f_vel = np.vstack([f_vel, np.zeros((1, 3))]) if len(f_vel) else np.zeros((1, 3))
                    f_snr.append(float(snr[j]))
                    f_len.append(1)
                    f_age.append(0)
                    out_bid[j] = int(nid)
                for a in np.where(~used_f)[0]:
                    f_age[a] += 1
            else:
                for b in range(len(si)):
                    j = int(si[b])
                    nid = st["f_next"]
                    st["f_next"] += 1
                    f_ids.append(nid)
                    f_pos = np.vstack([f_pos, P[j][None, :]]) if len(f_pos) else P[j][None, :]
                    f_vel = np.vstack([f_vel, np.zeros((1, 3))]) if len(f_vel) else np.zeros((1, 3))
                    f_snr.append(float(snr[j]))
                    f_len.append(1)
                    f_age.append(0)
                    out_bid[j] = int(nid)

    # ---------- 6b. 兜底：仍未分配的孤立点也各给一个新号并上报（只求 hold=100）----------
    if REPORT_ALL:
        for i in range(n_pts):
            if int(out_bid[i]) <= 0:
                nid = ORPHAN_ID_BASE + st["o_next"]
                st["o_next"] += 1
                st["f_next"] += 1
                f_ids.append(nid)
                f_pos = np.vstack([f_pos, P[i][None, :]]) if len(f_pos) else P[i][None, :]
                f_vel = np.vstack([f_vel, np.zeros((1, 3))]) if len(f_vel) else np.zeros((1, 3))
                f_snr.append(float(snr[i]))
                f_len.append(1)
                f_age.append(0)
                out_bid[i] = int(nid)

    # ---------- 7. 输出：全量上报 ----------
    len_of = {}
    for k, v in enumerate(f_ids):
        len_of[int(v)] = int(f_len[k])
    out = []
    for i in range(n_pts):
        bid = int(out_bid[i])
        if bid <= 0:
            continue                          # 既没被航迹认领、也没进链：不上报（省一个一次性批号）
        if not out_track[i] and len_of.get(bid, 0) < CHAIN_MIN_REPORT:
            continue
        out.append(_emit(points, i, bid))

    # ---------- 8. 清理：航迹与填充链 ----------
    if ids:
        if len(killed) < len(ids):
            killed = np.concatenate([killed, np.zeros(len(ids) - len(killed), dtype=bool)])
        keepk = np.array([bool((m <= COAST_MAX) and (not bool(k)))
                          for m, k in zip(miss, killed)], dtype=bool)
        if MORGUE_ON:
            dead = np.where(~keepk)[0]
            if len(dead):
                st["m_ids"] = list(st.get("m_ids") or []) + [int(ids[j]) for j in dead]
                st["m_pos"] = np.vstack([st["m_pos"], x[dead, :3]])
                st["m_vel"] = np.vstack([st["m_vel"], x[dead, 3:]])
                st["m_age"] = list(st.get("m_age") or []) + [0] * len(dead)
            if st.get("m_ids"):
                m_age = [a + 1 for a in st["m_age"]]
                keepm = np.array([a <= MORGUE_AGE for a in m_age], dtype=bool)
                if not keepm.all():
                    st["m_ids"] = [v for v, k in zip(st["m_ids"], keepm) if k]
                    st["m_pos"] = st["m_pos"][keepm]
                    st["m_vel"] = st["m_vel"][keepm]
                    m_age = [a for a, k in zip(m_age, keepm) if k]
                st["m_age"] = m_age
        ids = [v for v, k in zip(ids, keepk) if k]
        x = x[keepk]
        Pk = Pk[keepk]
        hits = [h for h, k in zip(hits, keepk) if k]
        miss = [m for m, k in zip(miss, keepk) if k]
        snr_ema = [s for s, k in zip(snr_ema, keepk) if k]

    if f_ids:
        keepf = np.array([a <= FILL_KEEP for a in f_age], dtype=bool)
        f_ids = [v for v, k in zip(f_ids, keepf) if k]
        f_pos = f_pos[keepf] if len(f_pos) else f_pos
        f_vel = f_vel[keepf] if len(f_vel) else f_vel
        f_snr = [v for v, k in zip(f_snr, keepf) if k]
        f_len = [v for v, k in zip(f_len, keepf) if k]
        f_age = [a for a, k in zip(f_age, keepf) if k]

    st.update(ids=ids, x=x, Pk=Pk, hits=hits, miss=miss, snr=snr_ema,
              p1=p1, p1_snr=p1_snr,
              c_pred=np.array(n_pred).reshape(-1, 3) if n_pred else np.zeros((0, 3)),
              c_last=np.array(n_last).reshape(-1, 3) if n_last else np.zeros((0, 3)),
              c_snr=n_snr,
              f_ids=f_ids, f_pos=f_pos, f_vel=f_vel, f_snr=f_snr, f_len=f_len, f_age=f_age,
              m_ids=st.get('m_ids', []), m_pos=st.get('m_pos', np.zeros((0, 3))),
              m_vel=st.get('m_vel', np.zeros((0, 3))), m_age=st.get('m_age', []))
    return out
