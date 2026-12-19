"""数据关联：门限、JPDA（迭代枚举）、GNN 兜底。

JPDA 的实现要点（对应 MATLAB 参考实现，修过一个递归共享变量的坑）：
  * 用**显式栈**做 DFS，不要用递归闭包 —— 递归嵌套函数会共享父作用域变量，
    循环变量被内层覆盖后，父层循环会读到错的 k，导致"已分配"事件全部丢失。
  * 权重用对数，避免 exp 下溢；事件数上限 4000，栈上限 3000。
  * 航迹数 > 6 或组合数 > 20000 时退化为逐航迹 PDA（工程兜底）。
"""
import numpy as np


def gate_and_price(D, XC, PC, R, gate, cap):
    """对每条航迹算门内候选。

    D: 3 x nD 量测；XC/PC: 该航迹组合预测；
    返回 idx (候选量测下标), d2 (马氏距离), q (似然密度)。
    """
    H = np.zeros((3, 6))
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0
    S = H @ PC @ H.T + R
    Si = np.linalg.inv(S)
    dS = abs(np.linalg.det(S))
    if D.shape[1] == 0:
        return np.array([], dtype=int), np.array([]), np.array([]), S
    nu = D - (H @ XC)[:, None]
    d2 = np.einsum('ij,jk,ik->i', nu.T, Si, nu.T)
    idx = np.where(d2 < gate)[0]
    if idx.size > cap:                                # 候选裁剪（复杂度熔断）
        idx = idx[np.argsort(d2[idx])[:cap]]
    q = np.exp(-0.5 * d2[idx]) / ((2 * np.pi) ** 1.5 * np.sqrt(dS))
    return idx, d2[idx], q, S


def _lse(a, b):
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    m = max(a, b)
    return m + np.log1p(np.exp(min(a, b) - m))


def jpda(cand, qall, nT, Pd, lam):
    """返回 beta(list of arrays) 与 beta0(array)。beta[k] 和为 1-beta0[k]。"""
    beta = [np.zeros(len(c)) for c in cand]
    beta0 = np.ones(nT)
    if nT == 0:
        return beta, beta0

    nCand = [len(c) for c in cand]
    if all(n == 0 for n in nCand):
        return beta, beta0

    # 组合爆炸兜底：逐航迹 PDA
    if nT > 6 or np.prod([1 + n for n in nCand]) > 20000:
        for k in range(nT):
            if nCand[k] == 0:
                continue
            q = qall[k]
            a = (lam / Pd) * max(1e-9, 1 - Pd)
            beta[k] = q / (a + q.sum())
            beta0[k] = a / (a + q.sum())
        return beta, beta0

    logq = [np.log(np.maximum(q, 1e-300)) for q in qall]
    nDmax = max(max(c) for c in cand if len(c) > 0) + 1
    acc = np.full((nT, nDmax), -np.inf)
    acc0 = np.full(nT, -np.inf)
    Zsum, best, nEv = -np.inf, -np.inf, 0
    lp0 = np.log(max(1e-12, 1 - Pd))
    lp1 = np.log(max(1e-12, Pd))
    llam = np.log(lam)

    cap = 3000
    sk = np.zeros(cap, dtype=int)
    sl = np.zeros(cap)
    su = np.zeros((cap, nDmax + 1), dtype=np.uint8)
    sa = np.zeros((cap, nT), dtype=int)
    sk[0] = 1
    top = 1

    while top >= 1:
        top -= 1
        ck, lw = sk[top], sl[top]
        us = su[top].astype(bool).copy()
        asg = sa[top].copy()
        if nEv >= 4000:
            break
        if ck > nT:                                   # 叶子：一个联合事件
            nEv += 1
            Zsum = _lse(Zsum, lw)
            best = max(best, lw)
            for k2 in range(nT):
                j = asg[k2]
                if j > 0:
                    acc[k2, j - 1] = _lse(acc[k2, j - 1], lw)   # 存的是 1-based
                else:
                    acc0[k2] = _lse(acc0[k2], lw)
            continue

        k = ck - 1                     # 深度是 1-based，数组下标是 0-based
        # 分支 1：该航迹不分配量测
        nlw = lw + lp0
        if nlw >= best - 45 and top < cap - 10:
            sk[top], sl[top] = ck + 1, nlw
            su[top] = us
            sa[top] = asg
            sa[top, k] = 0
            top += 1
        # 分支 2：分配给它门内的某个量测
        for jj in range(len(cand[k])):
            j = cand[k][jj]
            if us[j]:
                continue
            nlw = lw + lp1 + logq[k][jj] - llam
            if nlw < best - 45 or top >= cap - 10:
                continue
            sk[top], sl[top] = ck + 1, nlw
            su[top] = us
            su[top, j] = True
            sa[top] = asg
            sa[top, k] = j + 1        # 1-based，0 专用于“未分配”
            top += 1

    if not np.isfinite(Zsum):
        return beta, beta0
    for k in range(nT):
        for jj, j in enumerate(cand[k]):
            v = acc[k, j]
            if np.isfinite(v):
                beta[k][jj] = np.exp(v - Zsum)
        beta0[k] = np.exp(min(0.0, acc0[k] - Zsum))
    return beta, beta0


def greedy_match(cand, d2all, nT, gate):
    """GNN 兜底：按距离升序贪心一对一（不用 scipy）。返回 [[k, j], ...]。"""
    pairs = []
    for k in range(nT):
        for jj, j in enumerate(cand[k]):
            pairs.append((d2all[k][jj], k, j))
    pairs.sort()
    usedT, usedD = set(), set()
    out = []
    for _, k, j in pairs:
        if k in usedT or j in usedD or _ >= gate:
            continue
        out.append((k, j))
        usedT.add(k)
        usedD.add(j)
    return out
