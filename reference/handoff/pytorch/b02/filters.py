"""滤波器：CV 卡尔曼 + 两模型 IMM。

状态 x = [x, vx, y, vy, z, vz]^T，量测 z = [x, y, z]^T（直角坐标，米）。
MATLAB 参考实现对每条航迹用 2 个 CV 模型（不同过程噪声）做 IMM，
这里逐行等价翻译。所有矩阵都是 numpy 的 (6,6) 或 (6,2)。
"""
import numpy as np


def F_matrix(dt):
    F = np.eye(6)
    F[0, 3] = dt
    F[1, 4] = dt
    F[2, 5] = dt
    return F


def Q_matrix(q, dt):
    """连续白噪声加速度模型。q 单位 m^2/s^3。"""
    qp = np.array([[dt ** 4 / 4.0, dt ** 3 / 2.0],
                   [dt ** 3 / 2.0, dt ** 2]])
    return q * np.kron(np.eye(3), qp)


class IMM:
    """两模型 IMM：mu 为模型概率，xs (6,2)，Ps (6,6,2)。"""

    def __init__(self, dt, q_bank=(2.0, 60.0), pi=None):
        self.dt = dt
        self.q = np.asarray(q_bank, dtype=float)
        self.nm = len(self.q)
        if pi is None:
            pi = np.array([[0.92, 0.08],
                           [0.12, 0.88]])
        self.Pi = np.asarray(pi, dtype=float)
        self.F = F_matrix(dt)
        self.Q = [Q_matrix(q, dt) for q in self.q]

    # ---------- 初始状态 ----------
    def init(self, p0, v0, pos_std=150.0, vel_std=120.0):
        x0 = np.concatenate([np.asarray(p0, float), np.asarray(v0, float)])
        P0 = np.diag([pos_std ** 2] * 3 + [vel_std ** 2] * 3)
        xs = np.repeat(x0[:, None], self.nm, axis=1)
        Ps = np.repeat(P0[:, :, None], self.nm, axis=2)
        mu = np.ones(self.nm) / self.nm
        return mu, xs, Ps

    # ---------- 预测（含模型混合） ----------
    def predict(self, mu, xs, Ps):
        cbar = self.Pi.T @ mu
        muij = (self.Pi * mu[:, None]) / np.maximum(cbar[None, :], 1e-12)

        xs0 = np.zeros_like(xs)
        Ps0 = np.zeros_like(Ps)
        for j in range(self.nm):
            xs0[:, j] = xs @ muij[:, j]
            for i in range(self.nm):
                d = xs[:, i] - xs0[:, j]
                Ps0[:, :, j] += muij[i, j] * (Ps[:, :, i] + np.outer(d, d))
            xs0[:, j] = self.F @ xs0[:, j]
            Ps0[:, :, j] = self.F @ Ps0[:, :, j] @ self.F.T + self.Q[j]
        return cbar, xs0, Ps0

    # ---------- 组合估计 ----------
    @staticmethod
    def combine(mu, xs, Ps):
        xc = xs @ mu
        Pc = np.zeros((6, 6))
        for i in range(len(mu)):
            d = xs[:, i] - xc
            Pc += mu[i] * (Ps[:, :, i] + np.outer(d, d))
        return xc, Pc

    # ---------- JPDA 加权更新 ----------
    def update(self, mu, xs, Ps, Z, R, beta, beta0):
        """Z: 3 x K 候选量测；beta: (K,)，和为 1-beta0。"""
        H = np.zeros((3, 6))
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        I6 = np.eye(6)
        beta = np.asarray(beta, dtype=float)
        L = np.zeros(self.nm)

        for i in range(self.nm):
            S = H @ Ps[:, :, i] @ H.T + R
            K = Ps[:, :, i] @ H.T @ np.linalg.inv(S)
            nu = Z - (H @ xs[:, i])[:, None]          # 3 x K
            nubar = nu @ beta                          # 3
            spread = (nu * beta[None, :]) @ nu.T       # 3x3
            xs[:, i] = xs[:, i] + K @ nubar
            Ps[:, :, i] = (beta0 * Ps[:, :, i]
                           + (1 - beta0) * (Ps[:, :, i] - K @ S @ K.T)
                           + K @ (spread - np.outer(nubar, nubar)) @ K.T)
            d = nubar @ np.linalg.solve(S, nubar)
            L[i] = np.exp(-0.5 * d) / np.sqrt(abs(np.linalg.det(S)) + 1e-30)

        if self.nm > 1:
            mu = mu * L
            s = mu.sum()
            mu = np.ones(self.nm) / self.nm if s <= 0 else mu / s
        return mu, xs, Ps
