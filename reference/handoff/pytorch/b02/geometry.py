"""几何与坐标转换。

赛题 I/O 的坐标约定（见 reference/ 赛题文档"点迹字段"）：
    点迹: Time, Azimuth, Elevation, Distance, Amp, SNR, CircleID, PntID
          其中 Azimuth / Elevation / Distance 都是 0~1 归一化
    航迹: Time, Azimuth, Elevation, Distance, BatchID, CircleID, PntID

本模块只做"归一化极坐标 <-> 直角坐标(米)"的转换，其余模块统一用直角坐标工作。
"""
import numpy as np


def plots_to_cart(az_norm, el_norm, dist_norm, rmax):
    """把归一化极坐标点迹转成 3xN 直角坐标（米）。

    az_norm in [0,1)   -> 方位角 2*pi*az
    el_norm in [-1,1]  -> 俯仰角 (pi/2)*el
    dist_norm in [0,1] -> 斜距 rmax*dist
    """
    az = np.asarray(az_norm, dtype=float) * 2.0 * np.pi
    el = np.asarray(el_norm, dtype=float) * (np.pi / 2.0)
    r = np.asarray(dist_norm, dtype=float) * rmax
    ce = np.cos(el)
    return np.stack([r * ce * np.cos(az),
                     r * ce * np.sin(az),
                     r * np.sin(el)], axis=0)


def cart_to_plots(xyz, rmax):
    """3xN 直角坐标 -> 归一化 (az, el, dist)，用于按赛题格式输出。"""
    x, y, z = xyz[0], xyz[1], xyz[2]
    r = np.linalg.norm(xyz, axis=0)
    r = np.maximum(r, 1e-9)
    az = np.mod(np.arctan2(y, x), 2 * np.pi) / (2 * np.pi)
    el = np.arcsin(np.clip(z / r, -1.0, 1.0)) / (np.pi / 2.0)
    return az, el, r / rmax


def wrap_az_deg(a):
    """方位角折返到 [0, 360)，仅用于显示/评估。"""
    return np.mod(np.asarray(a, dtype=float), 360.0)
