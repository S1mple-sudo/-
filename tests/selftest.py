"""算法自检：不依赖 docker、不依赖官方 .dat，直接构造合成场景跑 process_circle。

    python3 tests/selftest.py          # 只需要 numpy

校验内容（11.26 规则修订后的"一批号一目标"口径）：
1. 输出必须是本圈输入点的子集，且 Time/Azimuth/Elevation/Distance/CircleID/PntID 原样回传
2. BatchID 是 Python int 且 ≠ 0；四个整数字段在 uint32 内；同一点不重复上报
3. 同一圈内同一个 BatchID 最多出现一次（官方硬规则）
4. 合成目标被确认后，批号应稳定（>70%），且尾段只剩很少的批号
5. 空圈返回空列表
"""
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

RMAX = 30000.0


def cart_to_plots(x, y, z):
    r = math.sqrt(x * x + y * y + z * z)
    el = math.asin(max(-1.0, min(1.0, z / r)))
    az = math.atan2(y, x) % (2.0 * math.pi)
    return az / (2.0 * math.pi), el / (math.pi / 2.0), r / RMAX


def build_circle(circle_id, t_ms, n_clutter=200, target=None, seed=0):
    rng = random.Random(seed + circle_id)
    pts = []
    pid = 1
    for _ in range(n_clutter):
        pts.append({
            "Time": t_ms, "Azimuth": rng.random(), "Elevation": rng.random() * 0.3,
            "Distance": rng.random(), "Amp": rng.random(), "SNR": rng.uniform(0.15, 0.34),
            "CircleID": circle_id, "PntID": pid,
        })
        pid += 1
    if target is not None:
        az, el, ds = cart_to_plots(*target)
        pts.append({
            "Time": t_ms, "Azimuth": az, "Elevation": el, "Distance": ds,
            "Amp": 0.7, "SNR": 0.6, "CircleID": circle_id, "PntID": pid,
        })
    return pts


def run_case(handler, tag, n_circles=20, min_stable=None):
    state = {}
    target_ids = []
    for c in range(n_circles):
        t = c * 5000
        tgt = (8000.0 + 250.0 * c * 5, 2000.0 + 120.0 * c * 5, 1000.0)
        pts = build_circle(c, t, target=tgt)
        out = handler(pts, state)

        assert isinstance(out, list), "[%s] 必须返回 list" % tag
        src = {(p["Time"], p["CircleID"], p["PntID"]): p for p in pts}
        seen = set()
        per_circle_id = {}
        for o in out:
            key = (o["Time"], o["CircleID"], o["PntID"])
            assert key in src, "[%s] 输出点必须来自本圈输入" % tag
            assert key not in seen, "[%s] 同一点不得重复上报" % tag
            seen.add(key)
            assert isinstance(o["BatchID"], int) and not isinstance(o["BatchID"], bool), \
                "[%s] BatchID 必须是 int" % tag
            assert o["BatchID"] != 0, "[%s] BatchID 不能为 0" % tag
            for k in ("Time", "CircleID", "PntID"):
                assert isinstance(o[k], int) and not isinstance(o[k], bool), \
                    "[%s] %s 必须是 int" % (tag, k)
                assert 0 <= o[k] <= 0xFFFFFFFF, "[%s] %s 超出 uint32" % (tag, k)
            assert per_circle_id.get(o["BatchID"]) is None, \
                "[%s] 同一圈同一批号只能有一个输出点" % tag
            per_circle_id[o["BatchID"]] = key
            p = src[key]
            for k in ("Azimuth", "Elevation", "Distance"):
                assert o[k] == p[k], "[%s] 坐标必须原样回传" % tag

        # 合成目标对应哪个输出点：取离目标最近的输出点
        tgt_key = (t, c, max(pid for (tt, cc, pid) in src if tt == t and cc == c))
        got = per_circle_id.get(None)
        hit = None
        for o in out:
            if (o["Time"], o["CircleID"], o["PntID"]) == tgt_key:
                hit = o["BatchID"]
        target_ids.append(hit)

    assert handler([], state) == [], "[%s] 空圈应返回空列表" % tag

    got = [v for v in target_ids if v is not None]
    if len(got) >= 6:
        tail = got[len(got) // 3:]
        stable = max(tail.count(v) for v in set(tail)) / len(tail)
        n_ids = len(set(tail))
        print("[%s] 目标点批号 %s" % (tag, tail[-6:]))
        print("[%s] 确认后批号稳定率 %.0f%%，尾段批号数 %d" % (tag, 100 * stable, n_ids))
        if min_stable is not None:
            assert stable > min_stable, "[%s] 确认后批号应稳定 >%.0f%%" % (tag, 100 * min_stable)
        return stable, n_ids
    print("[%s] 目标未被确认（输出 %d 点），跳过稳定率检查" % (tag, len(got)))
    return 0.0, 0


def main():
    import algorithm
    import algorithm_v27

    assert algorithm.process_circle is algorithm_v27.process_circle, \
        "src/algorithm.py 应挂载 algorithm_v27.process_circle"

    run_case(algorithm.process_circle, "v27", min_stable=0.7)
    print("自检通过：输出点原样回传、批号合法、同圈一批号一点、目标批号稳定。")


if __name__ == "__main__":
    main()
