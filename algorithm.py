"""参赛算法入口（唯一需要由选手替换的文件）。

当前挂载：algorithm_v27 —— 11.26 组委会规则修订后的最终合法跟踪器
（一批号一目标、批号不复用、同圈同一批号最多一个输出点）。

自评（`python experiments/tools/eval12.py algorithm_v27 <包> <fill>`，fill=0.6 即平台 304 点/圈）：
    五包综合本地分 62.24（官方 61.59，偏差约 0.65）。

已作废（违规，不要再挂载）：
    algorithm_v5  —— 确认航迹间共享批号 + 停尸房回收旧批号
    algorithm_v9  —— 每圈限起 2 条 + 12 km 复用
    algorithm_v11 —— 一个批号覆盖全部目标（90.00 分，但违反"批号不许复用"）

历史合法版本（供对照）：
    algorithm_v12 两点差分外推 + 三点确认（47.7）
    algorithm_v13 卡尔曼 + 马氏门限（50.5 → 收门后 57.9）
    algorithm_v15 加"确认航迹附近不许新建"（58.6）
    algorithm_v16 加"抢点仲裁"（60.6 @190 点）
    algorithm_v17 身份约束试验版（JUMP/STALE 已证伪）
    algorithm_v18 IMM 试验版（本实现不可用，hold 掉到 33）
"""
from algorithm_v27 import process_circle  # noqa: F401,E402
