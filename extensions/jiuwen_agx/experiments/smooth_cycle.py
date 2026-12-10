# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""挖掘工作循环 → **一条连续的平滑关节轨迹**（对准→铲土→旋转→卸土）。

动作逻辑按**本机实测**设计，不照抄任何参考轨迹的关键帧（2026-10-17 实测，
见 work/215f_probe/bucket_logic*.py / bucket_dump_dir.py）：

    铲斗角**增大** = 齿尖向下/向外扫（开斗方向）
    铲斗角**减小** = 齿尖向上/向内扫（收斗/舀土方向）

于是"挖"必须由铲斗自己完成：

    就位（齿尖贴土面，斗放平）→ **压斗入土**（角度↑，齿尖插进土里）
    → **收斗舀土**（角度↓，齿尖往上往内扫，这一下才把土装进斗）
    → 收斗举升（大臂小臂只负责把斗抬离土堆，斗角保持）→ 摆到卸点
    → **翻斗卸料**（角度↑，只转铲斗，大臂小臂不动）→ 卸料驻留

配套的几何量（本机实测）：就位位形下斗角 0.45 → 齿尖入土 0.14 m；压到 0.9 →
入土 0.78 m；收斗到 0.2 → 举升后斗里 243~327 kg（≈ 本机一个满斗，与小脑组
teacher 记录的 269 kg 同量级）；搬运姿态下斗角一到 0.6 即卸空（0.0 kg）。

段序与时长：``DEFAULT_TEMPO_S`` 是**意图节奏**，实际每段取
``max(意图, 限速所需下限)``——慢的段不会拖累快的段；GLOBAL 限速伸缩只兜底。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from jiuwen_agx.trajectory import Trajectory, build_trajectory, waypoints_from_dicts

__all__ = [
    "DEFAULT_TEMPO_S",
    "DEFAULT_VMAX",
    "DEFAULT_BUCKET_ANGLES",
    "CYCLE_JOINTS",
    "CycleTrajectory",
    "cycle_trajectory",
    "shake_trajectory",
]

CYCLE_JOINTS: tuple[str, ...] = ("swing", "boom", "arm", "bucket")

# 每段时长（秒）—— 意图节奏。
DEFAULT_TEMPO_S: dict[str, float] = {
    "raise": 2.0,  # 举起 + 空中把斗放到就位角（保持方位；避免低位摆转刮土）
    "slew": 2.0,  # 举高后摆到挖点方位
    "reach": 1.6,  # 伸出去（悬在土堆上方，别直上直下插）
    "set": 1.8,  # curl_in 用：斜着下到土面（斗齿轻轻贴上）
    "plunge": 1.8,  # plunge_first 用：大臂小臂把"已张开的斗"压进土里
    "press": 1.4,  # curl_in 用：压斗入土（斗角↑，同时大臂下压一点）
    "curl": 2.4,  # 收斗舀土（斗角↓）—— 装土就发生在这一段
    "lift": 2.0,  # 收斗举升（抬离土堆，斗角保持）
    "slew_out": 2.4,  # 保持搬运姿态摆到卸点
    "dump": 1.4,  # 翻斗卸料（斗角↑，大臂小臂不动）
    "shake": 1.0,  # 抖斗（卸料姿态来回两下，把挂在斗壁上的土甩掉）
    "settle": 1.2,  # 驻留
}

# 压斗时大臂多下压的角度（做出"先压后收"的手感；收斗段再抬回）
PRESS_BOOM_DIP_RAD = -0.05

# 抖斗幅度（相对翻斗角往回关多少弧度）：来回两轮，把余料甩出来
SHAKE_AMP_RAD = 0.45
SHAKE_ROUNDS = 2

# 铲斗四个关键角（原生弧度，本机实测）：
#   entry 就位时"斗放平、齿尖刚贴土面"——再往里压就入土
#   press 压斗入土的角（齿尖往土里扫）：1.35 咬得最深且兜得住（接触 2952 kg、
#         举升后 ~300 kg = 满斗）；压到 1.6 反而撒光（只剩 10 kg）
#   curl  收斗舀土的角（齿尖扫回土面上方，把土兜进斗里）——举升搬运保持这个角
#   roll  翻斗卸料的角（实测翻到 1.4 残留 ≤10 kg；1.10 会余 170~190 kg）
DEFAULT_BUCKET_ANGLES: dict[str, float] = {
    "entry": 0.45,
    "press": 1.35,
    "curl": 0.15,
    "roll": 1.80,
}

# 卸料残留判据（kg）：与桥接的载料阈值同一口径。驻留后仍高于它就晃斗。
RESIDUE_THRESHOLD_KG = 50.0

# 每关节速度上限（原生单位/秒）。量级参照本机实测的作业节奏（回转 ~0.45、
# 斗 ~0.5 rad/s）；桥接速度伺服的硬上限是 2 rad/s，那是"机器极限"不是"作业节奏"。
DEFAULT_VMAX: dict[str, float] = {
    "swing": 0.45,
    "boom": 0.32,
    "arm": 0.40,
    "bucket": 0.70,  # 斗轻，转速可以快些（0.7 rad/s ≈ 40°/s）
}

# 平滑起步/停稳（段两端切线为零）的峰值/均值速度比：1.5。按时长下限自动配速用。
SHAPE_PEAK = 1.5


@dataclass(frozen=True)
class CycleTrajectory:
    """一条循环轨迹 + 各阶段的时间区间（供核对/标注，不参与执行）。"""

    trajectory: Trajectory
    phases: tuple[tuple[str, float, float], ...]  # (阶段名, t_start, t_end)
    waypoints: np.ndarray  # 关键帧（含起点的实际姿态）

    def phase_of(self, t_s: float) -> str:
        for name, start, end in self.phases:
            if start <= t_s < end:
                return name
        return self.phases[-1][0] if self.phases else ""


def _swing_target(bearing_rad: float, offset: float, unit: str) -> float:
    """摆转目标 = 方位角 + 零位偏移（与 work.execute_dig_cycle 同一约定）。"""
    if unit == "deg":
        return (math.degrees(bearing_rad) + offset + 180.0) % 360.0 - 180.0
    return (bearing_rad + offset + math.pi) % (2.0 * math.pi) - math.pi


def cycle_trajectory(
    tuning: dict[str, Any],
    *,
    dig_x_m: float,
    dig_y_m: float,
    dump_x_m: float,
    dump_y_m: float,
    start: dict[str, float] | None = None,
    rate_hz: float = 60.0,
    tempo: float = 1.0,
    tempo_s: dict[str, float] | None = None,
    vmax: dict[str, float] | None = None,
    limits: dict[str, tuple[float, float]] | None = None,
    swing_unit: str = "rad",
    rest_ends: bool = True,
    dig_style: str | None = None,
) -> CycleTrajectory:
    """按"铲斗自己干活"的逻辑串一条平滑循环轨迹。

    ``tuning``: 配置里的 ``dig_cycle_tuning``。需要 reach/entry/carry 三组大臂小臂
    位形键（本机示教得来，见 work/215f_probe/teach_poses.py），铲斗角走
    ``DEFAULT_BUCKET_ANGLES``（可用 ``bucket_entry_deg`` / ``bucket_press_deg`` /
    ``bucket_curl_deg`` / ``bucket_dump_deg`` 覆盖）。``start``: 当前实测姿态
    （平滑起步用）。``tempo``: 整体节奏倍数（>1 更慢）。
    """
    unit = str(swing_unit)
    required = [
        f"{prefix}_{joint}_deg"
        for prefix in ("reach", "entry", "carry")
        for joint in ("boom", "arm")
    ]
    missing = [key for key in required if key not in tuning]
    if missing:
        raise ValueError(f"dig_cycle_tuning 缺关键帧: {missing}")

    style = str(dig_style or tuning.get("dig_style") or "plunge_first")
    if style not in ("curl_in", "plunge_first"):
        raise ValueError(f"dig_style 只支持 curl_in / plunge_first，收到 {style!r}")

    angles = dict(DEFAULT_BUCKET_ANGLES)
    for key, name in (
        ("bucket_entry_deg", "entry"),
        ("bucket_press_deg", "press"),
        ("bucket_curl_deg", "curl"),
        ("bucket_dump_deg", "roll"),
    ):
        if key in tuning:
            angles[name] = float(tuning[key])

    offset_key = "swing_offset" if "swing_offset" in tuning else "swing_offset_deg"
    offset = float(tuning.get(offset_key, 0.0))
    if offset_key == "swing_offset_deg" and unit != "deg":
        offset = math.radians(offset)
    swing_dig = _swing_target(math.atan2(dig_y_m, dig_x_m), offset, unit)
    swing_dump = _swing_target(math.atan2(dump_y_m, dump_x_m), offset, unit)

    def pose(prefix: str, swing: float, bucket: float) -> dict[str, float]:
        """大臂小臂取 ``prefix`` 位形键，铲斗用显式角度（动作逻辑的载体）。"""
        return {
            "swing": float(swing),
            "boom": float(tuning[f"{prefix}_boom_deg"]),
            "arm": float(tuning[f"{prefix}_arm_deg"]),
            "bucket": float(bucket),
        }

    if start is not None:
        start_pose = {name: float(start[name]) for name in CYCLE_JOINTS}
        start_swing = start_pose["swing"]
        waypoint_list: list[dict[str, float]] = [
            start_pose,
            # 举起：抬到举高位（carry 位形），并在**空中**把斗转到就位角——低位带
            # 深斗角下放会把斗插进土堆 1.5 m（实测过），所以先放平再下去。
            pose("carry", start_swing, angles["entry"]),
            pose("carry", swing_dig, angles["entry"]),  # 举高位摆到挖点方位
        ]
        segment_names = ["raise", "slew"]
    else:
        start_swing = swing_dig
        waypoint_list = [pose("carry", swing_dig, angles["entry"])]
        segment_names = []

    # —— 接近 + 挖：两种挖法（dig_style）——
    #   plunge_first（默认，实测更优）：伸出去时就把斗**张开** → 由大臂小臂把张开的斗
    #     压进土里（下扎）→ 收斗舀土。两次对照：搬到卸点 384/390 kg。
    #   curl_in：就位时斗放平 → 靠**斗自身翻转**把斗齿扎进土里（压斗）→ 收斗。
    #     两次对照：搬到卸点 293/256 kg（少 ~35%），保留了这条路径便于对比。
    #   见 docs/215f-sim.md 附三".)
    #
    if style == "plunge_first":
        waypoint_list.append(pose("reach", swing_dig, angles["press"]))  # 伸出去 + 张开斗
        segment_names.append("reach")
        waypoint_list.append(pose("entry", swing_dig, angles["press"]))  # 大臂小臂下扎
        segment_names.append("plunge")
    else:
        waypoint_list.append(pose("reach", swing_dig, angles["entry"]))  # 伸到土堆上方
        segment_names.append("reach")
        waypoint_list.append(pose("entry", swing_dig, angles["entry"]))  # 斜切到土面
        segment_names.append("set")
        press = pose("entry", swing_dig, angles["press"])  # 压斗入土（斗角↑）
        press["boom"] = float(press["boom"]) + PRESS_BOOM_DIP_RAD  # 大臂同时下压一点
        waypoint_list.append(press)
        segment_names.append("press")
    waypoint_list.append(pose("entry", swing_dig, angles["curl"]))  # 收斗舀土（斗角↓）
    segment_names.append("curl")

    # —— 搬运（大臂小臂抬，斗角保持收斗角）——
    waypoint_list.append(pose("carry", swing_dig, angles["curl"]))  # 收斗举升
    segment_names.append("lift")
    waypoint_list.append(pose("carry", swing_dump, angles["curl"]))  # 摆到卸点
    segment_names.append("slew_out")

    # —— 卸（只转铲斗，大臂小臂不动）：翻斗 → 抖两下 → 驻留 ——
    tempo_table = {**DEFAULT_TEMPO_S, **(tempo_s or {})}
    roll = float(angles["roll"])
    waypoint_list.append(pose("carry", swing_dump, roll))  # 翻斗卸料
    segment_names.append("dump")
    if float(tempo_table.get("shake", 0.0)) > 0:
        back = max(roll - float(SHAKE_AMP_RAD), 0.0)
        for _ in range(int(SHAKE_ROUNDS)):
            waypoint_list.append(pose("carry", swing_dump, back))
            waypoint_list.append(pose("carry", swing_dump, roll))
        segment_names.extend(["shake"] * (2 * int(SHAKE_ROUNDS)))
    if float(tempo_table.get("settle", 0.0)) > 0:
        waypoint_list.append(pose("carry", swing_dump, roll))  # 驻留
        segment_names.append("settle")

    names = list(CYCLE_JOINTS)
    points = waypoints_from_dicts(waypoint_list, names)
    vmax_map = {**DEFAULT_VMAX, **(vmax or {})}
    vmax_vec = np.asarray([float(vmax_map[name]) for name in names], dtype=np.float64)
    limits_vec = (
        [[float(limits[name][0]), float(limits[name][1])] for name in names]
        if limits
        else None
    )

    # 每段时长 = max(意图节奏, 限速所需下限)；限速下限按该段各关节行程推。
    durations: list[float] = []
    for index, name in enumerate(segment_names):
        intent = float(tempo_table[name]) * float(tempo)
        delta = np.abs(points[index + 1] - points[index])
        need = float(np.max(SHAPE_PEAK * delta / np.maximum(vmax_vec, 1e-9)))
        durations.append(max(intent, need))

    traj = build_trajectory(
        points,
        durations,
        rate_hz=rate_hz,
        rest_ends=rest_ends,
        vmax=vmax_vec,
        unwrap_joints=[names.index("swing")],
        limits=limits_vec,
    )

    scale = traj.time_scale
    phases: list[tuple[str, float, float]] = []
    cursor = 0.0
    for name, span in zip(segment_names, durations):
        span_scaled = float(span) * scale
        phases.append((name, cursor, cursor + span_scaled))
        cursor += span_scaled
    return CycleTrajectory(trajectory=traj, phases=tuple(phases), waypoints=points)


def shake_trajectory(
    start: dict[str, float],
    *,
    open_rad: float,
    close_rad: float,
    rounds: int = 2,
    rate_hz: float = 60.0,
    segment_s: float = 0.55,
) -> Trajectory:
    """卸料卡料时"晃斗"：只让铲斗在 ``close_rad`` ↔ ``open_rad`` 之间来回，其余关节不动。

    为什么需要它：翻斗动作结束时斗里常还剩几十到两百公斤（土还在往下掉），
    光靠驻留不一定流光——实测把斗在卸料姿态来回晃两轮能把余料抖空。
    调用方（采集/演示）读桥接的载料真值判定残留，高于阈值就播这一段，
    直到空或试满次数（见 work/215f_probe/smooth_cycle_demo.py 的残留闭环）。
    """
    if rounds < 1:
        raise ValueError("rounds 必须 >= 1")
    names = list(CYCLE_JOINTS)
    base = [float(start[name]) for name in names]
    frames = [base]
    for _ in range(int(rounds)):
        frames.append([*base[:3], float(open_rad)])
        frames.append([*base[:3], float(close_rad)])
    frames.append([*base[:3], float(open_rad)])
    durations = [segment_s] * (len(frames) - 1)
    return build_trajectory(
        frames,
        durations,
        rate_hz=rate_hz,
        rest_ends=True,
        vmax=[float("inf")] * 3 + [0.7],
    )
