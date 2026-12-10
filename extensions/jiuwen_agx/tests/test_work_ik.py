# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""3D IK work-cycle tests: the dump point must be reachable with the bucket OPEN."""

from __future__ import annotations

import math

import numpy as np
import pytest

from jiuwen_agx.agx_excavator.work_ik import (
    execute_pose_dig_cycle,
    execute_pose_dig_phase,
    execute_pose_dump_phase,
)
from jiuwen_agx.excavator_ik import ExcavatorIk, machine_file_path

_JOINTS = ("swing", "boom", "arm", "bucket")
_LIMITS = {
    "swing": (-3.14159, 3.14159),
    "boom": (-1.570796, 1.570796),
    "arm": (0.0, 2.2183),
    "bucket": (0.0, 3.248105),
}
# The 215F keyframes, in native radians (the config carries these under the
# historical *_deg names). The IK path needs a real ready/dig posture; the
# generic DEFAULT_DIG_TUNING is in degrees for the 365 keyframe path.
_TUNING = {
    "ready_boom_deg": -0.392224,
    "ready_arm_deg": 1.329440,
    "ready_bucket_deg": 0.001275,
    "dig_boom_deg": -0.550090,
    "dig_arm_deg": 1.084667,
    "dig_bucket_deg": 0.386657,
    "curl_boom_deg": -0.641547,
    "curl_arm_deg": 1.109371,
    "curl_bucket_deg": 0.449709,
}


def _ik() -> ExcavatorIk:
    ik = ExcavatorIk.from_machine_file(
        machine_file_path("configs/machine_swe215f.json")
    )
    ik.set_execution_limits_native(_LIMITS)
    return ik


class _FakeDriver:
    """Exact joint/tip feedback; optionally reports a load that never empties."""

    joint_names = _JOINTS

    def __init__(
        self,
        ik: ExcavatorIk,
        *,
        stuck_load: bool = False,
        fail_when_tip_near: tuple[float, float, float] | None = None,
    ) -> None:
        self._ik = ik
        self._stuck_load = stuck_load
        self._loaded = False
        self.fail_when_tip_near = fail_when_tip_near
        self.calls: list[dict[str, float]] = []
        self.q = ik.native_to_policy(
            dict(zip(_JOINTS, (0.0, -0.670305, 0.678116, 1.992748), strict=True))
        )

    def get_joint_positions(self) -> dict[str, float]:
        return self._ik.policy_to_native(self.q)

    def move_joints_blocking(self, targets, **_kwargs):
        self.calls.append({str(k): float(v) for k, v in targets.items()})
        native = self._ik.policy_to_native(self.q)
        native.update({str(k): float(v) for k, v in targets.items()})
        next_q = self._ik.native_to_policy(native)
        if self.fail_when_tip_near is not None:
            tip = np.asarray(self._ik.forward(next_q), dtype=float)
            target = np.asarray(self.fail_when_tip_near, dtype=float)
            if float(np.linalg.norm(tip - target)) < 0.05:
                raise ValueError("drag3: simulated stall")
        self.q = next_q
        return native

    def snapshot(self, points=None):
        return {
            "tip": {"policy_m": list(self._ik.forward(self.q))},
            "surface_m": [1.339, 0.0],
        }

    def scoop_state(self) -> bool:
        return True if self._stuck_load else self._loaded

    def mark_scoop(self, loaded: bool) -> None:
        self._loaded = bool(loaded)


def _run(
    ik: ExcavatorIk,
    driver: _FakeDriver,
    dump,
    *,
    dump_tolerance_m: float = 0.25,
    dig=(5.0, 2.0, 1.339),
    min_drag_radius_m: float = 0.0,
):
    return execute_pose_dig_cycle(
        driver,
        ik=ik,
        dig_pose=dig,
        dump_pose=dump,
        tuning=_TUNING,
        approach_gap_m=0.35,
        bite_m=0.25,
        cut_length_m=1.0,
        min_drag_radius_m=min_drag_radius_m,
        carry_lift_m=1.0,
        dig_bucket_open_native=1.5,
        dig_bucket_curl_native=0.1,
        dump_bucket_open_native=2.0,
        ik_tolerance_m=0.05,
        dump_tolerance_m=dump_tolerance_m,
        ik_max_iters=80,
        ik_stall_iters=8,
        dump_dwell_s=0.0,
    )


def test_dump_point_is_reached_with_bucket_open():
    ik = _ik()
    result = _run(ik, _FakeDriver(ik), (5.0, -1.0, 3.5))
    assert result["mode"] == "ik"
    # The dump uses its own (looser) arrival tolerance; the achieved residual
    # is allowed to exceed the dig tolerance before the bucket is opened.
    assert result["tip_error_m"] <= 0.25
    assert result["volume_m3"] > 0.0


def test_low_dump_point_is_refused_not_half_opened():
    ik = _ik()
    with pytest.raises(
        ValueError, match="cannot be reached while carrying the bucket closed"
    ):
        _run(ik, _FakeDriver(ik), (3.0, 0.0, 0.0))


def test_bucket_still_loaded_after_open_is_refused():
    ik = _ik()
    with pytest.raises(ValueError, match="still loaded"):
        _run(ik, _FakeDriver(ik, stuck_load=True), (5.0, -1.0, 3.5))


def test_near_dig_point_is_refused_before_any_motion():
    ik = _ik()
    driver = _FakeDriver(ik)

    with pytest.raises(ValueError, match="inward cut"):
        _run(
            ik,
            driver,
            (5.0, -1.0, 3.5),
            dig=(3.0, 0.72, 1.339),
            min_drag_radius_m=3.0,
        )

    assert driver.calls == [], "the drag-radius check must run before the ready move"


def test_contact_failure_opens_the_bucket_before_raising():
    ik = _ik()
    origin = getattr(ik, "origin_in_base", (0.0, 0.0, 0.0))
    radius = math.hypot(5.0, 2.0)
    scaled = max(radius - 1.0, 0.6) / radius
    drag_tip = (
        5.0 * scaled - origin[0],
        2.0 * scaled - origin[1],
        1.339 - 0.25 + 0.05 - origin[2],
    )
    driver = _FakeDriver(ik, fail_when_tip_near=drag_tip)

    with pytest.raises(ValueError, match="simulated stall"):
        _run(ik, driver, (5.0, -1.0, 3.5))

    # The failure itself, then the cleanup opens the bucket in place.
    assert driver.calls[-1] == {"bucket": 2.0}
    assert driver._loaded is False


_CARRY = {"boom": -0.280293, "arm": 0.917791}


def _compound_kwargs() -> dict:
    return {
        "tuning": _TUNING,
        "approach_gap_m": 0.35,
        "bite_m": 0.25,
        "cut_length_m": 1.0,
        "carry_lift_m": 1.0,
        "carry": _CARRY,
        "dig_bucket_open_native": 1.5,
        "dig_bucket_curl_native": 0.1,
        "dump_bucket_open_native": 2.0,
        "ik_tolerance_m": 0.05,
        "dump_tolerance_m": 0.25,
        "contact_tolerance_m": 0.25,
        "ik_max_iters": 80,
        "ik_stall_iters": 8,
        "dump_dwell_s": 0.0,
    }


def test_split_phases_reproduce_the_compound_call_sequence():
    """复合 dig = dig 相位 + dump 相位：同一假驱动上调用序列逐位一致。"""
    ik = _ik()
    compound_driver = _FakeDriver(ik)
    compound = execute_pose_dig_cycle(
        compound_driver,
        ik=ik,
        dig_pose=(5.0, 2.0, 1.339),
        dump_pose=(5.0, -1.0, 3.5),
        **_compound_kwargs(),
    )

    split_driver = _FakeDriver(ik)
    dug = execute_pose_dig_phase(
        split_driver,
        ik=ik,
        dig_pose=(5.0, 2.0, 1.339),
        **{
            k: v
            for k, v in _compound_kwargs().items()
            if k not in ("dump_tolerance_m", "contact_tolerance_m")
        },
        contact_tolerance_m=0.25,
    )
    dumped = execute_pose_dump_phase(
        split_driver,
        ik=ik,
        dump_pose=(5.0, -1.0, 3.5),
        **{
            k: v
            for k, v in _compound_kwargs().items()
            if k
            not in (
                "contact_tolerance_m",
                "dig_bucket_open_native",
                "bite_m",
                "cut_length_m",
                "min_drag_radius_m",
                "carry_lift_m",
            )
        },
    )

    assert split_driver.calls == compound_driver.calls
    assert compound["volume_m3"] == dumped["volume_m3"]
    assert dug["loaded"] is True
    assert split_driver.scoop_state() is False  # dump 相位收尾：卸完即收斗


def test_dig_phase_ends_loaded_at_carry():
    ik = _ik()
    driver = _FakeDriver(ik)

    result = execute_pose_dig_phase(
        driver,
        ik=ik,
        dig_pose=(5.0, 2.0, 1.339),
        tuning=_TUNING,
        approach_gap_m=0.35,
        bite_m=0.25,
        cut_length_m=1.0,
        carry_lift_m=1.0,
        carry=_CARRY,
        dig_bucket_open_native=1.5,
        dig_bucket_curl_native=0.1,
        ik_tolerance_m=0.05,
        contact_tolerance_m=0.25,
        ik_max_iters=80,
        ik_stall_iters=8,
    )

    assert result["loaded"] is True
    assert driver.scoop_state() is True


def test_dump_phase_refuses_an_empty_bucket():
    ik = _ik()
    driver = _FakeDriver(ik)  # scoop truth: empty

    with pytest.raises(ValueError, match="nothing to dump"):
        execute_pose_dump_phase(
            driver,
            ik=ik,
            dump_pose=(5.0, -1.0, 3.5),
            tuning=_TUNING,
            approach_gap_m=0.35,
            dig_bucket_curl_native=0.1,
            dump_bucket_open_native=2.0,
            ik_tolerance_m=0.05,
            dump_tolerance_m=0.25,
            ik_max_iters=80,
            ik_stall_iters=8,
        )


def test_dig_phase_preopens_partly_then_curls_back_through_the_drag():
    """挖土习惯编排（2026-11-21 修正）：下降/入土/压入 = entry 角（部分开）；
    压入之后拖切段渐进往回卷（开→收，舀土动作本体）；收斗在最后。
    （215F 实配 entry=1.5=全开：下降即全开，本例用 0.75 验证一般机器。）"""
    ik = _ik()
    driver = _FakeDriver(ik)
    execute_pose_dig_phase(
        driver,
        ik=ik,
        dig_pose=(5.0, 2.0, 1.339),
        tuning=_TUNING,
        approach_gap_m=0.35,
        bite_m=0.25,
        cut_length_m=1.0,
        carry_lift_m=1.0,
        carry=_CARRY,
        dig_bucket_open_native=1.5,
        dig_bucket_curl_native=0.1,
        dig_bucket_entry_native=0.75,
        ik_tolerance_m=0.05,
        contact_tolerance_m=0.25,
        ik_max_iters=80,
    )
    calls = driver.calls
    # 顺序：ready（四关节，斗≈0）→ 预开（单键 0.75）→ 之后的四关节全部是
    # 下降/压入/拖切。预开紧跟 ready，先于一切下降运动。
    assert {"bucket": 0.75} in calls
    assert calls.index({"bucket": 0.75}) == 1
    # 四关节运动分两段：下降（approach/entry）全在 entry 角，压入/拖切全开。
    # （闭环节的斗角经 policy↔native 往返，带 ~1e-15 浮点差，用容差比较。）
    buckets = [c["bucket"] for c in calls if len(c) == 4]
    # buckets[0] 是 ready 移动（斗≈0 平放，标定位形）；其后才分两段。
    descent = buckets[1:]
    first_open = next(i for i, b in enumerate(descent) if abs(b - 1.5) < 1e-6)
    assert first_open > 0
    assert all(abs(b - 0.75) < 1e-6 for b in descent[:first_open])
    assert all(abs(b - 1.5) < 1e-6 for b in descent[first_open:])
    # 收斗仍在最后（单键 bucket=0.1）——"压入之后角度往回"。
    assert {"bucket": 0.1} in calls


def test_dig_phase_entry_angle_out_of_band_is_refused():
    ik = _ik()
    driver = _FakeDriver(ik)
    with pytest.raises(ValueError, match="entry"):
        execute_pose_dig_phase(
            driver,
            ik=ik,
            dig_pose=(5.0, 2.0, 1.339),
            tuning=_TUNING,
            dig_bucket_open_native=1.5,
            dig_bucket_curl_native=0.1,
            dig_bucket_entry_native=1.9,
        )


def test_dump_phase_ends_curled_and_empty():
    ik = _ik()
    driver = _FakeDriver(ik)
    execute_pose_dig_phase(
        driver,
        ik=ik,
        dig_pose=(5.0, 2.0, 1.339),
        tuning=_TUNING,
        approach_gap_m=0.35,
        bite_m=0.25,
        cut_length_m=1.0,
        carry_lift_m=1.0,
        carry=_CARRY,
        dig_bucket_open_native=1.5,
        dig_bucket_curl_native=0.1,
        ik_tolerance_m=0.05,
        contact_tolerance_m=0.25,
        ik_max_iters=80,
        ik_stall_iters=8,
    )
    assert driver.scoop_state() is True

    execute_pose_dump_phase(
        driver,
        ik=ik,
        dump_pose=(5.0, -1.0, 3.5),
        tuning=_TUNING,
        approach_gap_m=0.35,
        carry=_CARRY,
        dig_bucket_curl_native=0.1,
        dump_bucket_open_native=2.0,
        ik_tolerance_m=0.05,
        dump_tolerance_m=0.25,
        ik_max_iters=80,
        ik_stall_iters=8,
    )

    assert driver.scoop_state() is False
    # 收斗到 carry 角仍在；随后抬离卸料堆（boom/arm 到标定 carry 位形，斗保持闭合）
    # ——铲尖终点高于任何新卸料堆顶（~1.5 m），回程不再把刚倒的土舀回来。
    assert {"bucket": 0.1} in driver.calls
    last = driver.calls[-1]
    assert {"boom", "arm", "bucket"} <= set(last)
    assert last["bucket"] == pytest.approx(0.1)
    assert float(ik.forward(driver.q)[2]) > 2.0  # above the fresh heap top
