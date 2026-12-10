# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""AgxExcavatorApi — the excavator's additions to the shared sim surface.

Everything generic (move_joint / navigate / get_terrain / home) is inherited
from ``SimMachineApi``; this class binds the machine-family work cycles — the
scripted ``dig`` and the learned-policy ``act_exec``. Domain-level refusals
(reach envelope, loaded bucket, illegal policy output) come back as a failure
dict so the LLM can read the reason and re-plan; hardware-level problems still
raise.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any

from jiuwensymbiosis.api import defaults
from jiuwensymbiosis.api.actions import (
    DRIVE_ARC,
    NAVIGATE_RELATIVE,
    ROTATE_BASE,
    implements,
)

from jiuwen_agx.actions import ACT_EXECUTE, DIG, DIG_SOIL, DUMP_SOIL
from jiuwen_agx.agx_excavator.brain import terrain_tools
from jiuwen_agx.agx_excavator.brain.scene_agent import run_scene_agent
from jiuwen_agx.agx_excavator.brain.spatial_agent import run_spatial_agent
from jiuwen_agx.agx_excavator.brain.supervisor_agent import run_diagnosis_agent
from jiuwen_agx.agx_excavator.config import AgxExcavatorConfig
from jiuwen_agx.agx_excavator.work import (
    check_cycle_preconditions,
    execute_dig_cycle,
    execute_dig_phase,
    execute_dump_phase,
    verify_dig_point,
    verify_dump_point,
)
from jiuwen_agx.agx_excavator.work_ik import (
    SnapshotUnavailable,
    execute_pose_dig_cycle,
    execute_pose_dig_phase,
    execute_pose_dump_phase,
)
from jiuwen_agx.contracts import (
    ActFailure,
    ActResult,
    DigFailure,
    DigResult,
    DigSoilResult,
    DumpSoilResult,
)
from jiuwen_agx.sim.api import SimMachineApi
from jiuwen_agx.sim.env import SimMachineEnv

__all__ = ["AgxExcavatorApi"]

logger = logging.getLogger(__name__)


class AgxExcavatorApi(SimMachineApi):
    """SimMachine surface + the dig work cycle + the policy seam consumer."""

    def __init__(self, env: SimMachineEnv) -> None:
        super().__init__(env)
        # The learned policy is constructed LAZILY on the first act_exec call:
        # session build stays cheap and torch-free until a policy is actually
        # used (and an unconfigured policy never constructs one at all).
        self._policy_obj: Any = None
        self._ik: Any = None
        self._ik_machine: str | None = None
        # 最近一次 scan_workface 的网格缓存——route_options 的取景复用
        self._scene_grid: Any = None

    @property
    def capabilities(self) -> frozenset[str]:
        """Advertise ``policy.act`` only when a policy is configured.

        ``act_exec`` is always implemented, so the MRO derivation would claim
        the capability unconditionally and trip the session capability-mismatch
        alarm on every unconfigured build — even though the tool gate (api ∩
        env) already hides the action. Withholding the claim on the api side
        too keeps the vocabulary AND the alarm consistent with the config.
        """
        caps = super().capabilities
        env_cfg = getattr(self.env, "cfg", None)
        if not getattr(env_cfg, "policy", None):
            caps = caps - {"policy.act"}
        return caps

    # ------------------------------------------------------------------ scripted cycle
    @implements(DIG)
    def dig(
        self,
        dig_x_m: float,
        dig_y_m: float,
        dump_x_m: float,
        dump_y_m: float,
        dig_z_m: float | None = None,
        dump_z_m: float | None = None,
        dig_pitch_deg: float | None = None,
        dump_pitch_deg: float | None = None,
    ) -> DigResult | DigFailure:
        """One dig-and-dump cycle (see the DIG contract). Config carries the
        reach envelope and keyframe tuning; geometry lives in work.execute_dig_cycle.

        z/pitch are optional 3D-pose fields. The keyframe path ignores them (365
        compatibility); the IK path uses them to place the bucket tip.
        """
        env = self.env
        if not isinstance(env, SimMachineEnv) or not isinstance(
            getattr(env, "cfg", None), AgxExcavatorConfig
        ):
            raise RuntimeError(
                "AgxExcavatorApi requires an env built from AgxExcavatorConfig"
            )
        cfg: AgxExcavatorConfig = env.cfg  # type: ignore[assignment]
        if cfg.dig_mode == "ik":
            try:
                dig_z = float(dig_z_m) if dig_z_m is not None else None
                dump_z = float(dump_z_m) if dump_z_m is not None else None
                if dig_z is None or dump_z is None:
                    snap = env.driver.snapshot(
                        points=[
                            [float(dig_x_m), float(dig_y_m)],
                            [float(dump_x_m), float(dump_y_m)],
                        ]
                    )
                    surfaces = (snap or {}).get("surface_m") or []
                    if dig_z is None and len(surfaces) > 0 and surfaces[0] is not None:
                        dig_z = float(surfaces[0])
                    if dump_z is None and len(surfaces) > 1 and surfaces[1] is not None:
                        # A dump point at ground level cannot be reached with the
                        # bucket open; keep the brain's XY but release clear of
                        # the ground. An explicit dump_z_m is used exactly.
                        dump_z = float(surfaces[1]) + float(cfg.dump_clearance_m)
                if dig_z is None:
                    raise SnapshotUnavailable(
                        "dig_z_m missing and no surface height at the dig point"
                    )
                if dump_z is None:
                    raise SnapshotUnavailable(
                        "dump_z_m missing and no surface height at the dump point"
                    )
                result = execute_pose_dig_cycle(
                    env.driver,
                    ik=self._get_ik(cfg.dig_ik_machine or ""),
                    dig_pose=(float(dig_x_m), float(dig_y_m), dig_z),
                    dump_pose=(float(dump_x_m), float(dump_y_m), dump_z),
                    dig_pitch=(
                        math.radians(float(dig_pitch_deg))
                        if dig_pitch_deg is not None
                        else None
                    ),
                    dump_pitch=(
                        math.radians(float(dump_pitch_deg))
                        if dump_pitch_deg is not None
                        else None
                    ),
                    tuning=cfg.dig_cycle_tuning,
                    reach_min_m=cfg.reach_min_m,
                    reach_max_m=cfg.reach_max_m,
                    reach_z_min_m=cfg.reach_z_min_m,
                    reach_z_max_m=cfg.reach_z_max_m,
                    approach_gap_m=cfg.approach_gap_m,
                    bite_m=cfg.bite_m,
                    cut_length_m=cfg.cut_length_m,
                    min_drag_radius_m=cfg.dig_min_drag_radius_m,
                    carry_lift_m=cfg.carry_lift_m,
                    carry=cfg.dig_carry,
                    dig_bucket_open_native=cfg.dig_bucket_open_rad,
                    dig_bucket_curl_native=cfg.dig_bucket_curl_rad,
                    dig_bucket_entry_native=(
                        cfg.dig_bucket_entry_rad
                        if cfg.dig_bucket_entry_rad is not None
                        else 0.75
                    ),
                    dump_bucket_open_native=cfg.dump_bucket_open_rad,
                    ik_tolerance_m=cfg.ik_tolerance_m,
                    dump_tolerance_m=cfg.dump_tolerance_m,
                    contact_tolerance_m=cfg.contact_tolerance_m,
                    ik_max_iters=cfg.ik_max_iters,
                    ik_stall_iters=cfg.ik_stall_iters,
                    dump_dwell_s=cfg.dig_dump_dwell_s,
                )
            except SnapshotUnavailable as exc:
                logger.warning("[dig] %s — 回落到 keyframe 循环", exc)
            except ValueError as exc:
                # A business failure (unreachable pose, stall, empty bucket), not
                # a framework exception: return it so the runner can re-plan with
                # the exact reason instead of marking it recovery-managed.
                return {"ok": False, "error": str(exc)}
            else:
                return {"ok": True, **result}
        try:
            result = execute_dig_cycle(
                env.driver,
                dig_x_m=float(dig_x_m),
                dig_y_m=float(dig_y_m),
                dump_x_m=float(dump_x_m),
                dump_y_m=float(dump_y_m),
                tuning=cfg.dig_cycle_tuning,
                reach_min_m=cfg.reach_min_m,
                reach_max_m=cfg.reach_max_m,
                swing_unit=cfg.swing_unit,
                travel=cfg.dig_travel,
                cut_path=cfg.dig_cut_path,
                carry=cfg.dig_carry,
                dump_dwell_s=cfg.dig_dump_dwell_s,
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        return {
            "ok": True,
            "volume_m3": result["volume_m3"],
            "cycle_s": result["cycle_s"],
        }

    # ------------------------------------------------------------------ split cycle
    @implements(DIG_SOIL)
    def dig_soil(
        self,
        dig_x_m: float,
        dig_y_m: float,
        dig_z_m: float | None = None,
        dig_pitch_deg: float | None = None,
    ) -> DigSoilResult | DigFailure:
        """Dig ONE bucket at the dig point — the DIG half, no dumping.

        Ends with the bucket loaded at the carry posture (``payload.held``);
        follow with ``dump_soil`` — possibly after driving the loaded machine
        into range of the dump target. The split exists so a plan can
        reposition between digging and dumping, which the one-call ``dig``
        cannot express. Same reach/drag rules and refusals as ``dig``.
        """
        env = self.env
        if not isinstance(env, SimMachineEnv) or not isinstance(
            getattr(env, "cfg", None), AgxExcavatorConfig
        ):
            raise RuntimeError(
                "AgxExcavatorApi requires an env built from AgxExcavatorConfig"
            )
        cfg: AgxExcavatorConfig = env.cfg  # type: ignore[assignment]
        if cfg.dig_mode == "ik":
            try:
                dig_z = float(dig_z_m) if dig_z_m is not None else None
                if dig_z is None:
                    snap = env.driver.snapshot(
                        points=[[float(dig_x_m), float(dig_y_m)]]
                    )
                    surfaces = (snap or {}).get("surface_m") or []
                    if surfaces and surfaces[0] is not None:
                        dig_z = float(surfaces[0])
                    if dig_z is None:
                        raise SnapshotUnavailable(
                            "dig_z_m missing and no surface height at the dig point"
                        )
                result = execute_pose_dig_phase(
                    env.driver,
                    ik=self._get_ik(cfg.dig_ik_machine or ""),
                    dig_pose=(float(dig_x_m), float(dig_y_m), dig_z),
                    dig_pitch=(
                        math.radians(float(dig_pitch_deg))
                        if dig_pitch_deg is not None
                        else None
                    ),
                    tuning=cfg.dig_cycle_tuning,
                    reach_min_m=cfg.reach_min_m,
                    reach_max_m=cfg.reach_max_m,
                    reach_z_min_m=cfg.reach_z_min_m,
                    reach_z_max_m=cfg.reach_z_max_m,
                    approach_gap_m=cfg.approach_gap_m,
                    bite_m=cfg.bite_m,
                    cut_length_m=cfg.cut_length_m,
                    min_drag_radius_m=cfg.dig_min_drag_radius_m,
                    carry_lift_m=cfg.carry_lift_m,
                    carry=cfg.dig_carry,
                    dig_bucket_open_native=cfg.dig_bucket_open_rad,
                    dig_bucket_curl_native=cfg.dig_bucket_curl_rad,
                    dig_bucket_entry_native=(
                        cfg.dig_bucket_entry_rad
                        if cfg.dig_bucket_entry_rad is not None
                        else 0.75
                    ),
                    dump_bucket_open_native=cfg.dump_bucket_open_rad,
                    ik_tolerance_m=cfg.ik_tolerance_m,
                    contact_tolerance_m=cfg.contact_tolerance_m,
                    ik_max_iters=cfg.ik_max_iters,
                    ik_stall_iters=cfg.ik_stall_iters,
                    dump_dwell_s=cfg.dig_dump_dwell_s,
                )
            except SnapshotUnavailable as exc:
                logger.warning("[dig_soil] %s — 回落到 keyframe 相位", exc)
            except ValueError as exc:
                # 业务失败（不可达/拖切受限/空斗）：返回原因供大脑重规划
                return {"ok": False, "error": str(exc)}
            else:
                return {"ok": True, **result}
        try:
            result = execute_dig_phase(
                env.driver,
                dig_x_m=float(dig_x_m),
                dig_y_m=float(dig_y_m),
                tuning=cfg.dig_cycle_tuning,
                reach_min_m=cfg.reach_min_m,
                reach_max_m=cfg.reach_max_m,
                swing_unit=cfg.swing_unit,
                travel=cfg.dig_travel,
                cut_path=cfg.dig_cut_path,
                carry=cfg.dig_carry,
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, **result}

    @implements(DUMP_SOIL)
    def dump_soil(
        self,
        dump_x_m: float,
        dump_y_m: float,
        dump_z_m: float | None = None,
        dump_pitch_deg: float | None = None,
    ) -> DumpSoilResult | DigFailure:
        """Dump the loaded bucket at the dump point — the DUMP half.

        Requires the bucket to be loaded (``dig_soil`` first — an empty bucket
        has nothing to dump). The machine may drive to the dump target LOADED
        before this call; the dump point is expressed in the current base
        frame. If ``dump_z_m`` is omitted it falls back to the terrain height
        there plus the configured clearance. Ends with the bucket curled.
        """
        env = self.env
        if not isinstance(env, SimMachineEnv) or not isinstance(
            getattr(env, "cfg", None), AgxExcavatorConfig
        ):
            raise RuntimeError(
                "AgxExcavatorApi requires an env built from AgxExcavatorConfig"
            )
        cfg: AgxExcavatorConfig = env.cfg  # type: ignore[assignment]
        if cfg.dig_mode == "ik":
            try:
                dump_z = float(dump_z_m) if dump_z_m is not None else None
                if dump_z is None:
                    snap = env.driver.snapshot(
                        points=[[float(dump_x_m), float(dump_y_m)]]
                    )
                    surfaces = (snap or {}).get("surface_m") or []
                    if surfaces and surfaces[0] is not None:
                        dump_z = float(surfaces[0]) + float(cfg.dump_clearance_m)
                    if dump_z is None:
                        raise SnapshotUnavailable(
                            "dump_z_m missing and no surface height at the dump point"
                        )
                # 先举到 carry 再进卸料相位：闭斗可行性门从**当前位形**探测，
                # 蜷缩（home）位形下 IK 爬不上去，会把可达卸点误判成不可达
                # （实测：同半径同高度的卸点在 carry 位形下成功过、在 home
                # 位形下报 1.21 m 不足）。
                self._lift_bucket_for_travel()
                result = execute_pose_dump_phase(
                    env.driver,
                    ik=self._get_ik(cfg.dig_ik_machine or ""),
                    dump_pose=(float(dump_x_m), float(dump_y_m), dump_z),
                    dump_pitch=(
                        math.radians(float(dump_pitch_deg))
                        if dump_pitch_deg is not None
                        else None
                    ),
                    tuning=cfg.dig_cycle_tuning,
                    reach_min_m=cfg.reach_min_m,
                    reach_max_m=cfg.reach_max_m,
                    reach_z_min_m=cfg.reach_z_min_m,
                    reach_z_max_m=cfg.reach_z_max_m,
                    approach_gap_m=cfg.approach_gap_m,
                    carry=cfg.dig_carry,
                    dig_bucket_curl_native=cfg.dig_bucket_curl_rad,
                    # 卸料相位不需要 dig 的入口预开角（descend 时斗是闭合载料态），
                    # 且 execute_pose_dump_phase 签名没有这个参数——传了会
                    # TypeError：bad params for 'dump_soil'。
                    dump_bucket_open_native=cfg.dump_bucket_open_rad,
                    ik_tolerance_m=cfg.ik_tolerance_m,
                    dump_tolerance_m=cfg.dump_tolerance_m,
                    ik_max_iters=cfg.ik_max_iters,
                    ik_stall_iters=cfg.ik_stall_iters,
                    dump_dwell_s=cfg.dig_dump_dwell_s,
                )
            except SnapshotUnavailable as exc:
                logger.warning("[dump_soil] %s — 回落到 keyframe 相位", exc)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            else:
                return {"ok": True, **result}
        try:
            self._lift_bucket_for_travel()
            result = execute_dump_phase(
                env.driver,
                dump_x_m=float(dump_x_m),
                dump_y_m=float(dump_y_m),
                tuning=cfg.dig_cycle_tuning,
                reach_min_m=cfg.reach_min_m,
                reach_max_m=cfg.reach_max_m,
                swing_unit=cfg.swing_unit,
                carry=cfg.dig_carry,
                dump_dwell_s=cfg.dig_dump_dwell_s,
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, **result}

    def release_effector(self) -> dict:
        """Open the bucket so a failed cycle does not leave ``payload.held``.

        ``RecoveryRail`` / ``_safe_retreat`` call this before homing. An
        excavator has no gripper, so the generic ``set_end_effector(False)``
        fallback refuses the body; opening the bucket is this body's release.
        """
        env = self.env
        cfg: AgxExcavatorConfig = env.cfg  # type: ignore[assignment]
        # Only the IK cycle has a calibrated open angle in the bucket's native
        # units. The 365 keyframe body's bucket is a prismatic joint in metres;
        # sending the generic 1.5 "rad" default there would be rejected.
        if str(getattr(cfg, "dig_mode", "")) != "ik":
            return {
                "ok": False,
                "reason": "release_effector is only calibrated for dig_mode=ik",
            }
        bucket = cfg.dump_bucket_open_rad
        if bucket is None:
            bucket = cfg.dig_bucket_open_rad
        env.driver.move_joints_blocking({"bucket": float(bucket)}, timeout_s=10.0)
        env.driver.mark_scoop(False)
        return {"ok": True, "bucket": float(bucket)}

    # ------------------------------------------------------------------ travel safety
    _TRAVEL_TOL_RAD = 0.15

    def _lift_bucket_for_travel(self) -> None:
        """Raise the work arm to the calibrated carry posture BEFORE the chassis
        moves — a hard, action-layer guarantee, not planner teaching.

        Measured live: parked near the pile, the first move in the (low) home
        posture plowed a FULL bucket out of the ramp; the model cannot be
        trusted to schedule the lift, so every base verb (and ``dump_soil``'s
        entry) does. The posture comes from ``cfg.dig_carry`` (the real 215F
        config's block — reading ``dig_cycle_tuning.carry_*_deg`` instead made
        this protection silently no-op live) with the tuning keys as a fallback.
        The tolerance check makes it free on haul chains (dig_soil already ends
        at carry). No calibrated posture stated → no invented lift.
        """
        cfg = getattr(self.env, "cfg", None)
        carry = getattr(cfg, "dig_carry", None)
        tuning = getattr(cfg, "dig_cycle_tuning", None) or {}
        if isinstance(carry, dict) and "boom" in carry and "arm" in carry:
            target = {
                "boom": float(carry["boom"]),
                "arm": float(carry["arm"]),
                "bucket": float(
                    carry.get("bucket", tuning.get("bucket_curl_deg", 0.15))
                ),
            }
        elif "carry_boom_deg" in tuning and "carry_arm_deg" in tuning:
            target = {
                "boom": float(tuning["carry_boom_deg"]),
                "arm": float(tuning["carry_arm_deg"]),
                "bucket": float(tuning.get("bucket_curl_deg", 0.15)),
            }
        else:
            return
        try:
            current = self.env.get_joint_positions()
            if all(
                abs(float(current.get(joint, value)) - value) <= self._TRAVEL_TOL_RAD
                for joint, value in target.items()
            ):
                return  # already travel-safe (e.g. mid-haul: dig_soil ends here)
            self.env.driver.move_joints_blocking(target, timeout_s=10.0)
        except Exception as exc:  # noqa: BLE001 - one clear business failure
            raise ValueError(
                f"travel lift failed; refusing to move the chassis with the "
                f"bucket down (it plows the pile): {exc}"
            ) from exc

    @implements(NAVIGATE_RELATIVE)
    def navigate_relative(
        self, dx_m: float, dy_m: float = 0.0, dyaw_rad: float = 0.0
    ) -> dict:
        self._lift_bucket_for_travel()
        return defaults.navigate_relative(self, dx_m, dy_m, dyaw_rad)

    @implements(ROTATE_BASE)
    def rotate_base(self, dyaw_rad: float) -> dict:
        self._lift_bucket_for_travel()
        return defaults.rotate_base(self, dyaw_rad)

    @implements(DRIVE_ARC)
    def drive_arc(self, radius_m: float, dyaw_rad: float) -> dict:
        self._lift_bucket_for_travel()
        return defaults.drive_arc(self, radius_m, dyaw_rad)

    def _get_ik(self, machine_path: str) -> Any:
        """Load/caches the per-machine IK model; native limits from this body."""
        if self._ik is None or self._ik_machine != machine_path:
            from jiuwen_agx.excavator_ik import ExcavatorIk, machine_file_path

            try:
                ik = ExcavatorIk.from_machine_file(machine_file_path(machine_path))
                cfg = self.env.cfg
                limits = getattr(cfg, "joint_limits", None)
                if limits:
                    ik.set_execution_limits_native(limits)
            except (FileNotFoundError, KeyError, ValueError) as exc:
                raise ValueError(
                    f"cannot load IK machine file {machine_path!r}: {exc}"
                ) from exc
            self._ik = ik
            self._ik_machine = machine_path
        return self._ik

    # ------------------------------------------------------------------ learned cycle
    @implements(ACT_EXECUTE)
    def act_exec(
        self,
        dig_x_m: float,
        dig_y_m: float,
        dump_x_m: float,
        dump_y_m: float,
    ) -> ActResult | ActFailure:
        """One policy-driven dig-and-dump cycle (see the ACT_EXECUTE contract).

        The policy emits chunks of absolute joint targets; each beat goes
        through ``move_joints_blocking`` so driver validation is the last gate
        on network output. Success = the scoop truth goes loaded→unloaded (the
        same measured mass threshold dig relies on); ``policy_max_beats`` is
        the failure backstop. Requires a configured policy (env gating already
        hides this action when none is set).
        """
        env = self.env
        if not isinstance(env, SimMachineEnv) or not isinstance(
            getattr(env, "cfg", None), AgxExcavatorConfig
        ):
            raise RuntimeError(
                "AgxExcavatorApi requires an env built from AgxExcavatorConfig"
            )
        cfg: AgxExcavatorConfig = env.cfg  # type: ignore[assignment]
        driver = env.driver
        try:
            check_cycle_preconditions(
                driver,
                dig_x_m=float(dig_x_m),
                dig_y_m=float(dig_y_m),
                dump_x_m=float(dump_x_m),
                dump_y_m=float(dump_y_m),
                reach_min_m=cfg.reach_min_m,
                reach_max_m=cfg.reach_max_m,
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        goal = {
            "dig_x_m": float(dig_x_m),
            "dig_y_m": float(dig_y_m),
            "dump_x_m": float(dump_x_m),
            "dump_y_m": float(dump_y_m),
        }

        def observe() -> dict[str, Any]:
            # ``scoop`` is the body's measured carry truth: the goal-act-v2
            # adapter consumes it for phase estimation; other policies ignore it.
            return {
                "joints": driver.get_joint_positions(),
                "goal": dict(goal),
                "scoop": bool(driver.scoop_state()),
            }

        try:
            policy = self._get_policy(cfg)
        except Exception as exc:  # noqa: BLE001 - surfaced as a readable failure
            return {"ok": False, "error": f"policy unavailable: {exc}"}

        started = time.perf_counter()
        policy.reset()
        try:
            queue = list(policy.predict(observe()))
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"policy predict failed: {exc}"}

        beats = 0
        was_loaded = False
        while beats < cfg.policy_max_beats:
            if not queue:  # chunk exhausted → re-observe and re-query
                try:
                    queue = list(policy.predict(observe()))
                except Exception as exc:  # noqa: BLE001
                    return {"ok": False, "error": f"policy predict failed: {exc}"}
            target = queue.pop(0)
            try:
                driver.move_joints_blocking(target, timeout_s=cfg.policy_beat_timeout_s)
            except ValueError as exc:
                # The driver's own validation is the per-beat guard on network
                # output; keep the reason readable instead of raising past the
                # runner's structured-failure path.
                return {
                    "ok": False,
                    "error": f"policy output rejected at beat {beats}: {exc}",
                }
            beats += 1
            if driver.scoop_state():
                was_loaded = True
            elif was_loaded:
                # loaded → unloaded: scooped, then dumped — one full cycle.
                return {
                    "ok": True,
                    "beats": beats,
                    "cycle_s": time.perf_counter() - started,
                }
        return {
            "ok": False,
            "error": (
                f"cycle incomplete after {beats} beats "
                f"(bucket {'was loaded but never dumped' if was_loaded else 'never loaded'})"
            ),
        }

    # ============================================================ 规划期校验（挖点智能体工具）
    @staticmethod
    def _interp_z_floor(radius_m: float, table: list) -> float | None:
        """标定表 [[radius, z_min], ...]（按半径升序）线性插值；出表范围取端值。"""
        pts = [(float(r), float(z)) for r, z in table]
        if not pts:
            return None
        if radius_m <= pts[0][0]:
            return pts[0][1]
        if radius_m >= pts[-1][0]:
            return pts[-1][1]
        for (r0, z0), (r1, z1) in zip(pts, pts[1:], strict=False):
            if r0 <= radius_m <= r1:
                t = (radius_m - r0) / max(r1 - r0, 1e-9)
                return z0 + t * (z1 - z0)
        return pts[-1][1]

    def verify_dig_point(self, dig_x_m: float, dig_y_m: float, dig_z_m: float) -> dict:
        """不动机械臂的挖点可行性校验（规划期/挖点智能体工具，sensing.face）。"""
        cfg = self.env.cfg
        reasons: list = list(
            verify_dig_point(
                dig_x_m=dig_x_m,
                dig_y_m=dig_y_m,
                dig_z_m=dig_z_m,
                reach_min_m=cfg.reach_min_m,
                reach_max_m=cfg.reach_max_m,
                reach_z_min_m=getattr(cfg, "reach_z_min_m", None),
                reach_z_max_m=getattr(cfg, "reach_z_max_m", None),
                cut_length_m=cfg.cut_length_m,
                min_drag_radius_m=cfg.dig_min_drag_radius_m,
            ).get("reasons", [])
        )
        # 机器事实：可达下限随半径抬高（"碗"形工作空间，标定表）。过深的
        # 挖点在远半径必然 entry 卡滞——规划期拒绝并提示分层，而不是让
        # 执行层去撞 8 拍 stall（2026-11-19 平地挖沟实弹定位）。
        floor_table = getattr(cfg, "dig_z_floor_at_radius_m", None)
        if floor_table:
            radius = math.hypot(float(dig_x_m), float(dig_y_m))
            z_floor = self._interp_z_floor(radius, floor_table)
            if z_floor is not None and float(dig_z_m) < z_floor:
                reasons.append(
                    f"半径 {radius:.2f} m 处机器可达下限 z≈{z_floor:.2f} m（标定值），"
                    f"dig_z_m={dig_z_m} 过深——请抬高该层 z；目标更深时分层挖"
                    f"（同 x/y 多个挖点、z 每层降 ≤{cfg.bite_m}）"
                )
        # 机器事实：可挖方位扇区（标定：侧/后方连空中都卡滞，只有前向 ±30°）。
        # 出扇区的点必须先挪机（基座系坐标随挪机换扇区），规划期拒绝。
        bearing_range = getattr(cfg, "dig_bearing_range_deg", None)
        if bearing_range and not self._bearing_in_range(
            math.degrees(math.atan2(float(dig_y_m), float(dig_x_m))), bearing_range
        ):
            lo, hi = (float(v) for v in bearing_range)
            bearing = (
                math.degrees(math.atan2(float(dig_y_m), float(dig_x_m))) + 360.0
            ) % 360.0
            reasons.append(
                f"挖点方位角 {bearing:.0f}° 在机器可挖扇区 [{lo:.0f}°, {hi:.0f}°] 之外"
                "（标定：该扇区外 entry 卡滞）——请把作业线移进前向扇区，"
                "或先挪机再挖（基座系坐标随挪机改变）"
            )
        return {"ok": not reasons, "reasons": reasons}

    @staticmethod
    def _bearing_in_range(bearing_deg: float, bearing_range: Any) -> bool:
        """方位角是否在标定扇区内（归一到 [0,360)；±1° 容差；lo>hi 跨 0°）。"""
        try:
            lo, hi = (float(v) for v in bearing_range)
        except (TypeError, ValueError):
            return True
        bearing = (
            float(bearing_deg) + 360.0
        ) % 360.0  # 调用方可能传 atan2 原值（负角）
        tol = 1.0  # 标定边界按 30° 步进测得，本身有粒度模糊
        if lo <= hi:
            return lo - tol <= bearing <= hi + tol
        return bearing >= lo - tol or bearing <= hi + tol

    def z_floor_at(self, x_m: float, y_m: float) -> float | None:
        """该半径处的标定入土下限（最低可达 z）；未标定返回 None。"""
        table = getattr(self.env.cfg, "dig_z_floor_at_radius_m", None)
        if not table:
            return None
        return self._interp_z_floor(math.hypot(float(x_m), float(y_m)), table)

    def candidate_dig_points(
        self,
        max_n: int = 8,
        near_xy: tuple[float, float] | None = None,
        ground_ref_m: float | None = None,
        min_height_m: float | None = None,
    ) -> dict:
        """确定性预筛候选挖点菜单（规划期，sensing.face）：从缓存的场景网格
        筛出满足全部标定约束（环带/扇区/入土下限）的点，按料厚降序、彼此
        ≥1 m 分布——空间决策智能体从合法菜单中选择，减少盲提-被拒的轮次。

        ``near_xy`` 给上一挖点/上一段作业点时，排序在料厚主序上叠一个轻微
        距离惩罚（每米 3 cm 料厚），相近厚度优先就近，避免来回跳。
        ``ground_ref_m`` + ``min_height_m``：清堆类任务只要高出当地地面足够
        厚的点（避免把地面/散落薄土当料，刮到料堆外）；挖沟类不传。"""
        grid = self._scene_grid
        if grid is None:
            return {"ok": False, "reason": "no cached grid (run scan_workface first)"}
        cfg = self.env.cfg
        floor_table = getattr(cfg, "dig_z_floor_at_radius_m", None)
        bearing_range = getattr(cfg, "dig_bearing_range_deg", None)
        r_min = max(
            cfg.reach_min_m,
            (cfg.dig_min_drag_radius_m + cfg.cut_length_m)
            if cfg.dig_min_drag_radius_m > 0
            else 0.0,
        )
        r_max = cfg.reach_max_m - 0.2
        ground = float(ground_ref_m) if ground_ref_m is not None else None
        min_height = float(min_height_m) if min_height_m is not None else None
        pool: list[dict] = []
        for r_idx, row in enumerate(grid.z):
            for c, zv in enumerate(row):
                if zv is None:
                    continue
                x, y = grid.x_at(c), grid.y_at(r_idx)
                radius = math.hypot(x, y)
                if not (r_min <= radius <= r_max):
                    continue
                if bearing_range and not self._bearing_in_range(
                    (math.degrees(math.atan2(y, x)) + 360.0) % 360.0, bearing_range
                ):
                    continue
                if floor_table is not None:
                    z_floor = self._interp_z_floor(radius, floor_table)
                    if z_floor is not None and zv < z_floor:
                        continue  # 地表低于该半径的可达下限——铲尖够不到
                height = zv - ground if ground is not None else zv
                if min_height is not None and height < min_height:
                    continue  # 高出地面不足一层料——地面/散落薄土，不是料堆
                pool.append(
                    {
                        "x_m": round(x, 3),
                        "y_m": round(y, 3),
                        "z_m": round(zv, 3),
                        "height_m": round(height, 3),
                        "radius_m": round(radius, 2),
                    }
                )
        # 按料厚降序；给了邻近参考点时叠轻微距离惩罚（料厚仍是主序）；
        # 贪心保持彼此 ≥1 m（菜单覆盖更广，不聚在峰顶）
        nx: float | None = None
        ny: float | None = None
        if near_xy is not None:
            try:
                nx, ny = float(near_xy[0]), float(near_xy[1])
            except (TypeError, ValueError, IndexError):
                nx, ny = None, None
        if nx is None or ny is None:
            pool.sort(key=lambda p: p.get("height_m", p["z_m"]), reverse=True)
        else:
            pool.sort(
                key=lambda p: p.get("height_m", p["z_m"])
                - 0.03 * math.hypot(p["x_m"] - nx, p["y_m"] - ny),
                reverse=True,
            )
        picked: list[dict] = []
        for p in pool:
            if all(
                math.hypot(p["x_m"] - q["x_m"], p["y_m"] - q["y_m"]) >= 1.0
                for q in picked
            ):
                picked.append(p)
            if len(picked) >= max(1, int(max_n)):
                break
        return {"ok": True, "candidates": picked}

    def verify_dump_point(
        self, dump_x_m: float, dump_y_m: float, dump_z_m: float
    ) -> dict:
        """不动机械臂的卸点可行性校验（规划期/挖点智能体工具，sensing.face）。"""
        cfg = self.env.cfg
        return verify_dump_point(
            dump_x_m=dump_x_m,
            dump_y_m=dump_y_m,
            dump_z_m=dump_z_m,
            reach_min_m=cfg.reach_min_m,
            reach_max_m=cfg.reach_max_m,
            reach_z_min_m=getattr(cfg, "reach_z_min_m", None),
            reach_z_max_m=getattr(cfg, "reach_z_max_m", None),
        )

    # ============================================================ 空间决策智能体（服务任务规划器）
    def spatial_decision(
        self,
        *,
        query: str,
        work_order: dict,
        api_base: str,
        api_key: str,
        model_name: str,
        envelope: dict | None = None,
        failure: dict | None = None,
        max_rounds: int = 12,
        max_points: int | None = None,
        temperature: float = 0.2,
        timeout_s: float = 120.0,
    ) -> dict:
        """空间决策智能体：挖点/卸点/站位成套方案（工作单契约）。

        任务规划器的下属：规划器把「挖什么、在哪一带、多少斗、约束」委托给
        本方法；智能体经 sample_terrain/verify_* 工具循环观察-提议-验证，
        返回结构化空间方案。物理合法性以 verify_* 为准。
        """
        return run_spatial_agent(
            query=query,
            work_order=work_order,
            api=self,
            api_base=api_base,
            api_key=api_key,
            model_name=model_name,
            envelope=envelope,
            failure=failure,
            max_rounds=max_rounds,
            max_points=max_points,
            temperature=temperature,
            timeout_s=timeout_s,
        )

    # ============================================================ 场景理解（统一场景表示，任务无关）
    def _reachable_stats(self, grid: Any, ground_ref: float | None) -> dict:
        """可达区（环带+扇区+z_floor）的最高 z / 最高离地料厚。

        完成度不能再用全场 z_max：工作面上可能有一个不可达高点（扇区外、
        太近/太远），它会把 done 永远卡住。这里只统计机器当前站位真正能
        挖到的格子，作为 done 的量化依据。
        """
        cfg = self.env.cfg
        try:
            r_min = max(
                float(getattr(cfg, "reach_min_m", 1.0)),
                float(getattr(cfg, "dig_min_drag_radius_m", 0.0) or 0.0)
                + float(getattr(cfg, "cut_length_m", 0.0) or 0.0),
            )
            r_max = float(getattr(cfg, "reach_max_m", 6.0)) - 0.2
        except (TypeError, ValueError):
            r_min, r_max = 1.0, 5.8
        floor_table = getattr(cfg, "dig_z_floor_at_radius_m", None)
        bearing_range = getattr(cfg, "dig_bearing_range_deg", None)
        zs: list[float] = []
        heights: list[float] = []
        for r_idx, row in enumerate(grid.z):
            for c, zv in enumerate(row):
                if zv is None:
                    continue
                x, y = grid.x_at(c), grid.y_at(r_idx)
                radius = math.hypot(x, y)
                if not (r_min <= radius <= r_max):
                    continue
                if bearing_range and not self._bearing_in_range(
                    (math.degrees(math.atan2(y, x)) + 360.0) % 360.0, bearing_range
                ):
                    continue
                if floor_table is not None:
                    z_floor = self._interp_z_floor(radius, floor_table)
                    if z_floor is not None and zv < z_floor:
                        continue
                zs.append(float(zv))
                heights.append(float(zv) - (ground_ref or 0.0))
        if not zs:
            return {
                "reachable_z_max_m": None,
                "reachable_height_max_m": None,
                "reachable_points": 0,
            }
        return {
            "reachable_z_max_m": round(max(zs), 3),
            "reachable_height_max_m": round(max(heights), 3),
            "reachable_points": len(zs),
        }

    def scan_workface(
        self,
        *,
        center_x_m: float | None = None,
        center_y_m: float | None = None,
        extent_m: float | None = None,
        step_m: float = 0.5,
    ) -> dict:
        """统一场景表示：高度网格 ASCII + 统计 + 语义区域（默认空）+ 机器包络。

        场景理解智能体的取景器，也是 route_options 的网格源。任务无关：
        本方法只产几何事实；语义区域（regions）由评测注入或场景理解智能体
        填写，代码不写任何任务类分支。
        """
        cfg = self.env.cfg
        cx = float(center_x_m) if center_x_m is not None else 0.0
        cy = float(center_y_m) if center_y_m is not None else 0.0
        extent = (
            float(extent_m) if extent_m is not None else float(cfg.reach_max_m) + 2.0
        )
        extent = max(1.0, float(extent))
        n = max(3, min(61, int(round(extent * 2 / float(step_m))) + 1))
        step = 2.0 * extent / (n - 1)
        pts = [
            [cx - extent + i * step, cy - extent + j * step]
            for j in range(n)
            for i in range(n)
        ]
        heights = self.env.surface(pts)
        points = [
            {"x": px, "y": py, "z": (float(z) if z is not None else None)}
            for (px, py), z in zip(pts, heights, strict=False)
        ]
        grid = terrain_tools.grid_from_points(points, step_m=step)
        self._scene_grid = grid
        envelope = {
            k: getattr(cfg, k)
            for k in (
                "reach_min_m",
                "reach_max_m",
                "reach_z_min_m",
                "reach_z_max_m",
                "dig_min_drag_radius_m",
                "cut_length_m",
            )
            if getattr(cfg, k, None) is not None
        }
        stats = terrain_tools.surface_stats(grid)
        ground_ref = terrain_tools.boundary_ground_ref(grid)
        if ground_ref is not None:
            stats["ground_ref_m"] = ground_ref
        stats.update(self._reachable_stats(grid, ground_ref))
        return {
            "ok": True,
            "grid": {
                "ascii": terrain_tools.ascii_render(grid),
                "x0_m": round(grid.x0_m, 3),
                "y0_m": round(grid.y0_m, 3),
                "dx_m": grid.dx_m,
                "rows": grid.rows,
                "cols": grid.cols,
            },
            "surface_stats": stats,
            "regions": [],
            "envelope": envelope,
        }

    def route_options(
        self, a_x_m: float, a_y_m: float, b_x_m: float, b_y_m: float, k: int = 3
    ) -> dict:
        """A→B 候选走廊（确定性几何工具，任务无关）：直线/最缓/最低，带代价。

        挖点智能体的规划工具：选项由 terrain_tools 确定性算出，智能体只择优，
        不编坐标。无缓存网格或覆盖不住两点时现场取景。
        """
        grid = self._scene_grid
        if (
            grid is None
            or not grid.covers(a_x_m, a_y_m)
            or not grid.covers(b_x_m, b_y_m)
        ):
            cx = (float(a_x_m) + float(b_x_m)) / 2.0
            cy = (float(a_y_m) + float(b_y_m)) / 2.0
            span = (
                math.hypot(float(b_x_m) - float(a_x_m), float(b_y_m) - float(a_y_m))
                / 2.0
                + 2.0
            )
            scan = self.scan_workface(center_x_m=cx, center_y_m=cy, extent_m=span)
            if not scan.get("ok"):
                return {"ok": False, "reason": "workface scan failed"}
            grid = self._scene_grid
        return terrain_tools.route_options(
            grid, (float(a_x_m), float(a_y_m)), (float(b_x_m), float(b_y_m)), k=k
        )

    def scene_understanding(
        self,
        *,
        query: str,
        scene: dict,
        api_base: str,
        api_key: str,
        model_name: str,
        **kwargs: Any,
    ) -> dict:
        """场景理解智能体：几何表示 → 语义摘要与区域表（原场景 dict 带回）。

        ok=True 时返回的 dict 增加 summary/regions 两个语义字段；失败时
        原样带回（不带语义层），上层降级为纯几何表示。
        """
        result = run_scene_agent(
            query=query,
            scene=scene,
            api_base=api_base,
            api_key=api_key,
            model_name=model_name,
            **kwargs,
        )
        scene = dict(scene)
        if result.get("ok"):
            scene["ok"] = True
            scene["summary"] = result["summary"]
            scene["regions"] = result["regions"]
        else:
            scene.setdefault("ok", False)
            scene["reason"] = result.get("reason")
        return scene

    def diagnose_failure(
        self,
        *,
        failure: dict,
        history: list | None = None,
        scene: dict | None = None,
        api_base: str,
        api_key: str,
        model_name: str,
        **kwargs: Any,
    ) -> dict:
        """执行监督智能体：结构化失败 → 归因 + 恢复方案（kind 固定枚举）。

        只判「病因」与「方向」，不动坐标——坐标仍由空间决策智能体按 verify
        循环产出。恢复方案作为诊断附进失败反馈，由任务规划器重规划时采纳。
        """
        return run_diagnosis_agent(
            failure=failure,
            history=history,
            scene=scene,
            api_base=api_base,
            api_key=api_key,
            model_name=model_name,
            **kwargs,
        )

    def _get_policy(self, cfg: AgxExcavatorConfig) -> Any:
        """Lazily construct the configured policy (cached on the api instance)."""
        if self._policy_obj is not None:
            return self._policy_obj
        from jiuwen_agx.policy import POLICIES

        policy_cfg = dict(cfg.policy or {})
        name = str(policy_cfg.get("name", ""))
        cls = POLICIES.get(name)
        if cls is None:
            raise ValueError(
                f"unknown policy {name!r} — registered policies: {sorted(POLICIES)}; "
                "for 'act' install the learning stack first "
                "(pip install -e extensions/jiuwen_agx[policy])"
            )
        self._policy_obj = cls(
            policy_cfg,
            joint_names=tuple(cfg.joint_names),
            joint_limits=cfg.joint_limits,
            home_joints=cfg.home_joints,
        )
        return self._policy_obj
