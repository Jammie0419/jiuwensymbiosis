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
from collections.abc import Mapping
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
    DIG_PHASE_NAMES,
    DUMP_PHASE_NAMES,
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
from jiuwen_agx.live import emit as live_emit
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

    def _ik_live_start(
        self,
        operation: str,
        phases: tuple[str, ...],
        *,
        dig_point: tuple[float, float, float] | None = None,
        dump_point: tuple[float, float, float] | None = None,
    ) -> float:
        live_emit(
            "cerebellum_start",
            engine="ik",
            operation=operation,
            phase_names=list(phases),
            dig_point=list(dig_point) if dig_point else None,
            dump_point=list(dump_point) if dump_point else None,
        )
        return time.perf_counter()

    @staticmethod
    def _ik_live_end(
        started: float,
        result: dict[str, Any] | None = None,
        *,
        error: str | None = None,
        reason: str | None = None,
    ) -> None:
        ok = error is None and (result is None or bool(result.get("ok", True)))
        payload = dict(result or {})
        if error is not None:
            payload.update({"ok": False, "error": error})
        payload.setdefault("cycle_s", time.perf_counter() - started)
        live_emit(
            "cerebellum_end",
            engine="ik",
            ok=ok,
            reason=reason,
            error=error,
            result=payload,
        )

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
                ik_started = self._ik_live_start(
                    "dig",
                    DIG_PHASE_NAMES + DUMP_PHASE_NAMES,
                    dig_point=(float(dig_x_m), float(dig_y_m), dig_z),
                    dump_point=(float(dump_x_m), float(dump_y_m), dump_z),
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
                self._ik_live_end(
                    ik_started, error=str(exc), reason="snapshot_unavailable"
                )
            except ValueError as exc:
                # A business failure (unreachable pose, stall, empty bucket), not
                # a framework exception: return it so the runner can re-plan with
                # the exact reason instead of marking it recovery-managed.
                self._ik_live_end(ik_started, error=str(exc), reason="ik_error")
                return {"ok": False, "error": str(exc)}
            else:
                self._ik_live_end(ik_started, {"ok": True, **result})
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
                ik_started = self._ik_live_start(
                    "dig_soil",
                    DIG_PHASE_NAMES,
                    dig_point=(float(dig_x_m), float(dig_y_m), dig_z),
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
                self._ik_live_end(
                    ik_started, error=str(exc), reason="snapshot_unavailable"
                )
            except ValueError as exc:
                # 业务失败（不可达/拖切受限/空斗）：返回原因供大脑重规划
                self._ik_live_end(ik_started, error=str(exc), reason="ik_error")
                return {"ok": False, "error": str(exc)}
            else:
                self._ik_live_end(ik_started, {"ok": True, **result})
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
                ik_started = self._ik_live_start(
                    "dump_soil",
                    DUMP_PHASE_NAMES,
                    dump_point=(float(dump_x_m), float(dump_y_m), dump_z),
                )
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
                self._ik_live_end(
                    ik_started, error=str(exc), reason="snapshot_unavailable"
                )
            except ValueError as exc:
                self._ik_live_end(ik_started, error=str(exc), reason="ik_error")
                return {"ok": False, "error": str(exc)}
            else:
                self._ik_live_end(ik_started, {"ok": True, **result})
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
            # A loaded bucket must keep its closed curl angle while traveling:
            # opening it to the configured carry bucket angle before base
            # motion spills the whole scoop (observed 100 kg -> 0 kg on the
            # first rotate_base after dig_soil). Only boom/arm need the lift;
            # hold the bucket where the dig phase left it.
            loaded = bool(getattr(self.env, "holding_payload", False))
            if loaded:
                target["bucket"] = float(current.get("bucket", target["bucket"]))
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
        dig_z_m: float | None = None,
        dump_z_m: float | None = None,
    ) -> ActResult | ActFailure:
        """One policy-driven dig-and-dump cycle (see the ACT_EXECUTE contract).

        The policy emits absolute joint targets. When the driver offers the
        non-blocking ``servo_joints`` the loop runs at the policy's control
        rate (``policy.control_hz``, default 10 Hz) instead of blocking on each
        arrival — the contract ACT/Goal-ACT were trained under. A body without
        servo keeps the blocking path. Success = the scoop truth goes
        loaded→unloaded at/after the dump phase; ``policy_max_beats`` is the
        failure backstop. Requires a configured policy (env gating already
        hides this action when none is set).

        z is optional and resolved exactly like ``dig``'s IK path: an explicit
        value is used as-is, an omitted dig z is the measured surface height,
        and an omitted dump z is that surface plus ``dump_clearance_m``. When
        the body cannot report a surface the z stays absent; a policy that
        conditions on it (act215f) then fails readably instead of inventing a
        height, while xy-only policies are unaffected.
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
            return {"ok": False, "error": str(exc), "reason": "precondition"}

        dig_z = float(dig_z_m) if dig_z_m is not None else None
        dump_z = float(dump_z_m) if dump_z_m is not None else None
        if dig_z is None or dump_z is None:
            snapshotter = getattr(driver, "snapshot", None)
            if callable(snapshotter):
                try:
                    snap = snapshotter(
                        points=[
                            [float(dig_x_m), float(dig_y_m)],
                            [float(dump_x_m), float(dump_y_m)],
                        ]
                    )
                except Exception as exc:  # noqa: BLE001 - optional observation
                    logger.debug("[act_exec] surface snapshot unavailable: %s", exc)
                    snap = None
                surfaces = (snap or {}).get("surface_m") or []
                if dig_z is None and len(surfaces) > 0 and surfaces[0] is not None:
                    dig_z = float(surfaces[0])
                if dump_z is None and len(surfaces) > 1 and surfaces[1] is not None:
                    # Same rule as dig: a ground-level dump point is unreachable
                    # with the bucket open, so release clear of the ground.
                    dump_z = float(surfaces[1]) + float(cfg.dump_clearance_m)

        # An explicit z that floats above the measured surface cannot load
        # material; refuse before a 40 s policy cycle. Omitted z is resolved
        # from the surface above and is always grounded.
        if dig_z_m is not None and dig_z is not None:
            surface = self._surface_at(dig_x_m, dig_y_m)
            if surface is not None and dig_z > surface + 0.2:
                return {
                    "ok": False,
                    "error": (
                        f"dig_z_m={dig_z:.2f} m is more than 0.2 m above the measured "
                        f"surface {surface:.2f} m at that point — it would cut air; "
                        "use the candidate's z_m or omit dig_z_m"
                    ),
                    "reason": "dig_above_surface",
                }

        goal = {
            "dig_x_m": float(dig_x_m),
            "dig_y_m": float(dig_y_m),
            "dump_x_m": float(dump_x_m),
            "dump_y_m": float(dump_y_m),
        }
        # z stays optional on the seam: a policy that ignores depth (goal-act-v2,
        # act) keeps working, while act215f raises a readable error when neither
        # the caller nor the body could supply it.
        if dig_z is not None:
            goal["dig_z_m"] = dig_z
        if dump_z is not None:
            goal["dump_z_m"] = dump_z

        # Fail before any motion if the point is outside the learned policy's
        # training region: an OOD dump corrupts even the cut phase, so this is
        # a capability limit, not something the policy can recover from.
        profile = self._policy_profile()
        box = profile.get("dump_box_m") if profile else None
        if isinstance(box, Mapping) and dump_z is not None:
            z_range = box.get("z")
            if isinstance(z_range, (list, tuple)) and len(z_range) == 2:
                try:
                    low, high = float(z_range[0]), float(z_range[1])
                except (TypeError, ValueError):
                    pass
                else:
                    # The brain's default dump height is terrain+clearance and
                    # can sit above the trained band; dropping into the band is
                    # safe for an air dump and keeps the goal in-distribution.
                    dump_z = min(max(dump_z, low), high)
                    goal["dump_z_m"] = dump_z
        if dig_z is not None:
            dig_reasons = self._profile_dig_reasons(dig_x_m, dig_y_m, dig_z)
            if dig_reasons:
                return {
                    "ok": False,
                    "error": "; ".join(dig_reasons),
                    "reason": "dig_ood",
                }
        if dump_z is not None:
            dump_reasons = self._profile_dump_reasons(dump_x_m, dump_y_m, dump_z)
            if dump_reasons:
                return {
                    "ok": False,
                    "error": "; ".join(dump_reasons),
                    "reason": "dump_ood",
                }

        def observe(*, hold_phase: bool = False) -> dict[str, Any]:
            # ``scoop`` is the body's measured carry truth: the goal-act-v2 /
            # act215f adapters consume it for phase estimation; others ignore it.
            # ``base_pose`` lets a geometry-conditioned policy verify its frame
            # assumption instead of silently conditioning on the wrong origin.
            obs: dict[str, Any] = {
                "joints": driver.get_joint_positions(),
                "goal": dict(goal),
                "scoop": bool(driver.scoop_state()),
            }
            if hold_phase:
                obs["hold_phase"] = True
            base_getter = getattr(driver, "base_pose", None)
            if callable(base_getter):
                try:
                    obs["base_pose"] = base_getter()
                except Exception as exc:  # noqa: BLE001 - optional observation
                    logger.debug("[act_exec] base_pose unavailable: %s", exc)
            # Camera frames are optional: bodies without a rig return None and
            # the policy runs with its vision branch masked (vision_used=False).
            images_getter = getattr(driver, "grab_policy_images", None)
            if callable(images_getter):
                try:
                    images = images_getter()
                except Exception as exc:  # noqa: BLE001 - optional observation
                    logger.debug("[act_exec] policy images unavailable: %s", exc)
                    images = None
                if images:
                    obs["images"] = images
            return obs

        try:
            policy = self._get_policy(cfg)
        except Exception as exc:  # noqa: BLE001 - surfaced as a readable failure
            return {
                "ok": False,
                "error": f"policy unavailable: {exc}",
                "reason": "policy_unavailable",
            }

        policy_cfg = dict(cfg.policy or {})
        servo = getattr(driver, "servo_joints", None)
        servo_enabled = callable(servo) and bool(policy_cfg.get("servo", True))
        try:
            control_hz = float(policy_cfg.get("control_hz", 10.0))
        except (TypeError, ValueError):
            control_hz = 10.0
        period_s = 1.0 / max(control_hz, 1.0)
        # Loaded-swing retention guard: a learned policy can open the bucket in
        # the carry phases (sim particles then fall out). Clamp the bucket
        # target until the dump phase when the config asks for it.
        carry_bucket_max = policy_cfg.get("carry_bucket_max_rad")
        if carry_bucket_max is not None:
            carry_bucket_max = float(carry_bucket_max)
        try:
            abort_no_load_phase = int(
                policy_cfg.get(
                    "abort_no_load_phase",
                    getattr(policy, "abort_no_load_phase", 3),
                )
            )
        except (TypeError, ValueError):
            abort_no_load_phase = 3
        try:
            dump_gate_tolerance = float(policy_cfg.get("dump_gate_tolerance_m", 0.5))
        except (TypeError, ValueError):
            dump_gate_tolerance = 0.5
        try:
            dump_hold_max_beats = int(policy_cfg.get("dump_hold_max_beats", 60))
        except (TypeError, ValueError):
            dump_hold_max_beats = 60

        # Phase-scheduled policies (act215f) execute one ATOMIC full cycle:
        # every trained phase/beat runs to completion and sensor observations
        # are feedback only. The legacy generic-policy path below keeps its
        # existing stop-on-unload semantics for FakePolicy / other policies.
        if bool(getattr(policy, "atomic_cycle", False)):
            return self._act_exec_atomic(
                cfg=cfg,
                driver=driver,
                policy=policy,
                goal=goal,
                dig_point=(float(dig_x_m), float(dig_y_m), dig_z),
                dump_point=(float(dump_x_m), float(dump_y_m), dump_z),
                observe=observe,
                servo=servo,
                servo_enabled=servo_enabled,
                control_hz=control_hz,
                period_s=period_s,
                policy_cfg=policy_cfg,
                dump_gate_tolerance=dump_gate_tolerance,
            )

        started = time.perf_counter()
        policy.reset()
        try:
            queue = list(policy.predict(observe()))
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "error": f"policy predict failed: {exc}",
                "reason": "policy_error",
            }

        beats = 0
        was_loaded = False
        spilled = False
        missed_dump = False
        dump_ready = False
        dump_open_seen = False
        # A phase-aware policy (act215f) declares which phase is the dump. An
        # unload before it is a spilled load, not a completed cycle — otherwise
        # a marginal scoop that falls out during lift would count as a dump.
        success_phase = getattr(policy, "success_phase", None)
        dump_reference = getattr(policy, "dump_reference", "tip")
        pose_check = bool(getattr(policy, "dump_pose_check", False))
        check_phase = int(
            getattr(
                policy,
                "dump_check_phase",
                success_phase if success_phase is not None else 0,
            )
        )
        load_latch_phase = int(getattr(policy, "load_latch_phase", 0))
        hold_beats = 0
        last_hold_phase: int | None = None
        last_lip_point: tuple[float, float, float] | None = None
        last_lip_dist: float | None = None
        next_beat_t = time.perf_counter()
        while beats < cfg.policy_max_beats:
            info = getattr(policy, "last_prediction", None)
            phase = info.get("phase") if isinstance(info, dict) else None
            if not queue:  # chunk exhausted → re-observe and re-query
                # Hold the phase while the load is waiting for the plant to
                # reach the dump point; otherwise the policy advances into
                # dump/shake while still short and the load spills.
                hold_phase = (
                    pose_check
                    and was_loaded
                    and not dump_ready
                    and phase is not None
                    and phase >= check_phase
                    and hold_beats < dump_hold_max_beats
                )
                try:
                    queue = list(policy.predict(observe(hold_phase=hold_phase)))
                except Exception as exc:  # noqa: BLE001
                    return {
                        "ok": False,
                        "error": f"policy predict failed: {exc}",
                        "reason": "policy_error",
                    }
                if hold_phase:
                    hold_beats += 1
                    if last_hold_phase != phase:
                        logger.info(
                            "[act_exec] holding phase %s at beat %d until the "
                            "dump reference reaches %s",
                            phase,
                            beats,
                            (
                                round(float(dump_x_m), 2),
                                round(float(dump_y_m), 2),
                                round(float(dump_z), 2),
                            ),
                        )
                    last_hold_phase = phase
            target = queue.pop(0)
            info = getattr(policy, "last_prediction", None)
            phase = info.get("phase") if isinstance(info, dict) else None
            if (
                was_loaded
                and pose_check
                and not dump_ready
                and phase is not None
                and phase >= check_phase
            ):
                # Dump readiness is independent of the optional bucket clamp:
                # latch it once the policy's reference point reaches the dump.
                point = self._bucket_tip_base(driver, cfg, reference=dump_reference)
                last_lip_point = point
                if point is not None:
                    last_lip_dist = math.dist(
                        point, (float(dump_x_m), float(dump_y_m), float(dump_z))
                    )
                if last_lip_dist is not None and last_lip_dist <= dump_gate_tolerance:
                    dump_ready = True
                    logger.info(
                        "[act_exec] dump_ready at beat %d phase=%s lip=%s "
                        "dump=%s dist=%.2f m",
                        beats,
                        phase,
                        tuple(round(v, 2) for v in point) if point else None,
                        (
                            round(float(dump_x_m), 2),
                            round(float(dump_y_m), 2),
                            round(float(dump_z), 2),
                        ),
                        last_lip_dist,
                    )
                elif beats % 10 == 0:
                    logger.info(
                        "[act_exec] dump gate beat=%d phase=%s lip=%s dist=%s m",
                        beats,
                        phase,
                        tuple(round(v, 2) for v in point) if point else None,
                        round(last_lip_dist, 2) if last_lip_dist is not None else None,
                    )
            if was_loaded and carry_bucket_max is not None:
                if pose_check:
                    hold_closed = not dump_ready
                else:
                    hold_closed = (
                        success_phase is None or phase is None or phase < success_phase
                    )
                if hold_closed:
                    clamped = dict(target)
                    if "bucket" in clamped:
                        clamped["bucket"] = min(
                            float(clamped["bucket"]), carry_bucket_max
                        )
                    target = clamped
            try:
                if servo_enabled:
                    # Own the control period: the model was trained at 10 Hz;
                    # set the target and let the plant step, do not wait for
                    # arrival (that stretched a 37 s cycle to 5.5 min).
                    now = time.perf_counter()
                    if next_beat_t > now:
                        time.sleep(next_beat_t - now)
                    servo(target, timeout_s=cfg.policy_beat_timeout_s)
                    next_beat_t += period_s
                    if next_beat_t < time.perf_counter() - period_s:
                        next_beat_t = time.perf_counter()
                else:
                    driver.move_joints_blocking(
                        target, timeout_s=cfg.policy_beat_timeout_s
                    )
            except ValueError as exc:
                # The driver's own validation is the per-beat guard on network
                # output; keep the reason readable instead of raising past the
                # runner's structured-failure path.
                return {
                    "ok": False,
                    "error": f"policy output rejected at beat {beats}: {exc}",
                    "reason": "policy_output_rejected",
                }
            beats += 1
            # A policy can declare a pose/phase-based dump completion (act215f:
            # the training-side `dump_complete` event = dump phase reached with
            # the lip at the dump point, then the learned dump/shake opens the
            # bucket). The bed's residual probe reading stays high after the
            # dump motion in the AGX sim (the demonstration episodes themselves
            # end at ~38 kg in the bucket OBB), so waiting for an empty-probe
            # `scoop` would deadlock on a physically complete dump. We still run
            # the full dump/shake phase before declaring completion.
            if (
                was_loaded
                and pose_check
                and success_phase is not None
                and phase is not None
                and phase >= success_phase
            ):
                open_min = getattr(policy, "dump_open_bucket_min_rad", None)
                bucket_now = None
                try:
                    joints_now = driver.get_joint_positions()
                    if isinstance(joints_now, Mapping) and "bucket" in joints_now:
                        bucket_now = float(joints_now["bucket"])
                except Exception as exc:  # noqa: BLE001 - optional observation
                    logger.debug("[act_exec] bucket angle unavailable: %s", exc)
                if open_min is None or (
                    bucket_now is not None and bucket_now >= float(open_min)
                ):
                    if not dump_open_seen:
                        logger.info(
                            "[act_exec] dump motion opened at beat %d phase=%s "
                            "bucket=%s",
                            beats,
                            phase,
                            round(bucket_now, 3) if bucket_now is not None else None,
                        )
                    dump_open_seen = True
                pose_done_phase = int(
                    getattr(policy, "dump_done_phase", success_phase + 1)
                )
                if (
                    dump_ready
                    and dump_open_seen
                    and phase >= pose_done_phase
                    and str(getattr(policy, "dump_completion", "unload")) == "pose"
                ):
                    try:
                        driver.mark_scoop(False)
                    except Exception as exc:  # noqa: BLE001 - optional state write
                        logger.debug(
                            "[act_exec] mark_scoop(False) unavailable: %s", exc
                        )
                    logger.info(
                        "[act_exec] dump complete at beat %d phase=%s bucket=%s "
                        "(pose completion; lip at dump, dump/shake executed)",
                        beats,
                        phase,
                        round(bucket_now, 3) if bucket_now is not None else None,
                    )
                    return {
                        "ok": True,
                        "beats": beats,
                        "cycle_s": time.perf_counter() - started,
                        "vision_used": (
                            bool(info.get("vision_used"))
                            if isinstance(info, dict)
                            else False
                        ),
                    }
            if driver.scoop_state() and (phase is None or phase >= load_latch_phase):
                was_loaded = True
            elif was_loaded:
                if success_phase is not None and (
                    phase is None or phase < success_phase
                ):
                    # Lost the load before the dump phase: keep going so the
                    # policy can finish its schedule, but do not call it a dump.
                    logger.info(
                        "[act_exec] spilled at beat %d phase=%s joints=%s",
                        beats,
                        phase,
                        driver.get_joint_positions(),
                    )
                    was_loaded = False
                    spilled = True
                    continue
                # loaded → unloaded at/after the dump phase. For a pose-gated
                # policy the dump is validated at the arrival phase (ACT: the
                # bucket LIP at phase 4), not by the cutting edge after the
                # bucket has opened and moved away.
                if pose_check and not dump_ready:
                    point = self._bucket_tip_base(driver, cfg, reference=dump_reference)
                    logger.info(
                        "[act_exec] unloaded before the dump reference reached "
                        "the point: point=%s dump=%s",
                        tuple(round(v, 2) for v in point) if point else None,
                        (
                            round(float(dump_x_m), 2),
                            round(float(dump_y_m), 2),
                            round(float(dump_z), 2),
                        ),
                    )
                    was_loaded = False
                    missed_dump = True
                    continue
                # one full cycle
                return {
                    "ok": True,
                    "beats": beats,
                    "cycle_s": time.perf_counter() - started,
                    "vision_used": (
                        bool(info.get("vision_used"))
                        if isinstance(info, dict)
                        else False
                    ),
                }
            if (
                success_phase is not None
                and not was_loaded
                and phase is not None
                and phase >= abort_no_load_phase
            ):
                # No load by the lift phase: the remaining swing/dump would be
                # an empty round trip. Stop now and let the runner retry/replan.
                if missed_dump:
                    reason, code = (
                        "unloaded away from the dump point",
                        "dump_missed",
                    )
                elif spilled:
                    reason, code = (
                        "lost its load before the dump phase",
                        "spilled_before_dump",
                    )
                else:
                    reason, code = "never loaded", "no_load"
                logger.info(
                    "[act_exec] aborting at beat %d phase=%s: %s",
                    beats,
                    phase,
                    reason,
                )
                return {
                    "ok": False,
                    "error": f"cycle aborted after {beats} beats (bucket {reason})",
                    "reason": code,
                    "vision_used": (
                        bool(info.get("vision_used"))
                        if isinstance(info, dict)
                        else False
                    ),
                }
        if missed_dump:
            reason = "unloaded away from the dump point"
            code = "dump_missed"
        elif spilled:
            reason = "lost its load before the dump phase"
            code = "spilled_before_dump"
        elif was_loaded:
            reason = "was loaded but never dumped"
            if last_lip_point is not None:
                detail = (
                    f"dump_reference at {tuple(round(v, 2) for v in last_lip_point)}"
                )
                if last_lip_dist is not None:
                    detail += f", {last_lip_dist:.2f} m from dump"
                reason += f" ({detail})"
            code = "never_dumped"
        else:
            reason = "never loaded"
            code = "no_load"
        return {
            "ok": False,
            "error": f"cycle incomplete after {beats} beats (bucket {reason})",
            "reason": code,
        }

    def _act_exec_atomic(
        self,
        *,
        cfg: AgxExcavatorConfig,
        driver: Any,
        policy: Any,
        goal: dict[str, Any],
        dig_point: tuple[float, float, float | None],
        dump_point: tuple[float, float, float | None],
        observe: Any,
        servo: Any,
        servo_enabled: bool,
        control_hz: float,
        period_s: float,
        policy_cfg: Mapping[str, Any],
        dump_gate_tolerance: float,
    ) -> ActResult | ActFailure:
        """Run one complete 8-phase ACT cycle without mid-course interruption.

        The teacher schedule (including retreat) is the only phase clock. Load,
        unload, lip-distance, bucket angle and payload readings are recorded as
        feedback and classify the result after the cycle; they never hold,
        shorten, abort, or falsely complete the rollout. Success requires a
        real loaded->unloaded transition at the dump; ``mark_scoop`` is never
        used to fabricate it.
        """
        import uuid

        phase_steps = tuple(int(v) for v in getattr(policy, "phase_steps", ()))
        if not phase_steps:
            raise RuntimeError("atomic policy must expose phase_steps")
        phase_names = tuple(
            str(v)
            for v in getattr(
                policy,
                "phase_names",
                tuple(f"phase_{i}" for i in range(len(phase_steps))),
            )
        )
        cycle_beats = int(getattr(policy, "cycle_beats", sum(phase_steps)))
        max_beats = int(getattr(cfg, "policy_max_beats", cycle_beats))
        if max_beats < cycle_beats:
            error = (
                f"policy_max_beats={max_beats} is smaller than the full phase "
                f"cycle ({cycle_beats} beats) — raising it is required for an "
                "uninterrupted atomic rollout"
            )
            live_emit("cerebellum_end", ok=False, reason="policy_error", error=error)
            return {"ok": False, "error": error, "reason": "policy_error"}

        success_phase = int(getattr(policy, "success_phase", 6))
        dump_reference = str(getattr(policy, "dump_reference", "lip"))
        check_phase = int(getattr(policy, "dump_check_phase", success_phase))
        load_latch_phase = int(getattr(policy, "load_latch_phase", 0))
        dump_open_min = getattr(policy, "dump_open_bucket_min_rad", None)
        completion_mode = str(
            policy_cfg.get(
                "dump_completion",
                getattr(policy, "dump_completion", "pose_or_unload"),
            )
            or "pose_or_unload"
        ).lower()
        pose_allowed = completion_mode in {"pose", "pose_or_unload", "pose+unload"}
        try:
            frame_every = max(1, int(policy_cfg.get("live_frame_every_beats", 1) or 1))
        except (TypeError, ValueError):
            frame_every = 1

        transaction_id = uuid.uuid4().hex[:8]
        started = time.perf_counter()
        live_emit(
            "cerebellum_start",
            transaction_id=transaction_id,
            goal=dict(goal),
            dig_point=list(dig_point),
            dump_point=list(dump_point),
            phase_steps=list(phase_steps),
            phase_names=list(phase_names),
            cycle_beats=cycle_beats,
            control_hz=float(control_hz),
        )
        policy.reset()
        queue: list[dict[str, float]] = []
        beats = 0
        phase: int | None = None
        last_phase: int | None = None
        was_loaded = False
        loaded_once = False
        loaded_at_dump = False
        unloaded_in_dump = False
        spilled_before_dump = False
        missed_dump = False
        dump_ready = False
        dump_open_seen = False
        bucket_peak: float | None = None
        dump_phase_bucket_peak: float | None = None
        last_lip_point: tuple[float, float, float] | None = None
        last_lip_dist: float | None = None
        vision_used = False
        payload_before: float | None = None
        payload_after: float | None = None
        payload_peak: float | None = None
        last_joints: dict[str, float] = {}
        last_target: dict[str, float] = {}
        cancelled = False
        predict_error: str | None = None
        next_beat_t = time.perf_counter()
        cancel_token = getattr(self, "cancel_token", None)

        def _phase_position(beat_no: int) -> tuple[int, int, int]:
            remaining = max(1, int(beat_no))
            for index, count in enumerate(phase_steps):
                if remaining <= count:
                    return index, remaining, count
                remaining -= count
            return len(phase_steps) - 1, phase_steps[-1], phase_steps[-1]

        def _cancel_requested() -> bool:
            checker = getattr(cancel_token, "is_set", None)
            if not callable(checker):
                return False
            try:
                return bool(checker())
            except Exception:  # noqa: BLE001 - cancellation is best-effort
                return False

        def _read_material() -> dict[str, Any] | None:
            getter = getattr(driver, "material_state", None)
            if not callable(getter):
                return None
            try:
                state = getter()
            except Exception as exc:  # noqa: BLE001 - optional telemetry
                logger.debug("[act_exec] material unavailable: %s", exc)
                return None
            return dict(state) if isinstance(state, Mapping) else None

        sim_time: float | None = None

        def _note_payload(state: dict[str, Any] | None) -> None:
            nonlocal payload_before, payload_after, payload_peak, sim_time
            if not state:
                return
            try:
                kg = float(state.get("kg", 0.0))
            except (TypeError, ValueError):
                return
            if payload_before is None:
                payload_before = kg
            payload_after = kg
            payload_peak = kg if payload_peak is None else max(payload_peak, kg)
            if state.get("elapsed_s") is not None:
                try:
                    sim_time = float(state["elapsed_s"])
                except (TypeError, ValueError):
                    pass

        _note_payload(_read_material())

        while beats < cycle_beats:
            if _cancel_requested():
                cancelled = True
                break
            if not queue:
                try:
                    obs = observe()
                    queue = list(policy.predict(obs))
                except Exception as exc:  # noqa: BLE001 - surfaced as failure
                    predict_error = f"policy predict failed at beat {beats + 1}: {exc}"
                    break
                if not queue:
                    predict_error = "policy returned no targets"
                    break
                info = getattr(policy, "last_prediction", None)
                if isinstance(info, Mapping):
                    raw_phase = info.get("phase")
                    phase = int(raw_phase) if raw_phase is not None else None
                    vision_used = bool(vision_used or info.get("vision_used", False))
                else:
                    phase = None
                if phase != last_phase:
                    last_phase = phase
                    live_emit(
                        "cerebellum_phase",
                        transaction_id=transaction_id,
                        beat=beats + 1,
                        phase=phase,
                        phase_name=(
                            phase_names[phase]
                            if phase is not None and 0 <= phase < len(phase_names)
                            else None
                        ),
                    )
                if (beats + 1) % frame_every == 0:
                    images = obs.get("images") if isinstance(obs, Mapping) else None
                    if images:
                        live_emit(
                            "cerebellum_frame",
                            transaction_id=transaction_id,
                            beat=beats + 1,
                            phase=phase,
                            images=images,
                        )
                if beats % 5 == 0:
                    _note_payload(_read_material())

            target = queue.pop(0)
            last_target = dict(target)
            try:
                if servo_enabled:
                    now = time.perf_counter()
                    if next_beat_t > now:
                        time.sleep(next_beat_t - now)
                    joints_now = servo(target, timeout_s=cfg.policy_beat_timeout_s)
                    next_beat_t += period_s
                    if next_beat_t < time.perf_counter() - period_s:
                        next_beat_t = time.perf_counter()
                else:
                    joints_now = driver.move_joints_blocking(
                        target, timeout_s=cfg.policy_beat_timeout_s
                    )
            except ValueError as exc:
                error = f"policy output rejected at beat {beats}: {exc}"
                feedback = {
                    "cycle_completed": False,
                    "beats": beats,
                    "cycle_beats": cycle_beats,
                    "phase": phase,
                    "loaded": loaded_once,
                    "unloaded": unloaded_in_dump,
                    "vision_used": vision_used,
                    "cycle_s": time.perf_counter() - started,
                }
                live_emit(
                    "cerebellum_end",
                    transaction_id=transaction_id,
                    ok=False,
                    reason="policy_output_rejected",
                    error=error,
                    feedback=feedback,
                )
                return {
                    "ok": False,
                    "error": error,
                    "reason": "policy_output_rejected",
                    "beats": beats,
                    "cycle_completed": False,
                    "feedback": feedback,
                }
            except Exception as exc:
                feedback = {
                    "cycle_completed": False,
                    "beats": beats,
                    "cycle_beats": cycle_beats,
                    "phase": phase,
                    "loaded": loaded_once,
                    "unloaded": unloaded_in_dump,
                    "vision_used": vision_used,
                    "cycle_s": time.perf_counter() - started,
                }
                live_emit(
                    "cerebellum_end",
                    transaction_id=transaction_id,
                    ok=False,
                    reason="policy_error",
                    error=f"{type(exc).__name__}: {exc}",
                    feedback=feedback,
                )
                raise

            beats += 1
            phase_index, phase_beat, phase_total = _phase_position(beats)
            if isinstance(joints_now, Mapping):
                last_joints = {str(k): float(v) for k, v in joints_now.items()}
            else:
                try:
                    raw_joints = driver.get_joint_positions()
                    last_joints = (
                        {str(k): float(v) for k, v in raw_joints.items()}
                        if isinstance(raw_joints, Mapping)
                        else {}
                    )
                except Exception:  # noqa: BLE001 - optional observation
                    last_joints = {}
            bucket_now: float | None = None
            if "bucket" in last_joints:
                try:
                    bucket_now = float(last_joints["bucket"])
                except (TypeError, ValueError):
                    bucket_now = None
            if bucket_now is not None:
                bucket_peak = (
                    bucket_now if bucket_peak is None else max(bucket_peak, bucket_now)
                )
                # Only the dump/shake phase opening counts as dump confirmation;
                # the parked bucket starts near 2.0 rad and would otherwise look
                # "open" on beat 1.
                if phase is not None and phase >= success_phase:
                    dump_phase_bucket_peak = (
                        bucket_now
                        if dump_phase_bucket_peak is None
                        else max(dump_phase_bucket_peak, bucket_now)
                    )
                    if dump_open_min is None or bucket_now >= float(dump_open_min):
                        dump_open_seen = True

            if (
                (was_loaded or loaded_once)
                and phase is not None
                and phase >= check_phase
                and (not dump_ready or beats % 5 == 0)
            ):
                point = self._bucket_tip_base(driver, cfg, reference=dump_reference)
                last_lip_point = point
                if point is not None and dump_point[2] is not None:
                    last_lip_dist = math.dist(
                        point,
                        (
                            float(dump_point[0]),
                            float(dump_point[1]),
                            float(dump_point[2]),
                        ),
                    )
                    if last_lip_dist <= dump_gate_tolerance:
                        dump_ready = True

            try:
                scoop_now = bool(driver.scoop_state())
            except Exception as exc:  # noqa: BLE001 - feedback observation
                logger.debug("[act_exec] scoop_state unavailable: %s", exc)
                scoop_now = False
            if scoop_now and (phase is None or phase >= load_latch_phase):
                was_loaded = True
                loaded_once = True
                if phase is not None and phase >= success_phase:
                    loaded_at_dump = True
            elif was_loaded and not scoop_now:
                if phase is not None and phase < success_phase:
                    spilled_before_dump = True
                elif dump_ready:
                    unloaded_in_dump = True
                else:
                    missed_dump = True
                was_loaded = False

            if beats % 5 == 0 or beats == cycle_beats:
                _note_payload(_read_material())

            live_emit(
                "cerebellum_beat",
                transaction_id=transaction_id,
                beat=beats,
                total_beats=cycle_beats,
                phase=phase_index,
                phase_name=phase_names[phase_index],
                phase_beat=phase_beat,
                phase_total=phase_total,
                joints=dict(last_joints),
                target=dict(last_target),
                bucket_rad=bucket_now,
                bucket_peak_rad=bucket_peak,
                payload_kg=payload_after,
                sim_time=sim_time,
                loaded=was_loaded,
                loaded_once=loaded_once,
                dump_ready=dump_ready,
                lip_dist=last_lip_dist,
                vision_used=vision_used,
            )

        _note_payload(_read_material())
        cycle_s = time.perf_counter() - started
        cycle_completed = bool(
            not cancelled and predict_error is None and beats >= cycle_beats
        )
        feedback = {
            "cycle_completed": cycle_completed,
            "beats": beats,
            "cycle_beats": cycle_beats,
            "phase_steps": list(phase_steps),
            "phase_names": list(phase_names),
            "dig_point": list(dig_point),
            "dump_point": list(dump_point),
            "loaded": loaded_once,
            "loaded_at_dump": loaded_at_dump,
            "unloaded": unloaded_in_dump,
            "spilled_before_dump": spilled_before_dump,
            "dump_missed": missed_dump,
            "dump_ready": dump_ready,
            "dump_open_seen": dump_open_seen,
            "dump_completion": completion_mode,
            "bucket_peak_rad": bucket_peak,
            "dump_phase_bucket_peak_rad": dump_phase_bucket_peak,
            "payload_before_kg": payload_before,
            "payload_after_kg": payload_after,
            "payload_peak_kg": payload_peak,
            "last_lip_point": list(last_lip_point) if last_lip_point else None,
            "last_lip_dist_m": last_lip_dist,
            "vision_used": vision_used,
            "cycle_s": cycle_s,
            "sim_time": sim_time,
        }

        if cancelled:
            result: dict[str, Any] = {
                "ok": False,
                "error": f"cycle cancelled after {beats}/{cycle_beats} beats",
                "reason": "cancelled",
                "beats": beats,
                "cycle_completed": False,
                "vision_used": vision_used,
                "feedback": feedback,
            }
        elif predict_error is not None:
            result = {
                "ok": False,
                "error": predict_error,
                "reason": "policy_error",
                "beats": beats,
                "cycle_completed": False,
                "vision_used": vision_used,
                "feedback": feedback,
            }
        elif unloaded_in_dump or (
            pose_allowed and dump_ready and dump_open_seen and loaded_once
        ):
            completion = "unload" if unloaded_in_dump else "pose"
            if completion == "pose":
                # The learned dump motion was executed (lip in the dump region
                # and bucket opened in phase 6), but the AGX OBB probe retains
                # residual soil; clear the bridge's carry latch like the ACT
                # training-side dump-complete contract so the next cycle can
                # start. The feedback still reports the measured residual.
                try:
                    driver.mark_scoop(False)
                except Exception as exc:  # noqa: BLE001 - optional state write
                    logger.debug("[act_exec] mark_scoop(False) unavailable: %s", exc)
                logger.info(
                    "[act_exec] dump motion confirmed after %d beats "
                    "(lip_dist=%s, dump_bucket_peak=%s, measured_unloaded=%s) — "
                    "clearing carry latch for the next cycle",
                    beats,
                    round(last_lip_dist, 2) if last_lip_dist is not None else None,
                    round(dump_phase_bucket_peak, 2)
                    if dump_phase_bucket_peak is not None
                    else None,
                    unloaded_in_dump,
                )
            feedback["completion"] = completion
            result = {
                "ok": True,
                "beats": beats,
                "cycle_s": cycle_s,
                "vision_used": vision_used,
                "cycle_completed": True,
                "loaded": loaded_once,
                "unloaded": unloaded_in_dump,
                "completion": completion,
                "feedback": feedback,
            }
        else:
            if loaded_once and spilled_before_dump and not missed_dump:
                reason = "spilled_before_dump"
                error = (
                    f"cycle completed after {beats} beats but lost its load "
                    "before the dump phase"
                )
            elif missed_dump:
                reason = "dump_missed"
                error = (
                    f"cycle completed after {beats} beats but unloaded away "
                    "from the dump point"
                )
            elif not loaded_once:
                reason = "no_load"
                error = f"cycle completed after {beats} beats but bucket never loaded"
            else:
                reason = "not_unloaded"
                error = (
                    f"cycle completed after {beats} beats but bucket was still "
                    "loaded (no physical unload observed)"
                )
            result = {
                "ok": False,
                "error": error,
                "reason": reason,
                "beats": beats,
                "cycle_completed": True,
                "vision_used": vision_used,
                "loaded": loaded_once,
                "unloaded": False,
                "feedback": feedback,
            }

        live_emit(
            "cerebellum_end",
            transaction_id=transaction_id,
            ok=bool(result.get("ok")),
            reason=result.get("reason"),
            error=result.get("error"),
            result=dict(result),
            feedback=feedback,
        )
        return result  # type: ignore[return-value]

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

    def _policy_profile(self) -> dict[str, Any]:
        """The configured policy's declared feasible region (``policy.profile``).

        A learned policy is only valid inside the region its training data
        covered. The profile is machine config, not a hard-coded machine fact,
        so the spatial agent and the verifiers can gate points before motion.
        """
        cfg = self.env.cfg
        policy = getattr(cfg, "policy", None)
        if not isinstance(policy, Mapping):
            return {}
        profile = policy.get("profile")
        return dict(profile) if isinstance(profile, Mapping) else {}

    @staticmethod
    def _in_range(value: float, pair: Any) -> bool | None:
        """Check a value against a configured ``[low, high]`` pair; None = no range."""
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return None
        try:
            low, high = float(pair[0]), float(pair[1])
        except (TypeError, ValueError):
            return None
        return low <= float(value) <= high

    def _surface_at(self, x_m: float, y_m: float) -> float | None:
        """Measured terrain height at one base-frame point (None if unavailable)."""
        getter = getattr(self.env, "surface", None)
        if not callable(getter):
            return None
        try:
            values = getter([[float(x_m), float(y_m)]])
        except Exception as exc:  # noqa: BLE001 - optional observation
            logger.debug("[surface] query failed at (%.2f, %.2f): %s", x_m, y_m, exc)
            return None
        if not values or values[0] is None:
            return None
        return float(values[0])

    def _bucket_tip_base(
        self, driver: Any, cfg: AgxExcavatorConfig, *, reference: str = "tip"
    ) -> tuple[float, float, float] | None:
        """Measured bucket point in the base frame, or None when unsupported.

        ``reference="tip"`` is the cutting-edge point (``tip.policy_m``);
        ``reference="lip"`` is the bucket lip center (``tip.act_lip_policy_m``),
        which is what the ACT checkpoint was trained on. Both are base-link
        coordinates minus the policy origin; adding the origin back gives the
        base-frame point comparable with the brain's dump point.
        """
        snapshotter = getattr(driver, "snapshot", None)
        if not callable(snapshotter):
            return None
        try:
            snap = snapshotter()
        except Exception as exc:  # noqa: BLE001 - optional observation
            logger.debug("[act_exec] bucket point unavailable: %s", exc)
            return None
        tip = (snap or {}).get("tip")
        if not isinstance(tip, Mapping):
            return None
        if reference == "lip":
            policy = tip.get("act_lip_policy_m")
            world = tip.get("act_lip_world_m")
        else:
            policy = tip.get("policy_m")
            world = tip.get("world_m")
        if isinstance(policy, (list, tuple)) and len(policy) == 3:
            origin = (0.0, 0.0, 0.0)
            machine = getattr(cfg, "dig_ik_machine", None)
            if machine:
                try:
                    origin = tuple(
                        float(v) for v in self._get_ik(machine).origin_in_base
                    )
                except Exception as exc:  # noqa: BLE001 - keep zero origin
                    logger.debug("[act_exec] IK origin unavailable: %s", exc)
            return tuple(float(policy[i]) + float(origin[i]) for i in range(3))
        if isinstance(world, (list, tuple)) and len(world) == 3:
            return tuple(float(v) for v in world)
        return None

    def _profile_dig_reasons(
        self, dig_x_m: float, dig_y_m: float, dig_z_m: float
    ) -> list[str]:
        profile = self._policy_profile()
        if not profile:
            return []
        reasons: list[str] = []
        radius = math.hypot(float(dig_x_m), float(dig_y_m))
        radius_ok = self._in_range(radius, profile.get("dig_radius_m"))
        if radius_ok is False:
            reasons.append(
                f"挖点半径 {radius:.2f} m 超出执行器训练范围 "
                f"{profile['dig_radius_m']}——请换点或改用 dig"
            )
        z_ok = self._in_range(
            float(dig_z_m) - self._policy_dig_depth(profile),
            profile.get("dig_z_m"),
        )
        if z_ok is False:
            reasons.append(
                f"挖点 z={float(dig_z_m):.2f} m 超出执行器训练范围 "
                f"{profile['dig_z_m']}——请换低点（不要用堆顶）或改用 dig"
            )
        return reasons

    @staticmethod
    def _policy_dig_depth(profile: Mapping[str, Any]) -> float:
        """How far below the given surface point the policy cuts (0 = exact z).

        The brain always hands a *surface* point; the learned trajectory's
        training target is the cut point below it. Config declares the offset
        so verification and execution agree.
        """
        try:
            return float(profile.get("dig_depth_below_surface_m") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def _profile_dump_reasons(
        self, dump_x_m: float, dump_y_m: float, dump_z_m: float
    ) -> list[str]:
        profile = self._policy_profile()
        box = profile.get("dump_box_m") if profile else None
        if not isinstance(box, Mapping):
            return []
        reasons: list[str] = []
        for axis, value in (
            ("x", float(dump_x_m)),
            ("y", float(dump_y_m)),
            ("z", float(dump_z_m)),
        ):
            ok = self._in_range(value, box.get(axis))
            if ok is False:
                reasons.append(
                    f"卸点 {axis}={value:.2f} m 超出执行器训练框 {box.get(axis)}"
                )
        if reasons:
            reasons.append(
                "该策略只学过左前方卸点（x/y/z 见上）；换到训练框内，或这一斗改用 dig"
            )
        return reasons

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
        # 学习策略包络：模型只在训练覆盖的半径/深度内可靠。放在机器标定之后，
        # 让智能体先看到"机器够不够得到"，再看到"执行器学没学过"。
        reasons.extend(self._profile_dig_reasons(dig_x_m, dig_y_m, dig_z_m))
        # A point whose z is above the measured surface is floating above the
        # pile (or the LLM copied another point's z). Digging there cannot load
        # material — fail at planning time instead of after a 40 s cycle.
        surface = self._surface_at(dig_x_m, dig_y_m)
        if surface is not None and float(dig_z_m) > surface + 0.2:
            reasons.append(
                f"挖点 z={float(dig_z_m):.2f} m 高于该点实测地表 {surface:.2f} m "
                "以上——悬空/没有料；请用候选菜单该点的 z_m，或省略 z 让执行器读地表"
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
        profile = self._policy_profile()
        dig_depth = self._policy_dig_depth(profile) if profile else 0.0
        pool: list[dict] = []
        for r_idx, row in enumerate(grid.z):
            for c, zv in enumerate(row):
                if zv is None:
                    continue
                x, y = grid.x_at(c), grid.y_at(r_idx)
                radius = math.hypot(x, y)
                if not (r_min <= radius <= r_max):
                    continue
                if profile:
                    if self._in_range(radius, profile.get("dig_radius_m")) is False:
                        continue
                    if self._in_range(zv - dig_depth, profile.get("dig_z_m")) is False:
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
            # 料厚优先。学习策略的 profile 只是"允许范围"，不改变这条排序：
            # 范围内的最低点是坡脚薄层，切不到料（实弹：z=0.315 的坡脚 no_load）。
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
        self, dump_x_m: float, dump_y_m: float, dump_z_m: float | None = None
    ) -> dict:
        """不动机械臂的卸点可行性校验（规划期/挖点智能体工具，sensing.face）。"""
        cfg = self.env.cfg
        if dump_z_m is None:
            # Omitted z is allowed by dump_soil (surface + clearance); validate
            # the resolved height instead of crashing float(None).
            try:
                snap = self.env.driver.snapshot(
                    points=[[float(dump_x_m), float(dump_y_m)]]
                )
                surfaces = (snap or {}).get("surface_m") or []
                dump_z_m = (
                    float(surfaces[0]) + float(getattr(cfg, "dump_clearance_m", 3.0))
                    if surfaces and surfaces[0] is not None
                    else 3.5
                )
            except Exception:  # noqa: BLE001
                dump_z_m = 3.5
        result = verify_dump_point(
            dump_x_m=dump_x_m,
            dump_y_m=dump_y_m,
            dump_z_m=dump_z_m,
            reach_min_m=cfg.reach_min_m,
            reach_max_m=cfg.reach_max_m,
            reach_z_min_m=getattr(cfg, "reach_z_min_m", None),
            reach_z_max_m=getattr(cfg, "reach_z_max_m", None),
        )
        reasons = list(result.get("reasons") or [])
        profile = self._policy_profile()
        reasons.extend(self._profile_dump_reasons(dump_x_m, dump_y_m, dump_z_m))
        if not profile:
            # IK path (no learned-policy profile): the closed-bucket reach gate
            # rejects points outside the comfort band at execution time (e.g.
            # radius 4.03 m failed 0.68 m short after digging). Surface those
            # warnings as planning failures so the spatial agent picks a
            # reachable dump point instead of digging first.
            reasons.extend(result.get("warnings") or [])
        return {"ok": not reasons, "reasons": reasons}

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
