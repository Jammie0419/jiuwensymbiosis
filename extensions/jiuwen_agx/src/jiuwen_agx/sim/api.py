# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""SimMachineApi — the shared action bindings for every simulated machine.

Binds the GENERIC shared-vocabulary actions onto the sim driver surface once;
each action gates on its own capability, so a machine only advertises what its
config switches on (api ∩ env). Machine-family work cycles (excavator → dig)
are NOT here — a per-machine Api subclass binds those.
"""

from __future__ import annotations

from typing import Any

from jiuwensymbiosis.api import defaults
from jiuwensymbiosis.api.actions import (
    DRIVE_ARC,
    GET_JOINT_POSITIONS,
    MOVE_JOINT,
    NAVIGATE_RELATIVE,
    ROTATE_BASE,
    implements,
)
from jiuwensymbiosis.api.base import BaseRobotApi

from jiuwen_agx.actions import GET_TERRAIN

__all__ = ["SimMachineApi"]


class SimMachineApi(BaseRobotApi):
    """Generic sim-machine surface: joints + undercarriage + terrain truth."""

    @property
    def capabilities(self) -> frozenset[str]:
        """Withhold ``motion.base`` when the config declares no undercarriage.

        The base verbs stay implemented (any subclass shares the same surface), so
        the MRO derivation would otherwise advertise actions whose calls the
        bridge cannot serve — e.g. 215F, which has a fixed chassis.
        """
        caps = super().capabilities
        cfg = getattr(self.env, "cfg", None)
        if cfg is not None and not getattr(cfg, "has_base", False):
            caps = caps - {"motion.base"}
        return caps

    # ============================================================ Joint (motion.joint)
    @implements(MOVE_JOINT)
    def move_joint(self, targets: dict[str, float]) -> Any:
        return defaults.move_joint(self, targets)

    @implements(GET_JOINT_POSITIONS)
    def get_joint_positions(self) -> dict:
        """Read the latest joint positions keyed by joint name."""
        return self.env.get_joint_positions()

    # ============================================================ Undercarriage (motion.base)
    @implements(NAVIGATE_RELATIVE)
    def navigate_relative(
        self, dx_m: float, dy_m: float = 0.0, dyaw_rad: float = 0.0
    ) -> dict:
        return defaults.navigate_relative(self, dx_m, dy_m, dyaw_rad)

    @implements(ROTATE_BASE)
    def rotate_base(self, dyaw_rad: float) -> dict:
        return defaults.rotate_base(self, dyaw_rad)

    @implements(DRIVE_ARC)
    def drive_arc(self, radius_m: float, dyaw_rad: float) -> dict:
        return defaults.drive_arc(self, radius_m, dyaw_rad)

    # ============================================================ Terrain truth (sensing.terrain)
    @implements(GET_TERRAIN)
    def get_terrain(self) -> dict:
        """Material piles as {name, x_m, y_m, volume_m3} — the dig planner's map."""
        return {"ok": True, "piles": [dict(pile) for pile in self.env.read_terrain()]}

    # ============================================================ Workface sampling (sensing.face)
    def sample_terrain(
        self, x_m: float, y_m: float, radius_m: float = 2.0, step_m: float = 0.4
    ) -> dict:
        """Grid-sample soil heights around a base-frame point (agent tool).

        Zero-cost planning-time sampling — the dig-point agent's "eyes".
        Reachability-style planning-time judge: a plain method (no
        ActionSpec), so it never enters the action vocabulary — the
        dig-point agent calls it directly. Returns
        ``{origin_m, radius_m, step_m, points:[{x, y, z}|z=None]}``.
        """
        n = max(1, int(round(radius_m * 2 / step_m)) + 1)
        start = -float(radius_m)
        pts = [
            [float(x_m) + start + i * step_m, float(y_m) + start + j * step_m]
            for j in range(n)
            for i in range(n)
        ]
        heights = self.env.surface(pts)
        out = []
        for (px, py), z in zip(pts, heights, strict=False):
            out.append(
                {
                    "x": round(px, 3),
                    "y": round(py, 3),
                    "z": round(float(z), 3) if z is not None else None,
                }
            )
        return {
            "origin_m": [round(float(x_m), 3), round(float(y_m), 3)],
            "radius_m": float(radius_m),
            "step_m": float(step_m),
            "points": out,
        }

    # home() is inherited from BaseRobotApi (@implements(HOME) → defaults.home).
    # Stage B adds GET_IMAGE / PIXEL_TO_BASE_XYZ here once a sim camera reports
    # frames; until then no vision action is advertised.
