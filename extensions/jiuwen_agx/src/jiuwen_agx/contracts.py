# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""jiuwen_agx action result types — the simulation terrain & work-cycle contracts.

Mirrors the role of ``jiuwensymbiosis.contracts`` but owned by this extension:
``api/actions.py`` (the specs declared here) and the adapter implementations
both read these shapes. Keep this module dependency-free.
"""

from __future__ import annotations

from typing import Any, Literal, NotRequired, TypedDict

__all__ = [
    "ActFailure",
    "ActResult",
    "DigFailure",
    "DigResult",
    "DigSoilResult",
    "DumpSoilResult",
    "PileInfo",
    "TerrainScan",
]


class PileInfo(TypedDict):
    """One material pile as the simulator's terrain truth reports it.

    Ground coordinates in the BASE frame, in metres (REP-103) — the same frame
    ``navigate_relative`` speaks, so a planner can go from a pile to a dig spot
    without unit conversions.
    """

    name: str
    x_m: float
    y_m: float
    z_m: float
    volume_m3: float


class TerrainScan(TypedDict):
    """Success shape returned by ``get_terrain``.

    ``ok`` is required: the fast runner treats a bound step's return as a
    usable detection only when ``ok`` is truthy (same convention as the other
    sensing results).
    """

    ok: Literal[True]
    piles: list[PileInfo]


class DigFailure(TypedDict):
    """Failure shape returned by ``dig``."""

    ok: Literal[False]
    error: str


class DigResult(TypedDict, total=False):
    """Success shape returned by ``dig`` — one completed dig-and-dump cycle.

    ``volume_m3`` is the volume the simulator (or the nominal bucket figure, on
    a mock) reports as actually moved; ``total=False`` because a backend that
    cannot measure it may omit it.
    """

    ok: Literal[True]
    volume_m3: float
    cycle_s: float
    # Which work cycle actually ran, and the worst IK residual when the body
    # executed a 3D bucket-tip pose. Both optional: a keyframe/older backend
    # omits them.
    mode: Literal["keyframe", "ik"]
    tip_error_m: float


class DigSoilResult(TypedDict, total=False):
    """Success shape returned by ``dig_soil`` — the dig half of the cycle.

    Ends with the bucket LOADED at the carry posture: ``loaded`` is the scoop
    truth (the same measured mass threshold the compound cycle checks), and the
    field is required because "dug but empty" is the failure this action must
    never disguise. No ``volume_m3``: nothing has been dumped yet.
    """

    ok: Literal[True]
    loaded: bool
    cycle_s: float
    mode: Literal["keyframe", "ik"]
    tip_error_m: float


class DumpSoilResult(TypedDict, total=False):
    """Success shape returned by ``dump_soil`` — the dump half of the cycle.

    Requires a loaded bucket (``requires=("payload.held",)``); ``volume_m3``
    is the nominal/simulated moved volume, ``total=False`` for backends that
    cannot measure it.
    """

    ok: Literal[True]
    volume_m3: float
    cycle_s: float
    mode: Literal["keyframe", "ik"]
    tip_error_m: float


class ActFailure(TypedDict):
    """Failure shape returned by ``act_exec``.

    Same convention as ``DigFailure``: the fast runner reads ``ok`` and the
    planner reads ``error`` to self-correct. ``reason`` is a stable machine
    code (``no_load`` / ``spilled_before_dump`` / ``dump_missed`` /
    ``not_unloaded`` / ``cancelled`` / ``dig_ood`` / ``dump_ood`` /
    ``dig_above_surface`` / ``precondition`` / ``policy_unavailable`` /
    ``policy_error`` / ``policy_output_rejected``) so the supervisor can branch
    without parsing prose. ``beats``/``cycle_completed``/``feedback`` are
    additive fields present on the phase-scheduled atomic path.
    """

    ok: Literal[False]
    error: str
    reason: str
    beats: NotRequired[int]
    cycle_completed: NotRequired[bool]
    loaded: NotRequired[bool]
    unloaded: NotRequired[bool]
    completion: NotRequired[str]
    feedback: NotRequired[dict[str, Any]]


class ActResult(TypedDict, total=False):
    """Success shape returned by ``act_exec`` — one policy-driven work cycle.

    For phase-scheduled policies (act215f) one call is an atomic full 8-phase
    cycle including retreat. ``ok`` commits on either a real observed unload
    (``completion="unload"``) or — because the AGX OBB probe retains residual
    soil even in training demonstrations — a verified learned dump motion
    (``completion="pose"``: lip at the dump region and bucket opened during the
    dump phase). ``feedback`` carries complete cycle telemetry (loaded,
    unloaded, payload before/after, bucket peak, lip distance, vision_used), so
    callers and the UI can distinguish the two cases honestly.
    ``volume_m3`` is deliberately NOT promised: the client-side backend reports
    no measured volume (the float lives only in the bridge server's
    ``inventory``), so claiming the field would let plans bind a value that does
    not exist.
    """

    ok: Literal[True]
    beats: int
    cycle_s: float
    # True only when a vision-trained policy actually consumed camera frames
    # this cycle; False on the no-image path (never claim visual performance).
    vision_used: bool
    cycle_completed: NotRequired[bool]
    loaded: NotRequired[bool]
    unloaded: NotRequired[bool]
    completion: NotRequired[str]
    feedback: NotRequired[dict[str, Any]]
