# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Act215fPolicy — the 215F goal-act-v3-vision checkpoint behind the Policy seam.

Registered as ``"act215f"``. The model is the AGX policy-server bundle's
``base_2_model.pt`` (96 real 215F episodes, val 0.0735) — a 35-dim state
(joints in slots 6..9, degrees), a 13-dim goal (dig/dump world XYZ) and 16x4
radian increments at 10 Hz. ``ACT215FBridge`` owns the model dialect
(world→ideal geometry, SBAK↔native order, zero/sign offsets, increment
clipping); this adapter only translates between that dialect and the Policy
seam.

One predict = one absolute joint target (measured pose + chunk[0]). Returning
a single target makes ``act_exec``'s beat loop (queue empty → re-observe →
predict again) the model's own per-control-period replan loop, exactly like
``goal_act_v2``.

Phase is not a fixed dig/dump switch: the checkpoint was trained on the eight
phase labels of the real episodes, and the controller is expected to walk
0→7 (approach · lower · cut_and_curl · lift · loaded_swing · approach_dump ·
dump_and_shake · retreat). Holding phase 2 forever is out of distribution —
the first live run did exactly that for 300 beats and never loaded. This
adapter advances on the training-median beat counts, exactly the external
teacher schedule the checkpoint was trained against.

Goal frame: the bridge's geometry is the URDF base at the origin, i.e. it
expects **base-frame** points. The brain's points are already base-frame, so a
moved undercarriage needs no special case — the model always sees "base at
origin". (World coordinates would be wrong after a relocation; this adapter
never receives them.)

torch/numpy are imported only when a bridge is actually loaded, so registering
the name never requires the learning stack.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from pathlib import Path
from typing import Any

from jiuwen_agx.policy import register_policy

__all__ = ["Act215fPolicy", "DEFAULT_PHASE_STEPS", "PHASE_NAMES"]

logger = logging.getLogger(__name__)

_JOINT_NAMES = ("swing", "boom", "arm", "bucket")
_BRIDGE_ORDER = ("boom", "arm", "bucket", "swing")
# Median beat counts per phase over the 96 visact_20261119 training episodes (10 Hz):
# approach / lower / cut / lift / loaded swing / approach dump / dump / retreat.
DEFAULT_PHASE_STEPS = (46, 7, 66, 3, 35, 32, 129, 19)
_DEFAULT_PHASE_STEPS = DEFAULT_PHASE_STEPS
PHASE_NAMES = (
    "approach",
    "lower",
    "cut_and_curl",
    "lift",
    "loaded_swing",
    "approach_dump",
    "dump_and_shake",
    "retreat",
)
_REPO_ROOT = Path(__file__).resolve().parents[4]


def _resolve_existing(value: Any) -> Path:
    """Resolve a config path against cwd, then the repo root (YAML templates)."""
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    for base in (Path.cwd(), _REPO_ROOT):
        candidate = base / path
        if candidate.exists():
            return candidate
    return path


@register_policy("act215f")
class Act215fPolicy:
    """215F goal-act-v3 checkpoint behind the Policy seam (bridge loaded lazily)."""

    # ``act_exec`` treats one call as an ATOMIC full 8-phase cycle: it must
    # walk every trained phase (including retreat's 19 beats), and sensor
    # observations are only recorded for the end-of-cycle feedback. They never
    # hold, skip, abort, or complete the policy mid-rollout.
    atomic_cycle = True
    # Completion contract: a full 8-phase cycle commits when the learned dump
    # motion is confirmed (lip at the dump region + bucket opened in phase 6),
    # OR when the physical scoop sensor observes an unload. In the AGX bed the
    # OBB probe retains residual soil even in the training demonstrations, so
    # requiring probe-empty alone would dead-lock every real cycle; the result
    # still reports measured `unloaded` honestly alongside `completion`.
    dump_completion = "pose_or_unload"
    # Feedback classification semantics (not rollout gates): an unload before
    # this phase is a spill; the dump reference is the trained bucket-lip
    # centre, checked from phase 5 onward.
    success_phase = 6
    dump_reference = "lip"
    dump_check_phase = 5
    # Ignore transient scoop readings during approach/lower.
    load_latch_phase = 2

    def __init__(
        self,
        policy_cfg: dict[str, Any],
        *,
        joint_names: tuple[str, ...] = (),
        joint_limits: dict[str, tuple[float, float]] | None = None,
        home_joints: dict[str, float] | None = None,
        bridge: Any = None,
    ) -> None:
        del joint_limits, home_joints  # the checkpoint carries its own 215F guards
        names = tuple(joint_names)
        if set(names) != set(_JOINT_NAMES) or len(names) != 4:
            raise ValueError(
                f"policy 'act215f' expects the 215F joints {_JOINT_NAMES}, got {names}"
            )
        self._names = names
        steps = policy_cfg.get("phase_steps") or _DEFAULT_PHASE_STEPS
        self._phase_steps = tuple(int(value) for value in steps)
        if len(self._phase_steps) != 8 or any(
            value <= 0 for value in self._phase_steps
        ):
            raise ValueError(
                "policy 'act215f' phase_steps must be 8 positive beat counts "
                f"(one per phase 0..7), got {steps!r}"
            )
        self._phase_names = PHASE_NAMES
        self.cycle_beats = sum(self._phase_steps)
        self._phase = 0
        self._phase_beat = 0
        self._allow_missing_images = bool(policy_cfg.get("allow_missing_images", True))
        self._use_images = bool(policy_cfg.get("use_images", True))
        # "measured" = true closed loop (training contract); "target" = feed the
        # previous command back as the state. The latter is for plants that
        # cannot track 10 Hz (the sim's joint controller): measured state makes
        # the history look stationary, so the policy emits near-zero increments
        # and stalls. Target feedback keeps the model on its own plan while the
        # plant chases it; scoop truth still judges the result.
        self._state_source = str(policy_cfg.get("state_source", "measured"))
        if self._state_source not in {"measured", "target"}:
            raise ValueError(
                "policy 'act215f' state_source must be 'measured' or 'target'"
            )
        self._last_target_native: list[float] | None = None
        # The brain hands a surface point; the checkpoint's pick target is the
        # cut point below it (the trajectory curls through the soil there).
        # Accept the depth either top-level or in the same `profile` block the
        # planner/verifier read, so config cannot disagree with execution.
        depth = policy_cfg.get("dig_depth_below_surface_m")
        if depth is None:
            profile = policy_cfg.get("profile")
            if isinstance(profile, dict):
                depth = profile.get("dig_depth_below_surface_m")
        self._dig_depth_m = float(depth or 0.0)
        # Native bucket angle at which the phase-6 dump motion counts as having
        # opened (measured ~2.1 rad in the sim; carry clamp keeps it <= 0.8).
        self.dump_open_bucket_min_rad = float(
            policy_cfg.get("dump_open_bucket_min_rad", 1.6)
        )
        self.last_prediction: dict[str, Any] | None = None
        # The bridge's model call is not documented as thread-safe; act_exec is
        # single-threaded today, but hold the invariant here instead of relying
        # on it. threading is stdlib, so this stays compatible with the
        # torch-free import path.
        self._lock = threading.Lock()

        if bridge is not None:
            self._bridge = bridge
            return
        ckpt = policy_cfg.get("ckpt")
        if not ckpt:
            raise ValueError(
                "policy 'act215f' needs 'ckpt' in the YAML policy section "
                "(the 215F .pt checkpoint, e.g. data/ckpt/act215f_base2/base_2_model.pt)"
            )
        src = policy_cfg.get("src")
        if not src:
            raise ValueError(
                "policy 'act215f' needs 'src' in the YAML policy section "
                "(the directory containing the 'act_trajectory' package)"
            )
        import sys

        src_path = str(_resolve_existing(src))
        if src_path not in sys.path:
            sys.path.insert(0, src_path)
        try:
            from act_trajectory.deployment215f import ACT215FBridge
        except ImportError as exc:  # readable: torch/numpy or the package missing
            raise ValueError(
                f"policy 'act215f': cannot import ACT215FBridge from {src_path!r} "
                f"({exc}) — check the 'src' path and that torch/numpy are installed"
            ) from exc
        self._bridge = ACT215FBridge(
            str(_resolve_existing(ckpt)), device=str(policy_cfg.get("device", "cpu"))
        )
        logger.info(
            "[act215f] loaded %s (vision_trained=%s)",
            ckpt,
            bool(getattr(self._bridge.policy, "vision_trained", False)),
        )

    @property
    def phase_steps(self) -> tuple[int, ...]:
        return self._phase_steps

    @property
    def phase_names(self) -> tuple[str, ...]:
        return self._phase_names

    def reset(self) -> None:
        """Clear the model-side episode state and our phase schedule."""
        self._phase = 0
        self._phase_beat = 0
        self._last_target_native = None
        self._trace_seq = -1
        self.last_prediction = None
        self._bridge.reset()

    def _advance_phase(self) -> int:
        """One beat of the teacher-style phase schedule.

        Returns the phase this predict is conditioned on, then moves the
        schedule forward by the training-median beat counts. This mirrors the
        ``external teacher schedule`` the checkpoint was trained against; no
        sensor event shortens or holds any phase. The executor runs exactly
        ``cycle_beats`` beats (all eight phases, including retreat).
        """
        phase = self._phase
        self._phase_beat += 1
        if phase < 7 and self._phase_beat >= self._phase_steps[phase]:
            self._phase = phase + 1
            self._phase_beat = 0
            logger.info("[act215f] phase -> %d", self._phase)
        return phase

    # ---- geometry guards -----------------------------------------------------
    def _goal_xyz(
        self, goal: dict[str, Any], prefix: str
    ) -> tuple[float, float, float]:
        x = goal.get(f"{prefix}_x_m")
        y = goal.get(f"{prefix}_y_m")
        z = goal.get(f"{prefix}_z_m")
        if x is None or y is None or z is None:
            raise ValueError(
                f"policy 'act215f' needs {prefix}_x_m/{prefix}_y_m/{prefix}_z_m "
                "in the goal (act_exec fills z from the surface when omitted)"
            )
        depth = self._dig_depth_m if prefix == "dig" else 0.0
        return float(x), float(y), float(z) - depth

    # ---- one beat of prediction ----------------------------------------------
    def predict(self, obs: dict[str, Any]) -> list[dict[str, float]]:
        """ONE absolute joint target: measured pose + the chunk's first increment."""
        joints = obs.get("joints") or {}
        goal = obs.get("goal") or {}
        phase = self._advance_phase()

        native = [float(joints[name]) for name in _BRIDGE_ORDER]
        if self._state_source == "target" and self._last_target_native is not None:
            native = list(self._last_target_native)
        pick = self._goal_xyz(goal, "dig")
        dump = self._goal_xyz(goal, "dump")
        images = (obs.get("images") or None) if self._use_images else None
        with self._lock:
            out = self._bridge.predict(
                native,
                pick,
                dump,
                phase,
                images=images,
                allow_missing_images=self._allow_missing_images,
            )
        target_native = out["native_target_rad"]
        if self._state_source == "target":
            self._last_target_native = [float(value) for value in target_native]
        target = {
            name: float(target_native[index])
            for index, name in enumerate(_BRIDGE_ORDER)
        }
        if not all(math.isfinite(value) for value in target.values()):
            raise ValueError("policy 'act215f' produced a non-finite joint target")
        trace_path = os.environ.get("JIUWEN_ACT215F_TRACE")
        if trace_path:
            try:
                img_sig = None
                if images:
                    img_sig = {
                        str(key): [
                            tuple(int(v) for v in value.shape),
                            round(float(value.mean()), 2),
                        ]
                        for key, value in images.items()
                        if hasattr(value, "shape")
                    }
                self._trace_seq = getattr(self, "_trace_seq", -1) + 1
                with open(trace_path, "a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "seq": self._trace_seq,
                                "phase": int(phase),
                                "native": [round(float(v), 5) for v in native],
                                "pick": [round(float(v), 4) for v in pick],
                                "dump": [round(float(v), 4) for v in dump],
                                "target": [round(float(v), 5) for v in target_native],
                                "images": img_sig,
                            }
                        )
                        + "\n"
                    )
            except Exception:
                pass
        self.last_prediction = {
            "phase": int(phase),
            "vision_used": bool(out.get("vision_used", False)),
            "policy_latency_ms": float(out.get("policy_latency_ms", 0.0)),
            "native_increment_rad": [
                float(value) for value in out.get("native_increment_rad", [])
            ],
        }
        logger.debug(
            "[act215f] phase=%d vision=%s latency=%.1fms increment=%s",
            phase,
            self.last_prediction["vision_used"],
            self.last_prediction["policy_latency_ms"],
            [round(value, 5) for value in self.last_prediction["native_increment_rad"]],
        )
        return [{name: target[name] for name in self._names}]
