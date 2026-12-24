# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Unified task entry — the speed switch between the two execution mechanisms.

``run_robot_task(session, query, config)`` dispatches on ``config.exec_mode``:

* ``"stepagent"``: build the ``DeepAgent`` and ``invoke`` it — per-step LLM
  orchestration, many round-trips. Identical to calling ``build_robot_agent`` +
  ``agent.invoke`` directly. For single-step debugging / verification.

* ``"fastagent"`` (the task-running default): the C1 single-source path (see
  ``fast_path_single_source_design.md``).
    1. **Compile once** — a single LLM inference reads the candidate skills'
       SKILL.md (the same files the agent reads) and emits, in that one call, the
       flat **action sequence** for the task (skill selection + workflow
       transcription together — no separate compile round-trip).
    2. **Run** — the generic ``run_sequence`` executes that sequence in order with
       NO per-step LLM, passing detection results between steps and real-time-
       tracking targets at ``track_detect`` steps.

Single source of truth is each skill's SKILL.md; there is no per-skill Python
executor, so fast and agent can never drift, and a new skill is just a new
SKILL.md.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import re
import time
import uuid
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from jiuwensymbiosis.agent.builder import build_robot_agent, resolve_workspace
from jiuwensymbiosis.agent.config import RobotAgentConfig
from jiuwensymbiosis.agent.episode_trace import (
    EpisodeRecorder,
    NullEpisodeRecorder,
    episode_path,
)
from jiuwensymbiosis.agent.fast.sequence import (
    TRACK_DETECT,
    TRACK_GRASP,
    ActionStep,
    qualifiers_for,
)
from jiuwensymbiosis.agent.session import RobotSession
from jiuwensymbiosis.api.state import CONTAINMENT_RELATIONS

logger = logging.getLogger(__name__)

__all__ = ["run_robot_task", "run_fast_task"]


def _prime_fast_agent(agent: Any) -> None:
    """Run the agent's lazy async rail registration (its only ``invoke()``-time
    init the fast path skips).

    ``build_robot_agent`` only *queues* rails (``_pending_rails``); they are
    registered onto ``Runner.callback_framework`` lazily inside
    ``DeepAgent.invoke()`` → ``_ensure_initialized()``. The fast path never
    calls ``invoke()``, so without this the rails (SafetyRail / RecoveryRail /
    TraceRail) are never wired up and ``BEFORE_TOOL_CALL``/``AFTER_TOOL_CALL``
    fire to nothing. ``callback_framework`` is a process-wide class singleton
    whose registered callbacks survive across event loops, so running init in
    its own loop here is fine — the later per-op ``asyncio.run`` in
    ``ability_exec`` sees the same registered callbacks.
    """
    asyncio.run(agent.ensure_initialized())


def _fire_invoke_event(agent: Any, event: Any, *, conversation_id: str, query: str) -> None:
    """Fire one invoke-lifecycle event (BEFORE/AFTER_INVOKE) on the outer agent.

    These are ``_OUTER_ONLY_EVENTS`` in openjiuwen, so they route to the outer
    DeepAgent's callback manager (not ``react_agent``, which ``ability_exec``
    uses for the per-op tool-call events). BEFORE_INVOKE primes TraceRail's
    ``ExecutionTrace``; AFTER_INVOKE flushes the trace JSON to disk. Each runs
    in its own short-lived loop — no per-step cost, and the real-time servo
    ticks (which bypass ``ability_manager`` entirely) are never traced.
    """
    from openjiuwen.core.single_agent.rail.base import (
        AgentCallbackContext,
        InvokeInputs,
    )

    async def _fire() -> None:
        ctx = AgentCallbackContext(
            agent=agent,
            inputs=InvokeInputs(query=query, conversation_id=conversation_id),
        )
        await ctx.fire(event)

    asyncio.run(_fire())


def _emit_live(config: Any, kind: str, **payload: Any) -> None:
    """Best-effort in-process event for a live console; never breaks a task."""
    sink = getattr(config, "live_event_sink", None)
    if not callable(sink):
        return
    record = {"kind": kind, "ts": time.time()}
    for key, value in payload.items():
        if value is not None:
            record[key] = value
    try:
        sink(record)
    except Exception:  # noqa: BLE001 - observability must not stop planning
        pass


_CN_SCOOP_NUMBERS = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}


def _dig_count_from_query(query: Any) -> int | None:
    """Last-resort scoop count from the raw task text (``挖一斗`` / ``挖2斗``).

    Used only when intent parsing failed or omitted the count. Without it the
    rolling loop cannot stop on the requested scoop count and keeps digging
    until the spatial-done or failure budget runs out.
    """
    if not isinstance(query, str) or not query:
        return None
    match = re.search(r"([0-9]+|[一二两三四五六七八九十])\s*斗", query)
    if match is None:
        return None
    token = match.group(1)
    if token.isdigit():
        value = int(token)
    else:
        value = _CN_SCOOP_NUMBERS.get(token)
    return value if isinstance(value, int) and value > 0 else None


def _requested_dig_count(intent: Any, query: Any = None) -> int | None:
    """Explicit scoop count the task asked for (``挖两斗`` / 2 scoops), or None.

    ``details.scoops`` / ``details.scoop_count`` always means scoops. A bare
    ``count`` is only trusted for the dig-load/dig-dump carrier task classes;
    other dig classes (e.g. a trench task's count) are left to the spatial
    agent's done decision. When intent parsing failed (``task_class`` empty),
    fall back to an explicit ``N 斗`` in the raw query so the rolling loop still
    stops at the requested count.
    """
    if not isinstance(intent, Mapping):
        intent = {}
    task_class = str(intent.get("task_class") or "").lower()
    mode = str(intent.get("intent") or "").lower()
    count: Any = None
    details = intent.get("details")
    if isinstance(details, Mapping):
        for key in (
            "scoops",
            "scoop_count",
            "loads",
            "load_count",
            "digs",
            "dig_count",
            "buckets",
            "bucket_count",
        ):
            if details.get(key) is not None:
                count = details.get(key)
                break
    if count is None:
        scoop_task = task_class in ("dig_dump", "dig_load") or mode in ("carry", "dig_dump", "dig_load")
        if not scoop_task:
            if task_class in ("", "dig_dump", "dig_load"):
                return _dig_count_from_query(query)
            return None
        if isinstance(details, Mapping):
            for key in ("digs", "count"):
                if details.get(key) is not None:
                    count = details.get(key)
                    break
        if count is None:
            count = intent.get("count")
    try:
        value = int(count)
    except (TypeError, ValueError):
        return _dig_count_from_query(query) if task_class in ("", "dig_dump", "dig_load") else None
    return value if value > 0 else None


def _spatial_plan_points(result: Mapping[str, Any]) -> list[Any] | None:
    """取一段实际采用的挖点表（``spatial_plan`` 是智能体响应，方案在 .plan）。"""
    response = result.get("spatial_plan")
    if not isinstance(response, Mapping):
        return None
    plan = response.get("plan")
    if isinstance(plan, Mapping):
        response = plan
    points = response.get("dig_points")
    return points if isinstance(points, list) else None


def _snap_spatial_points_to_candidates(spatial_plan: Any, candidates: Any) -> int:
    """Snap a plan's dig points onto the deterministic candidate menu.

    The spatial agent is told to select from ``candidates`` but an LLM can
    rewrite x/y/z or repeat a near-identical point (observed: z below the
    measured surface, two points 0.1 m apart). The menu is measured and
    profile-filtered, so using its x/y/z is strictly safer: it removes the
    "invented z / same hole twice" failure mode without hard-coding any point.

    Returns the number of points changed. Mutates the plan in place.
    """
    response = spatial_plan if isinstance(spatial_plan, Mapping) else None
    if response is None:
        return 0
    plan = response.get("plan") if isinstance(response.get("plan"), Mapping) else response
    points = plan.get("dig_points") if isinstance(plan, Mapping) else None
    if not isinstance(points, list) or not points:
        return 0
    menu: list[dict[str, Any]] = []
    for candidate in candidates or []:
        if not isinstance(candidate, Mapping):
            continue
        try:
            menu.append(
                {
                    "x_m": float(candidate["x_m"]),
                    "y_m": float(candidate["y_m"]),
                    "z_m": float(candidate["z_m"]),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    if not menu:
        return 0
    changed = 0
    chosen: list[dict[str, Any]] = []
    for point in points:
        if not isinstance(point, dict):
            continue
        try:
            px, py = float(point["x_m"]), float(point["y_m"])
        except (KeyError, TypeError, ValueError):
            continue
        # Prefer a candidate that is close to the proposed point AND at least
        # 1 m from the points already chosen (the menu's own spacing rule).
        ranked = sorted(
            menu,
            key=lambda c: math.hypot(c["x_m"] - px, c["y_m"] - py),
        )
        target = next(
            (
                c
                for c in ranked
                if math.hypot(c["x_m"] - px, c["y_m"] - py) <= 1.0
                and all(math.hypot(c["x_m"] - s["x_m"], c["y_m"] - s["y_m"]) >= 1.0 for s in chosen)
            ),
            None,
        )
        if target is None:
            continue
        before = (point.get("x_m"), point.get("y_m"), point.get("z_m"))
        point["x_m"], point["y_m"], point["z_m"] = (
            target["x_m"],
            target["y_m"],
            target["z_m"],
        )
        chosen.append(target)
        after = (point["x_m"], point["y_m"], point["z_m"])
        if before != after:
            changed += 1
    return changed


def _format_fallback_dig_candidates(candidates: Any) -> str:
    """Fallback prompt block when the spatial agent call fails.

    The candidate menu is deterministic geometry (measured heightfield filtered
    by reach / drag-cut / sector / z-floor). The spatial LLM normally consumes
    it, but when that call dies on a transient network error the planner still
    needs a legal point — otherwise it binds to ``terrain.piles[0]`` (pile
    centre) which can sit inside the drag-cut exclusion zone.
    """
    items = [c for c in (candidates or []) if isinstance(c, Mapping)]
    if not items:
        return ""
    lines = [
        "【候选挖点（确定性预筛，已满足可达半径/拖切/z 下限/方位约束）】",
        "空间决策智能体本次不可用；请直接从以下候选中选点，x/y/z 照抄为字面量，"
        "不要绑定 get_terrain 或 terrain.piles[0]（料堆中心半径可能落在拖切禁区）：",
    ]
    for index, item in enumerate(items[:8], 1):
        try:
            x = float(item.get("x_m"))
            y = float(item.get("y_m"))
            z = float(item.get("z_m"))
        except (TypeError, ValueError):
            continue
        radius = item.get("radius_m")
        height = item.get("height_m")
        extra = []
        if isinstance(radius, (int, float)):
            extra.append(f"半径 {float(radius):.2f} m")
        if isinstance(height, (int, float)):
            extra.append(f"料厚 {float(height):.2f} m")
        suffix = f"（{'，'.join(extra)}）" if extra else ""
        lines.append(f"- 候选{index}: x_m={x:.3f}, y_m={y:.3f}, z_m={z:.3f}{suffix}")
    lines.append("")
    return "\n".join(lines) + "\n"


_SEGMENT_SCOOP_OPS = ("act_exec", "dig", "dig_soil")


def _limit_segment_scoops(steps: list, limit: int | None) -> list:
    """Keep at most ``limit`` dig cycles in one rolling segment.

    The compiler sees the whole task text ("挖两斗") and sometimes expands a
    one-point spatial table into two identical ``act_exec`` calls.  The second
    call then fails with ``dig_above_surface`` because the first scoop already
    removed that spot.  A rolling segment is one fresh perception + one cycle;
    the remaining scoops belong to the next segment, which re-scans the pile.
    """
    if limit is None or len(steps) <= 1:
        return steps
    scoop_positions = [
        index
        for index, step in enumerate(steps)
        if getattr(step, "op", None) in _SEGMENT_SCOOP_OPS
    ]
    if len(scoop_positions) <= limit:
        return steps
    end = scoop_positions[limit - 1]
    op = getattr(steps[end], "op", None)
    if (
        op == "dig_soil"
        and end + 1 < len(steps)
        and getattr(steps[end + 1], "op", None) == "dump_soil"
    ):
        end += 1
    keep_end = end + 1
    # Preserve a terminal home/cleanup step; everything planned for the extra
    # scoops is dropped so the next segment re-senses instead of reusing it.
    suffix = [
        step
        for step in steps[keep_end:]
        if getattr(step, "op", None) == "home"
    ]
    return [*steps[:keep_end], *suffix]


def _deterministic_fallback_plan(
    spatial_plan: Any,
    action_index: Mapping[str, Any],
    intent: Any = None,
    *,
    destination_world: Any = None,
    base_pose: Any = None,
    base_step_limits: Any = None,
    dig_reach: Any = None,
) -> list[dict[str, Any]] | None:
    """Build one work action from the validated spatial plan when the LLM is down.

    The spatial agent already validated the dig/dump points; if the planner or
    compiler model call fails (transient SSL/HTTP errors), failing the segment
    would waste a successful spatial plan.  This composes the exact action the
    body exposes (``act_exec`` / ``dig`` / ``dig_soil``+``dump_soil``) with
    literal coordinates so the rolling loop can still run.
    """
    plan = spatial_plan
    if isinstance(plan, Mapping) and isinstance(plan.get("plan"), Mapping):
        plan = plan["plan"]
    if not isinstance(plan, Mapping):
        return None
    dig_points = [
        point for point in (plan.get("dig_points") or []) if isinstance(point, Mapping)
    ]
    dump_points = [
        point for point in (plan.get("dump_points") or []) if isinstance(point, Mapping)
    ]
    if not dig_points or not dump_points:
        return None
    dig, dump = dig_points[0], dump_points[0]

    def _num(point: Mapping[str, Any], key: str) -> float | None:
        value = point.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value)

    try:
        dig_x, dig_y = float(dig["x_m"]), float(dig["y_m"])
        dump_x, dump_y = float(dump["x_m"]), float(dump["y_m"])
    except (KeyError, TypeError, ValueError):
        return None
    dig_z = _num(dig, "z_m")
    dump_z = _num(dump, "z_m")

    # Destination beyond one-station envelope: split dig -> haul -> dump.
    # The IK body exposes dig_soil/dump_soil precisely for this; an atomic
    # act_exec cannot move between digging and dumping.
    can_haul = all(
        name in action_index
        for name in ("dig_soil", "dump_soil", "rotate_base", "navigate_relative")
    )
    if can_haul and isinstance(destination_world, (list, tuple)) and len(destination_world) >= 2:
        try:
            ax, ay = float(destination_world[0]), float(destination_world[1])
            bx, by, byaw = (
                float(base_pose["x_m"]),
                float(base_pose["y_m"]),
                float(base_pose["yaw_rad"]),
            )
        except (KeyError, TypeError, ValueError):
            ax = ay = bx = by = byaw = float("nan")
        if all(math.isfinite(v) for v in (ax, ay, bx, by, byaw)):
            dist = math.hypot(ax - bx, ay - by)
            if dist > 5.5:
                ux, uy = (ax - bx) / dist, (ay - by) / dist
                sx, sy = ax - 5.0 * ux, ay - 5.0 * uy
                turn = math.atan2(sy - by, sx - bx) - byaw
                turn = (turn + math.pi) % (2.0 * math.pi) - math.pi
                advance = math.hypot(sx - bx, sy - by)
                try:
                    max_step, max_turn = (
                        float(base_step_limits[0]),
                        float(base_step_limits[1]),
                    )
                except (TypeError, ValueError, IndexError):
                    max_step, max_turn = 1.0, 0.7
                max_step = max(max_step, 1e-3)
                max_turn = max(max_turn, 1e-3)
                heading = (byaw + turn + math.pi) % (2.0 * math.pi) - math.pi
                c, s_ = math.cos(heading), math.sin(heading)
                lx = c * (ax - sx) + s_ * (ay - sy)
                ly = -s_ * (ax - sx) + c * (ay - sy)
                steps: list[dict[str, Any]] = []
                dig_params: dict[str, Any] = {"dig_x_m": dig_x, "dig_y_m": dig_y}
                if dig_z is not None:
                    dig_params["dig_z_m"] = dig_z
                steps.append({"op": "dig_soil", "params": dig_params})
                n_turn = (
                    max(1, int(math.ceil(abs(turn) / max_turn)))
                    if abs(turn) > 1e-6
                    else 0
                )
                for _ in range(n_turn):
                    steps.append(
                        {
                            "op": "rotate_base",
                            "params": {"dyaw_rad": round(turn / n_turn, 4)},
                        }
                    )
                n_adv = (
                    max(1, int(math.ceil(abs(advance) / max_step)))
                    if advance > 1e-6
                    else 0
                )
                for _ in range(n_adv):
                    steps.append(
                        {
                            "op": "navigate_relative",
                            "params": {"dx_m": round(advance / n_adv, 4)},
                        }
                    )
                dump_params: dict[str, Any] = {
                    "dump_x_m": round(lx, 2),
                    "dump_y_m": round(ly, 2),
                    "dump_z_m": 3.5 if dump_z is None else dump_z,
                }
                steps.append({"op": "dump_soil", "params": dump_params})
                if "home" in action_index:
                    steps.append({"op": "home", "params": {}})
                return steps

    full_params: dict[str, Any] = {
        "dig_x_m": dig_x,
        "dig_y_m": dig_y,
        "dump_x_m": dump_x,
        "dump_y_m": dump_y,
    }
    if dig_z is not None:
        full_params["dig_z_m"] = dig_z
    if dump_z is not None:
        full_params["dump_z_m"] = dump_z
    steps: list[dict[str, Any]] = []
    if "act_exec" in action_index:
        steps.append({"op": "act_exec", "params": dict(full_params)})
    elif "dig" in action_index:
        steps.append({"op": "dig", "params": dict(full_params)})
    elif "dig_soil" in action_index and "dump_soil" in action_index:
        dig_params: dict[str, Any] = {"dig_x_m": dig_x, "dig_y_m": dig_y}
        dump_params: dict[str, Any] = {"dump_x_m": dump_x, "dump_y_m": dump_y}
        if dig_z is not None:
            dig_params["dig_z_m"] = dig_z
        if dump_z is not None:
            dump_params["dump_z_m"] = dump_z
        steps.append({"op": "dig_soil", "params": dig_params})
        steps.append({"op": "dump_soil", "params": dump_params})
    else:
        return None
    if "home" in action_index:
        steps.append({"op": "home", "params": {}})
    return steps


def _segment_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    """滚动汇总里的一段：只留可对账的字段（完整轨迹在段自己的 episode）。"""
    dig_points = _spatial_plan_points(result)
    return {
        "segment": result.get("segment"),
        "ok": result.get("ok"),
        "goal_done": result.get("goal_done"),
        "digs_done": result.get("digs_done"),
        "spatial_failed": result.get("spatial_failed"),
        "blocked": result.get("blocked"),
        "relocated": result.get("relocated"),
        "done_verified": result.get("done_verified"),
        "plan_points": len(dig_points) if dig_points is not None else None,
        "batches": result.get("batches"),
        # 失败原因可能很长（多轮重试拼接）；汇总只留可读前缀，全文在 episode
        "reason": str(result.get("reason"))[:300] if result.get("reason") else None,
        "episode_path": result.get("episode_path"),
    }


def _write_rolling_summary(
    session: Any,
    config: Any,
    conv_id: str,
    payload: Mapping[str, Any],
) -> str | None:
    """滚动级汇总落盘（最佳努力）：逐段 episode 之外的跨段对账文件。"""
    if not getattr(config, "enable_episode_trace", False):
        return None
    try:
        workspace = resolve_workspace(session, getattr(config, "workspace", None))
        base = episode_path(workspace, getattr(config, "episode_dir", None), conv_id)
        path = base.with_name(base.stem + "_rolling.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str) + chr(10),
            encoding="utf-8",
        )
        return str(path)
    except Exception as exc:  # noqa: BLE001 - 汇总失败不阻断任务
        logger.warning("[rolling] summary write failed: %s", exc)
        return None


def _read_base_pose(session: Any) -> dict[str, Any] | None:
    """Read the base world pose for relocate verification (None when absent)."""
    try:
        env = getattr(session, "env", None) or getattr(getattr(session, "api", None), "env", None)
        driver = getattr(env, "driver", None)
        fn = getattr(driver, "base_pose", None)
        if callable(fn):
            pose = fn()
            return dict(pose) if isinstance(pose, Mapping) else None
    except Exception as exc:  # noqa: BLE001 - verification is best-effort
        logger.debug("[relocate] base_pose unavailable: %s", exc)
    return None


def _wrap_angle(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def _normalize_relocate(
    move: Mapping[str, Any],
    target: Mapping[str, Any] | None,
    api: Any,
) -> dict[str, float]:
    """Turn a blocked relocation into the minimum turn + radial correction.

    The spatial agent gives a target point (the remaining material it wants to
    reach). Code—not the model—computes the exact base turn and retreat/advance:

    - turn by the target's base-frame bearing so it lands on +X;
    - after the turn the target radius is unchanged; move along the new +X by
      ``r - clamp(r, dig_min_radius+0.2, dig_max_radius-0.2)`` (negative = back).

    Without a target, the model's own move is used unchanged.
    """
    result = {
        "dyaw_rad": float(move.get("dyaw_rad") or 0.0),
        "dx_m": float(move.get("dx_m") or 0.0),
    }
    if not isinstance(target, Mapping):
        return result
    try:
        tx = float(target.get("x_m"))
        ty = float(target.get("y_m"))
    except (TypeError, ValueError):
        return result
    if not (math.isfinite(tx) and math.isfinite(ty)):
        return result
    radius = math.hypot(tx, ty)
    if radius <= 1e-6:
        return result
    cfg = getattr(getattr(api, "env", None), "cfg", None)
    try:
        r_min = max(
            float(getattr(cfg, "reach_min_m", 1.0)),
            float(getattr(cfg, "dig_min_drag_radius_m", 0.0) or 0.0) + float(getattr(cfg, "cut_length_m", 0.0) or 0.0),
        )
        r_max = float(getattr(cfg, "reach_max_m", 6.0)) - 0.2
    except (TypeError, ValueError):
        r_min, r_max = 1.0, 5.8
    if r_min >= r_max:
        r_min, r_max = 4.8, 5.8
    desired = min(max(radius, r_min + 0.2), r_max - 0.2)
    return {
        "dyaw_rad": round(_wrap_angle(math.atan2(ty, tx)), 4),
        "dx_m": round(radius - desired, 4),
    }


def _execute_relocate(
    session: Any,
    config: Any,
    move: Mapping[str, Any],
) -> tuple[bool, str | None]:
    """执行 blocked 建议的整机移动（rotate_base / navigate_relative）。

    走与 fast 路径相同的 agent + executor，护栏与能力门控照常生效。挪机让
    旧基座系坐标全部失效，所以这里**只做移动**——挖点由下一段重扫后重新给。
    每条命令按底盘单步上限拆分；执行后用 base_pose 复核（有读数时），
    避免出现“执行器报成功、底盘其实没动”的假成功。
    """
    try:
        dyaw = float(move.get("dyaw_rad") or 0.0)
        dx = float(move.get("dx_m") or 0.0)
    except (TypeError, ValueError) as exc:
        return False, f"bad relocate: {exc}"
    if not (math.isfinite(dyaw) and math.isfinite(dx)):
        return False, "bad relocate: non-finite"
    if abs(dyaw) <= 1e-3 and abs(dx) <= 1e-3:
        return False, "empty relocate"
    if abs(dyaw) > 1e-3 and not hasattr(session.api, "rotate_base"):
        return False, "rotate_base unavailable"
    if abs(dx) > 1e-3 and not hasattr(session.api, "navigate_relative"):
        return False, "navigate_relative unavailable"

    before = _read_base_pose(session)
    env_obj = getattr(session, "env", None) or getattr(getattr(session, "api", None), "env", None)
    limits = getattr(env_obj, "base_step_limits", None)
    try:
        max_step = float(limits[0]) if limits else 1.0
        max_turn = float(limits[1]) if limits and len(limits) > 1 else 0.7
    except (TypeError, ValueError):
        max_step, max_turn = 1.0, 0.7
    max_step = max(0.05, max_step)
    max_turn = max(0.05, max_turn)

    from jiuwensymbiosis.agent.fast.ability_exec import build_ability_executor

    try:
        agent = build_robot_agent(session, config)
        _prime_fast_agent(agent)
        executor = build_ability_executor(agent)

        def _run(op: str, params: dict[str, Any]) -> tuple[bool, str | None]:
            res = executor(op, params)
            if not isinstance(res, Mapping):
                return False, f"{op} returned {res!r}"
            if not res.get("ok", False):
                return False, f"{op} failed: {res.get('reason') or res}"
            return True, None

        remaining = dyaw
        while abs(remaining) > 1e-3:
            step = max(-max_turn, min(max_turn, remaining))
            ok, err = _run("rotate_base", {"dyaw_rad": step})
            if not ok:
                return False, err
            remaining -= step
        remaining = dx
        while abs(remaining) > 1e-3:
            step = max(-max_step, min(max_step, remaining))
            ok, err = _run("navigate_relative", {"dx_m": step})
            if not ok:
                return False, err
            remaining -= step
    except Exception as exc:  # noqa: BLE001 - 挪机失败要如实上报，不能假装已就位
        return False, f"{type(exc).__name__}: {exc}"

    after = _read_base_pose(session)
    if before is not None or after is not None:
        logger.info("[relocate] base_pose %s -> %s", before, after)
    if before is not None and after is not None:
        try:
            if abs(dyaw) > 1e-3:
                turned = _wrap_angle(float(after["yaw_rad"]) - float(before["yaw_rad"]))
                if abs(turned) < max(0.02, abs(dyaw) * 0.5):
                    return False, (f"rotate_base did not take effect: asked {dyaw:.3f} rad, measured {turned:.3f} rad")
            if abs(dx) > 1e-3:
                moved = math.hypot(
                    float(after["x_m"]) - float(before["x_m"]),
                    float(after["y_m"]) - float(before["y_m"]),
                )
                if moved < max(0.02, abs(dx) * 0.5):
                    return False, (f"navigate_relative did not take effect: asked {dx:.3f} m, measured {moved:.3f} m")
        except (KeyError, TypeError, ValueError) as exc:
            logger.debug("[relocate] pose verification skipped: %s", exc)
    return True, None


def run_rolling_task(
    session: Any,
    query: str,
    config: Any,
    *,
    conversation_id: str | None = None,
    cancel_token: Any = None,
) -> dict[str, Any]:
    """滚动规划循环：每段 = 场景理解 + 空间决策 → 编译 → 执行 → 下一段。

    真实任务不告知斗数——任务只给目标语义，循环的正常终止只有一条：空间决策
    智能体对照目标与新鲜场景判定 done（附结构化依据，代码对照实测统计核验）。
    段数上限、连续无进展、连续空间决策失败、连续段失败都只是防失控的兜底，
    触发时经 stopped_reason 如实上报，不当成"任务完成"。

    每段复用 run_fast_task 作为段执行器；意图只在首段解析一次，段间复用；
    候选排序参考上一挖点；每段独立 episode，另落一份滚动级汇总。
    """
    max_segments = int(getattr(config, "max_plan_segments", 50) or 50)
    max_idle = max(1, int(getattr(config, "max_idle_segments", 2) or 2))
    max_spatial_fail = max(1, int(getattr(config, "max_spatial_failure_segments", 2) or 2))
    max_failed = max(1, int(getattr(config, "max_failed_segments", 2) or 2))
    max_relocations = max(1, int(getattr(config, "max_relocations", 5) or 5))
    segment_results: list[dict[str, Any]] = []
    total_digs = 0
    done_reason: str | None = None
    done_verified: bool | None = None
    done_evidence: dict[str, Any] | None = None
    blocked_reason: str | None = None
    goal_done = False
    idle_streak = 0
    spatial_fail_streak = 0
    failed_streak = 0
    relocations = 0
    initial_z_max: float | None = None
    intent_cache: dict[str, Any] | None = None
    segment_context: dict[str, Any] = {"near_xy": None, "prev_failure": None}
    # 正常终止只有 done；其余出口都写进 stopped_reason，回放时能分清
    # "目标达成" 与 "被兜底截停"
    stopped_reason = "segment_cap"

    for segment in range(1, max_segments + 1):
        progress = (
            "（执行进度：此前各段共完成 " + str(total_digs) + " 次挖掘；"
            "请继续剩余工作——若判断目标已达成，由空间决策给出 done 与依据）"
        )
        if segment_context.get("prev_failure"):
            progress += chr(10) + (
                "（上一段执行失败：" + str(segment_context["prev_failure"])[:200] + "；"
                "请重新评估现场，必要时换点/换策略）"
            )
        seg_query = query if segment == 1 else query + chr(10) + progress
        conv = f"{conversation_id or 'rolling'}-seg{segment}"
        logger.info("[rolling] segment %d/%d starts", segment, max_segments)
        _emit_live(
            config,
            "segment_started",
            segment=segment,
            max_segments=max_segments,
            total_digs=total_digs,
        )
        # 挪机预算：用尽后本段仍可挖，但 blocked 不再执行移动（避免多挪一次）
        segment_context["allow_relocate"] = relocations < max_relocations
        try:
            result = run_fast_task(
                session,
                seg_query,
                config,
                conversation_id=conv,
                cancel_token=cancel_token,
                segment_mode=True,
                intent_override=intent_cache,
                segment_context=dict(segment_context),
            )
        except Exception as exc:  # noqa: BLE001 - 单段异常按段失败处理，不炸整条循环
            if cancel_token is not None and getattr(cancel_token, "is_set", lambda: False)():
                raise
            logger.warning("[rolling] segment %d raised: %s", segment, exc)
            result = {
                "ok": False,
                "reason": f"{type(exc).__name__}: {exc}",
                "digs_done": 0,
                "steps": [],
            }
        result["segment"] = segment
        segment_results.append(result)
        digs = int(result.get("digs_done") or 0)
        total_digs += digs
        _emit_live(
            config,
            "segment_finished",
            segment=segment,
            digs_done=digs,
            total_digs=total_digs,
            ok=bool(result.get("ok")),
        )
        # 完成度：相对首段最高点的下降量（清场类任务 done 判定的量化依据——
        # 只看"还有没有候选点"会让智能体为几厘米薄层无限刮地）
        stats = result.get("scene_stats")
        if isinstance(stats, Mapping):
            reachable_z = stats.get("reachable_z_max_m")
            global_z = stats.get("z_max_m")
            current_z_max = None
            for candidate in (reachable_z, global_z):
                if candidate is None:
                    continue
                try:
                    current_z_max = float(candidate)
                    break
                except (TypeError, ValueError):
                    continue
            if current_z_max is not None:
                if initial_z_max is None:
                    initial_z_max = current_z_max
                drop_m = initial_z_max - current_z_max
                progress: dict[str, Any] = {
                    "initial_z_max_m": round(initial_z_max, 3),
                    "current_z_max_m": round(current_z_max, 3),
                    "drop_m": round(drop_m, 3),
                    "drop_ratio": round(drop_m / initial_z_max, 3) if initial_z_max > 0.01 else 0.0,
                    "total_digs": total_digs,
                }
                if global_z is not None:
                    try:
                        progress["global_z_max_m"] = round(float(global_z), 3)
                    except (TypeError, ValueError):
                        pass
                ground = stats.get("ground_ref_m")
                reachable_height = stats.get("reachable_height_max_m")
                if reachable_height is not None:
                    try:
                        progress["reachable_height_m"] = round(float(reachable_height), 3)
                        # 清堆类 done 的主指标：可达区最高料厚，不再看全场 z_max
                        progress["height_above_ground_m"] = round(float(reachable_height), 3)
                    except (TypeError, ValueError):
                        pass
                elif ground is not None:
                    try:
                        progress["ground_ref_m"] = round(float(ground), 3)
                        progress["height_above_ground_m"] = round(current_z_max - float(ground), 3)
                    except (TypeError, ValueError):
                        pass
                if ground is not None:
                    progress.setdefault("ground_ref_m", round(float(ground), 3))
                segment_context["goal_progress"] = progress
        # 首段意图缓存给后续段复用（同一任务语义不变）
        if intent_cache is None and isinstance(result.get("intent"), Mapping) and result.get("intent"):
            intent_cache = dict(result["intent"])
        # 明确斗数的任务（"挖两斗"）：成功的执行循环（act_exec/dig 等）累计达到
        # 请求斗数即完成，不把"清堆 90%"进度判据套到定量任务上。证据 = 实测
        # digs_done（每次成功执行计一斗）。段内后续步骤失败（例如第 2 斗成功后
        # 同段预排的另一个点被拒）不应把已完成的两斗算成没完成，也不再开下一斗。
        requested_digs = _requested_dig_count(intent_cache or result.get("intent"), query)
        if requested_digs is not None and total_digs >= requested_digs:
            goal_done = True
            done_verified = True
            done_reason = f"完成 {total_digs}/{requested_digs} 斗（成功挖掘计数）"
            done_evidence = {
                "digs_done": total_digs,
                "requested_digs": requested_digs,
            }
            stopped_reason = "goal_done"
            logger.info(
                "[rolling] goal done at segment %d (digs_done=%d requested=%d)",
                segment,
                total_digs,
                requested_digs,
            )
            break
        # 下一段候选菜单的邻近性参考：本段方案表的第一个挖点
        points = _spatial_plan_points(result)
        if points and isinstance(points[0], Mapping):
            try:
                segment_context["near_xy"] = (
                    float(points[0].get("x_m")),
                    float(points[0].get("y_m")),
                )
            except (TypeError, ValueError):
                pass
        if result.get("goal_done"):
            goal_done = True
            done_reason = result.get("done_reason")
            done_verified = result.get("done_verified")
            done_evidence = result.get("done_evidence")
            stopped_reason = "goal_done"
            logger.info(
                "[rolling] goal done at segment %d (verified=%s): %s",
                segment,
                done_verified,
                done_reason,
            )
            break
        if result.get("blocked"):
            if result.get("relocated"):
                # 已按 blocked 建议挪机：可行域变了，下一段重扫后再决策。
                # 这不算"零进展"（挪机本身就是进展），也不占失败预算。
                relocations += 1
                idle_streak = 0
                spatial_fail_streak = 0
                failed_streak = 0
                logger.info(
                    "[rolling] segment %d blocked → relocated %s (%d/%d); continuing",
                    segment,
                    result.get("relocate"),
                    relocations,
                    max_relocations,
                )
                continue
            if result.get("relocate_denied"):
                blocked_reason = str(result.get("reason") or "")
                stopped_reason = "relocate_cap"
                logger.warning("[rolling] relocate budget exhausted (%d) — stopping", relocations)
                break
            # 目标未达成、当前站位/约束下做不了：换段重跑不会改变约束，直接停
            blocked_reason = str(result.get("reason") or "")
            stopped_reason = "blocked"
            logger.warning("[rolling] segment %d blocked: %s", segment, blocked_reason)
            break
        if not result.get("ok"):
            segment_context["prev_failure"] = str(result.get("reason") or "unknown")
            # 仍带料（失败收场兜底跳过了 home）时不能换段重试：新段第一步可能
            # 在满斗状态下继续挖——直接停，交给人工。
            if result.get("cleanup") == "skipped_holding_payload":
                stopped_reason = "segment_failed"
                logger.warning("[rolling] segment %d failed while holding payload — stopping", segment)
                break
            if digs > 0:
                # 本段已经完成至少一斗（例如后续多余步骤失败）：这是进展，
                # 不消耗连续失败预算；下一段重扫现场继续完成剩余斗数。
                logger.warning(
                    "[rolling] segment %d partial progress: +%d dig(s) before failure (%s) — continuing",
                    segment,
                    digs,
                    str(result.get("reason") or "unknown")[:160],
                )
                failed_streak = 0
                idle_streak = 0
                spatial_fail_streak = 0
                segment_context["prev_failure"] = None
                continue
            failed_streak += 1
            if failed_streak < max_failed:
                logger.warning(
                    "[rolling] segment %d failed (%d/%d) — retrying in next segment",
                    segment,
                    failed_streak,
                    max_failed,
                )
                continue
            stopped_reason = "segment_failed"
            logger.warning("[rolling] segment %d failed after recovery budget — stopping", segment)
            break
        failed_streak = 0
        segment_context["prev_failure"] = None
        idle_streak = idle_streak + 1 if digs <= 0 else 0
        spatial_fail_streak = spatial_fail_streak + 1 if result.get("spatial_failed") else 0
        if spatial_fail_streak >= max_spatial_fail:
            stopped_reason = "spatial_unavailable"
            logger.warning(
                "[rolling] spatial decision failed %d segment(s) in a row — stopping",
                spatial_fail_streak,
            )
            break
        if idle_streak >= max_idle:
            stopped_reason = "no_progress"
            logger.warning(
                "[rolling] %d consecutive segment(s) without digging — stopping",
                idle_streak,
            )
            break

    # ok 语义：执行层面无失败（目标是否达成看 goal_done/completed）。被兜底
    # 截停（连续空间失败/连续无进展/连续段失败）不算成功；段数兜底用尽但各段
    # 正常 → 视为预算跑完而非失败。零斗数且未 done 一律如实 ok=False。
    completed = goal_done
    overall_ok = completed or (
        stopped_reason == "segment_cap"
        and bool(segment_results)
        and all(r.get("ok") for r in segment_results)
        and total_digs > 0
    )
    conv_id = conversation_id or f"rolling-{uuid.uuid4().hex[:8]}"
    payload = {
        "query": query,
        "conversation_id": conv_id,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "max_plan_segments": max_segments,
            "max_idle_segments": max_idle,
            "max_spatial_failure_segments": max_spatial_fail,
            "max_failed_segments": max_failed,
            "max_relocations": max_relocations,
            "max_points_per_segment": getattr(config, "max_points_per_segment", None),
        },
        "outcome": {
            "ok": bool(overall_ok),
            "completed": completed,
            "goal_done": goal_done,
            "done_reason": done_reason,
            "done_verified": done_verified,
            "done_evidence": done_evidence,
            "blocked_reason": blocked_reason,
            "stopped_reason": stopped_reason,
            "segments": len(segment_results),
            "relocations": relocations,
            "total_digs": total_digs,
        },
        "segments": [_segment_summary(r) for r in segment_results],
    }
    rolling_path = _write_rolling_summary(session, config, conv_id, payload)
    return {
        "ok": bool(overall_ok),
        "completed": completed,
        "goal_done": goal_done,
        "done_reason": done_reason,
        "done_verified": done_verified,
        "done_evidence": done_evidence,
        "blocked_reason": blocked_reason,
        "stopped_reason": stopped_reason,
        "segments": len(segment_results),
        "relocations": relocations,
        "total_digs": total_digs,
        "segment_results": segment_results,
        "rolling_path": rolling_path,
        "query": query,
    }


def run_robot_task(
    session: RobotSession,
    query: str,
    config: RobotAgentConfig | None = None,
    *,
    conversation_id: str | None = None,
    cancel_token: Any = None,
) -> Any:
    """Run a task on ``session`` using the mechanism selected by ``config.exec_mode``.

    The session's ``connect()``/``disconnect()`` is the caller's responsibility
    (use ``with session:``).

    ``cancel_token`` (GUI-only ``CancelToken``) makes the fast path's compile LLM
    call abandonable; ``run_sequence`` reads it off ``session.cancel_token``. The
    slow agent path does not use it (its LLM calls live inside openjiuwen). ``None``
    → unchanged behaviour for CLI / tests.
    """
    config = config or RobotAgentConfig()
    if config.exec_mode == "fastagent":
        conv_id = conversation_id or f"task-{uuid.uuid4().hex[:8]}"
        if getattr(config, "rolling_planning", False):
            return run_rolling_task(session, query, config, conversation_id=conv_id, cancel_token=cancel_token)
        return run_fast_task(session, query, config, conversation_id=conv_id, cancel_token=cancel_token)

    # --- slow path: per-step LLM orchestration (unchanged behaviour) ---
    agent = build_robot_agent(session, config)
    conv_id = conversation_id or f"task-{uuid.uuid4().hex[:8]}"
    return asyncio.run(agent.invoke({"query": query, "conversation_id": conv_id}))


def _action_param_sig(fn: Any) -> str:
    """Render a bound action's call params as ``(a, b?)`` — ``?`` = optional (has a
    default). Feeds the compiler exact param names for every action so it never
    invents them (e.g. ``target`` instead of ``box``). Object-agnostic: params are
    the same regardless of which object the task names.
    """
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return ""
    parts = [
        name + ("?" if p.default is not inspect.Parameter.empty else "")
        for name, p in params.items()
        if name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]
    return "(" + ", ".join(parts) + ")"


def _narrow_for_policy_only(
    action_index: dict[str, Any], skills_md: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Keep only the learned cycle for a policy-only run (IK vs ACT A/B).

    ``action_index`` is both the compiler's vocabulary and ``parse_sequence``'s
    allow-list, so dropping the scripted ops here is what actually forces
    ``act_exec`` — prompting alone would leave ``dig`` selectable.
    """
    ik_ops = {"dig", "dig_soil", "dump_soil"}
    ik_skills = {"excavate", "dig_trench"}
    narrowed = {name: fn for name, fn in action_index.items() if name not in ik_ops}
    skills = [skill for skill in skills_md if skill.get("name") not in ik_skills]
    return narrowed, skills


def _scan_for(api: Any, names: list[str]) -> tuple[list[dict], list[str]]:
    """Detect each name via the standing detector.

    Returns ``(found, scanned)`` — ``scanned`` lists only the names the detector actually
    answered for. A name whose detector call RAISED is absent from both: a broken detector
    is not evidence of absence, and reporting "looked for it, not there" off a crash would
    hand the planner a fact nobody established.
    """
    found: list[dict] = []
    scanned: list[str] = []
    for n in names:
        try:
            res = api.analyze_scene(n)
        except Exception as exc:  # noqa: BLE001 - detector is best-effort
            logger.debug("[fast] analyze_scene(%r) failed: %s", n, exc)
            continue
        if isinstance(res, dict) and res.get("ok"):
            found.extend(res.get("objects") or [])
            scanned.append(n)
    return found, scanned


def _split_by_qualifier(
    objs: list[dict], refs: list[dict], reference: str, relation: str
) -> tuple[list[dict], list[dict]]:
    """Split ``objs`` into (satisfies ``<relation> reference``, seen but does not).

    Same predicate the grasp path uses, so the pre-plan prompt and execution agree on which
    apple the task means. When the reference wasn't found or either side lacks measured
    bounds nothing is judged — everything stays in the first list, because a qualifier we
    could not evaluate must not silently disqualify the only candidate.
    """
    from jiuwensymbiosis.perception import scene3d

    ref = next((r for r in refs if r.get("object") == reference and scene3d.has_extent(r)), None)
    if ref is None:
        return objs, []
    ok, rejected = [], []
    for obj in objs:
        if not scene3d.has_extent(obj):
            ok.append(obj)
        elif scene3d.relation_holds(obj, ref, relation):
            ok.append(obj)
        else:
            rejected.append(obj)
    return ok, rejected


def _perceive_scene(
    session: Any,
    targets: list[str],
    references: list[str] | None = None,
    grounding: dict[str, dict] | None = None,
) -> dict | None:
    """Pre-plan scene perception (NO LLM): detect the parsed targets AND the references
    they are located by, aggregated into an ``analyze_scene``-shaped summary for LLM②.

    References are scanned too because a reference the planner can SEE is what lets it
    reason about the target it CANNOT: told "the apple in the drawer", a prompt that
    reports only "apple 未见" is scene-blind, while one that also reports "drawer 在
    (0.6,0,0.7)" hands the model something its own commonsense can act on.

    Best-effort: returns ``None`` if the api has no ``analyze_scene`` / no
    ``vision.detection`` capability / nothing at all is detected — the compiler then
    plans scene-blind (backward compatible).
    """
    api = getattr(session, "api", None)
    if api is None or not hasattr(api, "analyze_scene"):
        return None
    if "vision.detection" not in getattr(api, "capabilities", frozenset()):
        return None
    objects, scanned_t = _scan_for(api, targets)
    refs, scanned_r = _scan_for(api, [r for r in (references or []) if r not in targets])
    # Apply the task's own qualifier ("the apple IN the drawer") before anything is reported.
    # Skipping this is how a scene with two same-label objects gets the wrong one advertised at a
    # concrete coordinate — and the planner then has every reason to go grasp it.
    unqualified: list[dict] = []
    for name in list(grounding or {}):
        same = [obj for obj in objects if obj.get("object") == name]
        quals = qualifiers_for(grounding, name)
        if not same or not quals:
            continue
        # Several qualifiers on one name mean several DIFFERENT objects the task wants
        # ("the box beside the banana" and "the box in the cabinet"). An instance is kept
        # if it satisfies any of them; only one satisfying none is out.
        keep: list[dict] = []
        for g in quals:
            kept, _ = _split_by_qualifier(same, refs, g["reference"], g["relation"])
            keep.extend(obj for obj in kept if obj not in keep)
        rejected = [obj for obj in same if obj not in keep]
        if rejected:
            objects = [obj for obj in objects if obj not in rejected]
            unqualified.append(
                {
                    "object": name,
                    "reference": " / ".join(g["reference"] for g in quals),
                    "relation": " / ".join(g["relation"] for g in quals),
                    "count": len(rejected),
                    "nearest_mm": min(
                        (
                            obj.get("distance_mm")
                            for obj in rejected
                            if isinstance(obj.get("distance_mm"), (int, float))
                        ),
                        default=None,
                    ),
                }
            )
    # The intersection, not the api alone: the judge lives on the Api and the URDF it reads
    # lives on the Env, so either half missing means the body cannot actually answer.
    from jiuwensymbiosis.tools.builder import _effective_capabilities

    has_reach = "planning.reachability" in _effective_capabilities(api, getattr(session, "env", None))
    looked_for = [*scanned_t, *scanned_r]
    if not objects and not refs:
        # Nothing found. Still report WHAT WAS LOOKED FOR: "we scanned for apple and drawer and saw
        # neither" tells the planner to search before reaching, whereas returning None tells it
        # nothing happened at all. If the body has a URDF reach model, add its reach envelope as a
        # prior so it can reason "reachable only after moving" instead of planning scene-blind.
        blind: dict[str, Any] = {"count": 0, "objects": []}
        if looked_for:
            blind["missing"] = looked_for
        if unqualified:
            blind["unqualified"] = unqualified
        if has_reach:
            try:
                prior = api.describe_reach()
            except Exception as exc:  # noqa: BLE001 - best-effort
                logger.debug("[fast] describe_reach failed: %s", exc)
                prior = None
            if prior:
                blind["reach_prior"] = prior
        return blind if (looked_for or "reach_prior" in blind) else None
    # Annotate each detected object with the framework reachability capability (URDF IK at the current
    # body pose). Capability-gated: bodies without planning.reachability get no field (piper unchanged).
    if has_reach:
        # References get it too: whether the drawer is within reach is exactly what decides
        # "open it from here" vs "drive up to it first".
        for obj in (*objects, *refs):
            try:
                verdict = api.check_reachable(obj)
            except Exception as exc:  # noqa: BLE001 - precheck is best-effort
                logger.debug("[fast] reachability precheck failed: %s", exc)
                continue
            # None means the judge could not decide (no URDF, no IK solution attempted) —
            # OMIT the field rather than writing False. ``bool(None)`` would tell the planner
            # every object is out of reach, which is the framework's "unknown is never false"
            # rule broken on the one field that decides whether to drive up to something.
            if verdict is not None:
                obj["reachable"] = bool(verdict)
    objects.sort(key=lambda obj: obj.get("distance_mm", float("inf")))
    refs.sort(key=lambda obj: obj.get("distance_mm", float("inf")))
    scene: dict[str, Any] = {"count": len(objects), "objects": objects}
    if refs:
        scene["references"] = refs
    if unqualified:
        scene["unqualified"] = unqualified
    # What was LOOKED FOR but not found is as informative as what was: it is the difference
    # between "the apple isn't here" and "nobody ever looked". Only stated when a scan ran.
    seen = {obj.get("object") for obj in (*objects, *refs)}
    missing = [n for n in looked_for if n not in seen]
    if missing:
        scene["missing"] = missing
    return scene


def _blocked_access(scene: Any, grounding: Mapping[str, Mapping[str, str]] | None) -> dict[str, str]:
    """``{thing: what the pre-plan look found in its way}`` — the evidence for check 5.

    Two routes, because a barrier reaches the planner two different ways:

    * **The task named it** — "the box IN the cabinet", and the look found the cabinet but
      not the box. Something is closing it; the box cannot be taken until that is dealt with.
    * **Only the camera knows** — a crate measured sitting ON the box. Nobody mentioned it,
      because the person giving the task neither knew nor cared. This is the common case for
      obstruction, and it is why the check cannot be driven off the task text alone.

    Absence of evidence stays absence: a thing nobody looked for, or a reference nobody
    found, produces no entry. What is returned is only ever "we saw this in the way".
    """
    if not isinstance(scene, dict):
        return {}
    from jiuwensymbiosis.perception import scene3d

    objects = scene.get("objects") or []
    refs = scene.get("references") or []
    missing = set(scene.get("missing") or [])
    seen = {obj.get("object"): obj for obj in (*objects, *refs) if obj.get("object")}
    out: dict[str, str] = {}
    for target in list(grounding or {}):
        for g in qualifiers_for(grounding, target):
            ref = g["reference"]
            if g["relation"] in CONTAINMENT_RELATIONS and target in missing and ref in seen:
                out[target] = str(ref)
                break
    for obj in objects:
        name = obj.get("object")
        if not name or name in out or not scene3d.has_extent(obj):
            continue
        for other in (*objects, *refs):
            if other is obj or not scene3d.has_extent(other) or other.get("object") == name:
                continue
            try:
                on_top = scene3d.relation_holds(obj, other, "under")
            except Exception as exc:  # noqa: BLE001 - a predicate that cannot judge blocks nothing
                logger.debug("[fast] relation_holds(%r under %r) failed: %s", name, other.get("object"), exc)
                continue
            if on_top:
                out[name] = str(other.get("object"))
                break
    return out


def _resolve_fast_special_ops(
    caps: frozenset[str] | set[str],
    api: Any,
    env: Any,
    *,
    enabled: bool = True,
) -> frozenset[str]:
    """Derive the authorized fast-path special ops from session capabilities.

    ``ServoBinding`` needs ``api.get_pose`` plus at least one dispatch sink —
    ``api.servo_to_tip`` OR ``env.servo_to_flange`` (it falls back to the env
    verb). Requiring both would wrongly disable tracking for an adapter that
    only implements the env sink.

    ``enabled`` is the ``RobotAgentConfig.enable_fast_special_ops`` switch: when
    False the runner-owned servo ops are withheld regardless of capabilities, so
    the fast path compiles to plain per-op steps only.
    """
    if not enabled:
        return frozenset()
    has_grasp = bool(caps & {"grasp.parallel", "grasp.suction"})
    binding_available = callable(getattr(api, "get_pose", None)) and (
        callable(getattr(api, "servo_to_tip", None)) or callable(getattr(env, "servo_to_flange", None))
    )
    if "vision.eye_to_hand" in caps:
        if {"motion.servo", "vision.detection"} <= caps and has_grasp and binding_available:
            return frozenset({TRACK_GRASP})
        return frozenset()
    if {"motion.servo", "vision.detection"} <= caps and binding_available:
        # Eye-in-hand adapters: relative tracking via track_detect.
        return frozenset({TRACK_DETECT})
    return frozenset()


def _package_version() -> str | None:
    """Installed jiuwensymbiosis version, for the episode header."""
    try:
        return version("jiuwensymbiosis")
    except PackageNotFoundError:
        return None


def _cerebellum_name(session: Any) -> str | None:
    """Best-effort name of the body's work-cycle implementation.

    The core cannot import an adapter, so it reads the two conventions the
    config already exposes: a learned policy name, else the dig mode
    (``ik`` / ``keyframe``). Absent on bodies that have neither.
    """
    cfg = getattr(getattr(session, "env", None), "cfg", None)
    policy = getattr(cfg, "policy", None)
    if isinstance(policy, Mapping) and policy.get("name"):
        return f"policy:{policy['name']}"
    dig_mode = getattr(cfg, "dig_mode", None)
    if isinstance(dig_mode, str) and dig_mode:
        return f"dig:{dig_mode}"
    return None


_DIG_SECTOR_WORDS: tuple[tuple[tuple[str, ...], tuple[float, float]], ...] = (
    # (识别词, [lo, hi] 度，[0,360)，hi<lo 表示跨 0°)。+X 是机身正前方（REP-103）。
    (("front", "ahead", "前方", "正前", "前侧"), (270.0, 90.0)),
    (("rear", "behind", "back", "后方", "背后"), (90.0, 270.0)),
    (("left", "左侧", "左边", "左方"), (0.0, 180.0)),
    (("right", "右侧", "右边", "右方"), (180.0, 360.0)),
)


def _scene_llm_needed(has_terrain: bool, spatial_agent: bool) -> bool:
    """场景 LLM 是否需要：空间决策开启且现场已有料堆事实时跳过（几何表示
    已足够，空间智能体自带采样）——省一次大模型调用。"""
    return not (has_terrain and spatial_agent)


def _rule_diagnosis(failure: Any, api: Any) -> dict[str, Any] | None:
    """规则前置的失败分类：常见失败由错误文本 + 标定数据直接判定，免一次
    模型调用；无法判定的返回 None，交给执行监督智能体（LLM）。

    载料不足的判定用到标定下限：该半径还有下探空间 → adjust_params（同点
    加深，快路径）；已到下限 → change_strategy（换点，走空间重委托）。"""
    if not isinstance(failure, Mapping):
        return None
    error = str(failure.get("error") or "")
    if "did not load" in error or "too shallow" in error or "未装满" in error:
        params = failure.get("params")
        if isinstance(params, Mapping):
            try:
                x = float(params.get("dig_x_m"))
                y = float(params.get("dig_y_m"))
                z = float(params.get("dig_z_m"))
                floor_fn = getattr(api, "z_floor_at", None)
                if floor_fn is None:
                    return None
                floor = float(floor_fn(x, y))
                bite = 0.25  # 单层切深；精确值从 cfg 取会引入反向依赖，保守常量
                if z - bite >= floor:
                    return {
                        "attribution": "挖掘点切入过浅或物料不足，载料未达阈值；标定下限允许继续下探",
                        "recovery": {
                            "kind": "adjust_params",
                            "hint": "同点加深一档（一个 bite）重试",
                            "adjusted_params": {"dig_z_m": round(max(floor, z - bite), 2)},
                        },
                    }
                return {
                    "attribution": "挖掘点物料不足，且该半径已达入土下限——需更换至物料更厚的位置",
                    "recovery": {
                        "kind": "change_strategy",
                        "hint": "重新选点：物料更厚、深度在标定下限之上的位置",
                    },
                }
            except (TypeError, ValueError):
                return None
        return None
    if "nothing to dump" in error or ("empty" in error and "dump" in error):
        return {
            "attribution": "铲斗为空时执行了卸载——动作顺序错误（先挖后卸）",
            "recovery": {"kind": "change_strategy", "hint": "先挖掘装满，再卸载"},
        }
    if "outside configured limits" in error or "限位" in error:
        return {
            "attribution": "规划目标触及关节限位边界",
            "recovery": {"kind": "adjust_params", "hint": "微调目标位姿，避开限位边界"},
        }
    return None


def _ensure_home_tail(steps: list, work_task: bool) -> list:
    """作业类任务的序列收尾加固：末步不是 home 时自动追加。

    技能文本规定收尾必须归位，但 home 无契约级前置、编译器偶发漏编
    （实测一次 [dig, dig] 漏收尾，机器停在卸料位形留给下一任务）。
    确定性追加比 LLM 重试更可靠；纯移动任务无臂部动作，不追加。
    """
    if not work_task or not steps:
        return steps
    last_op = getattr(steps[-1], "op", None)
    if last_op == "home":
        return steps
    return [*steps, ActionStep("home", {})]


def _ensure_home_head(steps: list) -> list:
    """ACT-only: start the first cycle from the training home posture.

    The learned policy was trained from a home-like start; the viewer's reset
    pose is not guaranteed home (measured swing -0.44/-0.07 rad), which made
    phase 0 spend its first seconds aligning instead of approaching the cut.
    One deterministic home before the first step costs ~5 s and removes that
    source of run-to-run variance. IK dig computes from the current pose and
    does not need this.
    """
    if not steps:
        return steps
    if getattr(steps[0], "op", None) == "home":
        return steps
    return [ActionStep("home", {}), *steps]


def _machine_envelope(api: Any) -> dict[str, Any]:
    """机器标定事实打包（工作单数据，不进提示词正文）：包络 + 扇区 + z_floor 表。"""
    cfg = getattr(getattr(api, "env", None), "cfg", None)
    envelope: dict[str, Any] = {}
    for key in (
        "reach_min_m",
        "reach_max_m",
        "dig_min_drag_radius_m",
        "cut_length_m",
        "bite_m",
        "dig_z_floor_at_radius_m",
        "dig_bearing_range_deg",
    ):
        value = getattr(cfg, key, None)
        if value is None:
            continue
        if isinstance(value, float) and not math.isfinite(value):
            continue
        envelope[key] = value
    # 派生可挖半径带：拖切终点必须 >= 下限，所以挖点半径下限 =
    # max(reach_min, min_drag + cut)；上限留 0.2 m 余量。relocate 的 dx 由
    # "目标半径 - 带边"直接给出，避免智能体把 r=3.5 误当"可达"却原地挖空气。
    try:
        r_min = float(envelope.get("reach_min_m", 0.0))
        drag = float(envelope.get("dig_min_drag_radius_m", 0.0))
        cut = float(envelope.get("cut_length_m", 0.0))
        if drag > 0 or cut > 0:
            envelope["dig_min_radius_m"] = round(max(r_min, drag + cut), 3)
    except (TypeError, ValueError):
        pass
    try:
        r_max = float(envelope.get("reach_max_m", 0.0))
        if r_max > 0:
            envelope["dig_max_radius_m"] = round(r_max - 0.2, 3)
    except (TypeError, ValueError):
        pass
    # 学习策略的可行域（训练分布）不是机器标定，但同属"布置前必须知道"的
    # 事实：放在包络里随工作单下发，空间决策第一轮就避开模型没学过的点。
    policy = getattr(cfg, "policy", None)
    if isinstance(policy, Mapping) and isinstance(policy.get("profile"), Mapping):
        envelope["policy_profile"] = dict(policy["profile"])
    return envelope


def _dig_sector_from_intent(intent: Any) -> tuple[float, float] | None:
    """从意图里识别挖掘区域的方位扇区——可判定约束，交给 verify 把关。

    扫任务细节/空间限定/参照物里的方向词（中英）；识别到返回 [lo, hi] 度
    （"前方" = bearing ∈ [270°, 90°]，跨 0°）。识别不到返回 None：不设扇区、
    不猜——错误扇区比没有扇区更糟。

    卸料/目的地方位不算挖掘方位：``details.disposal="right"``（"土倒到右边"）
    曾把作业线错误地锁到右侧扇区（实弹：段 2 的合法前方点被扇区拒）。
    """
    if not isinstance(intent, Mapping):
        return None

    def _is_dump_key(key: Any) -> bool:
        name = str(key).lower()
        if "dig" in name:  # dig_side / dig_direction are dig locations
            return False
        return (
            any(
                token in name
                for token in (
                    "disposal",
                    "dump",
                    "destination",
                    "placement",
                    "unload",
                    "卸",
                    "倒",
                )
            )
            or name in ("direction", "side")
            or name.endswith(("_side", "_direction"))
        )

    details = intent.get("details")
    if isinstance(details, Mapping):
        details = {key: value for key, value in details.items() if not _is_dump_key(key)}
    text = json.dumps(
        {
            "details": details,
            "grounding": intent.get("grounding"),
            "references": intent.get("references"),
        },
        ensure_ascii=False,
    ).lower()
    for words, sector in _DIG_SECTOR_WORDS:
        if any(w.lower() in text for w in words):
            return sector
    return None


def _scene_compact(scene_rep: Any) -> dict[str, Any] | None:
    """统一场景表示 → 智能体工作单用的紧凑场景（摘要/区域/网格图）。

    只挑语义与取景必需的字段，不把整个表示塞进提示词。
    """
    if not isinstance(scene_rep, Mapping):
        return None
    out: dict[str, Any] = {}
    if scene_rep.get("summary"):
        out["summary"] = scene_rep["summary"]
    if scene_rep.get("regions"):
        out["regions"] = scene_rep["regions"]
    stats = scene_rep.get("surface_stats")
    if isinstance(stats, Mapping) and stats.get("z_max_m") is not None:
        # done 判定与选点都要引用这组实测统计；以前只留在 scan 原始表示里，
        # 空间智能体看不到，done 只能写自由文本。
        out["surface_stats"] = dict(stats)
    grid = scene_rep.get("grid")
    if isinstance(grid, Mapping) and grid.get("ascii"):
        out["grid_ascii"] = grid["ascii"]
        out["grid_meta"] = {k: grid.get(k) for k in ("x0_m", "y0_m", "dx_m", "rows", "cols")}
    return out or None


_DONE_EVIDENCE_KEYS = ("z_max_m", "z_mean_m")


def _verify_done_evidence(
    evidence: Any,
    scene_rep: Any,
    *,
    tolerance_m: float = 0.2,
) -> tuple[bool | None, str]:
    """done 的结构化依据对照新鲜场景统计（确定性核验，不解析自由文本）。

    返回 ``(verdict, why)``：True=与实测一致；False=不符（应退回重判）；
    None=场景没有统计（未开场景理解）无从核对——调用方标记未核验后放行，
    不假装核过。
    """
    stats = scene_rep.get("surface_stats") if isinstance(scene_rep, Mapping) else None
    if not isinstance(stats, Mapping) or stats.get("z_max_m") is None:
        return None, "no scene stats to verify"
    if not isinstance(evidence, Mapping):
        return False, "done 缺少 evidence"
    checked = 0
    for key in _DONE_EVIDENCE_KEYS:
        if key not in evidence:
            continue
        try:
            cited = float(evidence[key])
        except (TypeError, ValueError):
            return False, f"evidence.{key} 不是数值: {evidence[key]!r}"
        # z_max 可引用全场，也可引用“可达区最高点”（清堆 done 的判据）；
        # 两者都是真实实测值，只要与其中之一一致就放行。
        actuals: list[float] = []
        if key == "z_max_m":
            for candidate in (stats.get("z_max_m"), stats.get("reachable_z_max_m")):
                if candidate is not None:
                    try:
                        actuals.append(float(candidate))
                    except (TypeError, ValueError):
                        pass
        else:
            candidate = stats.get(key)
            if candidate is not None:
                try:
                    actuals.append(float(candidate))
                except (TypeError, ValueError):
                    pass
        if not actuals:
            continue
        if not any(abs(cited - actual) <= tolerance_m for actual in actuals):
            shown = " / ".join(f"{value:.2f}" for value in actuals)
            return False, (f"evidence.{key}={cited:.2f} m 与实测 {shown} m 相差超过 {tolerance_m:.2f} m")
        checked += 1
    if checked == 0:
        return False, "evidence 没有可核对的字段（z_max_m/z_mean_m）"
    return True, ""


# ---- 泛化判定辅助（纯函数，可单测）：任务形态 / 重委托 / 分批提示与安全缝 ----

_MOVE_TASK_CLASSES = frozenset({"move"})


def _is_work_task(task_class: str, query: str) -> bool:
    """是否空间作业类任务（需要挖点/卸点/站位方案）。

    意图给了 task_class 就信意图（move=纯移动，其余自定标签都算作业——
    新任务类不进名单）；没给（旧解析/解析失败回落）按 query 里有无挖掘
    动词判——旧行为，保兼容。
    """
    tc = str(task_class or "").strip().lower()
    if tc:
        return tc not in _MOVE_TASK_CLASSES
    return "挖" in query


_CLEAR_TASK_WORDS = ("挖掉", "挖完", "清掉", "清完", "清除", "清空", "clear", "remove")


def _is_clear_task(query: str, intent: Any) -> bool:
    """清堆/清场类任务：需要"高出地面足够厚"的料，而不是刮地面。

    只用来决定候选菜单是否按"离地高度"过滤；挖沟/挖到指定深度类不启用。
    词面只是入口，真正的物理量由 ground_ref + min_height 把关。
    """
    text = str(query or "").lower()
    if any(word in text for word in _CLEAR_TASK_WORDS):
        return True
    if isinstance(intent, Mapping):
        details = intent.get("details")
        if isinstance(details, Mapping):
            goal = f"{details.get('goal') or ''} {details.get('action') or ''}".lower()
            if any(word in goal for word in ("clear", "remove")):
                return True
    return False


def _should_redelegate_spatial(failure: Any) -> bool:
    """失败后是否空间重委托（泛化判据：诊断驱动，不维护 op 名单）。

    有诊断 → 信诊断：恢复方向是挪机/换方案 且 失败参数含坐标（``*_x_m``）
    才重选点——retry_same/abort/无坐标（如 home 失败）都不重委托。
    无诊断（监督未启用或调用失败）→ 回落旧 op 名单（dig/dig_soil），保兼容。
    """
    if not isinstance(failure, Mapping):
        return False
    diagnosis = failure.get("diagnosis")
    recovery = diagnosis.get("recovery") if isinstance(diagnosis, Mapping) else None
    if isinstance(recovery, Mapping):
        kind = recovery.get("kind")
        params = failure.get("params")
        has_coords = isinstance(params, Mapping) and any(str(k).endswith("x_m") for k in params)
        return bool(kind in ("move_machine", "change_strategy") and has_coords)
    return failure.get("op") in ("dig", "dig_soil")


def _batch_milestone(task_class: str) -> str:
    """任务类的第一个里程碑指引（模板参数化，不再是挖堆专属文本）。"""
    tc = str(task_class or "").strip().lower()
    if tc in _MOVE_TASK_CLASSES:
        return "把整机移动到任务指定位置（转向/前进按算例拆条）"
    if tc:
        return "把整机移动到作业站点（转向/前进按算例拆条）并重读感知（以一次 get_terrain 结束）"
    return "完成本批可达的第一个阶段目标（含所需的移动与感知）"


def _batch_hint_for(task_class: str, *, continuing: bool = False) -> str:
    """分批提示：首批/续批共用里程碑模板，任务差异来自 task_class。"""
    milestone = _batch_milestone(task_class)
    if continuing:
        return (
            "任务尚未完成。上一批已执行完毕（机器位姿与地形以下方【当前状态】为准）。"
            "请规划剩余部分；若任务已全部完成，输出空数组 []。"
            f"本批只规划到下一个里程碑：{milestone}。"
        )
    return f"【分批指令】这个任务需要多阶段完成。**本批只规划到第一个里程碑**：{milestone}；其余阶段留给下一批。"


def _find_batch_cut(steps: list, *, action_index: Any = None) -> int:
    """批间安全缝位置（执行前缀长度）：批边界不落在"未收尾的状态链"里。

    判据是**契约数据**不是 op 名单：沿批内序列用各动作 meta 的
    provides/invalidates 推进载荷状态（dig_soil→held，dump/dig→clear…），
    批边界必须停在 payload 收尾（clear）的前缀上——带料跨批重规划是最容易
    出错的缝（重规划把带载当前提、旧坐标当参考）。无契约可读（loop/特殊
    op/无索引）时该步视作状态不变；没有任何安全前缀时至少保留一步照常执行
    （带载状态由 ExecutionMemory 承载）。
    """
    held = True  # 批起点默认空斗（上一条缝保证）
    safe = 0
    judged = False
    for i, step in enumerate(steps):
        op = getattr(step, "op", None)
        # action_index 是 op → 绑定方法；契约在其 __tool_meta__ 上
        meta = getattr(action_index.get(op), "__tool_meta__", None) if (action_index and op) else None
        if meta is not None:
            judged = True
            provides = getattr(meta, "provides", None) or ()
            invalidates = getattr(meta, "invalidates", None) or ()
            if "payload.held" in provides:
                held = True
            if "payload.clear" in provides:
                held = False
            if "payload.held" in invalidates:
                held = False
            if "payload.clear" in invalidates:
                held = True
        if held is False:
            safe = i + 1
    if not judged:
        # 整批读不到任何契约（loop-only/无索引）：无法判定 → 不裁，
        # 交给 parse_sequence 的 requires 校验兜底。
        return len(steps)
    return max(safe, 1)


def run_fast_task(
    session: RobotSession,
    query: str,
    config: RobotAgentConfig,
    *,
    conversation_id: str | None = None,
    cancel_token: Any = None,
    segment_mode: bool = False,
    intent_override: Mapping[str, Any] | None = None,
    segment_context: Mapping[str, Any] | None = None,
) -> dict:
    """Run one task on the fast path, optionally recording a planning-level trace.

    The episode recorder is opened before planning so the intent, the world
    snapshot and every plan attempt land in the JSONL. It is strictly
    best-effort: if the directory cannot be created or the file cannot be
    opened, the run continues with a no-op recorder.
    """
    conv_id = conversation_id or f"task-{uuid.uuid4().hex[:8]}"
    path: Path | None = None
    episode: EpisodeRecorder | NullEpisodeRecorder = NullEpisodeRecorder()
    if config.enable_episode_trace:
        try:
            workspace = resolve_workspace(session, config.workspace)
            path = episode_path(workspace, config.episode_dir, conv_id)
            spec = config.model_spec
            versions: dict[str, Any] = {
                "package": _package_version(),
                "model": spec.model_name if spec is not None else None,
                "exec_mode": config.exec_mode,
                "harness": "v0",
            }
            cerebellum = _cerebellum_name(session)
            if cerebellum:
                versions["cerebellum"] = cerebellum
            episode = EpisodeRecorder(
                path,
                episode_id=conv_id,
                query=query,
                robot=getattr(session, "name", None),
                mode="fastagent",
                workspace=workspace,
                versions=versions,
                capabilities=getattr(getattr(session, "env", None), "capabilities", ()) or (),
                on_event=getattr(config, "live_event_sink", None),
            )
        except (OSError, ValueError) as exc:
            logger.warning("[fast] episode trace disabled: %s", exc)
            path = None
            episode = NullEpisodeRecorder()
    with episode:
        result = _run_fast_task_impl(
            session,
            query,
            config,
            conv_id=conv_id,
            cancel_token=cancel_token,
            episode=episode,
            segment_mode=segment_mode,
            intent_override=intent_override,
            segment_context=segment_context,
        )
    result["episode_path"] = str(path) if path is not None else None
    return result


def _estimate_plan_steps(
    base_pose: Any,
    anchor: Any,
    terrain_piles: Any,
    base_step_limits: Any,
    dig_reach: Any,
    *,
    move_target: bool = False,
    dig_point: Any = None,
) -> int:
    """Pre-compile step estimate for the batching trigger — the SAME numbers
    the worked recipe computes, just counted: 4 fixed ops + per-leg splits
    (turn chunks + advance chunks + one terrain re-read). Legs the recipe
    would skip (anchor already inside the envelope / dig point reachable)
    contribute nothing, so branches 1/2 stay single-shot by arithmetic, not
    by configuration. Pure function; never raises."""
    try:
        if not isinstance(base_pose, Mapping) or not isinstance(anchor, (list, tuple)) or len(anchor) != 2:
            return 0
        bx, by, byaw = (
            float(base_pose.get("x_m", 0.0)),
            float(base_pose.get("y_m", 0.0)),
            float(base_pose.get("yaw_rad", 0.0)),
        )
        ax, ay = float(anchor[0]), float(anchor[1])
        max_step = float(base_step_limits[0]) if base_step_limits else 1.0
        max_turn = float(base_step_limits[1]) if base_step_limits else 0.7

        def _leg_steps(tx: float, ty: float, from_x: float, from_y: float, from_yaw: float) -> int:
            turn = math.atan2(ty - from_y, tx - from_x) - from_yaw
            turn = (turn + math.pi) % (2.0 * math.pi) - math.pi
            advance = math.hypot(tx - from_x, ty - from_y)
            n_turn = math.ceil(abs(turn) / max_turn) if abs(turn) > 1e-6 else 0
            n_adv = math.ceil(advance / max_step) if advance > 1e-6 else 0
            return n_turn + n_adv

        if move_target:
            return 4 + _leg_steps(ax, ay, bx, by, byaw)
        # dig task: legs per the three-branch recipe
        legs = 0
        min_r, max_r, min_drag, cut = (
            (float(dig_reach[0]), float(dig_reach[1]), float(dig_reach[2]), float(dig_reach[3]))
            if dig_reach and len(dig_reach) >= 4
            else (1.0, 6.0, 3.0, 1.0)
        )
        dig_r = None
        dig_xy: tuple[float, float] | None = None
        if (
            isinstance(dig_point, (list, tuple))
            and len(dig_point) >= 2
            and all(isinstance(v, (int, float)) for v in dig_point[:2])
        ):
            dig_xy = (float(dig_point[0]), float(dig_point[1]))
        elif isinstance(terrain_piles, (list, tuple)) and terrain_piles:
            pile = terrain_piles[0]
            if isinstance(pile, Mapping):
                dx, dy = pile.get("x_m"), pile.get("y_m")
                if isinstance(dx, (int, float)) and isinstance(dy, (int, float)):
                    dig_xy = (float(dx), float(dy))
        if dig_xy is not None:
            dig_r = math.hypot(dig_xy[0], dig_xy[1])
        if dig_r is not None and (dig_r < min_drag + cut or dig_r > max_r):
            # case 3: reposition to the dig station first + re-read
            station_r = min(5.2, max_r - 0.3)
            signed = dig_r - station_r
            lx, ly = (dig_xy[0], dig_xy[1]) if dig_xy is not None else (0.0, 0.0)
            bearing = byaw + math.atan2(ly, lx)
            legs += _leg_steps(bx + signed * math.cos(bearing), by + signed * math.sin(bearing), bx, by, byaw) + 1
            # after repositioning, the dump anchor is measured from the NEW pose
            nx = bx + signed * math.cos(bearing)
            ny = by + signed * math.sin(bearing)
            legs += _leg_steps(ax, ay, nx, ny, bearing)
        else:
            d = math.hypot(ax - bx, ay - by)
            if d > 5.5:
                legs += _leg_steps(ax - (ax - bx) / d * 5.0, ay - (ay - by) / d * 5.0, bx, by, byaw)
        return 4 + legs
    except Exception:  # noqa: BLE001 - an estimator must never sink planning
        return 0


def _run_fast_task_impl(
    session: RobotSession,
    query: str,
    config: RobotAgentConfig,
    *,
    conv_id: str,
    cancel_token: Any,
    episode: EpisodeRecorder | NullEpisodeRecorder,
    segment_mode: bool = False,
    intent_override: Mapping[str, Any] | None = None,
    segment_context: Mapping[str, Any] | None = None,
) -> dict:
    """Fast path: plan the task into an action sequence, then run it through the
    SAME agent + rails the slow path uses — no per-step LLM.

    Planning is ``plan_task``: compose registered skills when the library covers the
    task, derive a sequence from the action contracts when it does not. Which tier
    ran is reported back as ``plan_tier``. Both tiers stay available mid-run: if the
    measured state contradicts a step's pre-conditions, the runner re-plans the
    remainder from what the world actually is rather than failing there.

    Fast and agent now share one execution engine: we build the agent exactly as
    agent mode does (``build_robot_agent`` → all rails), then drive its
    ``ability_manager`` with the precompiled sequence instead of looping the LLM.
    SafetyRail / VisualFeedbackRail / RecoveryRail therefore all apply.

    ``conv_id`` seeds the trace's run token (its JSON filename + frames subdir) the
    same way the agent path's ``invoke`` does. The fast path skips
    ``agent.invoke()`` (no per-step LLM), so it manually primes the rails
    (``_prime_fast_agent``) and fires the invoke lifecycle
    (``_fire_invoke_event`` BEFORE/AFTER) so TraceRail records each discrete
    sequence step and persists a trace JSON — exactly the trace the agent path
    produces, with zero overhead when tracing is off.

    ``episode`` is the planning-level recorder opened by :func:`run_fast_task`
    (a no-op recorder when the feature is off).
    """
    run_started = time.perf_counter()
    # Imported lazily so the slow path never pulls in the realtime stack.
    from jiuwensymbiosis.agent.fast import (
        DEFAULT_REGISTRY,
        ActionStep,
        SkillExecConfig,
        parse_sequence,
        plan_task,
        run_sequence,
    )
    from jiuwensymbiosis.agent.fast.ability_exec import build_ability_executor
    from jiuwensymbiosis.agent.fast.planner import (
        PlanResult,
        destination_world_anchor,
        parse_task,
    )
    from jiuwensymbiosis.api.world_state import WorldState
    from jiuwensymbiosis.tools.robot_control_tool import _build_action_index

    spec = config.model_spec
    if spec is None:
        episode.outcome(ok=False, error="no_model_spec")
        return {"ok": False, "reason": "no_model_spec", "query": query}

    exec_cfg = config.exec_config or SkillExecConfig()
    # planner_only: this index is BOTH the vocabulary the planner is shown and the
    # allow-list ``parse_sequence`` validates against, so narrowing it here is what
    # actually keeps a bring-up tool out of a plan (a prompt instruction would not).
    action_index = _build_action_index(session.api, planner_only=True)
    skills_md = DEFAULT_REGISTRY.skills_markdown()
    if config.policy_only:
        action_index, skills_md = _narrow_for_policy_only(action_index, skills_md)
    action_sigs = {name: _action_param_sig(fn) for name, fn in action_index.items()}

    caps = set(getattr(session.env, "capabilities", frozenset()))
    special_ops = _resolve_fast_special_ops(caps, session.api, session.env, enabled=config.enable_fast_special_ops)

    # ① LLM① parse the task → structured intent (targets); ② perceive the scene
    # (no LLM, reuses the standing detector) so ③ the compiler (LLM②) plans from
    # perception (far → move first; multiple targets → a loop). Both steps are
    # best-effort: if the parser/detector is unavailable, we fall back to a
    # scene-blind compile (backward compatible).
    intent_started = time.perf_counter()
    _emit_live(config, "brain_stage", stage="intent", status="started", query=query)
    intent_parse_error: str | None = None
    if isinstance(intent_override, Mapping) and intent_override:
        # 滚动段复用首段意图：任务语义不变，段间只多了进度文本；重跑解析
        # 既多一次模型调用，也可能把"此前共完成 N 次挖掘"误读成目标斗数。
        intent = dict(intent_override)
        episode.intent(ok=True, intent=intent, duration_s=0.0, reused=True)
        logger.info("[fast] intent reused from previous segment")
    else:
        try:
            intent = parse_task(
                query,
                api_base=spec.api_base,
                api_key=spec.api_key,
                model_name=spec.model_name,
                temperature=spec.temperature,
                timeout_s=config.intent_timeout_s,
            )
        except Exception as exc:  # noqa: BLE001 - parser is best-effort
            logger.warning("[fast] task parse failed (scene-blind compile): %s", exc)
            intent_parse_error = f"{type(exc).__name__}: {exc}"
            episode.intent(
                ok=False,
                error=intent_parse_error,
                duration_s=time.perf_counter() - intent_started,
            )
            intent = {"targets": []}
        else:
            episode.intent(
                ok=True,
                intent=intent,
                duration_s=time.perf_counter() - intent_started,
            )
    if intent_parse_error:
        _emit_live(
            config,
            "brain_stage",
            stage="intent",
            status="fallback",
            note="意图模型调用失败，已按任务原文与确定性规则降级继续",
        )
    else:
        _emit_live(config, "brain_stage", stage="intent", status="done")
    _emit_live(config, "brain_stage", stage="perceive", status="started")
    scene = _perceive_scene(
        session, intent.get("targets") or [], intent.get("references") or [], intent.get("grounding") or {}
    )
    _emit_live(config, "brain_stage", stage="perceive", status="done")
    # 任务类标签（泛化）：意图给 task_class 就信意图（自定标签，新任务类不经
    # 改码进入形态判定）；旧解析/解析失败回落不设标签，下游按旧行为兜底。
    task_class = str(intent.get("task_class") or "").strip().lower()
    intent_details = intent.get("details")

    plan_kwargs = {
        "skills_md": skills_md,
        "action_index": action_index,
        # 意图自由参数（P1）：新任务类的特有语义经【意图要点】块进编译提示，
        # 不经改码流转。
        **({"intent_details": intent_details} if isinstance(intent_details, Mapping) and intent_details else {}),
        # The index, not just its keys: parse_sequence reads each op's ToolMeta off it,
        # and a bare set of names silently no-ops the binding/freshness/state checks.
        "allowed_ops": action_index,
        "special_ops": special_ops,
        "api_base": spec.api_base,
        "api_key": spec.api_key,
        "model_name": spec.model_name,
        "temperature": spec.temperature,
        "api_capabilities": sorted(session.api.capabilities),
        "action_sigs": action_sigs,
        "scene": scene,
        # The task's own spatial qualifiers. parse_sequence rejects a step that could carry
        # one and drops it, so "the apple in the drawer" cannot compile into a call that
        # would grasp whichever apple the detector happens to rank first.
        "grounding": intent.get("grounding") or {},
        # 用户声明的卸料方向（"倒到左边"）——结构化进两层规划提示，并在编译循环里
        # 做确定性校验：方向错只会花一次编译重试，不会花一次物理挖掘。
        "destination_side": intent.get("destination_side"),
        "destination_distance_m": intent.get("destination_distance_m"),
        # What the look found in the way of what (shut container, crate stacked on top), so a
        # plan that reaches through it is rejected with the barrier named instead of running.
        "blocked_access": _blocked_access(scene, intent.get("grounding") or {}),
        # GUI-only: makes the compile/re-plan LLM call abandonable. None → unchanged
        # synchronous behaviour for CLI / tests. Kept in plan_kwargs so the initial
        # plan AND every re-plan are cancellable, not just the first one.
        "cancel_token": cancel_token,
    }

    world = WorldState.snapshot(session)
    episode.world(world.describe())
    # 跨任务残留提醒：上一条任务的"尸体"（斗里有料 / 底盘不在原点）会直接改写
    # 这条任务的分支判定（实测：离堆 2.3 m 的残留位置迫使 Case-3 先后退，且倒车
    # 犁了满满一斗）。不做自动复位——连续作业语义由用户决定——但必须显式可见。
    _leftover = world.tokens & {"payload.held"}
    _pose0 = world.extra.get("base_pose")
    if isinstance(_pose0, Mapping) and math.hypot(float(_pose0.get("x_m", 0.0)), float(_pose0.get("y_m", 0.0))) > 1.0:
        _leftover = _leftover | {"base_not_at_origin"}
    if _leftover:
        logger.warning(
            "[fast] 起始状态带上一条任务残留 %s（base=%s）——如需干净场景请重启桥接",
            sorted(_leftover),
            _pose0,
        )
    # 底盘单条限幅进编译循环：超限的移动命令在规划期拆条，而不是被 SafetyRail
    # 物理拒绝（护栏拒绝是 recovery_managed，不会触发重规划，整条序列直接失败）。
    plan_kwargs["base_step_limits"] = world.base_step_limits
    # 用户方向的**世界系锚点**：按任务开始时的底盘位姿把"左 10 米"换算成一个固定
    # 世界坐标点，整个任务（含所有重规划）都以它为目标——机器之后怎么转、怎么挪，
    # "左"都不再跟着参考系漂移（实测漂过 ~85°）。base_pose 则每次规划取当前值，
    # 供锚点校验在编译期重放移动链。
    plan_kwargs["base_pose"] = world.extra.get("base_pose")
    # 挖点（地形真值，基座系）+ 挖掘包络进规划器：让"零移动 / 先挖后运 / 先就位
    # 再挖"的三分支决策在规划期就算出来（挖点卸点是否可达是几何事实，不该靠
    # 模型现场推导——实测它推出了"先开过去再挖"这种顺序错误）。
    plan_kwargs["terrain_piles"] = world.extra.get("terrain")
    reach_keys = ("reach_min_m", "reach_max_m", "dig_min_drag_radius_m", "cut_length_m")
    if all(isinstance(world.extra.get(k), (int, float)) for k in reach_keys):
        # z bounds ride along when stated: the compile-time point check uses
        # them to reject dig/dump heights the machine cannot work at.
        dig_reach = [float(world.extra[k]) for k in reach_keys]
        for z_key in ("reach_z_min_m", "reach_z_max_m"):
            value = world.extra.get(z_key)
            dig_reach.append(float(value) if isinstance(value, (int, float)) else None)
        plan_kwargs["dig_reach"] = dig_reach
    anchor = destination_world_anchor(
        intent.get("destination_side"),
        intent.get("destination_distance_m"),
        plan_kwargs["base_pose"],
        intent.get("destination_bearing_rad"),
    )
    if anchor is not None:
        plan_kwargs["destination_world"] = [anchor[0], anchor[1]]
        logger.info(
            "[fast] destination anchor (world): (%.2f, %.2f) from %s %.1f m",
            anchor[0],
            anchor[1],
            intent.get("destination_side"),
            float(intent.get("destination_distance_m") or 0.0),
        )
    # 任务形态：优先信意图的 task_class（move=纯移动；其余自定标签=作业）。
    # 旧解析没给标签时按正则回落（旧行为保兼容）。移动任务锚点是机器自身
    # 终点——渲染"转向+前进"移动算例并按终点校验；作业任务走挖点/卸点/站位
    # 三分支算例。两种形态共用同一条腿原语（_leg_recipe）与锚点校验。
    if task_class == "move" or (
        not task_class
        and re.search(r"移动|前进|后退|开到|行驶|走到|驶到|走 ", query)
        and not re.search(r"挖|铲|倒|卸|装", query)
    ):
        plan_kwargs["destination_kind"] = "move"
    # ---- 分批触发（依赖断点，编译前确定性估算）------------------------------
    # 估计步数 = 固定步(4) + Σ腿(转向拆条 + 前进拆条 + 就位重读 1)。腿的 θ/d
    # 已由算例算出，这里只是数一数。超过阈值 ⇒ 分批模式：每批只规划到下一个
    # 里程碑（run_fast_task 的批循环负责续批）——25 步级长计划的 LLM 截断
    # 从源头消失。分支 1/2（零移动/单腿）天然在阈值下，不受影响。
    # ---- 场景理解智能体（可配置）：统一场景表示（几何）→ 语义摘要 ----------
    # scan_workface 产出任务无关的统一场景表示（高度网格 ASCII+统计+包络）；
    # 开启 scene_understanding 时由 LLM 补语义层（summary/regions）。失败优雅
    # 降级：场景只进智能体工作单，取景失败照常跑规则选点。
    scene_rep: dict[str, Any] | None = None
    # 滚动段必须重扫：候选菜单读的是 scan 缓存的网格，空间决策的"新鲜现场"
    # 也来自这里。scene_agent 只管语义摘要（LLM），不能反过来决定要不要取景。
    want_scene = bool(getattr(config, "scene_agent", False)) or bool(segment_mode)
    if want_scene and "sensing.face" in caps and hasattr(session.api, "scan_workface"):
        _emit_live(config, "brain_stage", stage="scene", status="started")
        try:
            _bp_sc = world.extra.get("base_pose")
            scene_rep = session.api.scan_workface(
                center_x_m=_bp_sc.get("x_m") if isinstance(_bp_sc, Mapping) else None,
                center_y_m=_bp_sc.get("y_m") if isinstance(_bp_sc, Mapping) else None,
            )
            spec_sc = config.model_spec
            # 场景 LLM 按需跳过：空间决策开启且现场已有料堆事实时，几何表示
            # 已足够（空间智能体自带采样），省去一次大模型调用（实测 ~56 s）
            scene_llm_needed = bool(getattr(config, "scene_agent", False)) and _scene_llm_needed(
                has_terrain=bool(world.extra.get("terrain")),
                spatial_agent=bool(getattr(config, "spatial_agent", False)),
            )
            if scene_llm_needed and hasattr(session.api, "scene_understanding") and spec_sc is not None:
                scene_rep = session.api.scene_understanding(
                    query=query,
                    scene=scene_rep,
                    api_base=spec_sc.api_base,
                    api_key=spec_sc.api_key or "",
                    model_name=spec_sc.model_name,
                )
            episode.emit(
                {
                    "type": "scene_understanding",
                    "ok": bool(scene_rep.get("ok", True)),
                    "regions": len(scene_rep.get("regions") or []),
                    "summarized": bool(scene_rep.get("summary")),
                    "llm_skipped": not scene_llm_needed,
                    # 分析记录全量落盘（回放审计用）：摘要原文 + 区域表
                    "summary": scene_rep.get("summary"),
                    "region_list": scene_rep.get("regions") or [],
                    # 地表统计（z_max/z_mean）：done 判定的量化依据，随事件落盘
                    # 才能在回放里核对"这一斗为什么算清完了"
                    "surface_stats": (scene_rep or {}).get("surface_stats"),
                }
            )
        except Exception as exc:  # noqa: BLE001 - 场景智能体失败不阻断任务
            logger.warning("[fast] scene agent failed, continuing without scene rep: %s", exc)
            scene_rep = None
        _emit_live(
            config,
            "brain_stage",
            stage="scene",
            status="done",
            summarized=bool(isinstance(scene_rep, Mapping) and scene_rep.get("summary")),
        )

    # ---- 空间决策智能体（可配置）：挖点/卸点/站位成套方案 ------------------
    # 开启后规划器从【空间方案】表照抄坐标（智能体已经过采样+验证循环）；
    # 关闭 = 现行为（get_terrain 单点，规则选点）。
    spatial_plan = None
    spatial_failure_note: str | None = None
    dig_cand: dict[str, Any] = {}
    # 本段实测地表统计（滚动循环据此累计 "相对初始下降了多少"，给 done 判定
    # 一个完成度依据——否则智能体会为几厘米薄层无限刮地）。
    scene_stats = (scene_rep or {}).get("surface_stats") if isinstance(scene_rep, Mapping) else None
    # 本段空间决策是否失败降级（模型调用异常 / 轮次用尽仍无合法方案）。
    # 滚动循环据此累计连续失败预算；未开启或非作业任务保持 False。
    spatial_failed = False
    _work_task = _is_work_task(task_class, query)
    logger.info(
        "[fast] spatial agent check: enabled=%s face_cap=%s has_api=%s work_task=%s task_class=%s",
        getattr(config, "spatial_agent", False),
        "sensing.face" in caps,
        hasattr(session.api, "spatial_decision"),
        _work_task,
        task_class or "-",
    )
    if (
        getattr(config, "spatial_agent", False)
        and "sensing.face" in caps
        and hasattr(session.api, "spatial_decision")
        and _work_task
    ):
        spec_sa = config.model_spec
        if spec_sa is not None:
            spatial_started = time.perf_counter()
            # 每段点数上限只在滚动分段模式生效：legacy 单次规划要覆盖全程，
            # 不能被"每段 4 点"截断。
            seg_max_points = max(1, int(getattr(config, "max_points_per_segment", 4) or 4)) if segment_mode else None
            near_xy: tuple[float, float] | None = None
            if isinstance(segment_context, Mapping):
                raw_near = segment_context.get("near_xy")
                if isinstance(raw_near, (list, tuple)) and len(raw_near) == 2:
                    try:
                        near_xy = (float(raw_near[0]), float(raw_near[1]))
                    except (TypeError, ValueError):
                        near_xy = None
            # 清堆类任务：候选只留"高出当地地面至少一层料"的点——否则料堆快平
            # 时会把地面/散落薄土当料，刮到料堆外（实弹：y=-2.5、z=0.11 也去挖）。
            clear_task = _is_clear_task(query, intent)
            ground_ref: float | None = None
            if isinstance(scene_stats, Mapping) and scene_stats.get("ground_ref_m") is not None:
                try:
                    ground_ref = float(scene_stats["ground_ref_m"])
                except (TypeError, ValueError):
                    ground_ref = None
            min_height: float | None = None
            if clear_task:
                try:
                    min_height = float(getattr(getattr(session.api, "env", None).cfg, "bite_m", 0.25) or 0.25)
                except (AttributeError, TypeError, ValueError):
                    min_height = 0.25

            # ② 确定性预筛候选菜单：满足全部标定约束的挖点（按料厚降序、
            # 彼此错开）——智能体从合法菜单中选择，减少盲提-被拒轮次。
            # 只算一次并放在 ask_spatial 外面：空间智能体 LLM 调用瞬断时，
            # 这份菜单仍能作为降级规划提示，不会连带丢失。
            if hasattr(session.api, "candidate_dig_points"):
                try:
                    cand_kwargs: dict[str, Any] = {"max_n": 8}
                    if near_xy is not None:
                        cand_kwargs["near_xy"] = near_xy
                    if ground_ref is not None:
                        cand_kwargs["ground_ref_m"] = ground_ref
                    if min_height is not None:
                        cand_kwargs["min_height_m"] = min_height
                    try:
                        dig_cand = session.api.candidate_dig_points(**cand_kwargs)
                    except TypeError:  # 别的机型的旧签名：退回只按机器约束筛
                        dig_cand = session.api.candidate_dig_points(max_n=8)
                except Exception as exc:  # noqa: BLE001 - 候选失败不阻断
                    logger.warning("[fast] dig candidates failed: %s", exc)

            def ask_spatial(
                done_feedback: str | None = None,
            ) -> tuple[dict[str, Any], dict[str, Any]]:
                """一次空间决策调用（工作单在此统一组装；重判走同一入口）。"""
                # 机器标定事实随工作单下发（数据，不进提示词正文）：扇区与
                # z_floor 表让智能体第一轮就在约束内布线，而不是靠 verify
                # 逐轮撞墙（实测 8 轮都不够盲找一条 3 m 沟线）。
                envelope = _machine_envelope(session.api)
                sa_scene = _scene_compact(scene_rep)
                dig_sector = _dig_sector_from_intent(intent)
                work_order: dict[str, Any] = {
                    "intent": intent,
                    "envelope": envelope,
                    **({"scene": sa_scene} if sa_scene else {}),
                    **({"dig_sector_deg": list(dig_sector)} if dig_sector else {}),
                    **({"candidates": dig_cand.get("candidates")} if dig_cand.get("candidates") else {}),
                    **(
                        {
                            "clear_material": True,
                            "ground_ref_m": ground_ref,
                            "min_material_height_m": min_height,
                        }
                        if clear_task
                        else {}
                    ),
                }
                if seg_max_points is not None:
                    work_order["max_points_per_segment"] = seg_max_points
                if isinstance(segment_context, Mapping) and isinstance(segment_context.get("goal_progress"), Mapping):
                    work_order["progress"] = dict(segment_context["goal_progress"])
                if done_feedback:
                    work_order["done_feedback"] = done_feedback
                call_kwargs: dict[str, Any] = {
                    "query": query,
                    "work_order": work_order,
                    "api_base": spec_sa.api_base,
                    "api_key": spec_sa.api_key or "",
                    "model_name": spec_sa.model_name,
                    "envelope": envelope or None,
                }
                if seg_max_points is not None:
                    try:
                        return (
                            session.api.spatial_decision(**call_kwargs, max_points=seg_max_points),
                            dig_cand,
                        )
                    except TypeError:  # 别的机型的旧签名
                        pass
                return session.api.spatial_decision(**call_kwargs), dig_cand

            try:
                _emit_live(config, "brain_stage", stage="spatial", status="started")
                spatial_plan, dig_cand = ask_spatial()
                _emit_live(
                    config,
                    "brain_stage",
                    stage="spatial",
                    status="done",
                    done=bool(spatial_plan.get("done")),
                    rounds=spatial_plan.get("rounds"),
                )
                done_verified: bool | None = None
                done_unverified_reason: str | None = None
                if spatial_plan.get("done"):
                    done_verified, mismatch = _verify_done_evidence(spatial_plan.get("evidence"), scene_rep)
                    if done_verified is False:
                        # done 的依据与实测统计对不上 → 退回重判一次（同一入口，
                        # 工作单带 done_feedback；只多一次模型调用，不无限重试）
                        logger.warning("[fast] done evidence rejected, re-judging: %s", mismatch)
                        episode.emit(
                            {
                                "type": "goal_done_rejected",
                                "mismatch": mismatch,
                                "evidence": spatial_plan.get("evidence"),
                            }
                        )
                        spatial_plan, dig_cand = ask_spatial(done_feedback=mismatch)
                        if spatial_plan.get("done"):
                            done_verified, mismatch = _verify_done_evidence(spatial_plan.get("evidence"), scene_rep)
                            if done_verified is False:
                                # 第二次仍不符：不假装核过——如实标记 unverified 后
                                # 结束（避免无限重判），回放可追责
                                done_unverified_reason = mismatch
                                done_verified = None
                                logger.warning("[fast] done evidence still mismatched: %s", mismatch)
                                episode.emit(
                                    {
                                        "type": "goal_done_unverified",
                                        "mismatch": mismatch,
                                        "evidence": spatial_plan.get("evidence"),
                                    }
                                )
                        else:
                            # 重判后改为给出下一段方案：本段不再有 done 结论
                            done_verified = None
                else:
                    done_verified = None
                snapped = _snap_spatial_points_to_candidates(spatial_plan, dig_cand.get("candidates"))
                if snapped:
                    logger.info(
                        "[fast] snapped %d spatial dig point(s) onto the measured candidate menu",
                        snapped,
                    )
                episode.emit(
                    {
                        "type": "spatial_decision",
                        "ok": bool(spatial_plan.get("ok")),
                        "rounds": spatial_plan.get("rounds"),
                        "duration_s": time.perf_counter() - spatial_started,
                        # 分析记录全量落盘（回放审计用）：方案表 + 完整轮次轨迹
                        # （含每轮 verify 的返回结果——"为什么拒"要能回放）
                        "plan": spatial_plan.get("plan"),
                        "trace": spatial_plan.get("trace"),
                        "reason": spatial_plan.get("reason"),
                        "done": bool(spatial_plan.get("done")),
                        "done_verified": done_verified,
                        "evidence": spatial_plan.get("evidence"),
                        # 分析记录：候选菜单原文随方案表落盘——"菜单给了什么、
                        # 模型选了什么、选序是否按料厚"可精确回放
                        "candidates": dig_cand.get("candidates"),
                        **({"max_points_per_segment": seg_max_points} if seg_max_points else {}),
                        **(
                            {"progress": dict(segment_context["goal_progress"])}
                            if isinstance(segment_context, Mapping)
                            and isinstance(segment_context.get("goal_progress"), Mapping)
                            else {}
                        ),
                    }
                )
                # 轮次轨迹同时落日志（出方案/被拒的实时可见性；全量在 episode）
                for ev in (spatial_plan.get("trace") or [])[-6:]:
                    logger.info(
                        "[fast] spatial r%s: %s",
                        ev.get("round"),
                        json.dumps(
                            {k: v for k, v in ev.items() if k not in ("result",)},
                            ensure_ascii=False,
                            default=str,
                        )[:300],
                    )
                if spatial_plan.get("blocked"):
                    # 目标未达成、当前站位/约束下做不了（需挪机/放宽扇区）：
                    # 这是"没做完"，不是"已完成"。若 blocked 带了 relocate，
                    # 先执行这次整机移动（只移动、不挖——旧坐标已失效），
                    # 下一段重扫后再决策；挪机失败才如实停。
                    blocked_reason = str(spatial_plan.get("reason") or "")
                    raw_relocate = spatial_plan.get("relocate")
                    relocate = dict(raw_relocate) if isinstance(raw_relocate, Mapping) else None
                    target = spatial_plan.get("target")
                    if isinstance(target, Mapping):
                        # 目标点已知 → 代码算最小转角/径向修正，覆盖模型自由估
                        relocate = _normalize_relocate(
                            relocate or {"dyaw_rad": 0.0, "dx_m": 0.0},
                            target,
                            session.api,
                        )
                    if (
                        relocate is not None
                        and abs(relocate.get("dyaw_rad", 0.0)) <= 1e-3
                        and abs(relocate.get("dx_m", 0.0)) <= 1e-3
                    ):
                        relocate = None
                    allow_relocate = True
                    if isinstance(segment_context, Mapping):
                        allow_relocate = bool(segment_context.get("allow_relocate", True))
                    relocate_denied = relocate is not None and not allow_relocate
                    relocated = False
                    relocate_error: str | None = None
                    if relocate is not None and allow_relocate:
                        relocated, relocate_error = _execute_relocate(session, config, relocate)
                        if relocated:
                            logger.info("[fast] blocked → relocated %s", relocate)
                        else:
                            logger.warning("[fast] relocate failed: %s", relocate_error)
                    elif relocate_denied:
                        logger.warning("[fast] relocate skipped: rolling budget exhausted")
                    logger.warning("[fast] spatial decision: blocked — %s", blocked_reason)
                    episode.emit(
                        {
                            "type": "spatial_blocked",
                            "reason": blocked_reason,
                            "rounds": spatial_plan.get("rounds"),
                            "target": dict(target) if isinstance(target, Mapping) else None,
                            "relocate": relocate,
                            "relocated": relocated,
                            "relocate_denied": relocate_denied,
                            "relocate_error": relocate_error,
                        }
                    )
                    episode.outcome(
                        ok=bool(relocated),
                        blocked=True,
                        relocated=relocated,
                        relocate_denied=relocate_denied,
                        reason=blocked_reason,
                        relocate_error=relocate_error,
                        duration_s=time.perf_counter() - spatial_started,
                    )
                    return {
                        "ok": bool(relocated),
                        "blocked": True,
                        "relocated": relocated,
                        "relocate": relocate,
                        "relocate_denied": relocate_denied,
                        "relocate_error": relocate_error,
                        "reason": blocked_reason,
                        "intent": dict(intent),
                        "steps_done": 1 if relocated else 0,
                        "query": query,
                        "episode_path": str(getattr(episode, "path", "") or ""),
                    }
                if spatial_plan.get("done"):
                    # 空间决策判定目标已达成（done 附结构化依据）→ 如实结束：
                    # 无剩余工作，方案表为空不是回落信号
                    done_reason = str(spatial_plan.get("reason") or "")
                    done_evidence = (
                        dict(spatial_plan.get("evidence"))
                        if isinstance(spatial_plan.get("evidence"), Mapping)
                        else None
                    )
                    logger.info(
                        "[fast] spatial decision: goal done (verified=%s) — %s",
                        done_verified,
                        done_reason,
                    )
                    episode.emit(
                        {
                            "type": "goal_done",
                            "reason": done_reason,
                            "evidence": done_evidence,
                            "verified": done_verified,
                            "rounds": spatial_plan.get("rounds"),
                        }
                    )
                    episode.outcome(
                        ok=True,
                        goal_done=True,
                        done_reason=done_reason,
                        done_verified=done_verified,
                        done_unverified_reason=done_unverified_reason,
                        duration_s=time.perf_counter() - spatial_started,
                    )
                    return {
                        "ok": True,
                        "goal_done": True,
                        "done_reason": done_reason,
                        "done_verified": done_verified,
                        "done_evidence": done_evidence,
                        "scene_stats": dict(scene_stats) if isinstance(scene_stats, Mapping) else None,
                        "intent": dict(intent),
                        "steps_done": 0,
                        "query": query,
                        "episode_path": str(getattr(episode, "path", "") or ""),
                    }
                if spatial_plan.get("ok"):
                    plan_kwargs["spatial_plan"] = spatial_plan.get("plan")
                else:
                    spatial_failed = True
                    spatial_failure_note = str(
                        spatial_plan.get("reason") or "无方案"
                    )
                    logger.warning("[fast] spatial agent returned no plan: %s", spatial_failure_note)
            except Exception as exc:  # noqa: BLE001 - 智能体失败回落规则选点
                spatial_failed = True
                spatial_failure_note = f"{type(exc).__name__}: {exc}"
                logger.warning("[fast] spatial agent failed, falling back to rules: %s", exc)
                _emit_live(
                    config,
                    "brain_stage",
                    stage="spatial",
                    status="failed",
                    error=f"{type(exc).__name__}: {exc}",
                )

    # 空间智能体失败/无方案时，把确定性候选菜单附到世界块里，供编译器
    # 直接照抄合法挖点（否则会绑定 terrain.piles[0] 料堆中心，IK 下半径
    # 4.71 m 落在 4.80 m 拖切禁区，每次执行都被拒并反复重规划）。
    world_block = world.as_prompt_block()
    if spatial_plan is None or (
        isinstance(spatial_plan, Mapping) and not spatial_plan.get("ok")
    ):
        cand_block = _format_fallback_dig_candidates(dig_cand.get("candidates"))
        if cand_block:
            world_block = str(world_block) + cand_block
            _emit_live(
                config,
                "brain_stage",
                stage="spatial",
                status="fallback",
                note="空间智能体暂不可用，编译器改用确定性候选挖点继续",
            )
    estimate_dig_point: tuple[float, float, float] | None = None
    if isinstance(spatial_plan, Mapping):
        _sp = spatial_plan.get("plan") if isinstance(spatial_plan.get("plan"), Mapping) else spatial_plan
        _digs = _sp.get("dig_points") if isinstance(_sp, Mapping) else None
        if isinstance(_digs, list) and _digs and isinstance(_digs[0], Mapping):
            try:
                _p = _digs[0]
                estimate_dig_point = (
                    float(_p["x_m"]),
                    float(_p["y_m"]),
                    float(_p.get("z_m", 1.9)),
                )
            except (KeyError, TypeError, ValueError):
                estimate_dig_point = None
    if estimate_dig_point is None and dig_cand.get("candidates"):
        try:
            _c = dig_cand["candidates"][0]
            estimate_dig_point = (
                float(_c["x_m"]),
                float(_c["y_m"]),
                float(_c.get("z_m", 1.9)),
            )
        except (KeyError, TypeError, ValueError):
            estimate_dig_point = None
    estimated_steps = _estimate_plan_steps(
        plan_kwargs.get("base_pose"),
        plan_kwargs.get("destination_world"),
        plan_kwargs.get("terrain_piles"),
        plan_kwargs.get("base_step_limits"),
        plan_kwargs.get("dig_reach"),
        move_target=plan_kwargs.get("destination_kind") == "move",
        dig_point=estimate_dig_point,
    )
    plan_kwargs["batched"] = estimated_steps > 12
    if plan_kwargs["batched"]:
        plan_kwargs["batch_hint"] = _batch_hint_for(task_class)
        logger.info("[fast] batched planning: estimated %d steps > threshold", estimated_steps)
    plan_started = time.perf_counter()
    _emit_live(config, "brain_stage", stage="plan", status="started")
    try:
        planned = plan_task(
            query,
            world_block=world_block,
            world_tokens=sorted(world.tokens) or None,
            **plan_kwargs,
        )
    except RuntimeError as exc:
        fallback_raw = _deterministic_fallback_plan(
            plan_kwargs.get("spatial_plan"),
            action_index,
            intent,
            destination_world=plan_kwargs.get("destination_world"),
            base_pose=plan_kwargs.get("base_pose"),
            base_step_limits=plan_kwargs.get("base_step_limits"),
            dig_reach=plan_kwargs.get("dig_reach"),
        )
        if fallback_raw is None:
            logger.error("[fast] planning failed: %s", exc)
            _emit_live(
                config,
                "brain_stage",
                stage="plan",
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            episode.plan_attempt(
                trigger="initial",
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                duration_s=time.perf_counter() - plan_started,
            )
            episode.outcome(ok=False, error=f"compile_failed: {exc}")
            return {
                "ok": False,
                "reason": f"compile_failed: {exc}",
                "query": query,
                "digs_done": 0,
                "spatial_failed": spatial_failed,
                "intent": dict(intent) if isinstance(intent, Mapping) else intent,
            }
        logger.warning(
            "[fast] planning model failed (%s) — deterministic fallback from spatial plan: %s",
            exc,
            fallback_raw,
        )
        planned = PlanResult(
            sequence=fallback_raw,
            tier="fallback",
            skills=(),
            reason=f"llm_planner_failed: {exc}",
        )

    raw = planned.sequence
    try:
        steps = parse_sequence(
            raw, allowed_ops=action_index, special_ops=special_ops, blocked_access=plan_kwargs["blocked_access"]
        )
    except Exception as exc:
        _emit_live(
            config,
            "brain_stage",
            stage="plan",
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        episode.plan_attempt(
            trigger="initial",
            tier=planned.tier,
            skills=planned.skills,
            reason=planned.reason,
            raw=raw,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            duration_s=time.perf_counter() - plan_started,
        )
        raise
    steps = _ensure_home_tail(steps, _is_work_task(task_class, query))
    if getattr(config, "policy_only", False):
        steps = _ensure_home_head(steps)
    segment_scoop_limit = (
        max(1, int(getattr(config, "max_points_per_segment", 4) or 4))
        if segment_mode
        else None
    )
    if segment_scoop_limit is not None:
        limited = _limit_segment_scoops(steps, segment_scoop_limit)
        if len(limited) != len(steps):
            logger.info(
                "[fast] segment scoop cap=%d trimmed plan %d → %d steps",
                segment_scoop_limit,
                len(steps),
                len(limited),
            )
            steps = limited
    episode.plan_attempt(
        trigger="initial",
        tier=planned.tier,
        skills=planned.skills,
        reason=planned.reason,
        raw=raw,
        validated_steps=[step.op if isinstance(step, ActionStep) else f"loop:{step.detect_op}" for step in steps],
        duration_s=time.perf_counter() - plan_started,
    )
    logger.info("[fast] %s-tier plan → %d steps for task=%r", planned.tier, len(steps), query)
    _emit_live(
        config,
        "brain_stage",
        stage="plan",
        status="fallback" if planned.tier == "fallback" else "done",
        tier=planned.tier,
        steps=len(steps),
        note=(
            "规划模型不可用，已按空间方案直接生成动作序列"
            if planned.tier == "fallback"
            else None
        ),
    )
    # 批间安全缝：首批计划若以持料操作收尾（越过里程碑多规划了），裁掉尾部，
    # 让批以空斗/复位/移动收尾——带料跨批重规划是最容易出错的缝。
    if plan_kwargs.get("batched"):
        seam = _find_batch_cut(steps, action_index=action_index)
        if seam < len(steps):
            episode.emit({"type": "batch_seam", "batch": 1, "kept": seam, "dropped": len(steps) - seam})
            logger.info(
                "[fast] batch seam: trimmed %d trailing step(s) off batch 1 (unsafe tail)",
                len(steps) - seam,
            )
            steps = steps[:seam]
    failure_history: list[dict[str, Any]] = []

    def replan(
        measured: WorldState,
        why: str,
        failure: dict[str, Any] | None = None,
    ) -> list | None:
        """Re-plan the remainder from what the world actually is, both tiers again.

        The interruption reason goes into the task text so the planner works around
        what went wrong instead of re-deriving the sequence that just stopped fitting.

        The SCENE is re-perceived here, not reused. ``check_reachable`` answers "from where
        the body is standing NOW", and the commonest trigger for a re-plan is that the body
        moved — so reusing the pre-run annotations would hand the planner reachability
        computed at a base pose that no longer exists, exactly when it has changed. The same
        goes for ``blocked_access``: whether something is still in the way is a fact about
        the present. One extra detection pass is the price; a plan built on a stale scene is
        the alternative.
        """
        fresh_kwargs = dict(plan_kwargs)
        # 锚点是任务级常量（任务起点的世界坐标）；base_pose / terrain_piles 必须是
        # **此刻**的读数——锚点校验要用位姿重放移动链，地形是基座系坐标随移动失效。
        fresh_kwargs["base_pose"] = measured.extra.get("base_pose")
        fresh_kwargs["terrain_piles"] = measured.extra.get("terrain")
        # 结构化失败反馈（op/error_code/error/params）——比 query 里的自由文本
        # 更可被规划器利用；None（drift）时缺省。
        if failure:
            failure_history.append(failure)
            fresh_kwargs["failure_feedback"] = failure
        # 诊断规则前置：常见失败由错误文本 + 标定数据直接分类（免一次模型
        # 调用，≈52 s）；规则无法判定的才交执行监督智能体
        rule_diag = None
        if failure and hasattr(session.api, "z_floor_at"):
            try:
                rule_diag = _rule_diagnosis(failure, session.api)
            except Exception:  # noqa: BLE001 - 规则失败回落 LLM 诊断
                rule_diag = None
        if rule_diag is not None:
            failure = {**failure, "diagnosis": {**rule_diag, "source": "rule"}}
            fresh_kwargs["failure_feedback"] = failure
            episode.emit(
                {
                    "type": "diagnosis",
                    "op": failure.get("op"),
                    "source": "rule",
                    "attribution": rule_diag.get("attribution"),
                    "recovery": rule_diag.get("recovery"),
                }
            )
        # 执行监督智能体（可配置，规则未覆盖时）：失败先归因，归因随失败反馈进重规划提示词
        elif failure and getattr(config, "supervisor_agent", False) and hasattr(session.api, "diagnose_failure"):
            spec_sv = config.model_spec
            if spec_sv is not None:
                try:
                    diag = session.api.diagnose_failure(
                        failure=failure,
                        history=list(failure_history[:-1]),
                        scene=_scene_compact(scene_rep),
                        task={"query": query, "task_class": task_class, "details": intent_details},
                        api_base=spec_sv.api_base,
                        api_key=spec_sv.api_key or "",
                        model_name=spec_sv.model_name,
                    )
                    if diag.get("ok"):
                        failure = {
                            **failure,
                            "diagnosis": {
                                "attribution": diag.get("attribution"),
                                "recovery": diag.get("recovery"),
                            },
                        }
                        fresh_kwargs["failure_feedback"] = failure
                        episode.emit(
                            {
                                "type": "diagnosis",
                                "op": failure.get("op"),
                                "source": "model",
                                "attribution": diag.get("attribution"),
                                "recovery": diag.get("recovery"),
                            }
                        )
                except Exception as exc:  # noqa: BLE001 - 监督智能体失败不阻断重规划
                    logger.warning("[fast] supervisor agent failed: %s", exc)
        # drift 重规划（无业务失败；分批续编不算）也过监督智能体：漂移原因当
        # 输入，归因与建议附进重规划提示——drift 分支不再只靠 why 自由文本。
        if (
            failure is None
            and why
            and not why.startswith("分批续编")
            and getattr(config, "supervisor_agent", False)
            and hasattr(session.api, "diagnose_failure")
        ):
            spec_dv = config.model_spec
            if spec_dv is not None:
                try:
                    drift_diag = session.api.diagnose_failure(
                        failure={"op": "drift", "error": why},
                        history=list(failure_history),
                        scene=_scene_compact(scene_rep),
                        task={"query": query, "task_class": task_class, "details": intent_details},
                        api_base=spec_dv.api_base,
                        api_key=spec_dv.api_key or "",
                        model_name=spec_dv.model_name,
                    )
                    if drift_diag.get("ok"):
                        fresh_kwargs["failure_feedback"] = {
                            "op": "drift",
                            "error": why,
                            "diagnosis": {
                                "attribution": drift_diag.get("attribution"),
                                "recovery": drift_diag.get("recovery"),
                            },
                        }
                        episode.emit(
                            {
                                "type": "diagnosis",
                                "op": "drift",
                                "attribution": drift_diag.get("attribution"),
                                "recovery": drift_diag.get("recovery"),
                            }
                        )
                except Exception as exc:  # noqa: BLE001 - 监督智能体失败不阻断重规划
                    logger.warning("[fast] supervisor agent (drift) failed: %s", exc)
        # 坐标类操作失败（贴车/深坑/未载料…）→ 空间决策智能体带失败反馈重新选点。
        # 泛化判据：诊断驱动（挪机/换方案 + 坐标参数），无诊断回落旧 op 名单——
        # 不再维护"哪些 op 值得重选点"的名单。
        if (
            failure
            and getattr(config, "spatial_agent", False)
            and hasattr(session.api, "spatial_decision")
            and _should_redelegate_spatial(failure)
        ):
            spec_sa = config.model_spec
            if spec_sa is not None:
                try:
                    re_scene = None
                    if getattr(config, "scene_agent", False) and hasattr(session.api, "scan_workface"):
                        try:
                            _bp2 = measured.extra.get("base_pose")
                            re_scene = _scene_compact(
                                session.api.scan_workface(
                                    center_x_m=_bp2.get("x_m") if isinstance(_bp2, Mapping) else None,
                                    center_y_m=_bp2.get("y_m") if isinstance(_bp2, Mapping) else None,
                                )
                            )
                        except Exception as exc:  # noqa: BLE001 - 重取景失败不阻断
                            logger.warning("[fast] re-scan workface failed: %s", exc)
                    dig_cand2: dict[str, Any] = {}
                    if hasattr(session.api, "candidate_dig_points"):
                        try:
                            dig_cand2 = session.api.candidate_dig_points(max_n=8)
                        except Exception as exc:  # noqa: BLE001 - 候选失败不阻断
                            logger.warning("[fast] dig candidates failed: %s", exc)
                    fresh_sa = session.api.spatial_decision(
                        query=query,
                        work_order={
                            "failure": failure,
                            "intent": intent,
                            "envelope": _machine_envelope(session.api),
                            **({"scene": re_scene} if re_scene else {}),
                            **(
                                {"dig_sector_deg": list(_dig_sector_from_intent(intent))}
                                if _dig_sector_from_intent(intent)
                                else {}
                            ),
                            **({"candidates": dig_cand2.get("candidates")} if dig_cand2.get("candidates") else {}),
                        },
                        api_base=spec_sa.api_base,
                        api_key=spec_sa.api_key or "",
                        model_name=spec_sa.model_name,
                        failure=failure,
                        envelope=_machine_envelope(session.api),
                    )
                    if fresh_sa.get("ok"):
                        fresh_kwargs["spatial_plan"] = fresh_sa.get("plan")
                except Exception as exc:  # noqa: BLE001 - 智能体失败不影响重规划
                    logger.warning("[fast] spatial agent re-delegate failed: %s", exc)
        try:
            scene_now = _perceive_scene(
                session,
                intent.get("targets") or [],
                intent.get("references") or [],
                intent.get("grounding") or {},
            )
        except Exception as exc:  # a failed look must not sink the re-plan
            logger.warning("[fast] re-perception failed, re-planning on the pre-run scene: %s", exc)
        else:
            fresh_kwargs["scene"] = scene_now
            fresh_kwargs["blocked_access"] = _blocked_access(scene_now, intent.get("grounding") or {})
        replan_started = time.perf_counter()
        _emit_live(config, "brain_stage", stage="plan", status="started", trigger="replan")
        try:
            again = plan_task(
                f"{query}\n\n（执行中断：{why}。请依据【当前状态】重新规划剩余动作。）",
                world_block=measured.as_prompt_block(),
                world_tokens=sorted(measured.tokens) or None,
                **fresh_kwargs,
            )
        except Exception as exc:
            fallback_raw = _deterministic_fallback_plan(
                fresh_kwargs.get("spatial_plan") or plan_kwargs.get("spatial_plan"),
                action_index,
                intent,
                destination_world=fresh_kwargs.get("destination_world"),
                base_pose=fresh_kwargs.get("base_pose"),
                base_step_limits=fresh_kwargs.get("base_step_limits"),
                dig_reach=fresh_kwargs.get("dig_reach"),
            )
            if fallback_raw is not None:
                try:
                    fresh = parse_sequence(
                        fallback_raw,
                        allowed_ops=action_index,
                        special_ops=special_ops,
                        blocked_access=plan_kwargs["blocked_access"],
                    )
                except Exception:  # noqa: BLE001 - fall through to the normal failure
                    fresh = None
                if fresh is not None:
                    logger.warning(
                        "[fast] replan model failed (%s) — deterministic fallback from spatial plan",
                        exc,
                    )
                    fresh = _ensure_home_tail(fresh, _is_work_task(task_class, query))
                    if segment_scoop_limit is not None:
                        fresh = _limit_segment_scoops(fresh, segment_scoop_limit)
                    _emit_live(
                        config,
                        "brain_stage",
                        stage="plan",
                        status="fallback",
                        trigger="replan",
                        tier="fallback",
                        steps=len(fresh),
                        note="重规划模型不可用，已按空间方案直接生成动作序列",
                    )
                    episode.plan_attempt(
                        trigger="replan",
                        tier="fallback",
                        raw=fallback_raw,
                        validated_steps=[getattr(step, "op", str(step)) for step in fresh],
                        ok=True,
                        duration_s=time.perf_counter() - replan_started,
                    )
                    return fresh
            _emit_live(
                config,
                "brain_stage",
                stage="plan",
                status="failed",
                trigger="replan",
                error=f"{type(exc).__name__}: {exc}",
            )
            episode.plan_attempt(
                trigger="replan",
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                duration_s=time.perf_counter() - replan_started,
            )
            raise
        logger.info("[fast] re-planned at %s-tier → %d steps", again.tier, len(again.sequence))
        _emit_live(
            config,
            "brain_stage",
            stage="plan",
            status="done",
            trigger="replan",
            tier=again.tier,
            steps=len(again.sequence),
        )
        try:
            fresh = parse_sequence(
                again.sequence,
                allowed_ops=action_index,
                special_ops=special_ops,
                blocked_access=plan_kwargs["blocked_access"],
            )
        except Exception as exc:
            episode.plan_attempt(
                trigger="replan",
                tier=again.tier,
                skills=again.skills,
                reason=again.reason,
                raw=again.sequence,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                duration_s=time.perf_counter() - replan_started,
            )
            raise
        episode.plan_attempt(
            trigger="replan",
            tier=again.tier,
            skills=again.skills,
            reason=again.reason,
            raw=again.sequence,
            validated_steps=[step.op if isinstance(step, ActionStep) else f"loop:{step.detect_op}" for step in fresh],
            duration_s=time.perf_counter() - replan_started,
        )
        fresh = _ensure_home_tail(fresh, _is_work_task(task_class, query))
        if segment_scoop_limit is not None:
            limited = _limit_segment_scoops(fresh, segment_scoop_limit)
            if len(limited) != len(fresh):
                logger.info(
                    "[fast] segment scoop cap=%d trimmed replan %d → %d steps",
                    segment_scoop_limit,
                    len(fresh),
                    len(limited),
                )
                fresh = limited
        return fresh

    # The trace run token (JSON filename + frames subdir) derives from conv_id;
    # run_robot_task and the wrapper above always supply one.

    # Build the agent (same rails as agent mode) and run the sequence through its
    # ability_manager so every op passes the rail stack — no LLM in the loop.
    agent = build_robot_agent(session, config)
    # The fast path never calls agent.invoke(), so do its two invoke-time side
    # effects by hand: lazy rail registration, then the BEFORE/AFTER_INVOKE
    # lifecycle that primes + flushes the TraceRail (a no-op when tracing is off).
    _prime_fast_agent(agent)
    from openjiuwen.core.single_agent.rail.base import AgentCallbackEvent

    if config.enable_tracing:
        _fire_invoke_event(
            agent,
            AgentCallbackEvent.BEFORE_INVOKE,
            conversation_id=conv_id,
            query=query,
        )
    executor = build_ability_executor(agent)
    # ---- 分批执行（依赖断点：长任务切成"每批到下一个里程碑"的短计划）--------
    # batched=True 由编译前的步数估计触发（estimated_steps > 阈值）。批循环：
    # 执行一批 → 成功且未终止 → 重拍世界快照、用 replan 闭包续编剩余任务 →
    # 再执行。批预算独立计数（结构性续批不是出错救火）；续编返回空序列 =
    # 无剩余工作，任务完成。批间状态由 ExecutionMemory（session 级）承载。
    max_batches = 4
    batched = bool(plan_kwargs.get("batched"))
    batches = 1
    batch_reason = "initial"
    while True:
        _emit_live(
            config,
            "brain_stage",
            stage="execute",
            status="started",
            steps=[getattr(step, "op", str(step)) for step in steps],
        )
        result = run_sequence(
            session,
            steps,
            config=exec_cfg,
            executor=executor,
            replan=replan,
            max_replans=config.max_replans,
            trace_sink=episode.emit,
        )
        _emit_live(
            config,
            "brain_stage",
            stage="execute",
            status="done",
            ok=bool(result.get("ok")),
        )
        if not result.get("ok") or not batched or batches >= max_batches:
            break
        episode.emit(
            {
                "type": "batch_boundary",
                "batch": batches,
                "reason": batch_reason,
                "steps_done": result.get("steps_done"),
            }
        )
        world_now = WorldState.snapshot(session)
        fresh_kwargs = dict(plan_kwargs)
        fresh_kwargs["base_pose"] = world_now.extra.get("base_pose")
        fresh_kwargs["terrain_piles"] = world_now.extra.get("terrain")
        fresh_kwargs["batch_hint"] = _batch_hint_for(task_class, continuing=True)
        replan_started = time.perf_counter()
        try:
            next_steps = replan(world_now, f"分批续编（第 {batches + 1} 批）")
        except Exception as exc:
            episode.plan_attempt(
                trigger="batch",
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                duration_s=time.perf_counter() - replan_started,
            )
            break
        if not next_steps:
            break  # replan declined: nothing left to do — the task is complete
        seam = _find_batch_cut(next_steps, action_index=action_index)
        if seam < len(next_steps):
            episode.emit(
                {
                    "type": "batch_seam",
                    "batch": batches + 1,
                    "kept": seam,
                    "dropped": len(next_steps) - seam,
                }
            )
            next_steps = next_steps[:seam]
        episode.plan_attempt(
            trigger="batch",
            tier=None,
            reason=batch_reason,
            validated_steps=[step.op for step in next_steps],
            duration_s=time.perf_counter() - replan_started,
        )
        steps = next_steps
        batches += 1
        batch_reason = f"batch_{batches}"
    result["batches"] = batches
    # 段循环进度信号：本次运行成功的挖掘斗数（滚动循环据此累计与终止）。
    # act_exec 也是完整的一斗（学习策略循环），漏了它会让两个成功的 ACT 段
    # 仍被当成 0 进展、连续两段后按 no_progress 截停（实弹 2026-12-12）。
    result["digs_done"] = sum(
        1
        for record in result.get("steps", [])
        if record.get("op") in ("dig", "dig_soil", "act_exec") and record.get("ok")
    )
    # 段循环健康信号：本段空间决策是否失败降级（连续失败由滚动循环截停）
    result["spatial_failed"] = spatial_failed
    # 段间复用的上下文：意图（同一任务只需解析一次）与本段方案表（下一段
    # 候选排序可参考上一挖点，避免来回跳）
    result["intent"] = dict(intent) if isinstance(intent, Mapping) else intent
    result["spatial_plan"] = spatial_plan
    result["scene_stats"] = dict(scene_stats) if isinstance(scene_stats, Mapping) else None
    if not result.get("ok"):
        # 失败收场兜底：把机器收回安全姿态，别让下一条任务从上一条的"尸体"起步
        # （实测：carry 位形 + 任意站位原样留给了下一次运行）。带载不盲收
        # （直接 home 会把料洒在机器上），只记录原因。经同一个 executor 走，
        # 护栏与 trace 都照常生效；放在 AFTER_INVOKE 之前，步记录能进 trace。
        if getattr(session.env, "holding_payload", None) is True:
            result["cleanup"] = "skipped_holding_payload"
            logger.info("[fast] failure cleanup skipped: still holding payload")
        else:
            cleanup_started = time.perf_counter()
            cleanup_ok, cleanup_err = True, None
            try:
                executor("home", {})
            except Exception as exc:  # noqa: BLE001 - cleanup must never mask the failure
                cleanup_ok, cleanup_err = False, f"{type(exc).__name__}: {exc}"
                logger.warning("[fast] failure cleanup home failed: %s", exc)
            result["cleanup"] = "home_ok" if cleanup_ok else f"home_failed: {cleanup_err}"
            episode.emit(
                {
                    "type": "step",
                    "step_id": result.get("steps_done", 0),
                    "op": "home",
                    "params": {},
                    "bind": None,
                    "ok": cleanup_ok,
                    "result": None,
                    "error": cleanup_err,
                    "error_code": None,
                    "recovery_managed": False,
                    "duration_s": time.perf_counter() - cleanup_started,
                    "tokens_after": None,
                    "loop_iter": None,
                    "cancelled": False,
                    "cleanup": True,
                }
            )
    if config.enable_tracing:
        _fire_invoke_event(
            agent,
            AgentCallbackEvent.AFTER_INVOKE,
            conversation_id=conv_id,
            query=query,
        )
    rail = getattr(session, "_trace_rail", None)
    last_trace_path = getattr(rail, "last_trace_path", None)
    failures = [
        {
            "step_id": record.get("i"),
            "op": record.get("op"),
            "error": record.get("reason"),
        }
        for record in result.get("steps", [])
        if not record.get("ok", True)
    ]
    episode.outcome(
        ok=bool(result.get("ok")),
        steps_done=result.get("steps_done"),
        replans=result.get("replans", 0),
        failed_replans=result.get("failed_replans", 0),
        cleanup=result.get("cleanup"),
        attempts=episode.plan_attempts,
        final_tier=episode.last_plan_tier,
        duration_s=time.perf_counter() - run_started,
        trace_path=str(last_trace_path) if last_trace_path is not None else None,
        failure_summary=failures,
    )
    result["sequence"] = raw
    # How the sequence was planned — a successful "action"-tier run is a candidate
    # for distillation into a new skill, and there is no other way to tell.
    result["plan_tier"] = planned.tier
    if planned.skills:
        result["plan_skills"] = list(planned.skills)
    if planned.reason:
        result["plan_reason"] = planned.reason
    return result
