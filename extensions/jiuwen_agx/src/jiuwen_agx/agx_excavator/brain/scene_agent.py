# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""场景理解智能体 — 统一场景表示的语义层（大脑任务规划器的下属）。

输入 :meth:`AgxExcavatorApi.scan_workface` 的统一场景表示（高度网格 ASCII +
统计 + 包络），输出语义摘要与区域表（summary/regions）。分工判据：几何事实
由确定性工具给出，本智能体只做「读图」——把高度网格翻译成区域与边界描述。
任务类不出现在代码里：region 类型只是描述词表，不是分支逻辑。失败优雅降级：
``ok=False`` 时上层直接用几何表示，不带语义层。
"""

from __future__ import annotations

import json
import logging
from typing import Any

from jiuwen_agx.agx_excavator.brain.spatial_agent import _extract_json, _llm
from jiuwen_agx.live import emit as live_emit

logger = logging.getLogger(__name__)

__all__ = ["run_scene_agent"]

_MAX_ROUNDS_DEFAULT = 3

_SYSTEM_PROMPT = """你是机器人的场景理解员：给你一张作业区域的高度采样图\
（ASCII，每行一个 Y 值、首行最大；字符越密地势越高，'?' 表示无数据）与统计、\
机器包络。你输出一个 JSON 对象（不要输出其他内容）：
{"summary": "一段话描述地形与关键区域（哪里高、哪里低、边界在哪、有什么结构）",
 "regions": [{"type": "短名词", "bbox_m": [xmin, ymin, xmax, ymax], \
"z_range_m": [zlo, zhi], "note": "一句描述"}]}
规则：
- 只描述图里能看出的几何事实，不猜任务、不给执行建议；
- region 的 type 用短名词描述结构（如 料堆/坑洼/平地/坡/边界/水面），坐标为\
基座系米，bbox 必须落在网格范围内（范围见输入的 grid 元数据）；
- 没有把握的区域不要输出；没有可辨识结构就给空 regions，summary 照写。
"""


def _grid_bounds(scene: dict[str, Any]) -> tuple[float, float, float, float] | None:
    grid = scene.get("grid")
    if not isinstance(grid, dict):
        return None
    try:
        x0 = float(grid["x0_m"])
        y0 = float(grid["y0_m"])
        dx = float(grid["dx_m"])
        rows = int(grid["rows"])
        cols = int(grid["cols"])
    except (KeyError, TypeError, ValueError):
        return None
    return x0, y0, x0 + (cols - 1) * dx, y0 + (rows - 1) * dx


def _validate_regions(
    regions: Any, bounds: tuple[float, float, float, float] | None
) -> list[dict[str, Any]]:
    """区域表清洗：bbox 必须是界内 4 数；不合规的区域直接丢弃。"""
    if not isinstance(regions, list):
        return []
    out: list[dict[str, Any]] = []
    for region in regions:
        if not isinstance(region, dict) or not str(region.get("type") or "").strip():
            continue
        bbox = region.get("bbox_m")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            nums = [float(v) for v in bbox]
        except (TypeError, ValueError):
            continue
        if bounds is not None:
            xmin_b, ymin_b, xmax_b, ymax_b = bounds
            nums = [
                min(max(nums[0], xmin_b), xmax_b),
                min(max(nums[1], ymin_b), ymax_b),
                min(max(nums[2], xmin_b), xmax_b),
                min(max(nums[3], ymin_b), ymax_b),
            ]
        clean: dict[str, Any] = {
            "type": str(region["type"]).strip(),
            "bbox_m": [round(v, 3) for v in nums],
        }
        zr = region.get("z_range_m")
        if isinstance(zr, (list, tuple)) and len(zr) == 2:
            try:
                clean["z_range_m"] = [round(float(zr[0]), 3), round(float(zr[1]), 3)]
            except (TypeError, ValueError):
                pass
        if str(region.get("note") or "").strip():
            clean["note"] = str(region["note"]).strip()
        out.append(clean)
    return out


def run_scene_agent(
    *,
    query: str,
    scene: dict[str, Any],
    api_base: str,
    api_key: str,
    model_name: str,
    max_rounds: int = _MAX_ROUNDS_DEFAULT,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    timeout_s: float = 120.0,
    attempts: int = 3,
) -> dict[str, Any]:
    """跑一轮场景理解：几何场景表示 → 语义摘要 + 区域表。

    返回 ``{ok, summary, regions, rounds}``；LLM 不可用/输出不合法时
    ``ok=False``（上层降级为纯几何表示）。
    """
    bounds = _grid_bounds(scene)
    payload = {
        "场景表示": {k: v for k, v in scene.items() if k != "ok"},
        "任务原文": query,
    }
    live_emit("agent_started", agent="scene", max_rounds=max_rounds)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    rounds_used = 0
    for round_no in range(1, max_rounds + 1):
        rounds_used = round_no
        reply = _llm(
            messages,
            api_base=api_base,
            api_key=api_key,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            attempts=attempts,
        )
        parsed = _extract_json(reply)
        if parsed is None:
            live_emit(
                "agent_round",
                agent="scene",
                round=round_no,
                event="bad_json",
                thought=str(reply)[:300],
            )
            messages.append({"role": "assistant", "content": reply})
            messages.append(
                {
                    "role": "user",
                    "content": "回复不是合法 JSON 对象——请只输出一个 JSON。",
                }
            )
            continue
        summary = str(parsed.get("summary") or "")
        regions = _validate_regions(parsed.get("regions"), bounds)
        live_emit(
            "agent_round",
            agent="scene",
            round=round_no,
            summary=summary,
            regions=regions,
        )
        result = {
            "ok": True,
            "summary": summary,
            "regions": regions,
            "rounds": rounds_used,
        }
        live_emit(
            "agent_finished",
            agent="scene",
            outcome="ok",
            rounds=rounds_used,
            summary=summary,
            regions=regions,
        )
        return result
    reason = f"scene agent hit max rounds ({max_rounds}) without valid JSON"
    live_emit(
        "agent_finished",
        agent="scene",
        outcome="failed",
        rounds=rounds_used,
        reason=reason,
    )
    return {
        "ok": False,
        "reason": reason,
        "rounds": rounds_used,
    }
