# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""空间决策智能体 — 挖点/卸点/站位的统一判断体（大脑任务规划器的下属）。

服务对象：任务规划器（Tier1 编译器）。输入「工作单」（任务语义 + 约束）与
机器包络，通过工具循环观察-提议-验证，输出结构化空间方案（挖点/卸点序列）。

分工判据：物理合法性永远以 verify_* 工具为准（确定性，不交给概率）；
智能体只做策略与权衡（哪片料厚、从哪推进、什么时候该挪机）。工作循环：

    思考 → sample_terrain/route_options（观察）→ verify_*（提议验证）→ 调整 → finish(方案)

有界迭代（max_rounds）；每轮一个 JSON 对象；执行拒绝的结构化反馈可作为
下一轮的输入（失败自纠——今天 r=4.0 的教训由此变为动态行为）。
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Mapping
from typing import Any

from jiuwensymbiosis.utils.llm_headers import llm_http_headers

from jiuwen_agx.live import emit as live_emit

logger = logging.getLogger(__name__)

__all__ = ["run_spatial_agent"]

_MAX_ROUNDS_DEFAULT = 12

_SYSTEM_PROMPT = """你是挖掘机的空间决策智能体，服务于大脑任务规划器：规划器把\
「挖什么、在哪一带、多少斗、什么约束」委托给你，你输出具体的挖点/卸点方案。

工作方法（每轮回复一个 JSON 对象，不要输出其他内容；**控制在 2-3 轮内**）：
1. 工作单带 candidates（已通过机器约束初筛的候选挖点菜单，含各点表面高度\
与半径）时，**直接从菜单中选择与排序**，第一轮就提交完整方案；需要补充\
信息时可先采样：{"thought":"…", "tool":"sample_terrain", "args":{"x_m":..,"y_m":..,"radius_m":..,"step_m":..}}
2. **一次性提交完整方案**（所有挖点与卸点在同一轮给出，不要逐点分轮提交）：\
{"thought":"…", "finish":true, "plan":{"dig_points":[{"x_m":..,"y_m":..,"z_m":..,"note":"…"}], \
"dump_points":[…], "reasons":"…"}}
3. 提交后程序会**批量校验全部点位并一次性返回所有问题**——据此修正后重新\
提交即可（verify_dig_point/verify_dump_point 工具仅在个别点不确定时单独调用）。
4. **目标对照（每轮都要做）**：工作单的任务语义是**目标**（不是斗数——任务\
可能不说挖几斗）。对照新鲜场景判断：目标已达成（无可作业点/料已清/无满足\
约束的挖点）→ 提交时改用 done 形态：
   {"thought":"…", "finish":true, "done":true, "reason":"判定依据",
    "evidence":{"z_max_m":0.12,"z_mean_m":0.03}}
   evidence 必须抄工作单 scene.surface_stats 的实测值（z_max_m / z_mean_m \
至少一项；没有 surface_stats 时用 sample_terrain 的实测统计并注明来源）。\
**清堆类优先用 surface_stats.reachable_z_max_m（可达区最高点）判断完成，\
evidence.z_max_m 也取这个值，不要用全场 z_max**；缺 evidence 会被退回；\
程序会对照实测统计核验，不符也会退回重判。
   **注意 done ≠ "当前约束下没点"**：若目标未达成、只是当前站位/扇区/可达
范围做不了（需挪机、放宽扇区、换区域），改用 blocked 形态：
   {"thought":"…", "finish":true, "blocked":true, "reason":"为什么当前条件下做不了"}
   不要把 blocked 写成 done——那会把"没做完"报成"已完成"。
   **若只是目标在可挖扇区外、但半径可达**：在 blocked 里给 relocate，让整机把
目标转回正前方（下一段会重扫后再挖，本段不挖）：
   {"thought":"…", "finish":true, "blocked":true, "reason":"…",
    "relocate":{"dyaw_rad":0.35, "dx_m":0.0}}
   Δ 的算法：目标当前基座系方位 β=atan2(y,x)，rotate_base(β)（正=左转）把它转到
   0；需要沿新正前方前进/后退时再给 "dx_m"（正=前进）。半径本身不可达时 relocate
   也解决不了，不要硬给。**目标点用结构化字段带上**（剩余料/想够到的点，基座系）：
   {"target":{"x_m":5.0,"y_m":-3.2}}——有它时程序会自己算最小转角和前后距离，
   不用你估 dyaw/dx；不知道具体点就省略。
   **完成度**：工作单带 progress 时对照它判断是否还剩有效作业面——清堆类
优先看 `progress.reachable_height_m`（可达区最高料厚）或
`progress.height_above_ground_m`：≤0.15 m 且工作单 clear_material=true 时没有
高度 ≥ min_material_height_m 的候选 → done；没有这些字段时才退回
"current_z_max 相对 initial 下降 ≥90%"。不要为几厘米薄层/地面无限刮地。
挖沟/挖到指定深度类看目标深度，不用这个比例。
   未达成且条件允许 → 提交 plan。三种形态（plan/done/blocked）选其一。
5. **本段点数**：工作单带 max_points_per_segment 时，方案表挖点数不得超过\
该值（超出整表退回）——每一段只做一小步，下一段会重扫现场再给新点。

规则：
- 坐标系：+X 是机身正前方、+Y 左侧（基座系，米）。工作单带 \
dig_sector_deg=[lo,hi] 时，所有挖点的方位角 atan2(y,x) 必须落在扇区内\
（验证会拒出扇区的点）——任务说『前方』就把作业线布在 +X 扇区；
- **挖点 z 必须来自该点实测地表**：用 candidates 里该点的 `z_m`，或 \
`sample_terrain` 在该 x/y 的实测值；**不要把堆顶或别的点的 z 搬到另一个点**。\
z 高于该点实测地表 0.2 m 会被 verify 拒绝（悬空、挖不到料）——被拒就换该点的 \
实测 z，或直接省略 z_m 让执行器读地表。
- **卸点约束**：`dump_points` 的 x/y 也必须在可达半径内（通常半径 4.5–5.5 m），\
`z_m` 取铲尖卸料高度 **3.2–3.8 m**（不是地面高度 0；缺省/0 会被拒）。工作单里\
`destination_distance_m` 超过臂展（如左侧 8 m）时，不要把 8 m 外的世界点直接当\
基座系卸点——那是底盘搬运后的目标；这里只给当前方向上的**可达卸点**（例如左\
侧半径 5 m、z=3.5），并在 reasons/note 写明"先挖后运，到卸料站点后卸料"，\
位移由规划器安排。
- **包络（envelope）里的标定表是机器事实，第一轮就照着布线**：\
dig_bearing_range_deg = 可挖方位扇区（出扇区必卡滞）；\
dig_z_floor_at_radius_m = [[半径, z 下限], ...]（该半径铲尖能到的最低 \
z，低于它 entry 必卡滞）。平地任务的作业线应放在 z_floor 最低的半径带；\
验证会按表拒点——被拒就换位置/抬高 z，不要换深度硬凑；
- **可挖半径带 = [dig_min_radius_m, dig_max_radius_m]**（包络派生：拖切终点\
必须 ≥ 下限，上限留 0.2 m 余量）。目标半径小于下限 → relocate 必须**后退**\
dx_m = r - (dig_min_radius_m + 0.2)（负值）；大于上限 → **前进**\
dx_m = r - (dig_max_radius_m - 0.2)（正值）。不要把"在 reach 包络内"当成\
"可挖"——r<下限原地挖会挖空气（实弹：r≈3.5 报"可达"，应后退 1.5 m）；
- 工作单带 candidates 时优先采用：菜单已按扇区/下限/环带预筛并按料厚降序\
排序；从中选择、排序（连续作业优先邻近上一挖点），也可自行提议菜单外的点\
（提交时同样会被批量校验）；
- **clear_material=true（清堆/清场）时，候选里的 `height_m` 才是料厚**（相对\
当地地面 ground_ref_m）：只挖 height_m ≥ min_material_height_m 的点；地面/\
散落薄土不是料堆，挖了就是刮地，会把作业线带到料堆外。挖沟/挖到指定深度类\
不传这个标志，按目标深度判断；
- 方案表的挖点数量要**覆盖任务全程**（按工作单的斗数/沟长与段长推算），\
执行期逐斗照抄推进；点的 z 只作规划参考，执行时以实时地表为准；
- **深挖必须分层**：目标深度超过单层切深（≈bite_m，见包络）时，同一段输出\
多个挖点逐层下降——同一 x/y、z 每层递减 ≤bite_m、从地表下第一层直到沟底。\
一次直接挖到深底会因机器在远半径的最大切深受限而卡滞（实弹：r≈5 m 处\
z=-0.5 一次挖 0.75 m，entry 卡滞 0.6 m）；
- 工作单可能带 scene（场景摘要/区域/网格图）——据此选 sample_terrain 的采样区；\
需要「从 A 连到 B」的路线时先调 route_options 拿候选走廊（含代价），选一条后\
对其沿线采样、验证端点，再写进 plan；
- 任务类差异只看工作单与包络数据：工作单给了推进/卸料约束就照做，包络给了\
可行带/可达带就照做；都没给就在验证通过的候选里自行权衡，依据写进 reasons；
- 候选/地形显示某点不可行就换点；全部不可行 → finish 并在 reasons 说明「需挪机/换区域」；
- 工具报错就修正参数重试。
"""


def _extract_json(text: str) -> dict[str, Any] | None:
    """从模型回复里取第一个完整 JSON 对象（容忍 ```json 围栏）。"""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    parsed = json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
                return parsed if isinstance(parsed, dict) else None
    return None


def _llm(
    messages: list[dict[str, str]],
    *,
    api_base: str,
    api_key: str,
    model_name: str,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    timeout_s: float = 120.0,
    attempts: int = 3,
) -> str:
    """多轮对话传输（OpenAI 兼容；与 planner._chat 同款重试语义）。"""
    import httpx

    url = api_base.rstrip("/").removesuffix("/chat/completions") + "/chat/completions"
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        # 关掉推理链输出：选点/诊断是受限 JSON 转换，思考 token 会挤占正文
        # 预算（推理模型实测把 max_tokens 吃满、content 为空）
        "thinking": {"type": "disabled"},
    }
    headers = llm_http_headers(api_base, api_key)
    last_exc: Exception | None = None
    for attempt in range(1, max(1, attempts) + 1):
        try:
            with httpx.Client(timeout=timeout_s) as client:
                resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            return str(resp.json()["choices"][0]["message"]["content"])
        except Exception as exc:  # noqa: BLE001 - 瞬态 LLM/HTTP 失败重试
            last_exc = exc
            logger.warning(
                "[dig_agent] attempt %d/%d failed: %s", attempt, attempts, exc
            )
            if attempt < max(1, attempts):
                # 一次 SSL EOF / 连接重置往往是瞬时抖动；不等待就立刻重试会
                # 在同一个故障窗口里连续失败（实测 3 次尝试 1 秒内全部阵亡）。
                time.sleep(min(1.0, 0.4 * attempt))
    raise RuntimeError(
        f"dig agent LLM call failed after {attempts} attempts: {last_exc}"
    ) from last_exc


def _call_tool(api: Any, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """执行智能体工具；工具内抛错转成 {ok:false, error} 让模型自己修正。"""
    try:
        if name == "sample_terrain":
            return {"ok": True, **api.sample_terrain(**args)}
        if name == "route_options":
            return {"ok": True, **api.route_options(**args)}
        if name == "verify_dig_point":
            return dict(api.verify_dig_point(**args))
        if name == "verify_dump_point":
            return dict(api.verify_dump_point(**args))
        return {"ok": False, "error": f"unknown tool {name!r}"}
    except Exception as exc:  # noqa: BLE001 - 工具失败是智能体的输入，不是终态
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _bearing_in_sector(x_m: float, y_m: float, sector_deg: Any) -> bool:
    """方位角（度，[0,360)）是否落在 [lo, hi] 扇区内；hi<lo 表示跨 0°。"""
    try:
        lo, hi = (float(v) for v in sector_deg)
    except (TypeError, ValueError):
        return True
    bearing = (math.degrees(math.atan2(float(y_m), float(x_m))) + 360.0) % 360.0
    if lo <= hi:
        return lo <= bearing <= hi
    return bearing >= lo or bearing <= hi


def _validate_plan(
    api: Any,
    plan: dict[str, Any],
    sector_deg: Any = None,
    max_points: int | None = None,
) -> list[str]:
    """收尾兜底：方案里每个挖点/卸点再过一遍 verify（未验证不许输出）。"""
    problems: list[str] = []
    dig_count = len(plan.get("dig_points") or [])
    if max_points is not None and dig_count > int(max_points):
        problems.append(
            f"方案表给出 {dig_count} 个挖点，超过本段上限 {int(max_points)}——"
            f"请只保留本段要执行的 ≤{int(max_points)} 个（其余留给下一段，"
            "段边界会重扫现场再给新点）"
        )
    for point in plan.get("dig_points") or []:
        if sector_deg is not None and not _bearing_in_sector(
            point.get("x_m") or 0.0, point.get("y_m") or 0.0, sector_deg
        ):
            bearing = (
                math.degrees(
                    math.atan2(
                        float(point.get("y_m") or 0.0), float(point.get("x_m") or 0.0)
                    )
                )
                + 360.0
            ) % 360.0
            problems.append(
                f"挖点 ({point.get('x_m')}, {point.get('y_m')}) 方位角 {bearing:.0f}° "
                f"不在任务要求的扇区 [{sector_deg[0]:.0f}°, {sector_deg[1]:.0f}°] 内——"
                "任务方位词以 +X 为机身正前方；请把作业线移进扇区"
            )
            continue
        result = _call_tool(
            api,
            "verify_dig_point",
            {
                "dig_x_m": point.get("x_m"),
                "dig_y_m": point.get("y_m"),
                "dig_z_m": point.get("z_m"),
            },
        )
        if not result.get("ok"):
            problems.append(
                f"挖点 {point} 不可行: {result.get('reasons') or result.get('error')}"
            )
    for point in plan.get("dump_points") or []:
        result = _call_tool(
            api,
            "verify_dump_point",
            {
                "dump_x_m": point.get("x_m"),
                "dump_y_m": point.get("y_m"),
                "dump_z_m": point.get("z_m"),
            },
        )
        if not result.get("ok"):
            problems.append(
                f"卸点 {point} 不可行: {result.get('reasons') or result.get('error')}"
            )
    return problems


def run_spatial_agent(
    *,
    query: str,
    work_order: dict[str, Any],
    api: Any,
    api_base: str,
    api_key: str,
    model_name: str,
    envelope: dict[str, Any] | None = None,
    failure: dict[str, Any] | None = None,
    max_rounds: int = _MAX_ROUNDS_DEFAULT,
    max_points: int | None = None,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    timeout_s: float = 120.0,
    attempts: int = 3,
) -> dict[str, Any]:
    """跑一轮空间决策，返回 ``{ok, plan|reason, rounds, trace[]}``。

    work_order：任务规划器的工作单（任务语义/斗数/约束）；envelope：机器包络
    （可达带/拖切/距离-深度可行带）；failure：上一轮执行失败的结构化反馈
    （有则作为现场修正的输入）。
    """
    trace: list[dict[str, Any]] = []
    live_emit("agent_started", agent="spatial", max_rounds=max_rounds)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "工作单": work_order,
                    "机器包络": envelope or {},
                    "任务原文": query,
                    "上次执行失败": failure,
                },
                ensure_ascii=False,
            ),
        },
    ]
    plan: dict[str, Any] | None = None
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
                agent="spatial",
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
            trace.append({"round": round_no, "event": "bad_json"})
            continue
        plan_preview = None
        if isinstance(parsed.get("plan"), Mapping):
            plan_preview = {
                "dig_points": parsed["plan"].get("dig_points") or [],
                "dump_points": parsed["plan"].get("dump_points") or [],
            }
        live_emit(
            "agent_round",
            agent="spatial",
            round=round_no,
            thought=str(parsed.get("thought") or "")[:600],
            tool=parsed.get("tool"),
            args=parsed.get("args") if parsed.get("tool") else None,
            finish=bool(parsed.get("finish")),
            done=bool(parsed.get("done")),
            blocked=bool(parsed.get("blocked")),
            plan=plan_preview,
            reason=str(parsed.get("reason") or "")[:400],
        )
        messages.append(
            {"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False)}
        )
        if parsed.get("finish"):
            # 三种收尾：done = 目标已达成（引用场景数据）；blocked = 目标未达成、
            # 但当前站位/约束下做不了（需挪机/放宽扇区）；plan = 下一段方案。
            # 必须显式三选一，缺失则退回要求补全。
            if parsed.get("blocked"):
                reason = str(parsed.get("reason") or "").strip()
                if not reason:
                    messages.append(
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "验证结果": "blocked 缺少原因",
                                    "要求": "说明为什么当前站位/约束下做不了（需挪机/放宽扇区/换区域）",
                                },
                                ensure_ascii=False,
                            ),
                        }
                    )
                    trace.append({"round": round_no, "event": "blocked_missing_reason"})
                    continue
                relocate: dict[str, float] | None = None
                raw_move = parsed.get("relocate")
                if isinstance(raw_move, Mapping):
                    try:
                        dyaw = float(raw_move.get("dyaw_rad") or 0.0)
                        dx = float(raw_move.get("dx_m") or 0.0)
                    except (TypeError, ValueError):
                        dyaw = dx = None
                    if (
                        dyaw is None
                        or dx is None
                        or not math.isfinite(dyaw)
                        or not math.isfinite(dx)
                        or abs(dyaw) > math.pi
                        or abs(dx) > 5.0
                    ):
                        messages.append(
                            {
                                "role": "user",
                                "content": json.dumps(
                                    {
                                        "验证结果": "relocate 参数不合法",
                                        "要求": "dyaw_rad ∈ [-π, π]（正=左转），"
                                        "dx_m ∈ [-5, 5]（正=前进）；重新提交 blocked 或 relocate",
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        )
                        trace.append(
                            {"round": round_no, "event": "blocked_bad_relocate"}
                        )
                        continue
                    if abs(dyaw) > 1e-3 or abs(dx) > 1e-3:
                        relocate = {"dyaw_rad": dyaw, "dx_m": dx}
                target: dict[str, float] | None = None
                raw_target = parsed.get("target")
                if isinstance(raw_target, Mapping):
                    try:
                        tx = float(raw_target.get("x_m"))
                        ty = float(raw_target.get("y_m"))
                    except (TypeError, ValueError):
                        tx = ty = None
                    if (
                        tx is not None
                        and ty is not None
                        and math.isfinite(tx)
                        and math.isfinite(ty)
                    ):
                        target = {"x_m": tx, "y_m": ty}
                trace.append(
                    {
                        "round": round_no,
                        "event": "blocked",
                        "reason": reason,
                        "relocate": relocate,
                        "target": target,
                    }
                )
                live_emit(
                    "agent_finished",
                    agent="spatial",
                    outcome="blocked",
                    rounds=rounds_used,
                    reason=reason,
                )
                return {
                    "ok": True,
                    "blocked": True,
                    "reason": reason,
                    "relocate": relocate,
                    "target": target,
                    "rounds": rounds_used,
                    "trace": trace,
                }
            if parsed.get("done"):
                reason = str(parsed.get("reason") or "").strip()
                if not reason:
                    messages.append(
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "验证结果": "done 缺少判定依据",
                                    "要求": "给出 reason（引用场景统计）后重新提交",
                                },
                                ensure_ascii=False,
                            ),
                        }
                    )
                    trace.append({"round": round_no, "event": "done_missing_reason"})
                    continue
                evidence = parsed.get("evidence")
                if not isinstance(evidence, Mapping) or not any(
                    key in evidence for key in ("z_max_m", "z_mean_m")
                ):
                    messages.append(
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "验证结果": "done 缺少 evidence（至少给 z_max_m 或 z_mean_m）",
                                    "要求": "抄工作单 scene.surface_stats 的实测值后重新提交；"
                                    "没有 surface_stats 时用 sample_terrain 的实测统计并注明",
                                },
                                ensure_ascii=False,
                            ),
                        }
                    )
                    trace.append({"round": round_no, "event": "done_missing_evidence"})
                    continue
                trace.append(
                    {
                        "round": round_no,
                        "event": "done",
                        "reason": reason,
                        "evidence": dict(evidence),
                    }
                )
                live_emit(
                    "agent_finished",
                    agent="spatial",
                    outcome="done",
                    rounds=rounds_used,
                    reason=reason,
                    evidence=dict(evidence),
                )
                return {
                    "ok": True,
                    "done": True,
                    "reason": reason,
                    "evidence": dict(evidence),
                    "rounds": rounds_used,
                    "trace": trace,
                }
            plan = dict(parsed.get("plan") or {})
            problems = _validate_plan(
                api,
                plan,
                work_order.get("dig_sector_deg"),
                max_points=max_points,
            )
            if not plan.get("dig_points") and not problems:
                messages.append(
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "验证结果": "方案表无挖点——目标未达成时应给出下一段方案；"
                                "若判断目标已达成，请显式用 done=true 并给出判定依据",
                                "要求": "重新提交（plan 或 done 二选一）",
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
                trace.append({"round": round_no, "event": "empty_plan"})
                continue
            if problems:
                plan["rejected"] = problems
                live_emit(
                    "agent_validation",
                    agent="spatial",
                    round=round_no,
                    ok=False,
                    problems=list(problems),
                )
                messages.append(
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "验证结果": problems,
                                "要求": "不可行的点移除或换点后重新 finish",
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
                trace.append(
                    {"round": round_no, "event": "plan_rejected", "problems": problems}
                )
                continue
            trace.append({"round": round_no, "event": "finish"})
            live_emit(
                "agent_finished",
                agent="spatial",
                outcome="plan",
                rounds=rounds_used,
                plan={
                    "dig_points": plan.get("dig_points") or [],
                    "dump_points": plan.get("dump_points") or [],
                    "reasons": plan.get("reasons"),
                },
            )
            return {"ok": True, "plan": plan, "rounds": rounds_used, "trace": trace}
        tool_name = parsed.get("tool")
        tool_args = parsed.get("args") or {}
        result = _call_tool(api, str(tool_name), dict(tool_args))
        live_emit(
            "agent_tool_result",
            agent="spatial",
            round=round_no,
            tool=tool_name,
            ok=bool(result.get("ok")),
            reasons=result.get("reasons"),
            error=result.get("error"),
        )
        trace.append(
            {"round": round_no, "event": "tool", "tool": tool_name, "result": result}
        )
        messages.append(
            {
                "role": "user",
                "content": json.dumps(
                    {"tool": tool_name, "result": result},
                    ensure_ascii=False,
                    default=str,
                ),
            }
        )
    reason = f"spatial agent hit max rounds ({max_rounds}) without a verified plan"
    live_emit(
        "agent_finished",
        agent="spatial",
        outcome="failed",
        rounds=rounds_used,
        reason=reason,
    )
    return {
        "ok": False,
        "reason": reason,
        "rounds": rounds_used,
        "trace": trace,
    }
