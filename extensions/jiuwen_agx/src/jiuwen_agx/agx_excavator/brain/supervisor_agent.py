# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""执行监督智能体 — 业务失败的归因与恢复方案（大脑任务规划器的下属）。

输入结构化失败事实（op/error_code/error/params）、此前失败历史与场景概要，
输出归因 + 恢复方案（kind 固定枚举）。恢复方案不是执行指令：它作为诊断
附进结构化失败反馈，由任务规划器在重规划时采纳——监督员只判「病因」与
「方向」，不动坐标（坐标仍由空间决策智能体按 verify 循环产出）。
"""

from __future__ import annotations

import json
import logging
from typing import Any

from jiuwen_agx.agx_excavator.brain.spatial_agent import _extract_json, _llm
from jiuwen_agx.live import emit as live_emit

logger = logging.getLogger(__name__)

__all__ = ["run_diagnosis_agent", "RECOVERY_KINDS"]

RECOVERY_KINDS = (
    "retry_same",
    "adjust_params",
    "move_machine",
    "change_strategy",
    "abort",
)

_MAX_ROUNDS_DEFAULT = 3

_SYSTEM_PROMPT = """你是挖掘机的执行监督员（诊断）：执行层刚失败了一步，给你\
结构化失败事实、任务语义、此前失败历史与场景概要。你输出一个 JSON 对象（不\
要输出其他内容）：
{"attribution": "一句话归因（规划给的点/参数不可行，还是现场条件变了，还是机器状态问题）",
 "recovery": {"kind": "retry_same|adjust_params|move_machine|change_strategy|abort",
              "hint": "给重规划的一句话建议",
              "adjusted_params": {"失败动作的参数名": 建议值}}}
规则：
- **先对照任务语义再归因**：输入里有「任务」（任务原文/任务类/自由参数）——\
判断失败的动作是不是任务本来的形态。例：任务是在平地挖沟，挖点在平地就是\
对的，不要按挖堆先验建议去挖料堆；偏离任务语义的归因是错误归因；
- kind 必须取枚举之一：参数可救=adjust_params；需要挪机（就地无可行点）=\
move_machine；该换点/换方案=change_strategy；原样重试有意义（瞬态）=\
retry_same；任务不可行=abort；
- adjusted_params 只在 adjust_params 时给，且只能是失败 params 的子集；
- 归因基于失败事实、任务与历史，不编造没有的数据；不确定就明说不确定。
"""


def _normalize_recovery(recovery: Any) -> dict[str, Any] | None:
    """恢复方案清洗：kind 必须在枚举内；hint/adjusted_params 保形。"""
    if not isinstance(recovery, dict):
        return None
    kind = str(recovery.get("kind") or "").strip()
    if kind not in RECOVERY_KINDS:
        return None
    clean: dict[str, Any] = {"kind": kind}
    if str(recovery.get("hint") or "").strip():
        clean["hint"] = str(recovery["hint"]).strip()
    params = recovery.get("adjusted_params")
    if kind == "adjust_params" and isinstance(params, dict) and params:
        clean["adjusted_params"] = dict(params)
    return clean


def run_diagnosis_agent(
    *,
    failure: dict[str, Any],
    history: list[dict[str, Any]] | None = None,
    scene: dict[str, Any] | None = None,
    task: dict[str, Any] | None = None,
    api_base: str,
    api_key: str,
    model_name: str,
    max_rounds: int = _MAX_ROUNDS_DEFAULT,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    timeout_s: float = 120.0,
    attempts: int = 3,
) -> dict[str, Any]:
    """跑一轮失败诊断：返回 ``{ok, attribution, recovery, rounds}``。

    ``history`` = 本任务此前（不含本次）的结构化失败列表；``scene`` = 统一
    场景表示（可选，供现场条件归因）；``task`` = 任务语义（query/task_class/
    details，供"失败是否任务本来形态"的对照——缺了会按挖堆先验误归因，
    2026-11-19 真仿真平地挖沟实弹定位）。kind 不合法会触发一轮纠正重试。
    """
    payload = {
        "任务": task or {},
        "失败": failure,
        "此前失败历史": history or [],
        "场景概要": scene or {},
    }
    messages: list[dict[str, str]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, default=str),
        },
    ]
    live_emit("agent_started", agent="supervisor", max_rounds=max_rounds)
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
                agent="supervisor",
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
        live_emit(
            "agent_round",
            agent="supervisor",
            round=round_no,
            attribution=str(parsed.get("attribution") or "")[:400],
            recovery=parsed.get("recovery"),
        )
        recovery = _normalize_recovery(parsed.get("recovery"))
        if recovery is None:
            messages.append(
                {"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False)}
            )
            messages.append(
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "验证结果": "recovery.kind 非法",
                            "要求": f"kind 必须是 {RECOVERY_KINDS} 之一，重新输出",
                        },
                        ensure_ascii=False,
                    ),
                }
            )
            continue
        result = {
            "ok": True,
            "attribution": str(parsed.get("attribution") or ""),
            "recovery": recovery,
            "rounds": rounds_used,
        }
        live_emit(
            "agent_finished",
            agent="supervisor",
            outcome="ok",
            rounds=rounds_used,
            attribution=result["attribution"],
            recovery=recovery,
        )
        return result
    reason = (
        f"supervisor agent hit max rounds ({max_rounds}) without a valid recovery kind"
    )
    live_emit(
        "agent_finished",
        agent="supervisor",
        outcome="failed",
        rounds=rounds_used,
        reason=reason,
    )
    return {
        "ok": False,
        "reason": reason,
        "rounds": rounds_used,
    }
