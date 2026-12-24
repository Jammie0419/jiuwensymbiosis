# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Pure state reducer for the AGX live console.

Kept free of NiceGUI/hardware imports so the event projection can be unit-
tested offline. The UI thread feeds it every event from the live queue and
renders the resulting dictionaries.
"""

from __future__ import annotations

import json
import time
from collections import deque
from typing import Any


def _short(value: Any, limit: int = 600) -> str:
    try:
        text = (
            value
            if isinstance(value, str)
            else json.dumps(value, ensure_ascii=False, default=str)
        )
    except Exception:  # noqa: BLE001
        text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


STAGE_KEYS = ("intent", "scene", "spatial", "plan", "execute")
STAGE_TITLES = {
    "intent": "意图解析",
    "scene": "场景理解智能体",
    "spatial": "空间决策智能体",
    "plan": "计划编译",
    "execute": "小脑执行",
}


class ConsoleState:
    """Aggregate live brain/cerebellum events into UI-ready state."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.running = False
        self.status = "idle"
        self.engine = "act"
        self.view_preset = "overview"
        self.query = ""
        self.error: str | None = None
        self.rolling: dict[str, Any] = {
            "segment": 0,
            "max_segments": None,
            "total_digs": 0,
            "segments": [],
        }
        self.stages: dict[str, dict[str, Any]] = {
            key: {
                "status": "pending",
                "detail": [],
                "started_at": None,
                "ended_at": None,
            }
            for key in STAGE_KEYS
        }
        self.intent: dict[str, Any] | None = None
        self.scene: dict[str, Any] | None = None
        self.agents: dict[str, dict[str, Any]] = {
            "spatial": {"active": False, "rounds": [], "outcome": None},
            "scene": {"active": False, "rounds": [], "outcome": None},
            "supervisor": {"active": False, "rounds": [], "outcome": None},
        }
        self.spatial_plan: dict[str, Any] | None = None
        self.plan_attempts: list[dict[str, Any]] = []
        self.steps: list[dict[str, Any]] = []
        self.cerebellum: dict[str, Any] = {
            "active": False,
            "engine": "act",
            "operation": None,
            "ik_phases": [],
            "transaction_id": None,
            "phase_steps": [],
            "phase_names": [],
            "cycle_beats": None,
            "beat": 0,
            "phase": None,
            "phase_name": None,
            "phase_beat": 0,
            "phase_total": 0,
            "joints": {},
            "target": {},
            "bucket_rad": None,
            "bucket_peak_rad": None,
            "payload_kg": None,
            "loaded": False,
            "loaded_once": False,
            "dump_ready": False,
            "lip_dist": None,
            "vision_used": False,
            "sim_time": None,
            "goal": None,
            "dig_point": None,
            "dump_point": None,
            "result": None,
            "feedback": None,
            "reason": None,
            "error": None,
        }
        self.frames: dict[str, Any] = {}
        self.frame_seq = 0
        self.sim: dict[str, Any] = {
            "connected": False,
            "error": None,
            "payload_kg": None,
            "loaded": None,
            "joints": {},
            "updated_at": None,
        }
        self.feedback: deque[str] = deque(maxlen=500)
        self.log_seq = 0
        self.result: dict[str, Any] | None = None
        self.version = 0

    # --------------------------------------------------------------- helpers
    def _log(self, text: str) -> None:
        text = str(text).strip()
        if text:
            self.feedback.append(f"{time.strftime('%H:%M:%S')}  {text}")
            self.log_seq += 1

    def _set_stage(self, key: str, status: str, detail: Any = None) -> None:
        stage = self.stages[key]
        now = time.time()
        if status == "running":
            if stage.get("status") != "running" or stage.get("started_at") is None:
                stage["started_at"] = now
                stage["ended_at"] = None
        elif status in ("done", "failed", "warn") and stage.get("started_at") is not None:
            stage["ended_at"] = now
        stage["status"] = status
        if detail is not None:
            if isinstance(detail, list):
                stage["detail"] = [_short(item, 1000) for item in detail]
            elif status == "warn":
                # A fallback warning supersedes the raw transport trace; keep
                # the stage readable (the full error still lands in the log).
                stage["detail"] = [_short(detail, 240)]
            else:
                rendered = _short(detail, 1000)
                if rendered not in stage["detail"]:
                    stage["detail"].append(rendered)

    def _agent(self, name: str) -> dict[str, Any]:
        return self.agents.setdefault(
            name, {"active": False, "rounds": [], "outcome": None}
        )

    def _apply_episode(self, rec: dict[str, Any]) -> None:
        etype = str(rec.get("type") or "")
        if etype == "episode":
            self.query = str(rec.get("query") or self.query)
            self._log(f"[会话] {self.query}")
        elif etype == "intent":
            self.intent = (
                rec.get("intent") if isinstance(rec.get("intent"), dict) else None
            )
            if rec.get("ok"):
                intent = self.intent or {}
                details = intent.get("details")
                summary = (
                    f"task_class={intent.get('task_class') or '-'} "
                    f"details={_short(details, 240)}"
                )
                self._set_stage("intent", "done", summary)
                self._log(f"[意图] {summary}")
            else:
                self._set_stage("intent", "failed", rec.get("error"))
                self._log(f"[意图] 失败：{rec.get('error')}")
        elif etype == "scene_understanding":
            self.scene = {
                "ok": rec.get("ok"),
                "summary": rec.get("summary"),
                "regions": rec.get("region_list") or rec.get("regions") or [],
                "surface_stats": rec.get("surface_stats"),
                "llm_skipped": rec.get("llm_skipped"),
            }
            if rec.get("ok", True):
                if rec.get("llm_skipped"):
                    detail = (
                        "几何场景已扫描；空间决策智能体已启用，跳过独立摘要 LLM 调用"
                        "（避免重复大模型请求）"
                    )
                else:
                    detail = (
                        f"摘要：{_short(rec.get('summary') or '（无）', 260)}；"
                        f"区域 {len(self.scene['regions'])} 个"
                    )
                self._set_stage("scene", "done", detail)
                self._log(f"[场景] {_short(rec.get('summary') or '几何场景（摘要 LLM 已跳过）', 200)}")
            else:
                self._set_stage("scene", "done", "场景理解不可用，使用几何表示")
        elif etype == "spatial_decision":
            plan = rec.get("plan") if isinstance(rec.get("plan"), dict) else None
            self.spatial_plan = plan
            if plan:
                digs = plan.get("dig_points") or []
                dumps = plan.get("dump_points") or []
                self._set_stage(
                    "spatial",
                    "done",
                    f"rounds={rec.get('rounds')} 挖点 {len(digs)} 起，卸点 {len(dumps)} 个",
                )
                self._log(
                    f"[空间决策] {len(digs)} 个挖点 / {len(dumps)} 个卸点，"
                    f"rounds={rec.get('rounds')}"
                )
            elif rec.get("done"):
                self._set_stage("spatial", "done", f"目标判定完成：{rec.get('reason')}")
                self._log(f"[空间决策] done：{rec.get('reason')}")
            else:
                self._set_stage(
                    "spatial",
                    "failed",
                    rec.get("reason") or rec.get("error") or "无方案",
                )
                self._log(f"[空间决策] 失败：{rec.get('reason')}")
        elif etype == "plan_attempt":
            self.plan_attempts.append(rec)
            if rec.get("ok"):
                steps = rec.get("validated_steps") or []
                self._set_stage(
                    "plan",
                    "done",
                    f"tier={rec.get('tier') or '-'} skills={rec.get('skills') or []} "
                    f"steps={len(steps)}",
                )
                self._log(
                    f"[计划] tier={rec.get('tier') or '-'} skills={rec.get('skills') or []} "
                    f"steps={len(steps)}"
                )
            else:
                self._set_stage(
                    "plan",
                    "failed",
                    _short(rec.get("error") or "compile failed", 400),
                )
                self._log(f"[计划] 失败：{rec.get('error')}")
        elif etype == "step":
            self.steps.append(rec)
            op = rec.get("op")
            ok = rec.get("ok")
            if op == "act_exec":
                fb = rec.get("result") if isinstance(rec.get("result"), dict) else {}
                detail = (
                    f"act_exec ok={ok} beats={fb.get('beats')} "
                    f"reason={fb.get('reason') or fb.get('error') or '-'}"
                )
            else:
                detail = f"{op} ok={ok}" + (
                    f" err={_short(rec.get('error'), 120)}" if rec.get("error") else ""
                )
            self._log(f"[步骤] {detail}")
        elif etype == "replan":
            self._set_stage(
                "plan",
                "done",
                f"重规划：{rec.get('why') or rec.get('trigger')} ok={rec.get('ok')}",
            )
            self._log(f"[重规划] {rec.get('why') or rec.get('trigger')}")
        elif etype == "diagnosis":
            self._set_stage(
                "execute",
                self.stages["execute"]["status"],
                f"诊断：{_short(rec.get('attribution') or rec.get('diagnosis') or rec, 300)}",
            )
            self._log(f"[诊断] {_short(rec.get('attribution') or rec, 200)}")
        elif etype == "goal_done":
            self._log(f"[目标] 完成：{rec.get('reason')}")
        elif etype in ("goal_done_rejected", "goal_done_unverified"):
            self._log(f"[目标] 依据校验：{rec.get('mismatch') or etype}")
        elif etype == "outcome":
            self._log(f"[本段结果] ok={rec.get('ok')} steps={rec.get('steps_done')}")

    def apply(self, rec: dict[str, Any]) -> None:
        if not isinstance(rec, dict):
            return
        self.version += 1
        if "type" in rec and "kind" not in rec:
            self._apply_episode(rec)
            return
        kind = str(rec.get("kind") or "")
        if kind == "environment_reset":
            status = str(rec.get("status") or "")
            if status == "started":
                self._log("[系统] 正在重置实验环境…")
                return
            keep_engine = self.engine
            keep_view = self.view_preset
            keep_query = self.query
            keep_log_seq = self.log_seq
            self.reset()
            self.engine = keep_engine
            self.view_preset = keep_view
            self.query = keep_query
            # Keep the sequence monotonic so the page's log update guard sees
            # the post-reset system line (state.reset() zeroed it).
            self.log_seq = keep_log_seq
            if rec.get("ok"):
                self.sim["connected"] = True
                self.sim["error"] = None
                self._log("[系统] 实验环境已重置，已恢复到初始场景")
            else:
                self.error = str(rec.get("error") or "重置失败")
                self._log(f"[系统] 重置环境失败：{self.error}")
            return
        if kind == "run_started":
            self.running = True
            self.status = "running"
            self.engine = str(rec.get("engine") or self.engine or "act")
            self.query = str(rec.get("query") or self.query)
            self._log(f"[开始] {self.query}（执行引擎：{self.engine.upper()}）")
        elif kind == "run_finished":
            self.running = False
            self.status = "done" if rec.get("ok") else "failed"
            self.result = (
                rec.get("result") if isinstance(rec.get("result"), dict) else None
            )
            ok = rec.get("ok")
            self._set_stage("execute", "done" if ok else "failed")
            self._log(
                f"[结束] ok={ok} reason={rec.get('reason') or rec.get('error') or '-'}"
            )
        elif kind == "preview":
            if rec.get("connected"):
                self.sim["connected"] = True
                self.sim["error"] = None
                self.sim["updated_at"] = time.time()
                if rec.get("view"):
                    self.frames["view"] = rec["view"]
                    self.frame_seq += 1
                images = rec.get("images")
                if isinstance(images, dict) and images:
                    for key, value in images.items():
                        self.frames[key] = value
                    self.frame_seq += 1
                material = rec.get("material")
                if isinstance(material, dict):
                    self.sim["payload_kg"] = material.get("kg")
                    self.sim["loaded"] = material.get("loaded")
                joints = rec.get("joints")
                if isinstance(joints, dict):
                    self.sim["joints"] = joints
            else:
                self.sim["connected"] = False
                self.sim["error"] = rec.get("error") or "bridge unavailable"
        elif kind == "brain_stage":
            stage = str(rec.get("stage") or "")
            if stage in self.stages:
                raw_status = str(rec.get("status") or "done")
                if raw_status == "started":
                    status = "running"
                elif raw_status == "failed":
                    status = "failed"
                elif raw_status in ("fallback", "warn", "degraded"):
                    status = "warn"
                else:
                    status = "done"
                detail = rec.get("note") or rec.get("error")
                self._set_stage(stage, status, detail)
                if status == "warn":
                    self._log(f"[降级] {detail or stage}")
                if rec.get("stage") == "execute" and rec.get("steps"):
                    self._log(f"[执行] {rec.get('steps')}")
        elif kind == "segment_started":
            self.rolling.update(
                {
                    "segment": rec.get("segment"),
                    "max_segments": rec.get("max_segments"),
                    "total_digs": rec.get(
                        "total_digs", self.rolling.get("total_digs", 0)
                    ),
                }
            )
            # New rolling segment starts a fresh planning/execution pass.
            for key in ("scene", "spatial", "plan", "execute"):
                self.stages[key] = {
                    "status": "pending",
                    "detail": [],
                    "started_at": None,
                    "ended_at": None,
                }
            self._log(
                f"[滚动] 第 {rec.get('segment')}/{rec.get('max_segments')} 段开始"
            )
        elif kind == "segment_finished":
            self.rolling["total_digs"] = rec.get(
                "total_digs", self.rolling.get("total_digs", 0)
            )
            self.rolling.setdefault("segments", []).append(
                {
                    "segment": rec.get("segment"),
                    "digs_done": rec.get("digs_done"),
                    "total_digs": rec.get("total_digs"),
                    "ok": rec.get("ok"),
                }
            )
            self._log(
                f"[滚动] 第 {rec.get('segment')} 段结束：+{rec.get('digs_done')} 斗，"
                f"累计 {self.rolling['total_digs']}"
            )
        elif kind == "agent_started":
            agent = str(rec.get("agent") or "")
            info = self._agent(agent)
            info["active"] = True
            info["rounds"] = []
            info["outcome"] = None
            stage = {
                "scene": "scene",
                "spatial": "spatial",
                "supervisor": "execute",
            }.get(agent)
            if stage:
                self._set_stage(stage, "running")
        elif kind == "agent_round":
            agent = str(rec.get("agent") or "")
            info = self._agent(agent)
            info["active"] = True
            info["rounds"].append(rec)
            if agent == "spatial":
                thought = rec.get("thought")
                action = (
                    f"tool={rec.get('tool')}"
                    if rec.get("tool")
                    else (
                        "finish" if rec.get("finish") else rec.get("event") or "round"
                    )
                )
                self._log(
                    f"[空间智能体 第{rec.get('round')}轮] {action} "
                    f"{_short(thought or '', 100)}"
                )
            elif agent == "scene":
                self._log(
                    f"[场景智能体 第{rec.get('round')}轮] "
                    f"{_short(rec.get('summary') or '', 120)}"
                )
            elif agent == "supervisor":
                self._log(
                    f"[监督智能体 第{rec.get('round')}轮] "
                    f"{_short(rec.get('attribution') or '', 120)}"
                )
        elif kind == "agent_tool_result":
            agent = str(rec.get("agent") or "")
            info = self._agent(agent)
            info["rounds"].append(rec)
            if agent == "spatial":
                reasons = rec.get("reasons")
                self._log(
                    f"[空间智能体] {rec.get('tool')} ok={rec.get('ok')} "
                    f"{_short(reasons or rec.get('error') or '', 120)}"
                )
        elif kind == "agent_validation":
            agent = str(rec.get("agent") or "")
            info = self._agent(agent)
            info["rounds"].append(rec)
            self._log(f"[{agent} 校验] 拒绝：{_short(rec.get('problems') or '', 160)}")
        elif kind == "agent_finished":
            agent = str(rec.get("agent") or "")
            info = self._agent(agent)
            info["active"] = False
            info["outcome"] = rec
            outcome = rec.get("outcome")
            if agent == "spatial":
                if outcome == "plan":
                    self.spatial_plan = (
                        rec.get("plan")
                        if isinstance(rec.get("plan"), dict)
                        else self.spatial_plan
                    )
                    self._set_stage("spatial", "done")
                elif outcome == "done":
                    self._set_stage("spatial", "done", f"done: {rec.get('reason')}")
                elif outcome == "blocked":
                    self._set_stage("spatial", "done", f"blocked: {rec.get('reason')}")
                else:
                    self._set_stage("spatial", "failed", rec.get("reason"))
            elif agent == "scene" and outcome == "ok":
                self._set_stage("scene", "done")
            self._log(f"[{agent} 完成] {outcome} rounds={rec.get('rounds')}")
        elif kind == "cerebellum_start":
            engine = str(rec.get("engine") or self.engine or "act")
            names = list(rec.get("phase_names") or [])
            self.engine = engine
            self.cerebellum.update(
                {
                    "active": True,
                    "engine": engine,
                    "operation": rec.get("operation"),
                    "ik_phases": [
                        {"name": str(name), "status": "todo"} for name in names
                    ],
                    "transaction_id": rec.get("transaction_id"),
                    "phase_steps": rec.get("phase_steps") or [],
                    "phase_names": names,
                    "cycle_beats": rec.get("cycle_beats"),
                    "beat": 0,
                    "phase": None,
                    "phase_name": None,
                    "phase_beat": 0,
                    "phase_total": 0,
                    "goal": rec.get("goal"),
                    "dig_point": rec.get("dig_point"),
                    "dump_point": rec.get("dump_point"),
                    "result": None,
                    "feedback": None,
                    "reason": None,
                    "error": None,
                }
            )
            self._set_stage("execute", "running")
            if engine == "ik":
                self._log(
                    f"[小脑 IK] 开始 {rec.get('operation') or 'dig'}，"
                    f"{len(names)} 个步骤"
                )
            else:
                self._log(
                    f"[小脑 ACT] 原子周期开始：{rec.get('cycle_beats')} 拍，"
                    f"{len(names)} 相位"
                )
        elif kind == "ik_phase":
            name = str(rec.get("name") or "")
            phases = self.cerebellum.setdefault("ik_phases", [])
            names = list(self.cerebellum.get("phase_names") or [])
            if name in names:
                index = names.index(name)
                for i in range(index):
                    if i < len(phases) and phases[i].get("status") != "failed":
                        phases[i]["status"] = "done"
                while len(phases) <= index:
                    phases.append({"name": name, "status": "todo"})
                phases[index]["name"] = name
                phases[index]["status"] = "running"
                self.cerebellum["phase"] = index
            else:
                if phases and phases[-1].get("status") == "running":
                    phases[-1]["status"] = "done"
                phases.append({"name": name, "status": "running"})
                self.cerebellum["phase"] = len(phases) - 1
            self.cerebellum["phase_name"] = name
            self._log(f"[小脑 IK] {name}")
        elif kind == "cerebellum_phase":
            self.cerebellum["phase"] = rec.get("phase")
            self.cerebellum["phase_name"] = rec.get("phase_name")
            self._log(f"[小脑] 进入 phase {rec.get('phase')} · {rec.get('phase_name')}")
        elif kind == "cerebellum_beat":
            self.cerebellum.update(
                {
                    "beat": rec.get("beat"),
                    "phase": rec.get("phase"),
                    "phase_name": rec.get("phase_name"),
                    "phase_beat": rec.get("phase_beat"),
                    "phase_total": rec.get("phase_total"),
                    "joints": rec.get("joints") or {},
                    "target": rec.get("target") or {},
                    "bucket_rad": rec.get("bucket_rad"),
                    "bucket_peak_rad": rec.get("bucket_peak_rad"),
                    "payload_kg": rec.get("payload_kg"),
                    "loaded": rec.get("loaded"),
                    "loaded_once": rec.get("loaded_once"),
                    "dump_ready": rec.get("dump_ready"),
                    "lip_dist": rec.get("lip_dist"),
                    "vision_used": rec.get("vision_used"),
                    "sim_time": rec.get("sim_time"),
                }
            )
        elif kind == "cerebellum_frame":
            images = rec.get("images")
            if isinstance(images, dict):
                for key, value in images.items():
                    self.frames[key] = value
            if rec.get("view"):
                self.frames["view"] = rec["view"]
            self.frame_seq += 1
        elif kind == "cerebellum_end":
            feedback = (
                rec.get("feedback") if isinstance(rec.get("feedback"), dict) else {}
            )
            ok = bool(rec.get("ok"))
            phases = self.cerebellum.get("ik_phases") or []
            for phase in phases:
                if phase.get("status") == "running":
                    phase["status"] = "done" if ok else "failed"
            self.cerebellum.update(
                {
                    "active": False,
                    "result": rec.get("result") or feedback,
                    "feedback": feedback,
                    "reason": rec.get("reason"),
                    "error": rec.get("error"),
                }
            )
            self._set_stage("execute", "done" if ok else "failed")
            self._log(
                f"[小脑] 周期结束 ok={ok} "
                f"reason={rec.get('reason') or rec.get('error') or '-'}"
            )
        elif kind == "task_finished":
            self.running = False
            self.status = "done" if rec.get("ok") else "failed"
            self.result = (
                rec.get("result") if isinstance(rec.get("result"), dict) else None
            )
            self._log(
                f"[任务结束] ok={rec.get('ok')} "
                f"reason={rec.get('reason') or rec.get('error') or '-'}"
            )
        elif kind == "log":
            level = str(rec.get("level") or "INFO")
            if level in ("WARNING", "ERROR", "CRITICAL"):
                self._log(
                    f"[{level}] {rec.get('logger', '')}: "
                    f"{_short(rec.get('message'), 300)}"
                )
        elif kind == "status":
            self.status = str(rec.get("status") or self.status)
            if rec.get("error"):
                self.error = str(rec.get("error"))
                self._log(f"[状态] {rec.get('error')}")
