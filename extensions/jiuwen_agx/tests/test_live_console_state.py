# coding: utf-8
"""Offline tests for the AGX live console state reducer and live event bus."""

from __future__ import annotations

import numpy as np

from jiuwen_agx.live import bind_sink, clear_sink, emit
from jiuwen_agx.live_console_state import ConsoleState


def test_live_bus_swallows_sink_errors():
    def bad_sink(record):
        raise RuntimeError("ui gone")

    bind_sink(bad_sink)
    try:
        emit("cerebellum_phase", phase=1)  # must not raise
    finally:
        clear_sink(bad_sink)


def test_console_state_projects_brain_and_cerebellum_events():
    state = ConsoleState()
    state.apply(
        {
            "type": "intent",
            "ok": True,
            "intent": {"task_class": "dig_dump", "details": {"scoops": 2}},
        }
    )
    assert state.stages["intent"]["status"] == "done"
    state.apply({"kind": "agent_started", "agent": "spatial"})
    state.apply(
        {
            "kind": "agent_round",
            "agent": "spatial",
            "round": 1,
            "thought": "choose nearest pile",
            "tool": "verify_dig_point",
            "args": {"dig_x_m": 5.0, "dig_y_m": 0.0},
        }
    )
    state.apply(
        {
            "kind": "agent_tool_result",
            "agent": "spatial",
            "round": 1,
            "tool": "verify_dig_point",
            "ok": True,
            "reasons": [],
        }
    )
    state.apply(
        {
            "kind": "agent_finished",
            "agent": "spatial",
            "outcome": "plan",
            "rounds": 1,
            "plan": {
                "dig_points": [{"x_m": 5.0, "y_m": 0.0, "z_m": 0.3}],
                "dump_points": [{"x_m": 2.0, "y_m": 4.5, "z_m": 1.7}],
            },
        }
    )
    assert state.stages["spatial"]["status"] == "done"
    assert state.spatial_plan["dig_points"][0]["x_m"] == 5.0
    assert len(state.agents["spatial"]["rounds"]) == 2

    state.apply(
        {
            "kind": "cerebellum_start",
            "transaction_id": "tx1",
            "phase_steps": [1, 1, 2, 1, 1, 1, 1, 1],
            "phase_names": [
                "approach",
                "lower",
                "cut",
                "lift",
                "swing",
                "approach_dump",
                "dump",
                "retreat",
            ],
            "cycle_beats": 9,
            "dig_point": [5.0, 0.0, 0.3],
            "dump_point": [2.0, 4.5, 1.7],
        }
    )
    state.apply(
        {
            "kind": "cerebellum_beat",
            "beat": 3,
            "phase": 2,
            "phase_name": "cut",
            "phase_beat": 1,
            "phase_total": 2,
            "joints": {"bucket": 0.5},
            "bucket_rad": 0.5,
            "loaded": True,
            "loaded_once": True,
            "dump_ready": False,
            "payload_kg": 32.5,
            "vision_used": True,
        }
    )
    frame = np.zeros((72, 128, 3), dtype=np.uint8)
    state.apply(
        {
            "kind": "cerebellum_frame",
            "beat": 3,
            "images": {"front_camera": frame},
            "view": {"format": "jpeg", "data": "abc"},
        }
    )
    assert state.cerebellum["beat"] == 3
    assert state.cerebellum["phase_name"] == "cut"
    assert state.cerebellum["payload_kg"] == 32.5
    assert state.frames["front_camera"] is frame
    assert state.frames["view"]["data"] == "abc"
    assert state.frame_seq == 1

    state.apply(
        {
            "kind": "cerebellum_end",
            "ok": False,
            "reason": "not_unloaded",
            "result": {"ok": False, "reason": "not_unloaded", "beats": 9},
            "feedback": {
                "cycle_completed": True,
                "beats": 9,
                "loaded": True,
                "unloaded": False,
                "payload_before_kg": 0.0,
                "payload_after_kg": 60.0,
            },
        }
    )
    assert state.cerebellum["active"] is False
    assert state.cerebellum["reason"] == "not_unloaded"
    assert state.stages["execute"]["status"] == "failed"
    assert state.result is None
    state.apply(
        {"kind": "task_finished", "ok": False, "result": {"ok": False, "total_digs": 0}}
    )
    assert state.running is False
    assert state.result["total_digs"] == 0


def test_console_state_reset_clears_previous_cycle():
    state = ConsoleState()
    state.apply({"kind": "cerebellum_beat", "beat": 10, "phase": 6})
    state.apply({"kind": "cerebellum_frame", "images": {"front_camera": "x"}})
    state.reset()
    assert state.cerebellum["beat"] == 0
    assert state.frames == {}
    assert len(state.feedback) == 0


def test_episode_recorder_forwards_events_to_live_sink(tmp_path):
    from jiuwensymbiosis.agent.episode_trace import EpisodeRecorder

    seen = []
    recorder = EpisodeRecorder(
        tmp_path / "episode.jsonl",
        episode_id="live-test",
        query="挖一斗",
        on_event=seen.append,
    )
    recorder.intent(ok=True, intent={"task_class": "dig_dump"})
    recorder.close()
    assert any(event.get("type") == "intent" for event in seen)
    assert any(event.get("type") == "outcome" for event in seen)


def test_console_state_handles_idle_bridge_preview():
    state = ConsoleState()
    frame = np.zeros((72, 128, 3), dtype=np.uint8)
    state.apply(
        {
            "kind": "preview",
            "connected": True,
            "view": {"format": "jpeg", "data": "abc"},
            "images": {"front_camera": frame},
            "material": {"kg": 12.5, "loaded": True},
            "joints": {"bucket": 1.2},
        }
    )
    assert state.sim["connected"] is True
    assert state.sim["payload_kg"] == 12.5
    assert state.sim["loaded"] is True
    assert state.sim["joints"]["bucket"] == 1.2
    assert state.frames["view"]["data"] == "abc"
    assert state.frames["front_camera"] is frame
    assert state.frame_seq == 2
    state.apply({"kind": "preview", "connected": False, "error": "refused"})
    assert state.sim["connected"] is False
    assert state.sim["error"] == "refused"


def test_console_state_tracks_ik_phases():
    state = ConsoleState()
    state.apply(
        {
            "kind": "run_started",
            "query": "test ik",
            "engine": "ik",
        }
    )
    assert state.engine == "ik"
    state.apply(
        {
            "kind": "cerebellum_start",
            "engine": "ik",
            "operation": "dig",
            "phase_names": ["准备姿态", "接近挖点", "入土"],
            "dig_point": [4.5, -2.5, 1.3],
            "dump_point": [2.0, 4.5, 3.0],
        }
    )
    state.apply({"kind": "ik_phase", "name": "准备姿态"})
    state.apply({"kind": "ik_phase", "name": "接近挖点"})
    assert state.cerebellum["engine"] == "ik"
    assert state.cerebellum["phase"] == 1
    assert state.cerebellum["ik_phases"][0]["status"] == "done"
    assert state.cerebellum["ik_phases"][1]["status"] == "running"
    state.apply(
        {
            "kind": "cerebellum_end",
            "engine": "ik",
            "ok": True,
            "result": {"ok": True, "cycle_s": 12.3, "tip_error_m": 0.02},
        }
    )
    assert state.cerebellum["active"] is False
    assert state.cerebellum["ik_phases"][1]["status"] == "done"
    assert state.stages["execute"]["status"] == "done"


def test_console_state_marks_fallback_stage_as_warn():
    state = ConsoleState()
    state.apply({"kind": "run_started", "query": "把土堆挖一斗倒到左边", "engine": "ik"})
    state.apply({"kind": "brain_stage", "stage": "spatial", "status": "started"})
    state.apply(
        {
            "type": "spatial_decision",
            "plan": None,
            "reason": "dig agent LLM call failed after 3 attempts: SSL EOF",
        }
    )
    assert state.stages["spatial"]["status"] == "failed"
    state.apply(
        {
            "kind": "brain_stage",
            "stage": "spatial",
            "status": "fallback",
            "note": "空间智能体暂不可用，编译器改用确定性候选挖点继续",
        }
    )
    stage = state.stages["spatial"]
    assert stage["status"] == "warn"
    assert stage["detail"] == ["空间智能体暂不可用，编译器改用确定性候选挖点继续"]
    assert stage["ended_at"] is not None
    assert state.view_preset == "overview"


def test_console_state_environment_reset_clears_and_logs():
    state = ConsoleState()
    state.engine = "ik"
    state.view_preset = "close"
    state.apply({"kind": "run_started", "query": "挖一斗", "engine": "ik"})
    state.apply({"kind": "cerebellum_start", "engine": "ik", "operation": "dig"})
    seq = state.log_seq
    state.apply({"kind": "environment_reset", "status": "done", "ok": True})
    assert state.running is False and state.result is None
    assert state.engine == "ik" and state.view_preset == "close"
    assert state.cerebellum.get("active") is False
    assert state.log_seq > seq
    assert any("实验环境已重置" in line for line in state.feedback)
