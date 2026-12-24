# -*- coding: utf-8 -*-
"""全链路去写死（P0/P1/P2）单元测试：任务形态/重委托/分批缝/意图开放字段。

对应"换任务类不许改代码"的泛化判据——这里把 run.py 流程胶水的纯函数
判定逐个钉住。
"""

from __future__ import annotations

from types import SimpleNamespace

from jiuwensymbiosis.agent.fast.planner import (
    _format_intent_details,
    _loop_get_terrain_used,
    _validate_parsed,
)
from jiuwensymbiosis.agent.run import (
    _batch_hint_for,
    _deterministic_fallback_plan,
    _dig_sector_from_intent,
    _ensure_home_head,
    _find_batch_cut,
    _is_clear_task,
    _is_work_task,
    _limit_segment_scoops,
    _narrow_for_policy_only,
    _normalize_relocate,
    _requested_dig_count,
    _scene_compact,
    _should_redelegate_spatial,
    _snap_spatial_points_to_candidates,
    _verify_done_evidence,
)

# ---------------------------------------------------------------- P0-1 任务形态


def test_is_work_task_trusts_intent_task_class():
    assert _is_work_task("dig", "") is True
    assert _is_work_task("trench", "") is True
    assert _is_work_task("level", "") is True  # 自定标签都算作业
    assert _is_work_task("MOVE", "") is False  # 大小写归一
    assert _is_work_task("move", "把土堆挖两斗") is False  # 信意图，不看动词


def test_is_work_task_falls_back_to_query_without_task_class():
    assert _is_work_task("", "把面前的土堆挖两斗") is True  # 旧行为：含"挖"
    assert _is_work_task("", "移动到左边十米") is False  # 旧行为：无"挖"


# ---------------------------------------------------------------- P0-2 重委托


def test_redelegate_falls_back_to_op_list_without_diagnosis():
    # 监督未启用/调用失败（无诊断）→ 旧 op 名单兜底
    assert _should_redelegate_spatial({"op": "dig", "params": {"dig_x_m": 1.0}}) is True
    assert _should_redelegate_spatial({"op": "dig_soil"}) is True
    assert _should_redelegate_spatial({"op": "dump_soil"}) is False  # 名单外
    assert _should_redelegate_spatial(None) is False


def test_check_points_enforces_calibrated_sector_and_z_floor():
    """编译期与 verify 读同一份标定表：出扇区/过深的字面挖点直接拒。"""
    from jiuwensymbiosis.agent.fast.planner import _check_points

    dig_reach = [1.0, 6.0, 3.8, 1.0, None, None]
    bearing = [330.0, 30.0]
    floor = [[4.8, 0.30], [5.0, 0.15], [5.2, 0.00], [5.4, 0.00], [5.6, 0.30]]

    out_of_sector = [{"op": "dig_soil", "params": {"dig_x_m": -4.503, "dig_y_m": -2.6, "dig_z_m": 0.0}}]  # 方位 210°
    msg = _check_points(out_of_sector, dig_reach, bearing_range=bearing, floor_table=floor)
    assert msg is not None and "机器可挖扇区" in msg

    too_deep = [{"op": "dig_soil", "params": {"dig_x_m": 5.0, "dig_y_m": 0.0, "dig_z_m": -0.5}}]  # r=5.0，下限 0.15
    msg = _check_points(too_deep, dig_reach, bearing_range=bearing, floor_table=floor)
    assert msg is not None and "可达下限" in msg and "分层" in msg

    in_band = [{"op": "dig_soil", "params": {"dig_x_m": 5.2, "dig_y_m": 0.0, "dig_z_m": 0.0}}]  # 碗底边界值 → 放行
    assert _check_points(in_band, dig_reach, bearing_range=bearing, floor_table=floor) is None


def test_scene_llm_needed():
    """场景 LLM 按需跳过：空间决策开启 + 有料堆事实 → 跳过（省 ~56 s）。"""
    from jiuwensymbiosis.agent.run import _scene_llm_needed

    assert _scene_llm_needed(has_terrain=True, spatial_agent=True) is False  # 跳过
    assert _scene_llm_needed(has_terrain=False, spatial_agent=True) is True  # 无料堆 → 要
    assert _scene_llm_needed(has_terrain=True, spatial_agent=False) is True  # 空间未开 → 要


def test_rule_diagnosis_classification():
    """诊断规则前置：常见失败免模型调用；载料不足按标定下限选快/慢路径。"""
    from jiuwensymbiosis.agent.run import _rule_diagnosis

    class Api:
        """有标定表的桩：z_floor_at 按 z_floor 表插值。"""

        def __init__(self, floor):
            self._floor = floor

        def z_floor_at(self, x, y):
            import math as m

            r = m.hypot(x, y)
            if r >= 5.2:
                return self._floor
            return 0.15

    api = Api(floor=0.3)
    # 载料不足 + 还有下探空间（z=1.2，下限 0.3）→ adjust_params（快路径）
    d = _rule_diagnosis(
        {
            "op": "dig",
            "error": "dig did not load the bucket — the cut was too shallow",
            "params": {"dig_x_m": 5.0, "dig_y_m": 1.0, "dig_z_m": 1.2},
        },
        api,
    )
    assert d["recovery"]["kind"] == "adjust_params"
    assert d["recovery"]["adjusted_params"]["dig_z_m"] == 0.95
    # 载料不足 + 已到下限（z=0.3 = 下限）→ change_strategy（走重委托）
    d2 = _rule_diagnosis(
        {
            "op": "dig",
            "error": "dig did not load the bucket",
            "params": {"dig_x_m": 5.3, "dig_y_m": 0.5, "dig_z_m": 0.3},
        },
        api,
    )
    assert d2["recovery"]["kind"] == "change_strategy"
    # 空斗卸料 → change_strategy
    d3 = _rule_diagnosis({"op": "dump_soil", "error": "bucket is empty — nothing to dump"}, api)
    assert d3["recovery"]["kind"] == "change_strategy"
    # 关节限位 → adjust_params
    d4 = _rule_diagnosis({"op": "dig", "error": "target outside configured limits"}, api)
    assert d4["recovery"]["kind"] == "adjust_params"
    # 无法判定 → None（交 LLM）
    assert _rule_diagnosis({"op": "dig", "error": "unknown weirdness"}, api) is None
    assert _rule_diagnosis(None, api) is None


def test_rolling_task_loop_and_termination(monkeypatch):
    """滚动循环：段推进 / done 终止 / 无进展封顶——零斗数任务的循环语义。"""
    import jiuwensymbiosis.agent.run as run_mod
    from jiuwensymbiosis.agent.config import RobotAgentConfig

    cfg = RobotAgentConfig(rolling_planning=True, max_plan_segments=8, exec_mode="fastagent")
    session = SimpleNamespace(env=None, api=None)

    def fast(ok, goal_done=False, digs=1):
        return {
            "ok": ok,
            "goal_done": goal_done,
            "done_reason": "料堆已清" if goal_done else None,
            "digs_done": digs,
            "steps": [],
        }

    # 场景 1：第 2 段声明目标达成 → 循环终止，ok=True
    results = iter([fast(True), fast(True, goal_done=True, digs=0)])
    monkeypatch.setattr(run_mod, "run_fast_task", lambda *a, **kw: next(results))
    out = run_mod.run_rolling_task(session, "把土堆挖掉", cfg)
    assert out["ok"] is True and out["goal_done"] is True and out["segments"] == 2
    assert out["done_reason"] == "料堆已清"

    # 场景 2：第 1 段就 done → 1 段
    monkeypatch.setattr(run_mod, "run_fast_task", lambda *a, **kw: fast(True, goal_done=True, digs=0))
    out = run_mod.run_rolling_task(session, "x", cfg)
    assert out["segments"] == 1 and out["goal_done"] is True

    # 场景 3：零进展的段失败 → 换段重试一次；连续两段失败才如实终止 ok=False
    monkeypatch.setattr(run_mod, "run_fast_task", lambda *a, **kw: fast(False, digs=0))
    out = run_mod.run_rolling_task(session, "x", cfg)
    assert out["ok"] is False and out["segments"] == 2
    assert out["stopped_reason"] == "segment_failed"

    # 场景 3b：段内抛异常 → 按段失败处理，不炸整条循环
    def boom(*a, **kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(run_mod, "run_fast_task", boom)
    out = run_mod.run_rolling_task(session, "x", cfg)
    assert out["segments"] == 2 and out["stopped_reason"] == "segment_failed"
    assert "boom" in out["segment_results"][0]["reason"]

    # 场景 4：无进展（digs=0 且未 done）→ 连续两段才截停（单段可能只是挪机）
    monkeypatch.setattr(run_mod, "run_fast_task", lambda *a, **kw: fast(True, digs=0))
    out = run_mod.run_rolling_task(session, "x", cfg)
    assert out["ok"] is False and out["segments"] == 2
    assert out["stopped_reason"] == "no_progress"

    # 场景 5：正常推进至段数上限（每段 1 斗）→ ok=True（预算跑完，未 done）
    def always_progress(*a, **kw):
        return fast(True, digs=1)

    monkeypatch.setattr(run_mod, "run_fast_task", always_progress)
    cfg_hi = RobotAgentConfig(rolling_planning=True, max_plan_segments=3, exec_mode="fastagent")
    out = run_mod.run_rolling_task(session, "x", cfg_hi)
    assert out["segments"] == 3 and out["ok"] is True and out["total_digs"] == 3
    assert out["completed"] is False and out["stopped_reason"] == "segment_cap"

    # 场景 6：连续两段空间决策失败（降级规则选点）→ 截停，任务不算完成
    def spatial_down(*a, **kw):
        return {**fast(True, digs=1), "spatial_failed": True}

    monkeypatch.setattr(run_mod, "run_fast_task", spatial_down)
    cfg_sf = RobotAgentConfig(rolling_planning=True, max_plan_segments=10, exec_mode="fastagent")
    out = run_mod.run_rolling_task(session, "x", cfg_sf)
    assert out["segments"] == 2 and out["stopped_reason"] == "spatial_unavailable"
    assert out["ok"] is False and out["completed"] is False

    # 场景 7：空间决策失败一次后恢复 → 连续计数清零，继续循环至 done
    seq = iter(
        [
            {**fast(True, digs=1), "spatial_failed": True},
            fast(True, digs=1),
            fast(True, goal_done=True, digs=0),
        ]
    )
    monkeypatch.setattr(run_mod, "run_fast_task", lambda *a, **kw: next(seq))
    out = run_mod.run_rolling_task(session, "x", cfg_sf)
    assert out["segments"] == 3 and out["goal_done"] is True
    assert out["stopped_reason"] == "goal_done"

    # 场景 8：blocked（当前约束下做不了，需挪机/放宽）→ 直接停，不换段重试
    monkeypatch.setattr(
        run_mod,
        "run_fast_task",
        lambda *a, **kw: {
            "ok": False,
            "blocked": True,
            "reason": "需挪机或放宽扇区",
            "digs_done": 0,
            "steps": [],
        },
    )
    out = run_mod.run_rolling_task(session, "x", cfg_sf)
    assert out["segments"] == 1 and out["stopped_reason"] == "blocked"
    assert out["blocked_reason"] == "需挪机或放宽扇区"
    assert out["ok"] is False and out["completed"] is False

    # 场景 9：blocked 带 relocate 且挪机成功 → 继续下一段（不算零进展/失败）
    relocated = {
        "ok": True,
        "blocked": True,
        "relocated": True,
        "relocate": {"dyaw_rad": 0.3, "dx_m": 0.0},
        "reason": "目标在可挖扇区外",
        "digs_done": 0,
        "steps": [],
    }
    seq = iter([relocated, fast(True, goal_done=True, digs=0)])
    monkeypatch.setattr(run_mod, "run_fast_task", lambda *a, **kw: next(seq))
    out = run_mod.run_rolling_task(session, "x", cfg_sf)
    assert out["segments"] == 2 and out["goal_done"] is True
    assert out["relocations"] == 1

    # 场景 10：挪机预算用尽 → run_fast_task 不再执行移动，blocked 收场
    cfg_cap = RobotAgentConfig(
        rolling_planning=True,
        max_plan_segments=10,
        max_relocations=1,
        exec_mode="fastagent",
    )
    denied = {
        "ok": False,
        "blocked": True,
        "relocated": False,
        "relocate_denied": True,
        "relocate": {"dyaw_rad": 0.3, "dx_m": 0.0},
        "reason": "目标在可挖扇区外",
        "digs_done": 0,
    }
    seen: list[dict] = []

    def cap_fast(*a, **kw):
        seen.append(kw)
        return relocated if len(seen) == 1 else denied

    monkeypatch.setattr(run_mod, "run_fast_task", cap_fast)
    out = run_mod.run_rolling_task(session, "x", cfg_cap)
    assert out["segments"] == 2 and out["stopped_reason"] == "relocate_cap"
    assert out["relocations"] == 1
    assert seen[1]["segment_context"]["allow_relocate"] is False


def test_execute_relocate_drives_move_via_executor(monkeypatch):
    """blocked 的 relocate 走 fast 路径同一 executor（护栏/能力门控生效）。"""
    import jiuwensymbiosis.agent.run as run_mod

    calls: list[tuple[str, dict]] = []

    class FakeExec:
        def __call__(self, op, params):
            calls.append((op, dict(params)))
            return {"ok": True}

    monkeypatch.setattr(run_mod, "build_robot_agent", lambda *a, **k: object())
    monkeypatch.setattr(run_mod, "_prime_fast_agent", lambda agent: None)
    monkeypatch.setattr(
        "jiuwensymbiosis.agent.fast.ability_exec.build_ability_executor",
        lambda agent: FakeExec(),
    )
    session = SimpleNamespace(api=SimpleNamespace(rotate_base=lambda **k: None, navigate_relative=lambda **k: None))
    ok, err = run_mod._execute_relocate(session, SimpleNamespace(), {"dyaw_rad": 0.4, "dx_m": 1.0})
    assert ok is True and err is None
    assert calls == [
        ("rotate_base", {"dyaw_rad": 0.4}),
        ("navigate_relative", {"dx_m": 1.0}),
    ]


def test_normalize_relocate_uses_target_bearing_and_radius():
    """目标点已知时，转角/前后距离由代码算：面向目标 + 把半径拉回可挖带。"""
    api = SimpleNamespace(
        env=SimpleNamespace(
            cfg=SimpleNamespace(
                reach_min_m=1.0,
                reach_max_m=6.0,
                dig_min_drag_radius_m=3.8,
                cut_length_m=1.0,
            )
        )
    )
    # r=5.5, bearing=-30°：转到正前方，半径在带内 → 只转不退
    move = _normalize_relocate({"dyaw_rad": -0.9, "dx_m": 2.0}, {"x_m": 4.763, "y_m": -2.75}, api)
    assert abs(move["dyaw_rad"] + 0.524) < 0.01
    assert move["dx_m"] == 0.0
    # r=3.5, bearing=0：太近 → 后退到 min+0.2=5.0
    move2 = _normalize_relocate({}, {"x_m": 3.5, "y_m": 0.0}, api)
    assert move2["dyaw_rad"] == 0.0
    assert move2["dx_m"] == -1.5


def test_execute_relocate_reports_executor_failure(monkeypatch):
    """执行器返回 ok=False 时不能再报 relocated=True。"""
    import jiuwensymbiosis.agent.run as run_mod

    class FakeExec:
        def __call__(self, op, params):
            return {"ok": False, "reason": "safety rail rejected"}

    monkeypatch.setattr(run_mod, "build_robot_agent", lambda *a, **k: object())
    monkeypatch.setattr(run_mod, "_prime_fast_agent", lambda agent: None)
    monkeypatch.setattr(
        "jiuwensymbiosis.agent.fast.ability_exec.build_ability_executor",
        lambda agent: FakeExec(),
    )
    session = SimpleNamespace(api=SimpleNamespace(rotate_base=lambda **k: None), env=None)
    ok, err = run_mod._execute_relocate(session, SimpleNamespace(), {"dyaw_rad": 0.4, "dx_m": 0.0})
    assert ok is False
    assert err and "safety rail" in err


def test_execute_relocate_detects_yaw_not_applied(monkeypatch):
    """执行器报成功但 base_pose 的 yaw 没变 → 如实失败（本次真机抓到的假成功）。"""
    import jiuwensymbiosis.agent.run as run_mod

    class FakeExec:
        def __call__(self, op, params):
            return {"ok": True}

    monkeypatch.setattr(run_mod, "build_robot_agent", lambda *a, **k: object())
    monkeypatch.setattr(run_mod, "_prime_fast_agent", lambda agent: None)
    monkeypatch.setattr(
        "jiuwensymbiosis.agent.fast.ability_exec.build_ability_executor",
        lambda agent: FakeExec(),
    )
    driver = SimpleNamespace(base_pose=lambda: {"x_m": 0.0, "y_m": 0.0, "yaw_rad": 0.0})
    env = SimpleNamespace(driver=driver, base_step_limits=(1.0, 0.7))
    session = SimpleNamespace(api=SimpleNamespace(rotate_base=lambda **k: None), env=env)
    ok, err = run_mod._execute_relocate(session, SimpleNamespace(), {"dyaw_rad": 0.4, "dx_m": 0.0})
    assert ok is False
    assert err and "did not take effect" in err


def test_execute_relocate_splits_per_command_limits(monkeypatch):
    """单条命令不能超过 base_step_limits；+0.84 rad 被 SafetyRail 拒的根因。"""
    import jiuwensymbiosis.agent.run as run_mod

    calls: list[tuple[str, dict]] = []

    class FakeExec:
        def __call__(self, op, params):
            calls.append((op, dict(params)))
            return {"ok": True}

    monkeypatch.setattr(run_mod, "build_robot_agent", lambda *a, **k: object())
    monkeypatch.setattr(run_mod, "_prime_fast_agent", lambda agent: None)
    monkeypatch.setattr(
        "jiuwensymbiosis.agent.fast.ability_exec.build_ability_executor",
        lambda agent: FakeExec(),
    )
    session = SimpleNamespace(
        api=SimpleNamespace(rotate_base=lambda **k: None, navigate_relative=lambda **k: None),
        env=SimpleNamespace(base_step_limits=(1.0, 0.7)),
    )
    ok, err = run_mod._execute_relocate(session, SimpleNamespace(), {"dyaw_rad": 1.6, "dx_m": 2.5})
    assert ok is True and err is None
    rots = [p["dyaw_rad"] for op, p in calls if op == "rotate_base"]
    navs = [p["dx_m"] for op, p in calls if op == "navigate_relative"]
    assert rots == [0.7, 0.7, 0.2] or abs(sum(rots) - 1.6) < 1e-6
    assert abs(sum(navs) - 2.5) < 1e-6
    assert all(abs(v) <= 0.7001 for v in rots)
    assert all(abs(v) <= 1.0001 for v in navs)


def test_machine_envelope_derives_dig_radius_band():
    """包络派生可挖半径带：拖切终点下限 → 挖点半径下限；relocate 的 dx 依据。"""
    from jiuwensymbiosis.agent.run import _machine_envelope

    api = SimpleNamespace(
        env=SimpleNamespace(
            cfg=SimpleNamespace(
                reach_min_m=1.0,
                reach_max_m=6.0,
                dig_min_drag_radius_m=3.8,
                cut_length_m=1.0,
            )
        )
    )
    envelope = _machine_envelope(api)
    assert envelope["dig_min_radius_m"] == 4.8
    assert envelope["dig_max_radius_m"] == 5.8


def test_machine_envelope_carries_the_policy_profile():
    """学习策略的训练分布随工作单下发：空间决策第一轮就能避开 OOD 点。"""
    from jiuwensymbiosis.agent.run import _machine_envelope

    profile = {
        "dig_radius_m": [4.65, 6.37],
        "dig_z_m": [-0.05, 0.55],
        "dump_box_m": {"x": [-0.5, 4.2], "y": [2.9, 6.0], "z": [1.3, 2.3]},
    }
    api = SimpleNamespace(
        env=SimpleNamespace(
            cfg=SimpleNamespace(
                reach_min_m=1.0,
                reach_max_m=6.0,
                dig_min_drag_radius_m=3.8,
                cut_length_m=1.0,
                policy={"name": "act215f", "profile": profile},
            )
        )
    )
    envelope = _machine_envelope(api)
    assert envelope["policy_profile"] == profile


def test_rolling_reuses_intent_and_last_dig_point(monkeypatch):
    """段间复用首段意图，并把上一段首挖点作为下一段候选排序的邻近参考。"""
    import jiuwensymbiosis.agent.run as run_mod
    from jiuwensymbiosis.agent.config import RobotAgentConfig

    cfg = RobotAgentConfig(rolling_planning=True, max_plan_segments=6, exec_mode="fastagent")
    session = SimpleNamespace(env=None, api=None)
    calls: list[dict] = []

    def fast(*a, **kw):
        calls.append(kw)
        if len(calls) == 1:
            return {
                "ok": True,
                "goal_done": False,
                "digs_done": 1,
                "intent": {"targets": ["soil pile"]},
                "spatial_plan": {"dig_points": [{"x_m": 5.0, "y_m": 1.0, "z_m": 0.2}]},
                "steps": [],
            }
        return {"ok": True, "goal_done": True, "done_reason": "cleared", "digs_done": 0, "steps": []}

    monkeypatch.setattr(run_mod, "run_fast_task", fast)
    out = run_mod.run_rolling_task(session, "把土堆挖掉", cfg)

    assert out["goal_done"] is True
    assert calls[0]["segment_mode"] is True
    assert calls[0]["intent_override"] is None
    assert calls[0]["segment_context"]["near_xy"] is None
    assert calls[1]["intent_override"] == {"targets": ["soil pile"]}
    assert calls[1]["segment_context"]["near_xy"] == (5.0, 1.0)


def test_rolling_summary_written(tmp_path, monkeypatch):
    """滚动级汇总（逐段对账 + 终止原因）落到 episodes/ 旁，进程退出不丢。"""
    import json
    from pathlib import Path

    import jiuwensymbiosis.agent.run as run_mod
    from jiuwensymbiosis.agent.config import RobotAgentConfig

    cfg = RobotAgentConfig(
        rolling_planning=True,
        max_plan_segments=4,
        exec_mode="fastagent",
        enable_episode_trace=True,
        workspace=str(tmp_path),
    )
    session = SimpleNamespace(env=None, api=None, name="fake")

    def fast(*a, **kw):
        return {
            "ok": True,
            "goal_done": True,
            "done_reason": "料堆已清",
            "done_verified": True,
            "digs_done": 0,
            "steps": [],
        }

    monkeypatch.setattr(run_mod, "run_fast_task", fast)
    out = run_mod.run_rolling_task(session, "把土堆挖掉", cfg, conversation_id="conv")

    assert out["rolling_path"]
    path = Path(out["rolling_path"])
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["outcome"]["goal_done"] is True
    assert data["outcome"]["done_verified"] is True
    assert data["outcome"]["stopped_reason"] == "goal_done"
    assert data["segments"][0]["segment"] == 1


def test_dig_sector_ignores_dump_direction():
    """卸料方位不是挖掘方位：'土倒到右边' 不应把作业线锁到右扇区。"""
    assert _dig_sector_from_intent({"details": {"action": "excavate", "disposal": "right"}}) is None
    assert _dig_sector_from_intent({"details": {"location": "正前方"}}) == (270.0, 90.0)
    assert _dig_sector_from_intent({"details": {"dig_side": "左侧"}}) == (0.0, 180.0)


def test_clear_task_detection():
    """清堆类才启用"离地高度"过滤；挖沟/移动不启用。"""
    assert _is_clear_task("把面前的土堆挖掉，土倒到右边", {}) is True
    assert _is_clear_task("把土清完", {}) is True
    assert _is_clear_task("在正前方挖一条沟", {}) is False
    assert _is_clear_task("移动到左边", {}) is False
    assert _is_clear_task("task", {"details": {"goal": "clear material"}}) is True


def test_done_evidence_checked_against_scene_stats():
    """done 的结构化依据对照实测统计：一致放行、不符退回、无统计如实标未核验。"""
    scene = {"surface_stats": {"z_max_m": 0.12, "z_mean_m": 0.03}}
    assert _verify_done_evidence({"z_max_m": 0.15}, scene)[0] is True
    verdict, why = _verify_done_evidence({"z_max_m": 0.9}, scene)
    assert verdict is False and "z_max_m" in why
    assert _verify_done_evidence(None, scene)[0] is False
    assert _verify_done_evidence({"z_mean_m": 0.03}, None)[0] is None
    assert _verify_done_evidence({"z_mean_m": 0.03}, {"surface_stats": {"z_max_m": None}})[0] is None
    # 清堆 done 引用的“可达区最高点”也是合法实测值
    scene_reach = {"surface_stats": {"z_max_m": 0.9, "reachable_z_max_m": 0.4}}
    assert _verify_done_evidence({"z_max_m": 0.4}, scene_reach)[0] is True
    assert _verify_done_evidence({"z_max_m": 0.9}, scene_reach)[0] is True
    assert _verify_done_evidence({"z_max_m": 0.65}, scene_reach)[0] is False


def test_scene_compact_carries_surface_stats():
    out = _scene_compact({"surface_stats": {"z_max_m": 1.2, "z_mean_m": 0.4}})
    assert out is not None and out["surface_stats"]["z_max_m"] == 1.2


def test_loop_get_terrain_detection():
    assert _loop_get_terrain_used([{"op": "dig"}]) is False
    raw = [{"loop": {"detect": {"op": "get_terrain"}, "bind": "p", "body": [{"op": "dig"}]}}]
    assert _loop_get_terrain_used(raw) is True
    assert _loop_get_terrain_used([{"loop": {"detect": {"op": "locate_for_grasp"}}}]) is False


def test_rolling_tracks_goal_progress(monkeypatch):
    """段间把"相对首段最高点的下降量"带给空间决策——清场类 done 的量化依据。"""
    import jiuwensymbiosis.agent.run as run_mod
    from jiuwensymbiosis.agent.config import RobotAgentConfig

    cfg = RobotAgentConfig(rolling_planning=True, max_plan_segments=6, exec_mode="fastagent")
    session = SimpleNamespace(env=None, api=None)
    calls: list[dict] = []
    stats_seq = [1.6, 1.2, 0.1]

    def fast(*a, **kw):
        calls.append(kw)
        idx = len(calls) - 1
        return {
            "ok": True,
            "goal_done": idx == 2,
            "done_reason": "料已清" if idx == 2 else None,
            "digs_done": 2 if idx < 2 else 0,
            "scene_stats": {"z_max_m": stats_seq[idx], "z_mean_m": 0.2, "ground_ref_m": 0.1},
            "steps": [],
        }

    monkeypatch.setattr(run_mod, "run_fast_task", fast)
    out = run_mod.run_rolling_task(session, "把土堆挖掉", cfg)

    assert out["goal_done"] is True
    # 进度是"上一段结束时的实测"：段 1 后仍是初始值，段 2 后才体现下降
    p2 = calls[1]["segment_context"]["goal_progress"]
    assert p2["initial_z_max_m"] == 1.6 and p2["drop_m"] == 0.0
    p3 = calls[2]["segment_context"]["goal_progress"]
    assert p3["initial_z_max_m"] == 1.6 and p3["drop_m"] == 0.4
    assert p3["ground_ref_m"] == 0.1 and p3["height_above_ground_m"] == 1.1
    assert p3["drop_ratio"] == 0.25


def test_rolling_progress_prefers_reachable_stats(monkeypatch):
    """完成度优先用可达区最高点：全场 0.9 的不可达高点不再卡住 done。"""
    import jiuwensymbiosis.agent.run as run_mod
    from jiuwensymbiosis.agent.config import RobotAgentConfig

    cfg = RobotAgentConfig(rolling_planning=True, max_plan_segments=4, exec_mode="fastagent")
    session = SimpleNamespace(env=None, api=None)
    calls: list[dict] = []

    def fast(*a, **kw):
        calls.append(kw)
        idx = len(calls) - 1
        return {
            "ok": True,
            "goal_done": idx == 1,
            "done_reason": "可达区已清" if idx == 1 else None,
            "digs_done": 1 if idx == 0 else 0,
            "scene_stats": {
                "z_max_m": 0.9,
                "reachable_z_max_m": 0.4,
                "reachable_height_max_m": 0.3,
                "ground_ref_m": 0.0,
            },
            "steps": [],
        }

    monkeypatch.setattr(run_mod, "run_fast_task", fast)
    out = run_mod.run_rolling_task(session, "把土堆挖掉", cfg)
    assert out["goal_done"] is True
    p = calls[1]["segment_context"]["goal_progress"]
    assert p["initial_z_max_m"] == 0.4 and p["current_z_max_m"] == 0.4
    assert p["global_z_max_m"] == 0.9
    assert p["reachable_height_m"] == 0.3
    assert p["height_above_ground_m"] == 0.3


def test_dump_band_correction_offers_clamped_candidate():
    """卸点超带时给出确定性替代点（实弹：只给文字约束 LLM 6 次全败于 5.83）。"""
    from jiuwensymbiosis.agent.fast.planner import _check_points

    dig_reach = [1.0, 6.0, 3.8, 1.0, None, None]
    plan = [{"op": "dump_soil", "params": {"dump_x_m": 3.0, "dump_y_m": -4.5, "dump_z_m": 3.0}}]
    # r = hypot(3.0, -4.5) = 5.41 在带内 → 不报错
    assert _check_points(plan, dig_reach) is None
    # r = 5.94：缩放到 5.4 的候选点出现在纠正文本里
    far = [{"op": "dump_soil", "params": {"dump_x_m": 3.5, "dump_y_m": -4.75, "dump_z_m": 3.0}}]
    msg = _check_points(far, dig_reach)
    assert msg is not None and "合法替代" in msg
    assert "dump_x_m=" in msg and "dump_y_m=" in msg


def test_redelegate_is_diagnosis_driven():
    move = {
        "op": "dump_soil",
        "params": {"dump_x_m": 4.0, "dump_y_m": -1.0},
        "diagnosis": {"attribution": "就地无可行卸点", "recovery": {"kind": "move_machine"}},
    }
    assert _should_redelegate_spatial(move) is True  # 名单外的 op 也能重选点

    change = {
        "op": "navigate_relative",
        "params": {"dx_m": 1.0, "dyaw_rad": 0.2, "x_m": 2.0},
        "diagnosis": {"recovery": {"kind": "change_strategy"}},
    }
    assert _should_redelegate_spatial(change) is True

    retry = {
        "op": "dig",
        "params": {"dig_x_m": 1.0},
        "diagnosis": {"recovery": {"kind": "retry_same"}},
    }
    assert _should_redelegate_spatial(retry) is False  # 原样重试不值得重选点

    abort = {
        "op": "dig",
        "params": {"dig_x_m": 1.0},
        "diagnosis": {"recovery": {"kind": "abort"}},
    }
    assert _should_redelegate_spatial(abort) is False

    no_coords = {
        "op": "home",
        "params": {},
        "diagnosis": {"recovery": {"kind": "move_machine"}},
    }
    assert _should_redelegate_spatial(no_coords) is False  # 无坐标参数不重选点


# ---------------------------------------------------------------- P0-3 分批


def test_batch_hint_is_task_class_parameterized():
    dig_hint = _batch_hint_for("dig")
    assert "作业站点" in dig_hint and "get_terrain" in dig_hint
    move_hint = _batch_hint_for("move")
    assert "移动到任务指定位置" in move_hint and "作业站点" not in move_hint
    unknown = _batch_hint_for("trench")  # 未知作业类 → 通用作业里程碑
    assert "作业站点" in unknown
    generic = _batch_hint_for("")
    assert "第一个阶段目标" in generic
    cont = _batch_hint_for("dig", continuing=True)
    assert "任务尚未完成" in cont and "下一个里程碑" in cont


def test_find_batch_cut_follows_payload_contracts():
    """安全缝 = 载荷状态按契约数据推进（provides/invalidates），无 op 名单。"""

    def step(op: str):
        return SimpleNamespace(op=op)

    def meta(provides=(), invalidates=()):
        return SimpleNamespace(provides=tuple(provides), invalidates=tuple(invalidates))

    class Op:
        """模拟动作索引条目（op → 绑定方法，契约在 __tool_meta__ 上）。"""

        def __init__(self, m):
            self.__tool_meta__ = m

    index = {
        "get_terrain": Op(meta()),
        "dig_soil": Op(meta(provides=("payload.held",))),
        "dump_soil": Op(meta(provides=("payload.clear",))),
        "dig": Op(meta(provides=("payload.clear",))),
        "home": Op(meta(provides=("payload.clear",))),
    }

    steps = [step("get_terrain"), step("dig_soil")]
    assert _find_batch_cut(steps, action_index=index) == 1  # 裁掉持料尾
    assert _find_batch_cut([step("dig_soil"), step("dig_soil")], action_index=index) == 1
    # 复合链完整收尾：get_terrain → dig_soil → dump_soil → home，批末 clear，不裁
    chain = [step("get_terrain"), step("dig_soil"), step("dump_soil"), step("home")]
    assert _find_batch_cut(chain, action_index=index) == 4
    # LoopStep（无 op）状态不变：跟在收尾步之后仍安全
    assert _find_batch_cut([step("dig_soil"), SimpleNamespace(detect_op="x")], action_index=index) == 1
    assert _find_batch_cut([step("dig"), SimpleNamespace(detect_op="x")], action_index=index) == 2
    assert _find_batch_cut([], action_index=index) == 0  # 空批原样（批循环已先挡掉）
    # 至少保留一步：整批无安全前缀时照常执行（状态由 ExecutionMemory 承载）
    assert _find_batch_cut([step("dig_soil")], action_index=index) == 1
    # 无契约索引 → 无法判定，整批放行（parse_sequence 已校验 requires）
    assert _find_batch_cut([step("dig_soil"), step("dump_soil")], action_index=None) == 2


# ---------------------------------------------------------------- P1 意图开放字段


def test_validate_parsed_passes_task_class_and_details():
    intent = _validate_parsed({"targets": ["soil pile"], "task_class": " Trench ", "details": {"depth_m": 0.5}})
    assert intent["task_class"] == "trench"
    assert intent["details"] == {"depth_m": 0.5}
    missing = _validate_parsed({"targets": ["x"]})
    assert missing["task_class"] == ""
    assert missing["details"] is None
    bad = _validate_parsed({"targets": [], "task_class": 123, "details": ["not", "a", "dict"]})
    assert bad["task_class"] == ""
    assert bad["details"] is None


def test_spatial_plan_block_declares_single_authority():
    """双挖点源冗余的收尾：方案表存在时它是唯一权威源；z 禁绑 get_terrain。"""
    from jiuwensymbiosis.agent.fast.planner import _format_spatial_plan

    block = _format_spatial_plan(
        {"dig_points": [{"x_m": 4.8, "y_m": 2.0, "z_m": 1.6}], "dump_points": [], "reasons": "沿线可行"}
    )
    assert "唯一权威来源" in block
    assert "不要把 z 绑定到 get_terrain" in block
    assert "执行器会读该点实时地表" in block
    assert "挖点#1" in block  # 表内容照常渲染


def test_format_intent_details_renders_block():
    block = _format_intent_details({"depth_m": 0.5, "target_z_m": 1.2})
    assert "【意图要点" in block and "depth_m" in block
    assert _format_intent_details(None) == ""
    assert _format_intent_details({}) == ""
    assert _format_intent_details("not a dict") == ""


def test_policy_only_narrows_compiler_vocabulary_and_skills():
    """IK vs ACT 对照：词表只留 act_exec，脚本化挖掘技能不再进编译提示。"""
    index = {"act_exec": object(), "dig": object(), "dig_soil": object(), "dump_soil": object(), "home": object()}
    skills = [
        {"name": "excavate"},
        {"name": "excavate_act"},
        {"name": "dig_trench"},
        {"name": "transport"},
    ]
    narrowed, kept = _narrow_for_policy_only(index, skills)
    assert set(narrowed) == {"act_exec", "home"}
    assert [skill["name"] for skill in kept] == ["excavate_act", "transport"]


def test_spatial_plan_snaps_to_candidate_menu_and_keeps_spacing():
    """LLM 改写 z / 写两个近点会被候选菜单纠正（ACT 两斗不挖同一个坑）。"""
    plan = {
        "plan": {
            "dig_points": [
                {"x_m": 4.9, "y_m": 0.58, "z_m": 0.45},
                {"x_m": 5.0, "y_m": 0.70, "z_m": 0.50},
            ]
        }
    }
    candidates = [
        {"x_m": 5.0, "y_m": 0.6, "z_m": 0.55},
        {"x_m": 5.0, "y_m": 1.6, "z_m": 0.50},
    ]
    changed = _snap_spatial_points_to_candidates(plan, candidates)
    points = plan["plan"]["dig_points"]
    assert changed == 2
    assert (points[0]["x_m"], points[0]["y_m"], points[0]["z_m"]) == (5.0, 0.6, 0.55)
    assert (points[1]["x_m"], points[1]["y_m"], points[1]["z_m"]) == (5.0, 1.6, 0.50)


def test_ensure_home_head_prepends_one_home_for_act():
    from jiuwensymbiosis.agent.fast.sequence import ActionStep

    steps = [ActionStep("act_exec", {"dig_x_m": 5.0})]
    out = _ensure_home_head(steps)
    assert [s.op for s in out] == ["home", "act_exec"]
    assert [s.op for s in _ensure_home_head(out)] == ["home", "act_exec"]
    assert _ensure_home_head([]) == []


def test_requested_dig_count_reads_only_dig_or_carry_intents():
    assert _requested_dig_count({"task_class": "dig_dump", "count": 2, "details": {"scoops": 2}}) == 2
    assert _requested_dig_count({"task_class": "dig_load", "intent": "carry", "count": 1}) == 1
    assert _requested_dig_count({"intent": "carry", "details": {"scoop_count": 3}}) == 3
    assert _requested_dig_count({"task_class": "dig_dump", "details": {"loads": 1}}) == 1
    assert _requested_dig_count({"task_class": "dig_dump", "details": {"loads": 2}}) == 2
    # Non-dig task counts are not scoop counts.
    assert _requested_dig_count({"task_class": "move", "count": 2}) is None
    assert _requested_dig_count({"task_class": "dig_dump"}) is None
    assert _requested_dig_count({"task_class": "dig_dump", "count": "two"}) is None
    # A bare count on another dig class (e.g. trench) is not a scoop count.
    assert _requested_dig_count({"task_class": "dig_trench", "count": 2}) is None
    assert _requested_dig_count(None) is None
    # Intent parse failed (empty intent / task_class) but the raw task names N 斗:
    # the rolling loop still stops at the requested scoop count.
    assert _requested_dig_count({"targets": []}, "把土堆挖一斗倒到左边") == 1
    assert _requested_dig_count({"targets": []}, "把土堆挖2斗倒到右边") == 2
    assert _requested_dig_count({"targets": []}, "把土堆挖两斗倒到左边") == 2
    assert _requested_dig_count({"task_class": "move"}, "把土堆挖一斗倒到左边") is None


def test_rolling_stops_when_requested_digs_done_even_if_segment_failed(monkeypatch):
    """挖两斗：第 2 斗成功后同段后续步骤失败（ok=False）也应立即 goal_done，不再开第三斗。"""
    import jiuwensymbiosis.agent.run as run_mod
    from jiuwensymbiosis.agent.config import RobotAgentConfig

    cfg = RobotAgentConfig(rolling_planning=True, max_plan_segments=8, exec_mode="fastagent")
    session = SimpleNamespace(env=None, api=None)
    calls = []

    def fast(*a, **kw):
        calls.append(1)
        if len(calls) == 1:
            return {
                "ok": False,
                "goal_done": False,
                "digs_done": 2,
                "intent": {"task_class": "dig_dump", "count": 2, "details": {"scoops": 2}},
                "steps": [],
            }
        return {"ok": True, "goal_done": False, "digs_done": 1, "steps": []}

    monkeypatch.setattr(run_mod, "run_fast_task", fast)
    out = run_mod.run_rolling_task(session, "把面前的土堆挖两斗，倒到左边", cfg)
    assert out["goal_done"] is True and out["ok"] is True
    assert out["done_reason"].startswith("完成 2/2")
    assert out["segments"] == 1
    assert len(calls) == 1


def test_limit_segment_scoops_keeps_one_cycle_and_home():
    steps = [
        SimpleNamespace(op="home"),
        SimpleNamespace(op="act_exec"),
        SimpleNamespace(op="get_terrain"),
        SimpleNamespace(op="act_exec"),
        SimpleNamespace(op="home"),
    ]
    trimmed = _limit_segment_scoops(steps, 1)
    assert [s.op for s in trimmed] == ["home", "act_exec", "home"]
    assert [s.op for s in _limit_segment_scoops(steps, 2)] == [
        "home",
        "act_exec",
        "get_terrain",
        "act_exec",
        "home",
    ]


def test_deterministic_fallback_plan_uses_spatial_table_and_engine_actions():
    plan = {
        "dig_points": [{"x_m": 5.0, "y_m": -1.5, "z_m": 1.393}],
        "dump_points": [{"x_m": 1.5, "y_m": 4.0, "z_m": 3.5}],
    }
    act = _deterministic_fallback_plan(plan, {"act_exec": object(), "home": object()})
    assert act == [
        {
            "op": "act_exec",
            "params": {
                "dig_x_m": 5.0,
                "dig_y_m": -1.5,
                "dump_x_m": 1.5,
                "dump_y_m": 4.0,
                "dig_z_m": 1.393,
                "dump_z_m": 3.5,
            },
        },
        {"op": "home", "params": {}},
    ]
    ik = _deterministic_fallback_plan(plan, {"dig": object()})
    assert [s["op"] for s in ik] == ["dig"]
    assert _deterministic_fallback_plan(plan, {"move_base": object()}) is None
    assert _deterministic_fallback_plan(None, {"act_exec": object()}) is None


def test_rolling_continues_after_partial_progress_until_two_scoops(monkeypatch):
    """第 2 段挖了 1 斗但段末多余步骤失败：不能判段失败停掉，应继续第 3 段。"""
    import jiuwensymbiosis.agent.run as run_mod
    from jiuwensymbiosis.agent.config import RobotAgentConfig

    cfg = RobotAgentConfig(
        rolling_planning=True,
        max_plan_segments=8,
        max_failed_segments=2,
        exec_mode="fastagent",
    )
    session = SimpleNamespace(env=None, api=None)
    calls = []

    def fast(*a, **kw):
        calls.append(1)
        if len(calls) == 1:
            return {
                "ok": False,
                "goal_done": False,
                "digs_done": 0,
                "intent": {"task_class": "dig", "details": {"scoops": 2}},
                "reason": "compile_failed: transient LLM failure",
            }
        if len(calls) == 2:
            return {
                "ok": False,
                "goal_done": False,
                "digs_done": 1,
                "intent": {"task_class": "dig", "details": {"scoops": 2}},
                "reason": "dig_above_surface",
            }
        return {
            "ok": True,
            "goal_done": False,
            "digs_done": 1,
            "intent": {"task_class": "dig", "details": {"scoops": 2}},
        }

    monkeypatch.setattr(run_mod, "run_fast_task", fast)
    out = run_mod.run_rolling_task(session, "把土堆挖两斗倒到左边", cfg)
    assert len(calls) == 3
    assert out["ok"] is True and out["goal_done"] is True
    assert out["total_digs"] == 2
    assert out["done_reason"].startswith("完成 2/2")


def test_deterministic_fallback_plan_splits_far_destination_move():
    plan = {
        "dig_points": [{"x_m": 5.0, "y_m": -1.5, "z_m": 1.393}],
        "dump_points": [{"x_m": 0.0, "y_m": 5.0, "z_m": 3.5}],
    }
    action_index = {
        "dig_soil": object(),
        "dump_soil": object(),
        "rotate_base": object(),
        "navigate_relative": object(),
        "home": object(),
    }
    steps = _deterministic_fallback_plan(
        plan,
        action_index,
        {"task_class": "dig_dump", "details": {"scoops": 1}},
        destination_world=[0.0, 8.0],
        base_pose={"x_m": 0.0, "y_m": 0.0, "yaw_rad": 0.0},
        base_step_limits=(1.0, 0.7),
    )
    ops = [s["op"] for s in steps]
    assert ops[0] == "dig_soil" and ops[-2] == "dump_soil" and ops[-1] == "home"
    assert ops.count("rotate_base") == 3 and ops.count("navigate_relative") == 3
    assert abs(sum(s["params"]["dyaw_rad"] for s in steps if s["op"] == "rotate_base") - 1.5708) < 0.01
    assert abs(sum(s["params"]["dx_m"] for s in steps if s["op"] == "navigate_relative") - 3.0) < 0.05
    dump = [s for s in steps if s["op"] == "dump_soil"][0]["params"]
    assert abs(dump["dump_x_m"] - 5.0) < 0.05 and abs(dump["dump_y_m"]) < 0.05


def test_estimate_plan_steps_uses_valid_dig_point_for_far_anchor():
    from jiuwensymbiosis.agent.run import _estimate_plan_steps

    est = _estimate_plan_steps(
        {"x_m": 0.0, "y_m": 0.0, "yaw_rad": 0.0},
        [0.0, 8.0],
        [{"x_m": 4.258, "y_m": -2.016, "z_m": 1.393}],
        (1.0, 0.7),
        (1.0, 6.0, 3.8, 1.0),
        dig_point=(5.0, -1.5, 1.393),
    )
    assert est == 10  # 4 fixed + 3 rotate + 3 advance, below the batching threshold
