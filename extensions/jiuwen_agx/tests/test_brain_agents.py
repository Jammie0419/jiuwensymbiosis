# -*- coding: utf-8 -*-
"""大脑智能体化（阶段 2-4）单元测试。

覆盖：任务无关地形原语（terrain_tools）、场景理解智能体（scene_agent）、
执行监督智能体（supervisor_agent）、spatial agent 的 route_options 工具、
统一场景表示（api.scan_workface）、config 开关与失败反馈诊断渲染。
测试里的地形全是合成网格——不需要仿真后端，也不指向任何任务类。
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

import jiuwen_agx.agx_excavator.brain.terrain_tools as tt
from jiuwen_agx.agx_excavator.brain import scene_agent, supervisor_agent
from jiuwen_agx.agx_excavator.brain.spatial_agent import run_spatial_agent

# ---------------------------------------------------------------- 合成地形


def make_grid(step: float = 0.5, extent: float = 4.0) -> tt.HeightGrid:
    """本底 0.3+0.05x 的缓坡面 + 料堆(+1.2 @ (3,2)) + 坑(-0.8 @ (-3,-2))。"""
    n = int(extent * 2 / step) + 1
    pts = []
    for j in range(n):
        for i in range(n):
            x = -extent + i * step
            y = -extent + j * step
            z = 0.3 + 0.05 * x
            z += 1.2 * math.exp(-((x - 3.0) ** 2 + (y - 2.0) ** 2) / 1.5)
            z -= 0.8 * math.exp(-((x + 3.0) ** 2 + (y + 2.0) ** 2) / 1.5)
            pts.append({"x": round(x, 3), "y": round(y, 3), "z": round(z, 4)})
    return tt.grid_from_points(pts, step_m=step)


def make_two_level_grid(step: float = 0.5, extent: float = 3.0) -> tt.HeightGrid:
    """x<0 低台（z=0.2），x≥0 高台（z=1.2）——一条 1.0 m 的台阶。"""
    n = int(extent * 2 / step) + 1
    pts = [
        {
            "x": round(-extent + i * step, 3),
            "y": round(-extent + j * step, 3),
            "z": 0.2 if -extent + i * step < 0 else 1.2,
        }
        for j in range(n)
        for i in range(n)
    ]
    return tt.grid_from_points(pts, step_m=step)


# ---------------------------------------------------------------- terrain_tools


def test_grid_from_points_and_ascii():
    g = make_grid()
    assert g.rows == 17 and g.cols == 17
    art = tt.ascii_render(g)
    lines = art.splitlines()
    assert len(lines) == g.rows
    assert "?" not in art  # 合成网格无空洞
    assert set(art) - {"\n"} <= set(" .:-=+*#%@")
    assert len(set(art)) > 1  # 有高低起伏


def test_surface_stats_and_slope():
    g = make_grid()
    stats = tt.surface_stats(g)
    assert stats["z_min_m"] < stats["z_mean_m"] < stats["z_max_m"]
    assert 0.0 < stats["coverage"] <= 1.0
    slope = tt.slope_grid(g)
    flat = slope[0][0]
    assert flat is not None and flat < 10.0  # 缓坡本底


def test_extrema_find_pile_and_pit():
    g = make_grid()
    top = tt.extrema(g, k=3, mode="max")[0]
    assert math.hypot(top["x_m"] - 3.0, top["y_m"] - 2.0) < 1.0
    bottom = tt.extrema(g, k=3, mode="min")[0]
    assert math.hypot(bottom["x_m"] + 3.0, bottom["y_m"] + 2.0) < 1.0


def test_profile_and_segment_line():
    g = make_grid()
    prof = tt.profile(g, (-4, -4), (4, 4), n=48)
    assert len(prof["samples"]) == 48
    assert prof["z_max_m"] > prof["z_min_m"]
    seg = tt.segment_line((0, 0), (3, 0), 1.0)
    assert len(seg) == 4 and seg[0] == [0.0, 0.0] and seg[-1] == [3.0, 0.0]


def test_flow_path_descends():
    g = make_grid()
    res = tt.flow_path(g, 3.0, 2.0)  # 从堆顶出发
    assert res["ok"] is True
    assert res["total_drop_m"] > 0.8
    assert len(res["path"]) > 5
    # 路径逐点不升高
    zs = [p["z_m"] for p in res["path"]]
    assert all(b <= a + 1e-6 for a, b in zip(zs, zs[1:], strict=False))


def test_route_options_generic_corridors():
    g = make_grid()
    res = tt.route_options(g, (-3, -2), (3, 2), k=3)
    assert res["ok"] is True
    assert len(res["options"]) >= 1
    kinds = {o["kind"] for o in res["options"]}
    assert "straight" in kinds
    assert kinds <= {"straight", "gentlest", "lowest"}
    for opt in res["options"]:
        assert opt["cost"] >= opt["length_m"]
        for x, y in opt["waypoints_m"]:
            assert g.covers(x, y)
    # 端点高度未知 → 显式失败而不是编坐标
    bad = tt.route_options(g, (-100, -100), (0, 0))
    assert bad["ok"] is False


def test_connectivity_downhill_only():
    g = make_two_level_grid()
    up = tt.connectivity(g, (-2, 0), (2, 0))  # 低台 → 高台：要爬台阶
    down = tt.connectivity(g, (2, 0), (-2, 0))  # 高台 → 低台：下行
    assert up["ok"] is False
    assert down["ok"] is True
    assert down["drop_m"] == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------- scene_agent


def test_scene_agent_parses_regions(monkeypatch):
    canned = (
        '{"summary": "东北高西南低，东北角有一堆，西南有坑", '
        '"regions": [{"type": "料堆", "bbox_m": [2, 1, 4, 3], "note": "最高区"}, '
        '{"type": "坑洼", "bbox_m": [-4, -3, -2, -1]}]}'
    )
    monkeypatch.setattr(scene_agent, "_llm", lambda *a, **kw: canned)
    scene = {
        "grid": {
            "ascii": "..",
            "x0_m": -4.0,
            "y0_m": -4.0,
            "dx_m": 0.5,
            "rows": 17,
            "cols": 17,
        }
    }
    res = scene_agent.run_scene_agent(
        query="x", scene=scene, api_base="http://x", api_key="", model_name="m"
    )
    assert res["ok"] is True
    assert "堆" in res["summary"] and "坑" in res["summary"]
    assert len(res["regions"]) == 2
    assert res["regions"][0]["bbox_m"] == [2.0, 1.0, 4.0, 3.0]


def test_scene_agent_clips_and_drops_bad_regions(monkeypatch):
    canned = (
        '{"summary": "s", "regions": ['
        '{"type": "坡", "bbox_m": [0, 0, 99, 99]}, '  # 越界 → 裁剪
        '{"type": "", "bbox_m": [0, 0, 1, 1]}, '  # 无类型 → 丢弃
        '{"type": "坑", "bbox_m": "bad"}]}'  # bbox 非法 → 丢弃
    )
    monkeypatch.setattr(scene_agent, "_llm", lambda *a, **kw: canned)
    scene = {
        "grid": {
            "ascii": "..",
            "x0_m": -4.0,
            "y0_m": -4.0,
            "dx_m": 0.5,
            "rows": 17,
            "cols": 17,
        }
    }
    res = scene_agent.run_scene_agent(
        query="x", scene=scene, api_base="http://x", api_key="", model_name="m"
    )
    assert res["ok"] is True
    assert len(res["regions"]) == 1
    assert res["regions"][0]["bbox_m"] == [0.0, 0.0, 4.0, 4.0]  # 界内角保留、界外角裁掉


def test_scene_agent_degrades_on_bad_json(monkeypatch):
    monkeypatch.setattr(scene_agent, "_llm", lambda *a, **kw: "不是 JSON")
    scene = {
        "grid": {
            "ascii": "..",
            "x0_m": -4.0,
            "y0_m": -4.0,
            "dx_m": 0.5,
            "rows": 3,
            "cols": 3,
        }
    }
    res = scene_agent.run_scene_agent(
        query="x", scene=scene, api_base="http://x", api_key="", model_name="m"
    )
    assert res["ok"] is False


# ---------------------------------------------------------------- supervisor_agent


def test_supervisor_diagnoses_with_enum_kind(monkeypatch):
    canned = (
        '{"attribution": "挖点离履带过近，跌破拖切下限", '
        '"recovery": {"kind": "move_machine", "hint": "后退约 1 m 再挖"}}'
    )
    monkeypatch.setattr(supervisor_agent, "_llm", lambda *a, **kw: canned)
    res = supervisor_agent.run_diagnosis_agent(
        failure={
            "op": "dig",
            "error_code": "E_DRAG",
            "error": "too close",
            "params": {"dig_x_m": 1.2},
        },
        history=[],
        api_base="http://x",
        api_key="",
        model_name="m",
    )
    assert res["ok"] is True
    assert res["recovery"]["kind"] == "move_machine"
    assert "拖切" in res["attribution"]


def test_supervisor_rejects_bad_kind_then_corrects(monkeypatch):
    replies = iter(
        [
            '{"attribution": "a", "recovery": {"kind": "teleport", "hint": "h"}}',
            '{"attribution": "a", "recovery": {"kind": "adjust_params", "hint": "h", "adjusted_params": {"dig_z_m": 0.1}}}',
        ]
    )
    monkeypatch.setattr(supervisor_agent, "_llm", lambda *a, **kw: next(replies))
    res = supervisor_agent.run_diagnosis_agent(
        failure={"op": "dig", "error": "x"},
        api_base="http://x",
        api_key="",
        model_name="m",
    )
    assert res["ok"] is True
    assert res["recovery"]["kind"] == "adjust_params"
    assert res["recovery"]["adjusted_params"] == {"dig_z_m": 0.1}


def test_supervisor_receives_task_context(monkeypatch):
    """诊断必须带任务语义：平地挖沟失败时，归因不能按挖堆先验误判（实弹教训）。"""
    captured: list[str] = []

    def fake_llm(messages, **kw):
        captured.append(messages[-1]["content"])
        return (
            '{"attribution": "dig_z 绑到了料堆顶，平地任务切空气", '
            '"recovery": {"kind": "adjust_params", "hint": "z 改用方案表值"}}'
        )

    monkeypatch.setattr(supervisor_agent, "_llm", fake_llm)
    res = supervisor_agent.run_diagnosis_agent(
        failure={"op": "dig", "error": "no load", "params": {"dig_x_m": -1.5}},
        task={
            "query": "在平地上挖一条三米长的沟",
            "task_class": "trench",
            "details": {"length_m": 3.0},
        },
        api_base="http://x",
        api_key="",
        model_name="m",
    )
    assert res["ok"] is True
    assert res["recovery"]["kind"] == "adjust_params"
    payload = captured[0]
    assert "在平地上挖一条三米长的沟" in payload
    assert "trench" in payload


def test_verify_dig_point_rejects_below_calibrated_z_floor():
    """机器事实：可达下限随半径抬高（标定表）——过深的挖点规划期就拒。"""

    def surface(pts):
        return [0.0 for _ in pts]  # 平地

    api = _fake_api_with_surface(surface)
    api.env.cfg.dig_z_floor_at_radius_m = [[4.8, 0.0], [5.2, 0.15], [5.6, 0.35]]

    bad = api.verify_dig_point(5.2, 0.0, -0.5)  # r=5.2，z 低于标定下限 0.15
    assert bad["ok"] is False
    assert any("可达下限" in r and "分层" in r for r in bad["reasons"])

    edge = api.verify_dig_point(5.0, 0.0, 0.05)  # r=5.0 插值下限 0.075 → 0.05 过深
    assert edge["ok"] is False

    good = api.verify_dig_point(5.2, 0.0, 0.2)  # 高于下限 → 放行
    assert good["ok"] is True
    on_pile = api.verify_dig_point(5.0, 2.0, 1.6)  # 料堆上的点远高于下限 → 放行
    assert on_pile["ok"] is True


def test_candidate_dig_points_filters_by_calibrated_constraints():
    """候选菜单：确定性预筛（环带/扇区/入土下限），按料厚降序、彼此错开。"""
    import math as m

    from jiuwen_agx.agx_excavator.brain import terrain_tools as tt

    def surface(pts):
        out = []
        for x, y in pts:
            r = m.hypot(x, y)
            # 料堆峰在 (5.2, 0) 方位 0°；扇区外区域高度低
            peak = (
                1.9
                * m.exp(-(((m.degrees(m.atan2(y, x)) % 360) - 0) ** 2) / 800)
                * (r / 5.2)
            )
            out.append(round(0.1 + peak, 4))
        return out

    api = _fake_api_with_surface(surface)
    api.env.cfg.dig_min_drag_radius_m = 3.8  # 与 215F 实配一致 → 环带下限 4.8
    api.env.cfg.dig_bearing_range_deg = [330.0, 30.0]
    api.env.cfg.dig_z_floor_at_radius_m = [
        [4.8, 0.30],
        [5.0, 0.15],
        [5.2, 0.00],
        [5.4, 0.00],
        [5.6, 0.30],
    ]
    pts = []
    for j in range(25):
        for i in range(25):
            x = round(-6.0 + i * 0.5, 3)
            y = round(-6.0 + j * 0.5, 3)
            pts.append({"x": x, "y": y, "z": surface([(x, y)])[0]})
    api._scene_grid = tt.grid_from_points(pts, step_m=0.5)

    res = api.candidate_dig_points(max_n=6)
    assert res["ok"] is True
    cands = res["candidates"]
    assert 1 <= len(cands) <= 6
    zs = [c["z_m"] for c in cands]
    assert zs == sorted(zs, reverse=True)  # 按料厚降序
    for c in cands:
        r = m.hypot(c["x_m"], c["y_m"])
        assert 4.8 <= r <= 5.8  # 环带
        b = (m.degrees(m.atan2(c["y_m"], c["x_m"])) + 360.0) % 360.0
        assert (
            (330.0 - 1.0 <= b <= 30.0 + 1.0)
            if 330.0 <= 30.0
            else (b >= 329.0 or b <= 31.0)
        )  # 扇区（±1° 容差）
    # 彼此 ≥1 m
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            a, b2 = cands[i], cands[j]
            assert m.hypot(a["x_m"] - b2["x_m"], a["y_m"] - b2["y_m"]) >= 1.0

    # 清堆过滤：只留高出地面 ≥0.5 m 的点，地面薄土不进菜单
    filtered = api.candidate_dig_points(max_n=6, ground_ref_m=0.0, min_height_m=0.5)
    assert filtered["ok"] is True
    assert filtered["candidates"]
    assert all(c["height_m"] >= 0.5 for c in filtered["candidates"])


def test_boundary_ground_ref_ignores_center_pile():
    """地面参考取边界环中位数：中心料堆不影响，坑洞也不会把地面拉低。"""
    import jiuwen_agx.agx_excavator.brain.terrain_tools as tt

    pts = []
    for j in range(9):
        for i in range(9):
            x, y = -4.0 + i, -4.0 + j
            z = 1.5 if (abs(x) <= 1.0 and abs(y) <= 1.0) else 0.0
            pts.append({"x": x, "y": y, "z": z})
    grid = tt.grid_from_points(pts, step_m=1.0)
    assert tt.boundary_ground_ref(grid) == 0.0


def test_verify_dig_point_rejects_out_of_machine_bearing_sector():
    """机器事实：可挖扇区只有前向 ±30°——出扇区的点规划期就拒（挪机后再挖）。"""

    def surface(pts):
        return [0.0 for _ in pts]

    api = _fake_api_with_surface(surface)
    api.env.cfg.dig_bearing_range_deg = [330.0, 30.0]

    bad = api.verify_dig_point(-4.503, -2.6, 0.0)  # r=5.2，方位 210°（右后）
    assert bad["ok"] is False
    assert any("机器可挖扇区" in r for r in bad["reasons"])

    good = api.verify_dig_point(5.2, 0.0, 0.0)  # 方位 0°（正前）→ 放行
    assert good["ok"] is True
    edge = api.verify_dig_point(4.503, -2.6, 0.0)  # 方位 330° → 放行（跨 0 扇区）
    assert edge["ok"] is True


def test_validate_plan_enforces_dig_sector():
    """任务方位词（"前方"）→ 扇区约束确定性把关：出扇区的挖点被整表退回。"""
    from jiuwen_agx.agx_excavator.brain.spatial_agent import _validate_plan

    class FakeApi:
        def verify_dig_point(self, **kw):
            return {"ok": True, "reasons": []}

        def verify_dump_point(self, **kw):
            return {"ok": True, "reasons": []}

    plan = {"dig_points": [{"x_m": -1.5, "y_m": 5.0, "z_m": 0.0}], "dump_points": []}
    problems = _validate_plan(FakeApi(), plan, [270.0, 90.0])  # "前方"扇区
    assert len(problems) == 1
    assert "不在任务要求的扇区" in problems[0]
    # 扇区内（+X 方向）的点通过；无扇区（None）时不检查
    plan_in = {"dig_points": [{"x_m": 5.0, "y_m": 1.0, "z_m": 0.0}], "dump_points": []}
    assert _validate_plan(FakeApi(), plan_in, [270.0, 90.0]) == []
    assert _validate_plan(FakeApi(), plan, None) == []


def test_spatial_agent_requires_done_evidence(monkeypatch):
    """done 必须带结构化 evidence（z_max_m/z_mean_m）——缺了退回补，不直接结束。"""
    script = [
        '{"thought": "看起来清完了", "finish": true, "done": true, "reason": "料已清"}',
        '{"thought": "补实测统计", "finish": true, "done": true, "reason": "最高点已接近地面", '
        '"evidence": {"z_max_m": 0.12, "z_mean_m": 0.03}}',
    ]

    def fake_llm(messages, **kw):
        idx = sum(1 for m in messages if m["role"] == "assistant")
        return script[min(idx, len(script) - 1)]

    monkeypatch.setattr("jiuwen_agx.agx_excavator.brain.spatial_agent._llm", fake_llm)

    class FakeApi:
        def verify_dig_point(self, **kw):
            return {"ok": True, "reasons": []}

        def verify_dump_point(self, **kw):
            return {"ok": True, "reasons": []}

    res = run_spatial_agent(
        query="把土堆挖掉",
        work_order={"intent": {"goal": "clear"}},
        api=FakeApi(),
        api_base="http://x",
        api_key="",
        model_name="m",
    )
    assert res["ok"] is True and res["done"] is True
    assert res["evidence"]["z_max_m"] == 0.12
    assert res["rounds"] == 2
    assert any(ev.get("event") == "done_missing_evidence" for ev in res["trace"])


def test_spatial_agent_returns_blocked_not_done(monkeypatch):
    """当前约束下做不了（需挪机/放宽扇区）→ blocked，不许冒充 done。"""
    script = [
        '{"thought": "扇区与包络无交集，主体在扇区外", "finish": true, "blocked": true, '
        '"reason": "任务扇区与可挖扇区无交集，需挪机或放宽扇区"}'
    ]

    monkeypatch.setattr(
        "jiuwen_agx.agx_excavator.brain.spatial_agent._llm", lambda *a, **kw: script[0]
    )

    class FakeApi:
        def verify_dig_point(self, **kw):
            return {"ok": True, "reasons": []}

        def verify_dump_point(self, **kw):
            return {"ok": True, "reasons": []}

    res = run_spatial_agent(
        query="把土堆挖掉",
        work_order={"intent": {"goal": "clear"}},
        api=FakeApi(),
        api_base="http://x",
        api_key="",
        model_name="m",
    )
    assert res["ok"] is True and res.get("blocked") is True
    assert "done" not in res
    assert "挪机" in res["reason"]


def test_spatial_agent_blocked_carries_relocate(monkeypatch):
    """blocked 带 relocate（整机转向）→ 参数原样交给上层执行。"""
    script = [
        '{"thought": "料在扇区外，半径可达", "finish": true, "blocked": true, '
        '"reason": "目标方位 315°，需整机转向", "relocate": {"dyaw_rad": 0.4}, '
        '"target": {"x_m": 4.8, "y_m": -2.8}}'
    ]

    monkeypatch.setattr(
        "jiuwen_agx.agx_excavator.brain.spatial_agent._llm", lambda *a, **kw: script[0]
    )

    class FakeApi:
        def verify_dig_point(self, **kw):
            return {"ok": True, "reasons": []}

        def verify_dump_point(self, **kw):
            return {"ok": True, "reasons": []}

    res = run_spatial_agent(
        query="把土堆挖掉",
        work_order={"intent": {"goal": "clear"}},
        api=FakeApi(),
        api_base="http://x",
        api_key="",
        model_name="m",
    )
    assert res["blocked"] is True
    assert res["relocate"] == {"dyaw_rad": 0.4, "dx_m": 0.0}
    assert res["target"] == {"x_m": 4.8, "y_m": -2.8}


def test_validate_plan_enforces_segment_point_cap():
    """滚动分段模式：方案表挖点数超过本段上限 → 整表退回。"""
    from jiuwen_agx.agx_excavator.brain.spatial_agent import _validate_plan

    class FakeApi:
        def verify_dig_point(self, **kw):
            return {"ok": True, "reasons": []}

        def verify_dump_point(self, **kw):
            return {"ok": True, "reasons": []}

    plan = {
        "dig_points": [
            {"x_m": 4.0 + i * 0.2, "y_m": 0.0, "z_m": 0.0} for i in range(5)
        ],
        "dump_points": [],
    }
    problems = _validate_plan(FakeApi(), plan, None, max_points=4)
    assert len(problems) == 1 and "超过本段上限" in problems[0]
    assert _validate_plan(FakeApi(), plan, None, max_points=5) == []
    assert _validate_plan(FakeApi(), plan, None) == []  # 不分段时不限


def test_supervisor_gives_up_after_max_rounds(monkeypatch):
    monkeypatch.setattr(
        supervisor_agent, "_llm", lambda *a, **kw: '{"recovery": {"kind": "nope"}}'
    )
    res = supervisor_agent.run_diagnosis_agent(
        failure={"op": "dig", "error": "x"},
        api_base="http://x",
        api_key="",
        model_name="m",
    )
    assert res["ok"] is False


# ---------------------------------------------------------------- spatial agent + route tool


def test_spatial_agent_uses_route_options_tool(monkeypatch):
    script = [
        '{"thought": "先拿候选走廊", "tool": "route_options", '
        '"args": {"a_x_m": -3, "a_y_m": -2, "b_x_m": 3, "b_y_m": 2}}',
        '{"thought": "选最低洼走廊并验证端点", "finish": true, "plan": {'
        '"dig_points": [{"x_m": 0, "y_m": 0, "z_m": 0.2, "note": "沿 lowest 走廊"}], '
        '"dump_points": [], "reasons": "lowest 走廊代价最低"}}',
    ]
    calls: list[str] = []

    def fake_llm(messages, **kw):
        idx = sum(1 for m in messages if m["role"] == "assistant")
        return script[min(idx, len(script) - 1)]

    monkeypatch.setattr("jiuwen_agx.agx_excavator.brain.spatial_agent._llm", fake_llm)

    class FakeApi:
        def route_options(self, **kw):
            calls.append("route_options")
            assert kw["a_x_m"] == -3 and kw["b_x_m"] == 3
            return {
                "ok": True,
                "options": [
                    {"kind": "lowest", "cost": 1.0, "waypoints_m": [[-3, -2], [3, 2]]}
                ],
            }

        def verify_dig_point(self, **kw):
            calls.append("verify_dig_point")
            return {"ok": True, "reasons": []}

        def verify_dump_point(self, **kw):
            return {"ok": True, "reasons": []}

    res = run_spatial_agent(
        query="把 A 连到 B",
        work_order={"intent": {"goal": "connect"}, "envelope": {}},
        api=FakeApi(),
        api_base="http://x",
        api_key="",
        model_name="m",
    )
    assert res["ok"] is True
    assert "route_options" in calls and "verify_dig_point" in calls
    assert res["plan"]["dig_points"][0]["note"].startswith("沿")


# ---------------------------------------------------------------- 统一场景表示（api 层）


def _fake_api_with_surface(surface):
    """绕过构造器直接装配 api 实例（scan_workface 只依赖 env.cfg/surface）。"""
    from jiuwen_agx.agx_excavator.api import AgxExcavatorApi

    cfg = SimpleNamespace(
        reach_min_m=1.0,
        reach_max_m=6.0,
        cut_length_m=1.0,
        dig_min_drag_radius_m=1.5,
        bite_m=0.25,
        dig_z_floor_at_radius_m=None,
    )
    api = AgxExcavatorApi.__new__(AgxExcavatorApi)
    api.env = SimpleNamespace(cfg=cfg, surface=surface)
    api._policy_obj = None
    api._ik = None
    api._ik_machine = None
    api._scene_grid = None
    return api


def test_scan_workface_unified_representation():
    def surface(pts):
        out = []
        for x, y in pts:
            z = (
                0.3
                + 0.05 * x
                + 1.0 * math.exp(-((x - 2.0) ** 2 + (y - 1.0) ** 2) / 1.0)
            )
            out.append(round(z, 4))
        return out

    api = _fake_api_with_surface(surface)
    rep = api.scan_workface(center_x_m=0.0, center_y_m=0.0, extent_m=4.0, step_m=0.5)
    assert rep["ok"] is True
    assert rep["grid"]["rows"] == rep["grid"]["cols"] == 17
    assert rep["regions"] == []  # 语义区域默认空——只产几何事实
    assert rep["envelope"]["reach_max_m"] == 6.0
    assert rep["surface_stats"]["z_max_m"] > rep["surface_stats"]["z_min_m"]
    assert "?" not in rep["grid"]["ascii"]
    # 缓存网格供 route_options 复用
    opts = api.route_options(-3.0, -3.0, 3.0, 3.0)
    assert opts["ok"] is True and len(opts["options"]) >= 1


def test_scan_workface_handles_holes():
    def surface(pts):
        return [None if (x > 0 > y) else 0.3 for x, y in pts]  # 一象限无数据

    api = _fake_api_with_surface(surface)
    rep = api.scan_workface(center_x_m=0.0, center_y_m=0.0, extent_m=2.0, step_m=0.5)
    assert rep["ok"] is True
    assert "?" in rep["grid"]["ascii"]
    assert rep["surface_stats"]["coverage"] < 1.0


# ---------------------------------------------------------------- config / planner 契约


def test_agent_config_flags_default_off():
    from jiuwensymbiosis.agent.config import RobotAgentConfig

    cfg = RobotAgentConfig()
    assert cfg.spatial_agent is False
    assert cfg.scene_agent is False
    assert cfg.supervisor_agent is False
    cfg2 = RobotAgentConfig.from_dict({"scene_agent": True, "supervisor_agent": True})
    assert cfg2.scene_agent is True and cfg2.supervisor_agent is True


def test_failure_feedback_renders_diagnosis():
    from jiuwensymbiosis.agent.fast.planner import _format_failure_feedback

    block = _format_failure_feedback(
        {
            "op": "dig",
            "error_code": "E_DRAG",
            "error": "too close",
            "params": {"dig_x_m": 1.2},
            "diagnosis": {
                "attribution": "挖点贴车",
                "recovery": {"kind": "move_machine", "hint": "后退 1 m"},
            },
        }
    )
    assert "op=dig" in block and "params=(dig_x_m=1.2)" in block
    assert "诊断=挖点贴车" in block
    assert "建议恢复=move_machine（后退 1 m）" in block
    # 无诊断时不渲染诊断行
    plain = _format_failure_feedback({"op": "dig", "error": "x"})
    assert "诊断=" not in plain


def test_reachable_stats_ignore_unreachable_high_point():
    """完成度只看可达区：扇区外/太近的高点不能把 z_max 抬住。"""
    import jiuwen_agx.agx_excavator.brain.terrain_tools as tt

    def surface(pts):
        out = []
        for x, y in pts:
            z = 0.0
            if abs(x - 5.0) < 0.01 and abs(y) < 0.01:
                z = 0.8  # 可达带内（r=5，方位 0°）
            elif abs(x + 3.0) < 0.01 and abs(y) < 0.01:
                z = 1.5  # 方位 180°，扇区外
            elif abs(x - 1.0) < 0.01 and abs(y) < 0.01:
                z = 1.2  # r=1，太近
            out.append(round(z, 3))
        return out

    api = _fake_api_with_surface(surface)
    api.env.cfg.dig_min_drag_radius_m = 3.8
    api.env.cfg.cut_length_m = 1.0
    api.env.cfg.dig_bearing_range_deg = [330.0, 30.0]
    pts = []
    for j in range(25):
        for i in range(25):
            x = round(-6.0 + i * 0.5, 3)
            y = round(-6.0 + j * 0.5, 3)
            pts.append({"x": x, "y": y, "z": surface([(x, y)])[0]})
    grid = tt.grid_from_points(pts, step_m=0.5)
    stats = api._reachable_stats(grid, 0.0)
    assert stats["reachable_z_max_m"] == 0.8
    assert stats["reachable_height_max_m"] == 0.8


def test_dig_trench_skill_registered():
    """第一份任务类技能文本：目录即注册，frontmatter 过 token 校验。"""
    from jiuwensymbiosis.agent.fast.registry import DEFAULT_REGISTRY

    spec = DEFAULT_REGISTRY.get("dig_trench")
    assert spec is not None
    assert spec.capabilities == frozenset({"motion.excavator"})
    assert spec.requires == ("payload.clear",)
    assert spec.invalidates_locations is True
    md = spec.markdown()
    assert "【空间方案】" in md and "dig_soil" in md
