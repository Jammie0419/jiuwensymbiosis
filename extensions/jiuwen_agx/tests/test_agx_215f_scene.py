# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""215F 接入的回归测试（不需要 AGX）。

覆盖三件事：
  * 场景工厂的纯函数（土堆高度场/力矩表）；
  * 桥接的 ``attach_machine`` 契约（关节/单位/量程/身份/地形/载料）；
  * 215F 配置和 ``has_base: false`` 的能力门控。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from jiuwensymbiosis.tools.builder import list_tool_meta

from jiuwen_agx.agx_excavator.api import AgxExcavatorApi
from jiuwen_agx.agx_excavator.config import AgxExcavatorConfig
from jiuwen_agx.agx_excavator.env import AgxExcavatorEnv

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "agx_excavator"
    / "agx_excavator.215f.yaml"
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bridge():
    return _load_module(
        "agx_bridge_server_215f_test", _SCRIPTS / "agx_bridge_server.py"
    )


def _factory():
    return _load_module("agx_215f_scene_test", _SCRIPTS / "agx_215f_scene.py")


class _FakeRange:
    def __init__(self, low: float, high: float) -> None:
        self._low = low
        self._high = high

    def lower(self) -> float:
        return self._low

    def upper(self) -> float:
        return self._high


class _FakeHinge:
    def __init__(self, name: str, low: float = -3.14, high: float = 3.14) -> None:
        self._name = name
        self._low = low
        self._high = high

    def getName(self) -> str:
        return self._name

    def getAngle(self) -> float:
        return 0.0

    def getRange1D(self):
        return SimpleNamespace(getRange=lambda: _FakeRange(self._low, self._high))

    def getMotor1D(self):
        return None

    def getLock1D(self):
        return None


def _joints():
    return {name: _FakeHinge(name) for name in ("swing", "boom", "arm", "bucket")}


def _attached_adapter(mass_kg: float = 0.0):
    module = _bridge()
    adapter = module.AgxSceneAdapter(
        ["swing", "boom", "arm", "bucket"], {}, None, mode="headless"
    )
    adapter.attach_machine(
        SimpleNamespace(),
        _joints(),
        units=dict.fromkeys(("swing", "boom", "arm", "bucket"), "rad"),
        machine_name="excavator215f",
        terrain_truth=[
            {
                "name": "soil_pile_215f",
                "x_m": 5.0,
                "y_m": 2.0,
                "z_m": 1.95,
                "volume_m3": 9.98,
            }
        ],
        load_mass_fn=lambda: mass_kg,
        loaded_threshold_kg=50.0,
    )
    return module, adapter


class TestSceneFactoryPure:
    def test_default_pile_spec_and_heights(self):
        factory = _factory()
        spec = factory.pile_spec()
        assert spec == factory.DEFAULT_PILE
        heights = factory.pile_heights(spec)
        assert len(heights) == factory.TERRAIN_RES * factory.TERRAIN_RES
        # 土堆中心（世界 5.0, 2.0）应接近顶面
        cell = factory.TERRAIN_SIZE_M / factory.TERRAIN_RES
        half = factory.TERRAIN_RES // 2
        i = round(5.0 / cell) + half
        j = round(2.0 / cell) + half
        assert heights[j * factory.TERRAIN_RES + i] == pytest.approx(spec["top"])
        assert heights[0] == 0.0

    def test_default_force_ranges(self):
        factory = _factory()
        assert factory.force_ranges() == factory.DEFAULT_FORCE_KNM


class TestZoneProgressionSelection:
    """区块推进选点（select_cut_point）——面片分割+接续开挖，替代逐斗贪心。"""

    @staticmethod
    def _flat(x, y):
        return 0.0

    def _pile(self):
        """A synthetic pile: rich plateau at the NE corner region, thin skirt"""
        pts = []
        for gx in range(16):
            for gy in range(16):
                x, y = 2.0 + gx * 0.4, -1.0 + gy * 0.4
                h = (
                    1.9
                    if (4.0 <= x <= 5.6 and 0.0 <= y <= 1.6)
                    else max(0.1, 1.0 - abs(x - 4.8) * 0.3)
                )
                pts.append((x, y, h))
        return pts

    def test_foot_points_are_rejected(self):
        factory = _factory()
        picked = factory.select_cut_point(
            self._pile(),
            (0.0, 0.0),
            0.0,
            height_fn=lambda x, y: 0.0,
        )
        assert picked is not None
        (x, y, h), info = picked
        assert h >= 0.5 * info["top"]  # an entry on the face, not the foot

    def test_sticky_zone_keeps_working_the_face(self):
        factory = _factory()
        first = factory.select_cut_point(
            self._pile(), (0.0, 0.0), 0.0, height_fn=self._flat
        )
        assert first is not None
        zone = first[1]["zone"]
        again = factory.select_cut_point(
            self._pile(),
            (0.0, 0.0),
            0.0,
            height_fn=self._flat,
            current_zone=zone,
        )
        assert again is not None and again[1]["zone"] == zone

    def test_depleted_zone_hands_over_to_a_neighbour(self):
        factory = _factory()
        pile = self._pile()
        first = factory.select_cut_point(pile, (0.0, 0.0), 0.0, height_fn=self._flat)
        assert first is not None
        zone = first[1]["zone"]
        zx, zy = zone
        eaten = [
            (x, y, 0.2 if (int(x // 0.8), int(y // 0.8)) == zone else h)
            for x, y, h in pile
        ]
        nxt = factory.select_cut_point(
            eaten, (0.0, 0.0), 0.0, height_fn=self._flat, current_zone=zone
        )
        assert nxt is not None
        assert nxt[1]["zone"] != zone  # the consumed zone releases the pointer
        assert nxt[0][2] >= 0.8  # the next entry still carries real material

    def test_flat_ground_admits_the_whole_surface(self):
        """纯相对下限：平地（处处同高）不再被绝对 0.8 m 卡死，全部入选，"""
        """选点落在环带内。"""
        factory = _factory()
        pts = [(x, y, 0.0) for x in (4.0, 4.5, 5.0) for y in (-1.0, 0.0, 1.0)]
        picked = factory.select_cut_point(
            pts, (0.0, 0.0), 0.0, height_fn=lambda x, y: 0.0
        )
        assert picked is not None
        (x, y, h), info = picked
        assert 4.0 <= (x**2 + y**2) ** 0.5 <= 6.0

    def test_dug_pit_drops_out_without_memory(self):
        """平地挖出坑后（该处高度降为负），纯相对下限自动排除它——"""
        """下一斗选未挖地面，不需要任何记忆状态。"""
        factory = _factory()
        pts = [(x, y, 0.0) for x in (4.0, 4.5, 5.0) for y in (-1.0, 0.0, 1.0)]
        with_pit = [(x, y, -0.6 if (x, y) == (4.5, 0.0) else h) for x, y, h in pts]
        picked = factory.select_cut_point(
            with_pit, (0.0, 0.0), 0.0, height_fn=lambda x, y: 0.0
        )
        assert picked is not None
        (x, y, h), _info = picked
        assert (x, y) != (4.5, 0.0)  # the pit is not re-selected
        assert h >= 0.0  # the chosen entry is undug ground

    def test_mouth_cap_keeps_low_edge_points_from_exploding(self):
        """floor 失底回归钉子：坡脚低点的收益被斗口封顶，不再压过富料平台。"""
        factory = _factory()
        # one rich plateau entry vs one low edge entry whose drag runs up a wall
        pts = [
            (4.8, 0.8, 1.9),  # rich plateau
            (2.9, -0.6, 0.9),  # low edge; path climbs to h=6 (wall)
        ]

        def wall(x, y):
            return 6.0 if x < 3.5 else 0.9

        picked = factory.select_cut_point(pts, (0.0, 0.0), 0.0, height_fn=wall)
        assert picked is not None
        assert picked[1]["zone_yield"] < 0.6 * 1.0 + 1e-6  # capped per sample

    def test_sticky_zone_beats_a_richer_distant_zone(self):
        """粘滞钉子：上一区块还有合格入口时，别处更富也留在原地。

        回归 current_zone 双重换算 bug——索引被再除一次 zone_size_m，
        `same` 永远为 False，粘滞静默失效（实测整场 A/B 粘滞率 0.00）。
        """
        factory = _factory()

        def terrain(x, y):
            return 1.5 if y > 1.0 else 0.8

        # A(4.7,0) 区块 (5,0)：入口 1.0、路径料浅 → 收益低；B(4.0,3.2) 区块
        # (5,4)：入口 1.5、路径料厚 → 收益高。无粘滞时富者胜。
        # （坐标避开 0.8 的整数倍：4.8/0.8=5.999… 浮点 floor 会掉进 5。）
        pts = [(4.7, 0.0, 1.0), (4.0, 3.2, 1.5)]
        plain = factory.select_cut_point(pts, (0.0, 0.0), 0.0, height_fn=terrain)
        assert plain is not None and plain[1]["zone"] == (5, 4)
        sticky = factory.select_cut_point(
            pts, (0.0, 0.0), 0.0, height_fn=terrain, current_zone=(5, 0)
        )
        assert sticky is not None and sticky[1]["zone"] == (5, 0)

    def test_pit_guard_rejects_deeper_than_zone_top(self):
        """坑深护栏：坑底入口的拖切会扫过坑壁（yield 虚高）诱惑选点器反复
        深挖，实测挖到比区块内最高点低 ~0.8 m 后入土必卡死。护栏把超深坑
        视同耗尽。"""
        factory = _factory()
        # 同一区块 (5,0)：坑底入口 yield 更高（路径扫过 1.7 的坑壁、被斗口
        # 封顶到 0.6/样本），坑沿入口 yield 低但几何上可挖。
        pts = [(4.7, 0.0, 1.7), (4.4, 0.2, 0.9)]

        def wall(x, y):
            return 1.7

        greedy = factory.select_cut_point(pts, (0.0, 0.0), 0.0, height_fn=wall)
        assert greedy is not None and greedy[0] == (4.4, 0.2, 0.9)  # 无护栏：坑底赢
        guarded = factory.select_cut_point(
            pts, (0.0, 0.0), 0.0, height_fn=wall, max_pit_depth_m=0.6
        )
        assert guarded is not None and guarded[0] == (4.7, 0.0, 1.7)  # 护栏：坑沿

    def test_pit_guard_uses_global_top_across_zones(self):
        """护栏参考系 = 全场面最高：坑底入口即便低于「本区块内」最高不多，
        只要低于全场面最高超过限值就被拒——修「旁边高顶不挖」。"""
        factory = _factory()
        # 坑底入口 0.85（本区块无更高点），隔壁区块高顶 1.5：全局深度 0.65 > 0.6
        pts = [(4.7, 0.0, 0.85), (4.0, 3.2, 1.5)]
        picked = factory.select_cut_point(
            pts,
            (0.0, 0.0),
            0.0,
            height_fn=lambda x, y: 1.5,
            max_pit_depth_m=0.6,
        )
        assert picked is not None and picked[0] == (4.0, 3.2, 1.5)

    def test_surface_offset_helpers(self, monkeypatch):
        factory = _factory()
        spec = dict(factory.DEFAULT_PILE)
        # footprint 内/外
        assert factory._in_pile_footprint(5.0, 2.0, spec) is True
        assert factory._in_pile_footprint(8.5, 2.0, spec) is False
        assert factory._in_pile_footprint(5.0, 2.0, None) is False
        # 偏置默认值与坏值回落
        monkeypatch.delenv("JIUWEN_215F_SURFACE_OFFSET_M", raising=False)
        assert factory.pile_surface_offset_m() == 0.3
        monkeypatch.setenv("JIUWEN_215F_SURFACE_OFFSET_M", "bogus")
        assert factory.pile_surface_offset_m() == 0.3

    def test_append_select_log_appends_jsonl(self, tmp_path):
        factory = _factory()
        path = tmp_path / "select.jsonl"
        factory.append_select_log(str(path), {"seq": 1, "mode": "zone"})
        factory.append_select_log(str(path), {"seq": 2, "mode": "highest"})
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0])["mode"] == "zone"
        assert json.loads(lines[1])["seq"] == 2


class TestAttachMachine:
    def test_transfers_joints_units_machine_truth_and_load(self):
        _, adapter = _attached_adapter(mass_kg=123.0)
        assert set(adapter._constraints) == {"swing", "boom", "arm", "bucket"}
        assert set(adapter._units.values()) == {"rad"}
        assert adapter.read_terrain() == [
            {
                "name": "soil_pile_215f",
                "x_m": 5.0,
                "y_m": 2.0,
                "z_m": 1.95,
                "volume_m3": 9.98,
            }
        ]
        assert adapter.bucket_mass_kg() == 123.0
        assert adapter.scoop_state() is True

        inventory = adapter.inventory()
        machine = inventory["machines"][0]
        assert machine["name"] == "excavator215f"
        assert machine["loaded_threshold_kg"] == 50.0
        assert machine["bucket_mass_kg"] == 123.0
        assert machine["terrain"][0]["name"] == "soil_pile_215f"
        assert len(machine["joints"]) == 4

    def test_below_threshold_is_clear(self):
        _, adapter = _attached_adapter(mass_kg=1.0)
        assert adapter.scoop_state() is False

    def test_factory_scene_does_not_inherit_demo_piles(self):
        module = _bridge()
        adapter = module.AgxSceneAdapter(["swing", "boom", "arm", "bucket"], {}, None)
        adapter.attach_machine(
            SimpleNamespace(),
            _joints(),
            units=dict.fromkeys(("swing", "boom", "arm", "bucket"), "rad"),
            machine_name="excavator215f",
            terrain_truth=None,
        )
        assert adapter.read_terrain() == []

    def test_missing_joint_is_a_readable_error(self):
        module = _bridge()
        adapter = module.AgxSceneAdapter(["swing", "boom"], {}, None)
        with pytest.raises(ValueError, match="joint 'boom'"):
            adapter.attach_machine(SimpleNamespace(), {"swing": _FakeHinge("swing")})

    def test_unknown_machine_is_a_readable_error(self):
        module = _bridge()
        adapter = module.AgxSceneAdapter(["swing"], {}, None, machine="nope")
        with pytest.raises(ValueError, match="unknown --machine"):
            adapter.load()


class Test215Config:
    def test_yaml_is_all_radian_with_kinematic_base(self):
        cfg = AgxExcavatorConfig.from_yaml(_CONFIG)
        assert cfg.joint_names == ("swing", "boom", "arm", "bucket")
        assert cfg.joint_units == "rad"
        assert cfg.swing_unit == "rad"
        assert cfg.has_base is True
        assert cfg.base_step_limits == (1.0, 0.7)

    def test_all_six_frames_are_inside_joint_limits(self):
        cfg = AgxExcavatorConfig.from_yaml(_CONFIG)
        tuning = cfg.dig_cycle_tuning or {}
        limits = cfg.joint_limits or {}
        for prefix in ("ready", "dig", "curl", "dump"):
            for joint in ("boom", "arm", "bucket"):
                value = float(tuning[f"{prefix}_{joint}_deg"])
                low, high = limits[joint]
                assert low <= value <= high, (
                    f"{prefix}_{joint}={value} outside {limits[joint]}"
                )

    def test_natural_stages_parse_and_stay_inside_limits(self):
        cfg = AgxExcavatorConfig.from_yaml(_CONFIG)
        assert cfg.dig_travel is not None and cfg.dig_travel["bucket"] == 0.9
        assert cfg.dig_carry is not None and cfg.dig_carry["bucket"] == 0.449709
        assert cfg.dig_dump_dwell_s == 1.5
        cut_path = cfg.dig_cut_path or []
        assert len(cut_path) == 4
        limits = cfg.joint_limits or {}
        for frame in cut_path:
            for joint, value in frame.items():
                low, high = limits[joint]
                assert low <= value <= high, (
                    f"cut_path {joint}={value} outside {limits[joint]}"
                )

    def test_kinematic_base_capability_and_tools(self):
        cfg = AgxExcavatorConfig.from_yaml(_CONFIG)
        env = AgxExcavatorEnv(cfg)
        api = AgxExcavatorApi(env)
        assert "motion.base" in api.capabilities
        names = {entry["name"] for entry in list_tool_meta(api, env=env)}
        assert {"navigate_relative", "rotate_base", "drive_arc"} <= names
        assert {"dig", "move_joint", "get_terrain", "home"} <= names
