# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""AgxExcavator thin-package tests: config slice, dig-cycle geometry, api bindings."""

from __future__ import annotations

import math

import pytest
from jiuwensymbiosis.tools.builder import list_tool_meta

from jiuwen_agx.agx_excavator import build_agx_excavator_session
from jiuwen_agx.agx_excavator.api import AgxExcavatorApi
from jiuwen_agx.agx_excavator.config import AgxExcavatorConfig
from jiuwen_agx.agx_excavator.env import AgxExcavatorEnv
from jiuwen_agx.agx_excavator.work import REQUIRED_JOINTS, execute_dig_cycle


# ============================================================================ config
class TestConfig:
    def test_excavator_defaults(self):
        cfg = AgxExcavatorConfig()
        assert cfg.joint_names == ("swing", "boom", "arm", "bucket")
        assert cfg.has_base is True
        assert cfg.name == "agx_excavator"
        assert set(cfg.joint_limits or {}) == set(cfg.joint_names)

    def test_yaml_overlay_merges_with_defaults(self):
        cfg = AgxExcavatorConfig.from_dict(
            {
                "env": {
                    "cfg": {
                        "low_level": {
                            "backend": "mock",
                            "dig_cycle_tuning": {"dig_boom_deg": -50.5},
                        }
                    }
                },
            }
        )
        assert cfg.backend == "mock"
        assert cfg.dig_cycle_tuning == {"dig_boom_deg": -50.5}
        # untouched defaults survive
        assert cfg.joint_names == ("swing", "boom", "arm", "bucket")
        assert cfg.reach_max_m == 6.0

    def test_env_adds_work_capability(self):
        env = AgxExcavatorEnv(AgxExcavatorConfig())
        assert "motion.excavator" in env.capabilities
        assert env.capabilities == frozenset(
            {
                "motion.joint",
                "motion.base",
                "sensing.terrain",
                "motion.excavator",
                "sensing.face",
            }
        )

    def test_dig_min_drag_radius_is_validated(self):
        cfg = AgxExcavatorConfig.from_dict({"dig_min_drag_radius_m": 3.0})
        assert cfg.dig_min_drag_radius_m == 3.0
        assert AgxExcavatorConfig().dig_min_drag_radius_m == 0.0  # default: unchecked
        with pytest.raises(ValueError, match="dig_min_drag_radius_m"):
            AgxExcavatorConfig.from_dict({"dig_min_drag_radius_m": -0.1})


# ============================================================================ work cycle
class _SpyDriver:
    """Records keyframes and scoop writes; satisfies what work.py touches."""

    def __init__(self, joint_names=REQUIRED_JOINTS):
        self.joint_names = tuple(joint_names)
        self._joints = dict.fromkeys(self.joint_names, 0.0)
        self._scoop = False
        self.moves: list[dict[str, float]] = []

    def move_joints_blocking(self, targets, **kwargs):
        self._joints.update(targets)
        self.moves.append(dict(targets))
        return dict(self._joints)

    def scoop_state(self) -> bool:
        return self._scoop

    def mark_scoop(self, loaded: bool) -> None:
        self._scoop = bool(loaded)


class TestDigCycle:
    def test_swing_is_atan2_of_the_ground_point(self):
        driver = _SpyDriver()
        execute_dig_cycle(driver, dig_x_m=-2.0, dig_y_m=1.0, dump_x_m=3.0, dump_y_m=0.0)
        expected = math.degrees(math.atan2(1.0, -2.0))
        assert driver.moves[0] == {"swing": pytest.approx(expected)}
        assert {
            "swing": pytest.approx(math.degrees(math.atan2(0.0, 3.0)))
        } == driver.moves[5]

    def test_swing_offset_is_applied_and_normalised(self):
        driver = _SpyDriver()
        # offset rotates the whole dig plane; atan2(-2,0)=-90 + (-45) = -135
        execute_dig_cycle(
            driver,
            dig_x_m=0.0,
            dig_y_m=-2.0,
            dump_x_m=0.0,
            dump_y_m=2.0,
            tuning={"swing_offset_deg": -45.0},
        )
        assert driver.moves[0] == {"swing": pytest.approx(-135.0)}
        # wrap-around: atan2(2,0)=90 + 135 = 225 -> normalised to -135
        execute_dig_cycle(
            driver,
            dig_x_m=0.0,
            dig_y_m=2.0,
            dump_x_m=0.0,
            dump_y_m=2.0,
            tuning={"swing_offset_deg": 135.0},
        )
        assert driver.moves[0] == {"swing": pytest.approx(-135.0)}

    def test_cycle_shape_and_scoop_truth(self):
        driver = _SpyDriver()
        result = execute_dig_cycle(
            driver, dig_x_m=-2.0, dig_y_m=1.0, dump_x_m=3.0, dump_y_m=0.5
        )
        assert len(driver.moves) == 7  # 对准/就位/预开斗/下铲/收斗/摆转/卸料
        assert set(driver.moves[2]) == {"bucket"}  # ready 高度先预开斗
        assert result["volume_m3"] > 0
        assert result["cycle_s"] >= 0.0
        assert driver.scoop_state() is False  # cycle ends unloaded

    def test_optional_natural_stages_extend_the_cycle(self):
        driver = _SpyDriver()
        execute_dig_cycle(
            driver,
            dig_x_m=-2.0,
            dig_y_m=1.0,
            dump_x_m=3.0,
            dump_y_m=0.5,
            travel={"boom": 1.0, "arm": 2.0, "bucket": 3.0},
            cut_path=[
                {"boom": 0.1, "arm": 0.2, "bucket": 0.3},
                {"boom": 0.4, "arm": 0.5, "bucket": 0.6},
            ],
            carry={"boom": 0.7, "arm": 0.8, "bucket": 0.9},
        )
        # travel → swing → ready → pre-open → cut0 → cut1 → carry → swing_dump → dump
        assert len(driver.moves) == 9
        assert driver.moves[0] == {"boom": 1.0, "arm": 2.0, "bucket": 3.0}
        assert driver.moves[4] == pytest.approx(
            {"boom": 0.1, "arm": 0.2, "bucket": 0.3}
        )
        assert driver.moves[6] == {"boom": 0.7, "arm": 0.8, "bucket": 0.9}
        assert driver.scoop_state() is False

    def test_tuning_overlay_changes_keyframes_and_volume(self):
        driver = _SpyDriver()
        result = execute_dig_cycle(
            driver,
            dig_x_m=-2.0,
            dig_y_m=1.0,
            dump_x_m=3.0,
            dump_y_m=0.5,
            tuning={"bucket_volume_m3": 9.9, "dig_boom_deg": -50.0},
        )
        assert result["volume_m3"] == 9.9
        assert driver.moves[3]["boom"] == pytest.approx(-50.0)

    def test_depth_scale_one_is_identical_to_untuned(self):
        # default and explicit 1.0 must produce byte-identical keyframe streams
        driver_a, driver_b = _SpyDriver(), _SpyDriver()
        kwargs = {"dig_x_m": -2.0, "dig_y_m": 1.0, "dump_x_m": 3.0, "dump_y_m": 0.5}
        execute_dig_cycle(driver_a, **kwargs)
        execute_dig_cycle(driver_b, **kwargs, depth_scale=1.0)
        assert driver_b.moves == driver_a.moves

    def test_depth_scale_zero_bites_nothing(self):
        driver = _SpyDriver()
        execute_dig_cycle(
            driver,
            dig_x_m=-2.0,
            dig_y_m=1.0,
            dump_x_m=3.0,
            dump_y_m=0.5,
            depth_scale=0.0,
        )
        # dig and curl frames collapse onto the ready pose (pre-open at [2])
        assert driver.moves[3] == driver.moves[1]
        assert driver.moves[4] == driver.moves[1]

    def test_depth_scale_half_interpolates_toward_ready(self):
        driver = _SpyDriver()
        execute_dig_cycle(
            driver,
            dig_x_m=-2.0,
            dig_y_m=1.0,
            dump_x_m=3.0,
            dump_y_m=0.5,
            depth_scale=0.5,
        )
        ready_boom = 10.0  # DEFAULT_DIG_TUNING ready_boom_deg
        dig_boom = -35.0  # DEFAULT_DIG_TUNING dig_boom_deg
        assert driver.moves[3]["boom"] == pytest.approx((ready_boom + dig_boom) / 2)

    def test_depth_scale_out_of_range_is_refused(self):
        driver = _SpyDriver()
        with pytest.raises(ValueError, match="depth_scale"):
            execute_dig_cycle(
                driver,
                dig_x_m=-2.0,
                dig_y_m=1.0,
                dump_x_m=3.0,
                dump_y_m=0.5,
                depth_scale=1.5,
            )
        with pytest.raises(ValueError, match="depth_scale"):
            execute_dig_cycle(
                driver,
                dig_x_m=-2.0,
                dig_y_m=1.0,
                dump_x_m=3.0,
                dump_y_m=0.5,
                depth_scale=-0.1,
            )

    def test_refuses_point_outside_reach_annulus(self):
        driver = _SpyDriver()
        with pytest.raises(ValueError, match="annulus"):
            execute_dig_cycle(
                driver, dig_x_m=20.0, dig_y_m=0.0, dump_x_m=3.0, dump_y_m=0.0
            )
        with pytest.raises(ValueError, match="annulus"):
            execute_dig_cycle(
                driver, dig_x_m=0.0, dig_y_m=0.0, dump_x_m=3.0, dump_y_m=0.0
            )

    def test_refuses_when_still_loaded(self):
        driver = _SpyDriver()
        driver.mark_scoop(True)
        with pytest.raises(ValueError, match="loaded"):
            execute_dig_cycle(
                driver, dig_x_m=-2.0, dig_y_m=1.0, dump_x_m=3.0, dump_y_m=0.5
            )

    def test_refuses_body_missing_required_joints(self):
        driver = _SpyDriver(joint_names=("swing", "boom"))
        with pytest.raises(ValueError, match="needs joints"):
            execute_dig_cycle(
                driver, dig_x_m=-2.0, dig_y_m=1.0, dump_x_m=3.0, dump_y_m=0.5
            )

    def test_refuses_non_finite_point(self):
        driver = _SpyDriver()
        with pytest.raises(ValueError, match="finite"):
            execute_dig_cycle(
                driver, dig_x_m=math.nan, dig_y_m=1.0, dump_x_m=3.0, dump_y_m=0.5
            )


# ============================================================================ api / session
class TestApi:
    def _built(self):
        session = build_agx_excavator_session.from_dict({})
        return session

    def test_from_empty_dict_builds_a_session(self):
        session = self._built()
        assert isinstance(session.env, AgxExcavatorEnv)
        assert isinstance(session.api, AgxExcavatorApi)

    def test_tools_include_the_work_cycle(self):
        session = self._built()
        names = {
            entry["name"] for entry in list_tool_meta(session.api, env=session.env)
        }
        assert "dig" in names
        assert {"move_joint", "navigate_relative", "get_terrain", "home"} <= names

    def test_dig_success_and_failure_shapes(self):
        session = self._built()
        with session:
            good = session.api.dig(-2.0, 1.0, 3.0, 0.5)
            assert good["ok"] is True
            assert set(good) == {"ok", "volume_m3", "cycle_s"}
            bad = session.api.dig(20.0, 0.0, 3.0, 0.5)
            assert bad["ok"] is False
            assert "annulus" in bad["error"]

    def test_dig_refuses_second_scoop_while_loaded_mid_cycle_is_guarded_by_work(self):
        session = self._built()
        with session:
            # one cycle ends unloaded, so back-to-back digs are legal (matches the contract:
            # requires payload.clear, provides payload.clear)
            assert session.api.dig(-2.0, 1.0, 3.0, 0.5)["ok"] is True
            assert session.api.dig(-2.0, 1.0, 3.0, 0.5)["ok"] is True

    def test_get_terrain_reports_mock_truth(self):
        session = self._built()
        with session:
            piles = session.api.get_terrain()["piles"]
            assert piles and {"name", "x_m", "y_m", "volume_m3"} <= set(piles[0])

    def test_release_effector_opens_the_bucket(self):
        session = self._built()
        session.env.cfg.dig_mode = "ik"
        with session:
            session.env.driver.mark_scoop(True)
            result = session.api.release_effector()
            assert result["ok"] is True
            assert result["bucket"] == 1.5  # default dig_bucket_open_rad
            assert session.env.driver.scoop_state() is False

    def test_release_effector_is_keyframe_safe(self):
        session = self._built()  # default dig_mode="keyframe"
        with session:
            assert session.api.release_effector()["ok"] is False

    # -- travel lift: the chassis never moves with the bucket down ---------------
    _CARRY_TUNING = {
        "carry_boom_deg": -0.3,
        "carry_arm_deg": 0.8,
        "bucket_curl_deg": 0.15,
    }

    def _travel_log(self, session) -> list[str]:
        return [entry["cmd"] for entry in session.env.driver.backend.move_log]

    def test_navigate_lifts_the_arm_first_when_it_is_down(self):
        """实测教训：停在土堆边以低位姿态倒车，第一米就把斗犁满——模型安排
        不动的安全前置，动作层必须兜底。"""
        session = self._built()
        session.env.cfg.dig_cycle_tuning = dict(self._CARRY_TUNING)
        with session:
            session.env.driver.move_joints_blocking({"boom": -1.2, "arm": 1.9})
            session.env.driver.backend.move_log.clear()
            session.api.navigate_relative(1.0)
            log = self._travel_log(session)
            # a joint lift precedes the chassis move
            assert log[-2].startswith("send_joint") or log[-2] == "move_joints"
            assert log[-1] == "navigate_relative"
            lifted = session.env.driver.get_joint_positions()
            assert abs(lifted["boom"] - (-0.3)) < 1e-6
            assert abs(lifted["arm"] - 0.8) < 1e-6

    def test_navigate_skips_the_lift_when_already_at_carry(self):
        """连走带搬不额外花时间：dig_soil 结束就在 carry（误差内）→ 直接走。"""
        session = self._built()
        session.env.cfg.dig_cycle_tuning = dict(self._CARRY_TUNING)
        with session:
            session.env.driver.move_joints_blocking(
                {"boom": -0.3, "arm": 0.8, "bucket": 0.15}
            )
            session.env.driver.backend.move_log.clear()
            session.api.navigate_relative(1.0)
            assert self._travel_log(session) == ["navigate_relative"]

    def test_lift_reads_the_dig_carry_block_first(self):
        """真机教训：carry 位形在 ``dig_carry`` 块里，不在 tuning 的 carry_* 键——
        读错键会让保护在真机上静默失效（犁土复发）。"""
        session = self._built()
        session.env.cfg.dig_cycle_tuning = None  # tuning 完全缺失
        session.env.cfg.dig_carry = {"boom": -0.28, "arm": 0.92, "bucket": 0.45}
        with session:
            session.env.driver.move_joints_blocking({"boom": -1.2, "arm": 1.9})
            session.env.driver.backend.move_log.clear()
            session.api.rotate_base(0.1)
            lifted = session.env.driver.get_joint_positions()
            assert abs(lifted["boom"] - (-0.28)) < 1e-6
            assert abs(lifted["arm"] - 0.92) < 1e-6
            assert abs(lifted["bucket"] - 0.45) < 1e-6

    def test_loaded_travel_keeps_closed_bucket_angle(self):
        """带载行走不能为了“举斗”把收起的斗翻开——会直接洒光整斗土。"""
        session = self._built()
        session.env.cfg.dig_cycle_tuning = None
        session.env.cfg.dig_carry = {"boom": -0.28, "arm": 0.92, "bucket": 0.45}
        with session:
            session.env.driver.mark_scoop(True)
            session.env.driver.move_joints_blocking(
                {"boom": -0.30, "arm": 0.90, "bucket": 0.10}
            )
            session.env.driver.backend.move_log.clear()
            session.api.rotate_base(0.1)
            # boom/arm already within carry tolerance; bucket is held closed
            # (not opened to 0.45), so no joint move is inserted before the base.
            assert self._travel_log(session) == ["navigate_relative"]

    def test_dump_soil_lifts_to_carry_before_the_phase(self):
        """卸料进场先举：闭斗可行性门从当前位形探测，蜷缩位形会误判不可达。"""
        session = self._built()
        session.env.cfg.dig_cycle_tuning = None
        session.env.cfg.dig_carry = {"boom": -0.28, "arm": 0.92, "bucket": 0.45}
        with session:
            session.env.driver.move_joints_blocking({"boom": -1.2, "arm": 1.9})
            # 斗是空的：卸料相位会拒绝（前置检查），但举斗应已发生。
            result = session.api.dump_soil(dump_x_m=3.0, dump_y_m=0.5)
            assert result["ok"] is False and "empty" in result["error"]
            lifted = session.env.driver.get_joint_positions()
            assert abs(lifted["boom"] - (-0.28)) < 1e-6

    def test_navigate_without_tuning_moves_unchanged(self):
        """无标定位形不发明举斗（365/默认 mock 行为不变）。"""
        session = self._built()  # dig_cycle_tuning 默认 None
        with session:
            session.env.driver.backend.move_log.clear()
            session.api.navigate_relative(1.0)
            assert self._travel_log(session) == ["navigate_relative"]

    def test_split_actions_chain_on_mock(self):
        session = self._built()
        with session:
            dug = session.api.dig_soil(dig_x_m=-2.0, dig_y_m=1.0)
            assert dug["ok"] is True
            assert dug["loaded"] is True
            dumped = session.api.dump_soil(dump_x_m=3.0, dump_y_m=0.5)
            assert dumped["ok"] is True
            # 卸完斗空：复合 dig 立即可用（payload 链闭合）
            assert session.api.dig(-2.0, 1.0, 3.0, 0.5)["ok"] is True

    def test_dump_soil_requires_a_loaded_bucket(self):
        session = self._built()
        with session:
            bad = session.api.dump_soil(dump_x_m=3.0, dump_y_m=0.5)
            assert bad["ok"] is False
            assert "nothing to dump" in bad["error"]

    def test_split_plan_chain_validates_and_mix_is_rejected(self):
        from jiuwensymbiosis.agent.fast.sequence import SequenceError, parse_sequence
        from jiuwensymbiosis.tools.robot_control_tool import _build_action_index

        session = self._built()
        index = _build_action_index(session.api)
        chain = [
            {"op": "dig_soil", "params": {"dig_x_m": 4.0, "dig_y_m": 1.0}},
            {"op": "dump_soil", "params": {"dump_x_m": 5.0, "dump_y_m": -1.0}},
        ]
        steps = parse_sequence(
            chain, allowed_ops=index, initial_state={"payload.clear"}
        )
        assert [s.op for s in steps] == ["dig_soil", "dump_soil"]

        mixed = [
            {
                "op": "dig",
                "params": {
                    "dig_x_m": 4.0,
                    "dig_y_m": 1.0,
                    "dump_x_m": 5.0,
                    "dump_y_m": -1.0,
                },
            },
            {"op": "dump_soil", "params": {"dump_x_m": 5.0, "dump_y_m": -1.0}},
        ]
        # 复合 dig 结束时斗是空的，dump_soil 要求斗满——契约链自动拒绝混用
        with pytest.raises(SequenceError):
            parse_sequence(mixed, allowed_ops=index, initial_state={"payload.clear"})


class TestJointNamesReachThePlanner:
    """世界状态要把关节名报出来，否则规划器只能自己编（实测编成了 joint_1..4）。"""

    def test_env_exposes_joint_names_in_config_order(self):
        from jiuwen_agx.agx_excavator.config import AgxExcavatorConfig
        from jiuwen_agx.agx_excavator.env import AgxExcavatorEnv

        env = AgxExcavatorEnv(AgxExcavatorConfig())
        assert env.joint_names == ["swing", "boom", "arm", "bucket"]

    def test_world_state_renders_names_not_just_values(self):
        from jiuwensymbiosis.api.world_state import WorldState

        state = WorldState(
            joints=[0.0, -0.02, 0.0, 0.0],
            joint_names=("swing", "boom", "arm", "bucket"),
            joint_units="rad",
        )
        assert "swing=0.00" in state.as_prompt_block()
