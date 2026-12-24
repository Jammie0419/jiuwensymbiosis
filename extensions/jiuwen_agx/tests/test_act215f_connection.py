# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""act215f connection tests: adapter mapping + (optional) real checkpoint smoke.

The adapter is exercised with an injected bridge so the seam contract (joint
order, phase, z, base-pose guard, one-target chunk) is testable without torch.
The real ``base_2_model.pt`` / external ``act_trajectory`` package are loaded
only when both are present on this machine (they are gitignored) — otherwise
the smoke test skips and the contract tests still run.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from jiuwen_agx.agx_excavator import AgxExcavatorConfig, build_agx_excavator_session
from jiuwen_agx.agx_excavator.api import AgxExcavatorApi
from jiuwen_agx.agx_excavator.env import AgxExcavatorEnv
from jiuwen_agx.policy import POLICIES
from jiuwen_agx.policy_act215f import Act215fPolicy

JOINTS = ("swing", "boom", "arm", "bucket")
HOME = {"swing": 0.0, "boom": -0.670305, "arm": 0.678116, "bucket": 1.992748}
GOAL3 = {
    "dig_x_m": 5.0,
    "dig_y_m": 0.0,
    "dig_z_m": 0.3,
    "dump_x_m": 4.0,
    "dump_y_m": -3.5,
    "dump_z_m": 3.0,
}
_EXT_SRC = Path(
    r"E:\AGX-2.42.2.1\ACT_215F_trained_visual_5000_20261015"
    r"\ACT_215F_trained_visual_5000_20261015\src"
)
_CKPT = (
    Path(__file__).resolve().parents[3]
    / "extensions/jiuwen_agx/data/ckpt/act215f_base2/base_2_model.pt"
)


class _StubBridge:
    """Returns a fixed native [boom, arm, bucket, swing] target."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.resets = 0
        self.target = [-0.66, 0.67, 1.98, 0.01]

    def reset(self) -> None:
        self.resets += 1

    def predict(
        self,
        native_q_rad: Any,
        pick_world_m: Any,
        dump_world_m: Any,
        phase: int,
        images: Any = None,
        allow_missing_images: bool = False,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "native": list(native_q_rad),
                "pick": tuple(pick_world_m),
                "dump": tuple(dump_world_m),
                "phase": phase,
                "images": images,
                "allow_missing_images": allow_missing_images,
            }
        )
        return {
            "native_target_rad": self.target,
            "native_increment_rad": [0.01, 0.01, 0.01, 0.01],
            "policy_latency_ms": 1.0,
            "vision_used": False,
        }


class _StubDriver:
    joint_names = JOINTS

    def __init__(self, scoop_script: list[bool] | None = None) -> None:
        self._joints = dict(HOME)
        self._script = list(scoop_script or [])
        self.moves: list[dict[str, float]] = []
        self.scoop_marks: list[bool] = []

    def get_joint_positions(self) -> dict[str, float]:
        return dict(self._joints)

    def move_joints_blocking(
        self, targets: dict[str, float], *, timeout_s: float | None = None
    ) -> dict[str, float]:
        del timeout_s
        self._joints.update(targets)
        self.moves.append(dict(targets))
        return dict(self._joints)

    def scoop_state(self) -> bool:
        if self._script:
            return self._script[min(len(self.moves), len(self._script) - 1)]
        return False

    def mark_scoop(self, loaded: bool) -> None:
        self.scoop_marks.append(bool(loaded))

    def snapshot(self, points: list[list[float]] | None = None) -> dict[str, Any]:
        del points
        # The ACT success test dumps at (4, -3.5, 3.1): report both the
        # cutting-edge tip and the trained lip reference at that point.
        return {
            "surface_m": [0.3, 0.1],
            "tip": {
                "policy_m": [4.0, -3.5, 3.1],
                "act_lip_policy_m": [4.0, -3.5, 3.1],
            },
        }

    def surface(self, points: list[list[float]]) -> list[float]:
        return [0.5 for _ in points]

    def base_pose(self) -> dict[str, float]:
        return {"x_m": 0.0, "y_m": 0.0, "yaw_rad": 0.0}


class _TipDriver(_StubDriver):
    """Stub that reports a bucket point (policy frame) in snapshot()."""

    def __init__(
        self, tip: tuple[float, float, float], scoop_script: list[bool] | None = None
    ) -> None:
        super().__init__(scoop_script)
        self._tip = list(tip)

    def snapshot(self, points: list[list[float]] | None = None) -> dict[str, Any]:
        del points
        return {
            "surface_m": [0.3, 0.1],
            "tip": {
                "policy_m": list(self._tip),
                "act_lip_policy_m": list(self._tip),
            },
        }


class _ServoDriver(_StubDriver):
    """Stub with the non-blocking servo path (records every commanded target)."""

    def __init__(self, scoop_script: list[bool] | None = None) -> None:
        super().__init__(scoop_script)
        self.servo_moves: list[dict[str, float]] = []

    def servo_joints(
        self, targets: dict[str, float], *, timeout_s: float = 0.5
    ) -> dict[str, float]:
        del timeout_s
        self.servo_moves.append(dict(targets))
        self._joints.update(targets)
        return dict(self._joints)

    def scoop_state(self) -> bool:
        if self._script:
            index = len(self.moves) + len(self.servo_moves)
            return self._script[min(index, len(self._script) - 1)]
        return False


def _policy(bridge: _StubBridge, **cfg: Any) -> Act215fPolicy:
    return Act215fPolicy(cfg, joint_names=JOINTS, bridge=bridge)


class TestAdapterMapping:
    def test_native_order_round_trip_and_phase(self):
        bridge = _StubBridge()
        policy = _policy(bridge)
        obs = {"joints": HOME, "goal": GOAL3, "scoop": False}
        chunk = policy.predict(obs)
        assert len(chunk) == 1
        assert chunk[0] == pytest.approx(
            {"swing": 0.01, "boom": -0.66, "arm": 0.67, "bucket": 1.98}
        )
        assert bridge.calls[0]["native"] == pytest.approx(
            [HOME["boom"], HOME["arm"], HOME["bucket"], HOME["swing"]]
        )
        assert bridge.calls[0]["pick"] == (5.0, 0.0, 0.3)
        assert bridge.calls[0]["phase"] == 0
        assert policy.last_prediction["vision_used"] is False

        # The schedule walks on beat counts; loading does not shorten the cut.
        policy.predict({**obs, "scoop": True})
        policy.predict({**obs, "scoop": False})
        assert [call["phase"] for call in bridge.calls] == [0, 0, 0]
        policy.reset()
        assert bridge.resets == 1
        policy.predict(obs)
        assert bridge.calls[-1]["phase"] == 0

    def test_surface_z_is_shifted_to_the_cut_depth(self):
        bridge = _StubBridge()
        policy = _policy(bridge, dig_depth_below_surface_m=0.25)
        policy.predict({"joints": HOME, "goal": GOAL3, "scoop": False})
        assert bridge.calls[0]["pick"] == (5.0, 0.0, pytest.approx(0.05))

    def test_cut_depth_is_also_read_from_the_profile_block(self):
        # The planner/verifier read policy.profile.dig_depth_below_surface_m;
        # execution must use the same value or the cut lands above the soil.
        bridge = _StubBridge()
        policy = _policy(bridge, profile={"dig_depth_below_surface_m": 0.5})
        policy.predict({"joints": HOME, "goal": GOAL3, "scoop": False})
        assert bridge.calls[0]["pick"] == (5.0, 0.0, pytest.approx(-0.2))

    def test_hold_phase_flag_is_ignored_for_atomic_cycle(self):
        bridge = _StubBridge()
        policy = _policy(bridge, phase_steps=[1] * 8)
        obs = {"joints": HOME, "goal": GOAL3, "scoop": False}
        policy.predict(obs)
        policy.predict({**obs, "hold_phase": True})
        policy.predict(obs)
        assert [call["phase"] for call in bridge.calls] == [0, 1, 2]
        assert policy.cycle_beats == 8

    def test_default_phase_schedule_includes_retreat(self):
        policy = _policy(_StubBridge())
        assert policy.phase_steps == (46, 7, 66, 3, 35, 32, 129, 19)
        assert policy.cycle_beats == 337
        assert policy.phase_names[-1] == "retreat"

    def test_target_state_feedback_uses_the_previous_command(self):
        bridge = _StubBridge()
        policy = _policy(bridge, state_source="target")
        policy.predict({"joints": HOME, "goal": GOAL3, "scoop": False})
        # Move the measured joints somewhere else; with target feedback the
        # model's state is the previous command, not the lagging plant.
        policy.predict(
            {
                "joints": dict.fromkeys(JOINTS, 0.0),
                "goal": GOAL3,
                "scoop": False,
            }
        )
        assert bridge.calls[1]["native"] == pytest.approx(bridge.target)

    def test_phase_schedule_walks_all_eight_phases(self):
        bridge = _StubBridge()
        policy = _policy(bridge, phase_steps=[1] * 8)
        obs = {"joints": HOME, "goal": GOAL3, "scoop": False}
        for _ in range(10):
            policy.predict(obs)
        assert [call["phase"] for call in bridge.calls] == [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            7,
            7,
        ]

    def test_missing_z_is_a_readable_failure(self):
        bridge = _StubBridge()
        policy = _policy(bridge)
        goal = {key: value for key, value in GOAL3.items() if key != "dig_z_m"}
        with pytest.raises(ValueError, match="dig_z_m"):
            policy.predict({"joints": HOME, "goal": goal, "scoop": False})
        assert bridge.calls == []

    def test_moved_base_still_uses_base_frame_goals(self):
        # The bridge's "world" is the base frame (base at origin); a relocated
        # undercarriage changes the base→world transform, not the points the
        # brain hands us. The adapter must not reject a moved base.
        bridge = _StubBridge()
        policy = _policy(bridge)
        out = policy.predict(
            {
                "joints": HOME,
                "goal": GOAL3,
                "scoop": False,
                "base_pose": {"x_m": 1.0, "y_m": 0.0, "yaw_rad": 0.0},
            }
        )
        assert len(out) == 1
        assert bridge.calls[0]["pick"] == (5.0, 0.0, 0.3)

    def test_non_215f_joint_layout_is_rejected(self):
        with pytest.raises(ValueError, match="215F joints"):
            Act215fPolicy({}, joint_names=("a", "b", "c"), bridge=_StubBridge())

    def test_missing_ckpt_or_src_is_a_readable_failure(self):
        with pytest.raises(ValueError, match="ckpt"):
            Act215fPolicy({}, joint_names=JOINTS)
        with pytest.raises(ValueError, match="src"):
            Act215fPolicy({"ckpt": "x.pt"}, joint_names=JOINTS)


class TestActExecWithAct215f:
    STEPS = [1, 1, 2, 1, 1, 1, 1, 1]  # sum = 9 beats, phases 0..7

    def _api(
        self, driver: Any, *, phase_steps: list[int] | None = None, max_beats: int = 20
    ) -> AgxExcavatorApi:
        bridge = _StubBridge()
        POLICIES["test_act215f"] = lambda cfg, **kw: Act215fPolicy(
            cfg, bridge=bridge, **kw
        )
        cfg = AgxExcavatorConfig(
            policy={
                "name": "test_act215f",
                "phase_steps": list(phase_steps or self.STEPS),
                "control_hz": 1000.0,
            },
            policy_max_beats=max_beats,
        )
        env = AgxExcavatorEnv(cfg)
        env.low_level = driver
        return AgxExcavatorApi(env)

    def test_cycle_uses_surface_z_and_reports_vision_false(self):
        driver = _StubDriver(
            scoop_script=[False, False, True, True, True, True, True, True, False]
        )
        api = self._api(driver)
        try:
            result = api.act_exec(5.0, 0.0, 4.0, -3.5, dig_z_m=0.3, dump_z_m=None)
        finally:
            POLICIES.pop("test_act215f", None)
        assert result["ok"] is True
        assert result["vision_used"] is False
        assert result["beats"] == 9
        assert result["feedback"]["cycle_completed"] is True
        assert result["feedback"]["loaded"] is True
        assert result["feedback"]["unloaded"] is True
        assert driver.moves[0]["bucket"] == pytest.approx(1.98)
        assert len(driver.moves) == 9  # legacy blocking stub used when servo absent

    def test_dump_goal_keeps_the_clamped_z_handed_to_the_policy(self):
        bridge = _StubBridge()
        POLICIES["test_act215f"] = lambda cfg, **kw: Act215fPolicy(
            cfg, bridge=bridge, **kw
        )
        try:
            cfg = AgxExcavatorConfig(
                policy={
                    "name": "test_act215f",
                    "phase_steps": self.STEPS,
                    "control_hz": 1000.0,
                    "profile": {
                        "dump_box_m": {
                            "x": [-0.5, 4.2],
                            "y": [2.9, 6.0],
                            "z": [1.4, 1.7],
                        }
                    },
                },
                policy_max_beats=20,
            )
            env = AgxExcavatorEnv(cfg)
            env.low_level = _StubDriver()
            api = AgxExcavatorApi(env)
            api.act_exec(5.0, 0.0, 2.0, 4.5, dig_z_m=0.3, dump_z_m=3.0)
        finally:
            POLICIES.pop("test_act215f", None)
        assert bridge.calls[0]["dump"] == (2.0, 4.5, 1.7)
        assert len(bridge.calls) == 9

    def test_pose_confirmed_dump_completes_and_reports_honest_unload_feedback(self):
        driver = _StubDriver(scoop_script=[False, False, True])
        api = self._api(driver)
        try:
            result = api.act_exec(5.0, 0.0, 4.0, -3.5, dig_z_m=0.3, dump_z_m=3.1)
        finally:
            POLICIES.pop("test_act215f", None)
        assert result["ok"] is True
        assert result["beats"] == 9  # full cycle including retreat
        assert result["completion"] == "pose"
        assert result["feedback"]["unloaded"] is False  # measured residual stays honest
        assert result["feedback"]["dump_open_seen"] is True
        assert result["feedback"]["loaded_at_dump"] is True
        assert driver.scoop_marks == [False]

    def test_loaded_without_dump_pose_or_unload_is_not_unloaded(self):
        driver = _TipDriver(tip=(0.0, 0.0, 1.8), scoop_script=[False, False, True])
        api = self._api(driver)
        try:
            result = api.act_exec(5.0, 0.0, 4.0, -3.5, dig_z_m=0.3, dump_z_m=1.8)
        finally:
            POLICIES.pop("test_act215f", None)
        assert result["ok"] is False
        assert result["reason"] == "not_unloaded"
        assert result["beats"] == 9
        assert result["cycle_completed"] is True
        assert driver.scoop_marks == []

    def test_unload_away_from_the_dump_point_is_not_a_success(self):
        driver = _TipDriver(
            tip=(0.0, 0.0, 1.8),
            scoop_script=[False, False, True, True, True, True, True, True, False],
        )
        api = self._api(driver)
        try:
            result = api.act_exec(5.0, 0.0, 4.0, -3.5, dig_z_m=0.3, dump_z_m=1.8)
        finally:
            POLICIES.pop("test_act215f", None)
        assert result["ok"] is False
        assert result["reason"] == "dump_missed"
        assert result["beats"] == 9
        assert result["feedback"]["cycle_completed"] is True

    def test_early_unload_is_a_spilled_load_not_a_dump(self):
        driver = _StubDriver(
            scoop_script=[False, False, True, True, False, False, False, False, False]
        )
        api = self._api(driver)
        try:
            result = api.act_exec(5.0, 0.0, 4.0, -3.5, dig_z_m=0.3, dump_z_m=1.8)
        finally:
            POLICIES.pop("test_act215f", None)
        assert result["ok"] is False
        assert result["reason"] == "spilled_before_dump"
        assert "lost its load" in result["error"]
        assert result["beats"] == 9

    def test_no_load_still_runs_the_full_eight_phase_cycle(self):
        driver = _StubDriver(scoop_script=[False])
        api = self._api(driver, phase_steps=[1] * 8)
        try:
            result = api.act_exec(5.0, 0.0, 4.0, -3.5, dig_z_m=0.3, dump_z_m=1.8)
        finally:
            POLICIES.pop("test_act215f", None)
        assert result["ok"] is False
        assert result["reason"] == "no_load"
        assert result["beats"] == 8
        assert result["feedback"]["cycle_completed"] is True
        assert len(driver.moves) == 8

    def test_policy_max_beats_below_cycle_is_refused(self):
        api = self._api(_StubDriver(), phase_steps=[1] * 8, max_beats=4)
        try:
            result = api.act_exec(5.0, 0.0, 4.0, -3.5, dig_z_m=0.3, dump_z_m=1.8)
        finally:
            POLICIES.pop("test_act215f", None)
        assert result["ok"] is False
        assert result["reason"] == "policy_error"
        assert "policy_max_beats" in result["error"]

    def test_explicit_cancel_stops_the_atomic_cycle(self):
        class _Cancel:
            def is_set(self):
                return True

        api = self._api(_StubDriver())
        api.cancel_token = _Cancel()
        try:
            result = api.act_exec(5.0, 0.0, 4.0, -3.5, dig_z_m=0.3, dump_z_m=1.8)
        finally:
            POLICIES.pop("test_act215f", None)
        assert result["ok"] is False
        assert result["reason"] == "cancelled"
        assert result["beats"] == 0

    def test_servo_loop_sends_one_target_per_beat_without_blocking(self):
        driver = _ServoDriver(
            scoop_script=[False, False, True, True, True, True, True, True, False]
        )
        api = self._api(driver)
        try:
            result = api.act_exec(5.0, 0.0, 4.0, -3.5, dig_z_m=0.3, dump_z_m=3.1)
        finally:
            POLICIES.pop("test_act215f", None)
        assert result["ok"] is True
        assert result["beats"] == 9
        assert len(driver.servo_moves) == 9
        assert driver.moves == []  # never used blocking move_joints_blocking

    def test_atomic_cycle_emits_live_events(self):
        from jiuwen_agx.live import bind_sink, clear_sink

        seen: list[dict[str, Any]] = []
        bind_sink(seen.append)
        try:
            driver = _StubDriver(
                scoop_script=[False, False, True, True, True, True, True, True, False]
            )
            api = self._api(driver, phase_steps=[1] * 8)
            try:
                api.act_exec(5.0, 0.0, 4.0, -3.5, dig_z_m=0.3, dump_z_m=3.1)
            finally:
                POLICIES.pop("test_act215f", None)
        finally:
            clear_sink(seen.append)
        kinds = [event["kind"] for event in seen]
        assert "cerebellum_start" in kinds
        assert kinds.count("cerebellum_beat") == 8
        assert "cerebellum_phase" in kinds
        assert kinds[-1] == "cerebellum_end"
        assert any(event.get("phase_name") == "retreat" for event in seen)


class TestPolicyProfile:
    PROFILE = {
        "dig_radius_m": [4.65, 6.37],
        "dig_z_m": [-0.05, 0.55],
        "dump_box_m": {"x": [-0.5, 4.2], "y": [2.9, 6.0], "z": [1.3, 2.3]},
    }

    def _api(self) -> AgxExcavatorApi:
        cfg = AgxExcavatorConfig(policy={"name": "fake", "profile": self.PROFILE})
        return AgxExcavatorApi(AgxExcavatorEnv(cfg))

    def test_verify_dig_point_rejects_points_outside_the_policy_envelope(self):
        api = self._api()
        assert api.verify_dig_point(5.0, 0.0, 0.3)["ok"] is True
        high = api.verify_dig_point(5.0, 0.0, 1.2)
        assert high["ok"] is False
        assert any("训练范围" in reason for reason in high["reasons"])
        near = api.verify_dig_point(2.0, 0.0, 0.3)
        assert near["ok"] is False
        assert any("半径" in reason for reason in near["reasons"])

    def test_verify_dig_point_checks_the_effective_cut_depth(self):
        profile = dict(self.PROFILE, dig_depth_below_surface_m=0.25)
        cfg = AgxExcavatorConfig(policy={"name": "fake", "profile": profile})
        api = AgxExcavatorApi(AgxExcavatorEnv(cfg))
        # Surface 0.75 is outside the raw band, but the cut point 0.50 is not.
        assert api.verify_dig_point(5.0, 0.0, 0.75)["ok"] is True
        # Surface 1.2 -> cut 0.95: outside the trained cut band.
        assert api.verify_dig_point(5.0, 0.0, 1.2)["ok"] is False

    def test_verify_dump_point_rejects_out_of_distribution_dumps(self):
        api = self._api()
        assert api.verify_dump_point(1.7, 4.6, 1.8)["ok"] is True
        bad = api.verify_dump_point(4.0, -3.5, 3.0)
        assert bad["ok"] is False
        assert any("训练框" in reason for reason in bad["reasons"])

    def test_candidate_menu_prefers_the_thickest_point_inside_the_envelope(self):
        from jiuwen_agx.agx_excavator.brain import terrain_tools

        api = self._api()
        points = [
            {"x": x, "y": y, "z": z}
            for x, y, z in (
                (4.8, -0.4, 0.50),
                (4.8, 0.0, 0.30),
                (4.8, 0.4, 0.10),
                (5.2, -0.4, 0.40),
                (5.2, 0.0, 0.20),
                (5.2, 0.4, 0.05),
                (5.6, -0.4, 0.45),
                (5.6, 0.0, 0.25),
                (5.6, 0.4, 0.15),
            )
        ]
        api._scene_grid = terrain_tools.grid_from_points(points, step_m=0.4)
        result = api.candidate_dig_points(max_n=3)
        assert result["ok"] is True
        assert result["candidates"]
        assert all(0.05 <= c["z_m"] <= 0.55 for c in result["candidates"])
        # Thickest allowed point wins; the lowest toe point is thin material.
        assert result["candidates"][0]["z_m"] == pytest.approx(0.50)

    def test_act_exec_refuses_ood_dump_before_any_motion(self):
        cfg = AgxExcavatorConfig(policy={"name": "fake", "profile": self.PROFILE})
        env = AgxExcavatorEnv(cfg)
        driver = _StubDriver()
        env.low_level = driver
        api = AgxExcavatorApi(env)
        result = api.act_exec(5.0, 0.0, 4.0, -3.5, dig_z_m=0.3, dump_z_m=3.0)
        assert result["ok"] is False
        assert result["reason"] == "dump_ood"
        assert driver.moves == []

    def test_act_exec_refuses_a_dig_z_above_the_surface(self):
        cfg = AgxExcavatorConfig(policy={"name": "fake", "profile": self.PROFILE})
        env = AgxExcavatorEnv(cfg)
        env.low_level = _StubDriver()  # surface() reports 0.5 everywhere
        api = AgxExcavatorApi(env)
        result = api.act_exec(5.0, 0.0, 1.7, 4.6, dig_z_m=1.2, dump_z_m=1.8)
        assert result["ok"] is False
        assert result["reason"] == "dig_above_surface"


@pytest.mark.skipif(
    not (_EXT_SRC.exists() and _CKPT.exists()),
    reason="external act_trajectory package or base_2 checkpoint not on this machine",
)
class TestRealCheckpointSmoke:
    def test_base2_loads_and_emits_finite_in_limit_targets(self):
        policy = Act215fPolicy(
            {
                "ckpt": str(_CKPT),
                "src": str(_EXT_SRC),
                "device": "cpu",
                "allow_missing_images": True,
            },
            joint_names=JOINTS,
        )
        out = policy.predict({"joints": HOME, "goal": GOAL3, "scoop": False})
        assert len(out) == 1
        assert set(out[0]) == set(JOINTS)
        assert all(math.isfinite(value) for value in out[0].values())
        assert policy.last_prediction is not None
        assert policy.last_prediction["phase"] == 0
        assert policy.last_prediction["vision_used"] is False

        # Native bridge order is [boom, arm, bucket, swing]; the emitted target
        # must stay inside the checkpoint's own replay guards.
        limits = policy._bridge.native_limits
        native = [out[0][name] for name in ("boom", "arm", "bucket", "swing")]
        assert all(
            limits[index, 0] - 1e-5 <= value <= limits[index, 1] + 1e-5
            for index, value in enumerate(native)
        )


def test_act215f_is_registered_without_importing_torch():
    assert "act215f" in POLICIES
    # Registry construction is side-effect-free; the session only exposes
    # act_exec when the YAML carries a policy section.
    gated = build_agx_excavator_session.from_dict({})
    open_cfg = build_agx_excavator_session.from_dict(
        {"env": {"cfg": {"low_level": {"policy": {"name": "fake"}}}}}
    )
    assert "act_exec" not in {
        entry["name"] for entry in _toolnames(gated.api, gated.env)
    }
    assert "act_exec" in {
        entry["name"] for entry in _toolnames(open_cfg.api, open_cfg.env)
    }


def _toolnames(api: Any, env: Any) -> list[dict[str, Any]]:
    from jiuwensymbiosis.tools.builder import list_tool_meta

    return list_tool_meta(api, env=env)
