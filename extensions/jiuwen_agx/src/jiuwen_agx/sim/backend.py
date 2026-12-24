# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""SimBackend — the simulator seam every simulated machine drives through.

Layering: ``SimMachineDriver`` (protocol slices) → ``SimBackend`` (here) → simulator.

The backend speaks MACHINE-AGNOSTIC primitives — joints, undercarriage motion,
terrain truth, scoop truth, frames. Everything body-specific (keyframe work
cycles, reach envelopes) lives in the per-machine adapter package, so a new
simulated machine never touches this layer.

Three implementations ship:

  ``mock``       :class:`MockSimBackend`      in-memory; targets arrive instantly; zero
                                             dependencies — the offline dev/test path
  ``inprocess``  :class:`InProcessAgxBackend` imports ``agx`` in THIS process (stage B:
                                             fill in against the team's scene interface)
  ``remote``     :class:`RemoteSimBackend`    versioned JSON-line protocol over TCP,
                                             paired with ``scripts/agx_bridge_server.py``
                                             which runs inside AGX's own Python

Adding a backend = a class + one ``@register_backend`` decorator — nothing else
changes. Wire protocol version: remote peer and bridge both speak ``{"v": 1, ...}``.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import socket
import threading
from typing import Any, Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "BACKENDS",
    "InProcessAgxBackend",
    "MockSimBackend",
    "RemoteSimBackend",
    "SimBackend",
    "create_backend",
    "register_backend",
]

# Bridge protocol version — bump when a command/response shape changes
# incompatibly; RemoteSimBackend refuses peers announcing a different major.
PROTOCOL_VERSION = 1

# Default mock terrain: one pile to dig from. Ground points, base frame, metres.
DEFAULT_PILES: list[dict[str, Any]] = [
    {"name": "soil_pile", "x_m": -2.0, "y_m": 1.0, "z_m": 0.0, "volume_m3": 2.0},
]


@runtime_checkable
class SimBackend(Protocol):
    """What a simulator backend owes the driver — machine-agnostic primitives.

    Blocking calls (``send_joint_targets`` / ``navigate_*``) return when the
    simulator reports arrival or the timeout elapses; they never raise for
    "didn't quite reach" — the returned state tells the caller where it is.
    """

    def open(self) -> None:
        """Establish the simulator connection. Must be idempotent."""

    def close(self) -> None:
        """Release the simulator. Must be idempotent and safe at any state."""

    def read_joints(self) -> dict[str, float]:
        """Current joint angles keyed by joint name (the body's joint_units)."""

    def send_joint_targets(
        self, targets: dict[str, float], *, timeout_s: float
    ) -> dict[str, float]:
        """Command absolute joint targets (unmentioned joints hold), block until
        reached or timeout, return the full joint state after the motion."""

    def servo_joints(
        self, targets: dict[str, float], *, timeout_s: float = 0.5
    ) -> dict[str, float]:
        """Command absolute joint targets WITHOUT waiting for arrival.

        The caller owns the control period (a learned policy runs at its
        training rate); this is the non-blocking sibling of
        ``send_joint_targets``.
        """

    def grab_policy_images(self) -> dict[str, Any] | None:
        """Current synchronized camera frames (HxWx3 uint8 RGB), or None.

        Keys are the learned policy's camera names (``front_camera`` /
        ``lidar_bev``). Optional: only remote/AGX bridges with a camera rig
        implement it.
        """

    def play_trajectory(
        self,
        frames: list[list[float]],
        *,
        rate_hz: float = 60.0,
        timeout_s: float = 30.0,
    ) -> dict:
        """Play a fixed-rate joint trajectory; columns follow ``cfg.joint_names``.
        Blocks until the last frame is applied (a viewer bridge polls internally)."""

    def player_state(self) -> dict:
        """{playing, done, frame, total, rate_hz} for the active/last playback."""

    def stop_trajectory(self) -> dict:
        """Stop playback; joints hold their last commanded targets."""

    def navigate_relative(
        self, dx_m: float, dyaw_rad: float, *, timeout_s: float
    ) -> dict:
        """Drive the undercarriage: turn ``dyaw_rad`` then advance ``dx_m`` metres.
        Differential — there is no strafe. Returns what was commanded."""

    def navigate_arc(
        self, radius_m: float, dyaw_rad: float, *, timeout_s: float
    ) -> dict:
        """Drive ONE constant-curvature arc (signed radius, + = left). Returns
        what was commanded."""

    def base_pose(self) -> dict:
        """Base world pose ``{x_m, y_m, yaw_rad}`` — the odometry a planner
        needs to compute the SHORTEST remaining turn (|wrap(target - yaw)| ≤ π).
        ``yaw_rad`` positive = left (REP-103)."""

    def read_terrain(self) -> list[dict[str, Any]]:
        """Terrain truth: material piles as {name, x_m, y_m, volume_m3} (base
        frame, metres). Empty list = the sim reports no piles."""

    def scoop_state(self) -> bool:
        """Whether the work tool currently carries material (the payload token
        ``payload.held`` maps onto this)."""

    def mark_scoop(self, loaded: bool) -> None:
        """Write the scoop truth. Work cycles call this at keyframe boundaries to
        keep the observed state consistent with commanded motion; a MEASURING
        backend (AGX Terrain volume in the bucket) derives it from the sim and
        may treat this as a no-op."""

    def grab_frames(self) -> tuple[np.ndarray, np.ndarray] | None:
        """One (rgb, depth) frame pair, or ``None`` when no camera is available.
        Like the smoke-test stub: a backend without a camera returns None rather
        than inventing content."""

    def snapshot(
        self, points: list[list[float]] | None = None
    ) -> dict[str, Any] | None:
        """Current joints + optional bucket-tip pose and soil heights at ``points``.

        ``None`` = this backend cannot observe a tip/surface (mock or an old
        bridge); the caller falls back to the keyframe work cycle. A returning
        mapping may omit ``tip``/``surface_m`` — check before use."""

    def surface(self, points: list[list[float]]) -> list[float | None] | None:
        """Soil height (metres, base frame) at each ``(x, y)`` point.

        ``None`` = unsupported; entries may be ``None`` when a point is outside
        the height-field grid."""


# ---------------------------------------------------------------------------
# Backend registry — new backend = class + decorator, nothing else changes.
# ---------------------------------------------------------------------------
BACKENDS: dict[str, type] = {}


def register_backend(name: str):
    """Register a backend class under ``cfg.backend`` name for :func:`create_backend`."""

    def _wrap(cls: type) -> type:
        BACKENDS[name] = cls
        return cls

    return _wrap


def create_backend(cfg: Any) -> SimBackend:
    """Build the backend a config names. Unknown names fail here, loudly."""
    name = str(getattr(cfg, "backend", "mock"))
    cls = BACKENDS.get(name)
    if cls is None:
        raise ValueError(
            f"unknown sim backend {name!r}; registered: {sorted(BACKENDS)}"
        )
    return cls(cfg)  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# mock — offline development and tests
# ---------------------------------------------------------------------------
@register_backend("mock")
class MockSimBackend:
    """In-memory backend: targets arrive instantly, terrain is a fixed pile list.

    Deterministic and dependency-free, so the whole stack above it (driver, env,
    api, rails, planner) runs offline. Every command is recorded in ``move_log``
    for assertions.
    """

    def __init__(
        self,
        cfg: Any,
        *,
        joint_names: tuple[str, ...] | None = None,
        piles: list[dict[str, Any]] | None = None,
    ) -> None:
        self._joint_names = (
            tuple(joint_names)
            if joint_names is not None
            else tuple(getattr(cfg, "joint_names", ()))
        )
        self._joints: dict[str, float] = dict.fromkeys(self._joint_names, 0.0)
        self._piles: list[dict[str, Any]] = [
            dict(p)
            for p in (piles or getattr(cfg, "terrain_piles", None) or DEFAULT_PILES)
        ]
        self._scoop = False
        self._open = False
        self._base_pose = {"x_m": 0.0, "y_m": 0.0, "yaw_rad": 0.0}
        self.move_log: list[dict[str, Any]] = []

    # -- lifecycle
    def open(self) -> None:
        if self._open:
            return
        self._open = True
        self.move_log.append({"cmd": "open"})

    def close(self) -> None:
        self._open = False
        self.move_log.append({"cmd": "close"})

    def _require_open(self) -> None:
        if not self._open:
            raise RuntimeError("MockSimBackend: open() first")

    # -- joints
    def read_joints(self) -> dict[str, float]:
        self._require_open()
        return dict(self._joints)

    def send_joint_targets(
        self, targets: dict[str, float], *, timeout_s: float
    ) -> dict[str, float]:
        self._require_open()
        clean = {str(k): float(v) for k, v in targets.items()}
        self._joints.update(clean)
        self.move_log.append({"cmd": "move_joints", "targets": dict(clean)})
        return dict(self._joints)

    def servo_joints(
        self, targets: dict[str, float], *, timeout_s: float = 0.5
    ) -> dict[str, float]:
        del timeout_s
        self._require_open()
        clean = {str(k): float(v) for k, v in targets.items()}
        self._joints.update(clean)
        self.move_log.append({"cmd": "servo_joints", "targets": dict(clean)})
        return dict(self._joints)

    def play_trajectory(
        self,
        frames: list[list[float]],
        *,
        rate_hz: float = 60.0,
        timeout_s: float = 30.0,
    ) -> dict:
        self._require_open()
        rows = [[float(v) for v in row] for row in frames]
        if rows:
            last = rows[-1]
            self._joints.update(
                {
                    name: last[index]
                    for index, name in enumerate(self._joint_names)
                    if index < len(last)
                }
            )
        self.move_log.append(
            {"cmd": "play_trajectory", "frames": len(rows), "rate_hz": rate_hz}
        )
        return {"done": True, "frames": len(rows), "rate_hz": float(rate_hz)}

    def player_state(self) -> dict:
        return {
            "playing": False,
            "done": True,
            "frame": 0,
            "total": 0,
            "rate_hz": 0.0,
        }

    def stop_trajectory(self) -> dict:
        return {"stopped": True}

    # -- undercarriage
    def navigate_relative(
        self, dx_m: float, dyaw_rad: float, *, timeout_s: float
    ) -> dict:
        self._require_open()
        entry = {
            "cmd": "navigate_relative",
            "dx_m": float(dx_m),
            "dyaw_rad": float(dyaw_rad),
        }
        self.move_log.append(entry)
        # Same kinematics as the 215F scene's move_base: turn, then advance
        # along the NEW heading — so the mock pose a planner sees evolves like
        # the real machine's.
        pose = self._base_pose
        pose["yaw_rad"] = (pose["yaw_rad"] + float(dyaw_rad) + math.pi) % (
            2.0 * math.pi
        ) - math.pi
        pose["x_m"] += float(dx_m) * math.cos(pose["yaw_rad"])
        pose["y_m"] += float(dx_m) * math.sin(pose["yaw_rad"])
        return {"dx_m": float(dx_m), "dyaw_rad": float(dyaw_rad), **dict(pose)}

    def navigate_arc(
        self, radius_m: float, dyaw_rad: float, *, timeout_s: float
    ) -> dict:
        self._require_open()
        entry = {
            "cmd": "navigate_arc",
            "radius_m": float(radius_m),
            "dyaw_rad": float(dyaw_rad),
        }
        self.move_log.append(entry)
        pose = self._base_pose
        yaw0 = pose["yaw_rad"]
        dyaw = float(dyaw_rad)
        radius = float(radius_m)
        pose["x_m"] += radius * (math.sin(yaw0 + dyaw) - math.sin(yaw0))
        pose["y_m"] += radius * (math.cos(yaw0) - math.cos(yaw0 + dyaw))
        pose["yaw_rad"] = (yaw0 + dyaw + math.pi) % (2.0 * math.pi) - math.pi
        return {"radius_m": float(radius_m), "dyaw_rad": dyaw, **dict(pose)}

    def base_pose(self) -> dict:
        return dict(self._base_pose)

    # -- terrain / scoop
    def read_terrain(self) -> list[dict[str, Any]]:
        self._require_open()
        return [{**dict(p), "z_m": float(p.get("z_m", 0.0))} for p in self._piles]

    def scoop_state(self) -> bool:
        return self._scoop

    def mark_scoop(self, loaded: bool) -> None:
        self._scoop = bool(loaded)

    # -- camera (stage B: mock has no camera — None, never invented frames)
    def grab_frames(self) -> tuple[np.ndarray, np.ndarray] | None:
        return None

    def snapshot(
        self, points: list[list[float]] | None = None
    ) -> dict[str, Any] | None:
        return None

    def surface(self, points: list[list[float]]) -> list[float | None] | None:
        """Planning-time height sampling: flat ground + one smooth mound per pile.

        Mock 后端原先报不出表面（None）——场景理解/挖点智能体需要"眼睛"才能
        离线跑通，这里按 terrain_piles 合成闭式表面（单峰高斯逼近真实土堆，
        中心 = 堆坐标、峰高 = z_m、σ=1.3 m），仅供规划期判断，不参与物理。
        """
        self._require_open()
        out: list[float | None] = []
        for x, y in points:
            z = 0.0
            for pile in self._piles:
                px = float(pile.get("x_m", 0.0))
                py = float(pile.get("y_m", 0.0))
                pz = float(pile.get("z_m", 0.0))
                d2 = (float(x) - px) ** 2 + (float(y) - py) ** 2
                z += pz * math.exp(-d2 / (2.0 * 1.3**2))
            out.append(round(z, 4))
        return out


# ---------------------------------------------------------------------------
# inprocess — AGX in this process (stage B skeleton)
# ---------------------------------------------------------------------------
@register_backend("inprocess")
class InProcessAgxBackend:
    """Load the AGX scene in THIS process and drive it through ``agx`` directly.

    Stage-B skeleton: the class, its config surface and its place in the registry
    are final, but the AGX calls are deliberately NOT written yet — they depend
    on the team's scene structure (constraint names, motor interfaces, stepping
    loop). Fill in the ``TODO(AGX)`` blocks against the team's interface; the
    protocol to satisfy is :class:`SimBackend`, and
    ``scripts/agx_bridge_server.py`` carries an isomorphic command loop worth
    mirroring.
    """

    def __init__(self, cfg: Any) -> None:
        self._cfg = cfg
        self._scene: Any = None

    def open(self) -> None:
        try:
            import agx  # noqa: F401  (lazy; AGX ships its own Python env)
        except ImportError as exc:
            raise RuntimeError(
                "InProcessAgxBackend 需要 AGX Python 环境（import agx 失败）。"
                "在 AGX 自带的 Python 里运行，或改用 backend: remote + scripts/agx_bridge_server.py。"
            ) from exc
        # TODO(AGX): 加载 cfg.scene_path 场景；按 cfg.joint_names 找到对应铰链/液压约束
        # （约束名映射放 config.joint_constraint_map）；初始化履带驱动约束。
        raise NotImplementedError(
            "InProcessAgxBackend: 待 AGX 场景接口确认后实现（TODO(AGX) 块）"
        )

    def close(self) -> None:
        self._scene = None

    def read_joints(self) -> dict[str, float]:
        raise RuntimeError("InProcessAgxBackend: not open")

    def send_joint_targets(
        self, targets: dict[str, float], *, timeout_s: float
    ) -> dict[str, float]:
        raise RuntimeError("InProcessAgxBackend: not open")

    def servo_joints(
        self, targets: dict[str, float], *, timeout_s: float = 0.5
    ) -> dict[str, float]:
        raise RuntimeError("InProcessAgxBackend: not open")

    def play_trajectory(
        self,
        frames: list[list[float]],
        *,
        rate_hz: float = 60.0,
        timeout_s: float = 30.0,
    ) -> dict:
        raise RuntimeError("InProcessAgxBackend: not open")

    def player_state(self) -> dict:
        raise RuntimeError("InProcessAgxBackend: not open")

    def stop_trajectory(self) -> dict:
        raise RuntimeError("InProcessAgxBackend: not open")

    def navigate_relative(
        self, dx_m: float, dyaw_rad: float, *, timeout_s: float
    ) -> dict:
        raise RuntimeError("InProcessAgxBackend: not open")

    def navigate_arc(
        self, radius_m: float, dyaw_rad: float, *, timeout_s: float
    ) -> dict:
        raise RuntimeError("InProcessAgxBackend: not open")

    def base_pose(self) -> dict:
        raise RuntimeError("InProcessAgxBackend: not open")

    def read_terrain(self) -> list[dict[str, Any]]:
        raise RuntimeError("InProcessAgxBackend: not open")

    def scoop_state(self) -> bool:
        raise RuntimeError("InProcessAgxBackend: not open")

    def mark_scoop(self, loaded: bool) -> None:
        raise RuntimeError("InProcessAgxBackend: not open")

    def grab_frames(self) -> tuple[np.ndarray, np.ndarray] | None:
        return None

    def snapshot(
        self, points: list[list[float]] | None = None
    ) -> dict[str, Any] | None:
        raise RuntimeError("InProcessAgxBackend: not open")

    def surface(self, points: list[list[float]]) -> list[float | None] | None:
        raise RuntimeError("InProcessAgxBackend: not open")


# ---------------------------------------------------------------------------
# remote — bridge over TCP (works today, AGX or bridge --demo on the other end)
# ---------------------------------------------------------------------------
@register_backend("remote")
class RemoteSimBackend:
    """Talk to ``scripts/agx_bridge_server.py`` over a versioned JSON-line protocol.

    One request = one line in, one line out. The bridge may stand in front of a
    real AGX scene OR its built-in ``--demo`` mock, so the remote path is
    testable end-to-end without AGX. Machine-agnostic: one bridge serves every
    simulated machine.
    """

    def __init__(self, cfg: Any) -> None:
        self._host = str(getattr(cfg, "host", "127.0.0.1"))
        self._port = int(getattr(cfg, "port", 9700))
        self._startup_timeout_s = float(getattr(cfg, "startup_timeout_s", 60.0))
        self._default_timeout_s = float(getattr(cfg, "move_timeout_s", 30.0))
        self._joint_names = tuple(str(name) for name in getattr(cfg, "joint_names", ()))
        self._sock: socket.socket | None = None
        self._file: Any = None
        self._call_lock = threading.RLock()

    # -- lifecycle
    def open(self) -> None:
        if self._sock is not None:
            return
        sock = socket.create_connection(
            (self._host, self._port), timeout=self._startup_timeout_s
        )
        self._sock = sock
        self._file = sock.makefile("rw", encoding="utf-8", newline="\n")
        try:
            resp = self._call({"cmd": "ping"})
        except Exception:
            self.close()
            raise
        peer_version = int(resp.get("v", 0))
        if peer_version != PROTOCOL_VERSION:
            self.close()
            raise RuntimeError(
                f"bridge protocol version mismatch: peer v{peer_version}, client v{PROTOCOL_VERSION}"
            )
        self._report_peer()

    def _report_peer(self) -> None:
        """把对端身份打进日志 —— "连上了但怎么都不动"最常见的原因是连到了
        ``--demo`` 的内存假机（它照单全收所有命令，只是没有任何物理）。

        ``inventory`` 是协议里的可选查询：老桥不支持时只记 debug，绝不影响连接。
        """
        try:
            machines = self._call({"cmd": "inventory"}).get("machines") or []
        except Exception as exc:  # noqa: BLE001 - 对端不认 inventory 不算错误
            logger.debug(
                "bridge %s:%s 未返回 inventory（%s）；对端身份未知",
                self._host,
                self._port,
                exc,
            )
            return
        if not machines:
            logger.warning(
                "bridge %s:%s 报告 no machines —— 命令不会有任何动作",
                self._host,
                self._port,
            )
            return
        machine = machines[0]
        name = str(machine.get("name", "?"))
        joints = [str(j.get("name")) for j in (machine.get("joints") or [])]
        if name.startswith("demo"):
            logger.warning(
                'bridge %s:%s 的对端是 %r —— 内存演示机：命令会被"成功"应答，'
                "但不会有任何物理动作。要驱动真实 AGX，用 scripts/agx_viewer_bridge.agxPy"
                "（在 agxViewer 里跑）。",
                self._host,
                self._port,
                name,
            )
        else:
            logger.info(
                "bridge %s:%s 对端机器 %r，关节 %s",
                self._host,
                self._port,
                name,
                joints,
            )

    def close(self) -> None:
        file, sock = self._file, self._sock
        self._file = None
        self._sock = None
        try:
            if file is not None:
                file.close()
        finally:
            if sock is not None:
                sock.close()

    def _require_open(self) -> None:
        if self._sock is None or self._file is None:
            raise RuntimeError("RemoteSimBackend: open() first")

    def _call(
        self, cmd: dict[str, Any], *, read_timeout_s: float | None = None
    ) -> dict[str, Any]:
        with self._call_lock:
            return self._call_unlocked(cmd, read_timeout_s=read_timeout_s)

    def _call_unlocked(
        self, cmd: dict[str, Any], *, read_timeout_s: float | None = None
    ) -> dict[str, Any]:
        self._require_open()
        assert self._sock is not None and self._file is not None
        payload = {"v": PROTOCOL_VERSION, **cmd}
        self._file.write(json.dumps(payload) + "\n")
        self._file.flush()
        old_timeout = self._sock.gettimeout()
        if read_timeout_s is not None:
            self._sock.settimeout(max(float(read_timeout_s), 1.0))
        try:
            line = self._file.readline()
        finally:
            if read_timeout_s is not None:
                self._sock.settimeout(old_timeout)
        if not line:
            raise ConnectionError("bridge closed the connection")
        resp = json.loads(line)
        if not resp.get("ok", False):
            raise RuntimeError(
                f"bridge error on {cmd.get('cmd')!r}: {resp.get('error')!r}"
            )
        return resp

    # -- joints
    def read_joints(self) -> dict[str, float]:
        return {
            str(k): float(v) for k, v in self._call({"cmd": "joints"})["joints"].items()
        }

    def send_joint_targets(
        self, targets: dict[str, float], *, timeout_s: float
    ) -> dict[str, float]:
        resp = self._call(
            {
                "cmd": "move_joints",
                "targets": {str(k): float(v) for k, v in targets.items()},
                "timeout_s": float(timeout_s),
            },
            read_timeout_s=float(timeout_s) + 5.0,
        )
        joints = {str(k): float(v) for k, v in resp["joints"].items()}
        if resp.get("async"):
            # viewer 泵模式：桥接立即返回（不能阻塞主线程），客户端轮询到位
            import time as _time

            wanted = {str(k): float(v) for k, v in resp.get("targets", {}).items()}
            deadline = _time.monotonic() + float(timeout_s) + 5.0
            while _time.monotonic() < deadline:
                if all(
                    abs(joints.get(name, 1e9) - value) < 0.01
                    for name, value in wanted.items()
                ):
                    break
                _time.sleep(0.05)
                joints = self.read_joints()
        return joints

    def servo_joints(
        self, targets: dict[str, float], *, timeout_s: float = 0.5
    ) -> dict[str, float]:
        """Apply one learned-policy control beat and return the measured joints.

        The provider bridge implements ``servo_joints`` as exactly one 0.1 s
        simulation step (``execute_target``), so a policy beat and a sim step
        stay on the same 10 Hz clock. Older viewer/headless bridges only have
        ``move_joints``; for those we keep the old asynchronous target-set path
        as a compatibility fallback, but never use its convergence loop when
        the peer supports one-step servo.
        """
        clean = {str(k): float(v) for k, v in targets.items()}
        try:
            resp = self._call(
                {
                    "cmd": "servo_joints",
                    "targets": clean,
                    "timeout_s": float(timeout_s),
                },
                read_timeout_s=float(timeout_s) + 2.0,
            )
            return {str(k): float(v) for k, v in resp["joints"].items()}
        except RuntimeError as exc:
            if "unknown command" not in str(exc).lower():
                raise
        resp = self._call(
            {
                "cmd": "move_joints",
                "targets": clean,
                "timeout_s": float(timeout_s),
            },
            read_timeout_s=float(timeout_s) + 2.0,
        )
        return {str(k): float(v) for k, v in resp["joints"].items()}

    def grab_view_frame(self) -> dict[str, Any] | None:
        """Third-person simulation frame (JPEG base64) when the bridge offers it."""
        try:
            resp = self._call({"cmd": "view_frame"}, read_timeout_s=10.0)
        except Exception as exc:  # noqa: BLE001 - older bridge has no view command
            logger.debug("[%s] view_frame unavailable: %s", self._cfg.name, exc)
            return None
        if not resp.get("available"):
            return None
        view = resp.get("view")
        return dict(view) if isinstance(view, dict) else None

    def material_state(self) -> dict[str, Any] | None:
        """Numeric payload state when the bridge can measure it."""
        try:
            resp = self._call({"cmd": "material"}, read_timeout_s=10.0)
        except Exception as exc:  # noqa: BLE001 - older bridge has no material command
            logger.debug("[%s] material unavailable: %s", self._cfg.name, exc)
            return None
        return {
            "kg": float(resp.get("kg", 0.0)),
            "raw_kg": float(resp.get("raw_kg", resp.get("kg", 0.0))),
            "grid_kg": (
                float(resp["grid_kg"]) if resp.get("grid_kg") is not None else None
            ),
            "baseline_kg": (
                float(resp["baseline_kg"])
                if resp.get("baseline_kg") is not None
                else None
            ),
            "loaded": bool(resp.get("loaded", False)),
        }

    def grab_policy_images(self) -> dict[str, Any] | None:
        """Decode the bridge's current front/BEV frames for the policy."""
        try:
            resp = self._call({"cmd": "policy_images"}, read_timeout_s=10.0)
        except Exception as exc:  # noqa: BLE001 - older bridge has no camera command
            logger.debug("[%s] policy_images unavailable: %s", self._cfg.name, exc)
            return None
        if not resp.get("available"):
            return None
        images: dict[str, Any] = {}
        for name, item in (resp.get("images") or {}).items():
            try:
                shape = tuple(int(v) for v in item["shape"])
                raw = base64.b64decode(item["data"])
                images[str(name)] = (
                    np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("[%s] bad policy image %s: %s", self._cfg.name, name, exc)
        return images or None

    def play_trajectory(
        self,
        frames: list[list[float]],
        *,
        rate_hz: float = 60.0,
        timeout_s: float = 30.0,
    ) -> dict:
        import time as _time

        rows = [[float(v) for v in row] for row in frames]
        if not rows:
            raise ValueError("play_trajectory: empty frames")
        if self._joint_names and any(
            len(row) != len(self._joint_names) for row in rows
        ):
            raise ValueError(
                f"play_trajectory: every frame needs {len(self._joint_names)} "
                f"values (joint_names={list(self._joint_names)})"
            )
        resp = self._call(
            {
                "cmd": "play_trajectory",
                "frames": rows,
                "names": list(self._joint_names),
                "rate_hz": float(rate_hz),
                "timeout_s": float(timeout_s),
            },
            read_timeout_s=float(timeout_s) + 5.0,
        )
        if not resp.get("async"):
            return resp
        deadline = _time.monotonic() + float(timeout_s) + 5.0
        state = resp
        while _time.monotonic() < deadline:
            state = self._call({"cmd": "player_state"})
            if state.get("done"):
                return state
            _time.sleep(0.05)
        self.stop_trajectory()
        raise TimeoutError(
            f"play_trajectory: not done after {timeout_s:.1f}s "
            f"(frame {state.get('frame')}/{state.get('total')})"
        )

    def player_state(self) -> dict:
        return self._call({"cmd": "player_state"})

    def stop_trajectory(self) -> dict:
        return self._call({"cmd": "stop_trajectory"})

    # -- undercarriage
    def _await_base_idle(self, timeout_s: float, cmd: str) -> None:
        """pump 模式的底盘命令是"发了就走"：轮询到停车，恢复本协议承诺的阻塞语义。

        不轮询的后果实测过：连发的多条**相对**命令互相覆盖停车时刻（9 条
        ``rotate_base(0.7)`` 在 0.13 s 内发完，只走了一次 1.4 s ≈ 0.7 rad，
        而不是 2π）。桥接不认识 ``base_state``（老版本）时不等待，只记 debug。
        """
        import time as _time

        deadline = _time.monotonic() + float(timeout_s) + 5.0
        while _time.monotonic() < deadline:
            try:
                state = self._call({"cmd": "base_state"})
            except Exception as exc:  # noqa: BLE001 - 老桥没有这条命令
                logger.debug("%s: base_state unavailable (%s); not waiting", cmd, exc)
                return
            if not state.get("busy"):
                return
            _time.sleep(0.2)
        logger.warning("%s: base motion still busy after %.1fs", cmd, timeout_s)

    def navigate_relative(
        self, dx_m: float, dyaw_rad: float, *, timeout_s: float
    ) -> dict:
        resp = self._call(
            {
                "cmd": "navigate_relative",
                "dx_m": float(dx_m),
                "dyaw_rad": float(dyaw_rad),
                "timeout_s": float(timeout_s),
            },
            read_timeout_s=float(timeout_s) + 5.0,
        )
        if resp.get("async"):
            self._await_base_idle(timeout_s, "navigate_relative")
        return dict(resp["result"])

    def navigate_arc(
        self, radius_m: float, dyaw_rad: float, *, timeout_s: float
    ) -> dict:
        resp = self._call(
            {
                "cmd": "navigate_arc",
                "radius_m": float(radius_m),
                "dyaw_rad": float(dyaw_rad),
                "timeout_s": float(timeout_s),
            },
            read_timeout_s=float(timeout_s) + 5.0,
        )
        if resp.get("async"):
            self._await_base_idle(timeout_s, "navigate_arc")
        return dict(resp["result"])

    def base_pose(self) -> dict:
        """The bridge has served ``base_pose`` since protocol v1 — the live
        x/y/yaw the planner needs for shortest-direction turns."""
        return dict(self._call({"cmd": "base_pose"})["pose"])

    # -- terrain / scoop
    def read_terrain(self) -> list[dict[str, Any]]:
        return [dict(p) for p in self._call({"cmd": "terrain"})["piles"]]

    def scoop_state(self) -> bool:
        return bool(self._call({"cmd": "scoop"})["loaded"])

    def mark_scoop(self, loaded: bool) -> None:
        self._call({"cmd": "mark_scoop", "loaded": bool(loaded)})

    def snapshot(
        self, points: list[list[float]] | None = None
    ) -> dict[str, Any] | None:
        try:
            return self._call({"cmd": "snapshot", "points": points or []})
        except Exception:  # noqa: BLE001 - old bridge has no snapshot: keyframe fallback
            return None

    def surface(self, points: list[list[float]]) -> list[float | None] | None:
        try:
            return self._call({"cmd": "surface", "points": points}).get("surface_m")
        except Exception:  # noqa: BLE001 - old bridge has no surface query
            return None

    # -- camera (stage B)
    def grab_frames(self) -> tuple[np.ndarray, np.ndarray] | None:
        resp = self._call({"cmd": "frame"}, read_timeout_s=10.0)
        if not resp.get("rgb_base64"):
            return None
        shape = tuple(int(v) for v in resp["shape"])
        rgb = np.frombuffer(
            base64.b64decode(resp["rgb_base64"]), dtype=np.uint8
        ).reshape(shape)
        depth = np.frombuffer(
            base64.b64decode(resp["depth_base64"]), dtype=np.float32
        ).reshape(shape[:2])
        return rgb, depth
