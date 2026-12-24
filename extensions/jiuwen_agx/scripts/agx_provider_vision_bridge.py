# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""9700 bridge hosted by the ACT team's `provider_v2_vision` scene.

Why this exists: our viewer bridge cannot host the ACT team's offscreen camera
rig (attaching it next to the viewer's OSG window crashes AGX), while their
`provider_v2` + `VisionSidecar` path is the validated v2_000_lll visual loop.
This process runs in AGX's Python, builds that exact scene, and exposes the
same JSON-line protocol our brain already speaks on 127.0.0.1:9700:

    joints | move_joints | servo_joints | snapshot | surface | terrain |
    scoop | mark_scoop | base_pose | policy_images | view_frame |
    play_trajectory | stop_trajectory | player_state | ping | bye

The bridge only moves/observes; points and the 8-phase schedule still come
from the brain + `act_exec`; the model runs in the brain process via the
in-process `ACT215FBridge`, receiving the front/BEV frames returned by
``policy_images``.

Run with AGX Python (not the repo venv), e.g. via
``scripts/start_provider_vision_bridge.bat``.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import socket
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

AGX_ROOT = Path(os.environ.get("JIUWEN_AGX_ROOT", r"E:\AGX-2.42.2.1"))
ACT_DIR = AGX_ROOT / "act_215f_demo"
SCENARIO_DIR = ACT_DIR / "notes" / "offline_rl_v2_20261110" / "scenarios"
PLAN_SAMPLE = ACT_DIR / "notes" / "offline_rl_v2_20261110" / "plan_sample8.jsonl"
CALIBRATION = (
    ACT_DIR
    / "notes"
    / "offline_rl_v2_20261110"
    / "calibration"
    / "mass_calibration_dualgate_v2.json"
)
RIG = ACT_DIR / "vision" / "rig.json"
URDF = ACT_DIR / "patches" / "bucket_new" / "describe_215i"
MAPPING = ACT_DIR / "notes" / "dualgate_assets" / "agx_mapping_dualgate.json"
IMAGES_DIR = (
    AGX_ROOT / "act_215f_demo" / "notes" / "offline_rl_v2_20261110" / "bridge_images"
)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

for _p in (
    str(ACT_DIR / "notes" / "offline_rl_bridge_v2"),
    str(ACT_DIR),
    str(AGX_ROOT / "deploy" / "215f" / "215F_AGX_MINIMAL"),
    str(AGX_ROOT / "deploy" / "215f" / "pylibs"),
    str(ACT_DIR / "incoming" / "ACT_215F_AGX_Handoff_20261110"),
    str(ACT_DIR / "incoming" / "ACT_215F_DualGate_AGX_20261030"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Provider/vision configuration must be in place BEFORE importing provider_v2.
os.environ.setdefault("OFFLINE_RL_V2_SCENARIOS", str(SCENARIO_DIR))
os.environ.setdefault("OFFLINE_RL_V2_CONFIG", json.dumps({"dataset": "dualgate_v2"}))
if CALIBRATION.is_file():
    os.environ.setdefault("OFFLINE_RL_V2_CALIBRATION", str(CALIBRATION))
os.environ.setdefault("OFFLINE_RL_V2_VISION", "1")
os.environ.setdefault("OFFLINE_RL_V2_IMAGES_DIR", str(IMAGES_DIR))
os.environ.setdefault("OFFLINE_RL_V2_RIG", str(RIG))
os.environ.setdefault("OFFLINE_RL_V2_VISION_STRICT", "1")
os.environ.setdefault("OFFLINE_RL_V2_FINAL_FRAME", "0")
os.environ.setdefault("OFFLINE_RL_V2_VISION_CHANNELS", "front_camera,lidar_bev")
os.environ.setdefault("AGX_OSG_WINDOW", "0")
if not os.environ.get("AGX_215F_URDF_DIR"):
    os.environ["AGX_215F_URDF_DIR"] = str(URDF)

import provider_v2  # noqa: E402
import provider_v2_vision  # noqa: E402
from provider_v2 import native_to_act  # noqa: E402
from vision.record_sidecar import VisionSidecar  # noqa: E402

LOAD_MIN_KG = 10.0
CLEAR_GRID_KG = 1.0
CONTACT_GRID_KG = 50.0
LOAD_STABLE_S = 0.5
LOAD_REL_TOL = 0.02
UNLOAD_FRACTION = 0.5
TERRAIN_SIZE_M = 20.0
TERRAIN_RES = 128
ORIGIN = (0.093, -0.0425, 1.8125)
TIP_LOCAL_M = (-0.8236, 0.0029, 1.2164)

# Third-person display camera presets (world coordinates, metres).  The UI
# switches these live through the 9701 stream connection.
VIEW_PRESETS: dict[str, dict[str, Any]] = {
    "overview": {
        "eye": (10.0, -9.6, 7.0),
        "target": (2.9, 0.0, 1.15),
        "up": (0.0, 0.0, 1.0),
        "fov": 42.0,
    },
    "close": {
        "eye": (8.2, -7.1, 5.1),
        "target": (3.3, -0.7, 1.35),
        "up": (0.0, 0.0, 1.0),
        "fov": 42.0,
    },
    "top": {
        "eye": (2.9, -1.0, 15.0),
        "target": (2.9, -0.2, 0.9),
        "up": (0.0, 1.0, 0.0),
        "fov": 45.0,
    },
}


try:  # Windows default timer granularity is ~15 ms; needed for 30 fps pacing
    import ctypes as _ctypes

    _ctypes.windll.winmm.timeBeginPeriod(1)
except Exception:  # noqa: BLE001 - non-Windows / unavailable
    pass


def _wait_until(target: float) -> None:
    """Sleep/spin until perf_counter() reaches target (sub-ms accuracy)."""
    while True:
        remaining = target - time.perf_counter()
        if remaining <= 0.0:
            return
        if remaining > 0.004:
            time.sleep(remaining - 0.002)


def _jpeg_bytes(img: Any, quality: int = 86) -> bytes:
    import io

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _enhance_view_rgb(rgb: np.ndarray) -> Any:
    from PIL import Image, ImageEnhance, ImageFilter

    img = Image.fromarray(np.ascontiguousarray(rgb)[:, :, :3])
    img = ImageEnhance.Contrast(img).enhance(1.10)
    img = ImageEnhance.Color(img).enhance(1.12)
    img = ImageEnhance.Brightness(img).enhance(1.03)
    return img.filter(
        ImageFilter.UnsharpMask(radius=1.0, percent=70, threshold=2)
    )


def _enhance_front_rgb(arr: np.ndarray) -> Any:
    from PIL import Image, ImageEnhance

    img = Image.fromarray(np.ascontiguousarray(arr).astype(np.uint8))
    img = img.resize((480, 270), Image.Resampling.BILINEAR)
    img = ImageEnhance.Brightness(img).enhance(1.08)
    img = ImageEnhance.Contrast(img).enhance(1.16)
    img = ImageEnhance.Color(img).enhance(1.14)
    return img


_BEV_OVERLAY_CACHE: dict[int, Any] = {}


def _bev_overlay(size: int) -> Any:
    cached = _BEV_OVERLAY_CACHE.get(size)
    if cached is not None:
        return cached
    from PIL import Image, ImageDraw

    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    centre = size / 2.0
    px_per_m = size / 20.0
    width = max(1, int(size / 256))
    for radius_m in (2.0, 5.0, 8.0):
        radius = radius_m * px_per_m
        draw.ellipse(
            (centre - radius, centre - radius, centre + radius, centre + radius),
            outline=(86, 190, 235, 36),
            width=width,
        )
    draw.line((centre, 0, centre, size), fill=(86, 190, 235, 24), width=1)
    draw.line((0, centre, size, centre), fill=(86, 190, 235, 24), width=1)
    draw.ellipse(
        (centre - 5, centre - 5, centre + 5, centre + 5),
        outline=(125, 211, 252, 130),
        width=2,
    )
    _BEV_OVERLAY_CACHE[size] = layer
    return layer


def _enhance_bev_rgb(arr: np.ndarray, size: int = 384) -> Any:
    from PIL import Image, ImageEnhance

    a = np.ascontiguousarray(arr).astype(np.float32) / 255.0
    mask = a.max(axis=2) > 0.002
    boosted = np.clip(np.power(a, 0.55) * 1.40, 0.0, 1.0) * 255.0
    out = np.empty_like(boosted)
    out[..., 0] = 8.0
    out[..., 1] = 18.0
    out[..., 2] = 36.0
    out = np.where(mask[..., None], boosted, out)
    img = Image.fromarray(out.astype(np.uint8)).resize(
        (size, size), Image.Resampling.BILINEAR
    )
    img = ImageEnhance.Contrast(img).enhance(1.10)
    return img


def _plan_row(attempt_id: str) -> dict[str, Any]:
    if PLAN_SAMPLE.is_file():
        for line in PLAN_SAMPLE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("attempt_id") == attempt_id:
                return row
    scenario = json.loads(
        (SCENARIO_DIR / f"{attempt_id}.scenario.json").read_text(encoding="utf-8")
    )
    s = scenario["sampling"]
    return {
        "attempt_id": attempt_id,
        "start_q_deg": s["start_q_deg"],
        "pick": s["pick"],
        "dump": s["dump"],
    }


def _build_session(attempt_id: str, verbose: bool = False):
    sample = _plan_row(attempt_id)
    cfg = provider_v2_vision.vision_config(attempt_id)
    holder: dict[str, Any] = {}
    orig_create_env = provider_v2.create_env

    def hooked(scenario, **kwargs):
        env, mapping = orig_create_env(scenario, **kwargs)
        holder["sidecar"] = VisionSidecar.attach(
            env, scenario, attempt_id, cfg, mapping
        )
        holder["env"] = env
        holder["mapping"] = mapping
        return env, mapping

    provider_v2.create_env = hooked
    try:
        session = provider_v2.create_session(sample)
    finally:
        provider_v2.create_env = orig_create_env
    sidecar = holder.get("sidecar")
    if sidecar is None:
        raise RuntimeError("VisionSidecar.attach did not run")
    sidecar.cfg["session_start_s"] = float(session.start)
    return session, sidecar, holder["env"], holder["mapping"], sample


class LiveFrameHub:
    """Low-latency multi-channel JPEG stream on its own port for the UI.

    Packet layout: ``[4-byte big-endian length][1-byte channel][JPEG bytes]``
    where channel 0=view, 1=front_camera, 2=lidar_bev.  The command server
    stays single-client; this hub only ships already-rendered frames and
    accepts tiny JSON control lines back from the viewer (view preset).
    """

    CHANNEL_IDS = {"view": 0, "front_camera": 1, "lidar_bev": 2}
    ID_NAMES = {0: "view", 1: "front_camera", 2: "lidar_bev"}

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9701,
        fps: float = 30.0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.fps = float(fps)
        self._queue: deque[tuple[int, bytes]] = deque(maxlen=48)
        self._cond = threading.Condition()
        self._client: socket.socket | None = None
        self._stop = threading.Event()
        self._server: socket.socket | None = None
        self._settings_lock = threading.Lock()
        self._settings: dict[str, Any] = {"preset": "overview"}
        try:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((host, self.port))
            srv.listen(8)
            srv.settimeout(0.5)
            self._server = srv
            threading.Thread(
                target=self._accept_loop, name="agx-live-video", daemon=True
            ).start()
            print(
                f"[provider_bridge] live stream on {host}:{self.port} "
                "(view + front_camera + lidar_bev)",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - optional display channel
            print(
                f"[provider_bridge] live stream disabled: {type(exc).__name__}: {exc}",
                flush=True,
            )
            self._server = None

    def has_client(self) -> bool:
        with self._cond:
            return self._client is not None and self._server is not None

    def settings(self) -> dict[str, Any]:
        with self._settings_lock:
            return dict(self._settings)

    def set_preset(self, preset: str) -> bool:
        preset = str(preset or "overview")
        if preset not in VIEW_PRESETS:
            return False
        with self._settings_lock:
            self._settings["preset"] = preset
        return True

    def offer(self, data: bytes, channel: str = "view") -> None:
        cid = self.CHANNEL_IDS.get(str(channel))
        if not data or cid is None:
            return
        with self._cond:
            if self._client is None:
                return
            # Freshness wins: replace any unsent frame of the same channel.
            self._queue = deque(
                (item for item in self._queue if item[0] != cid), maxlen=48
            )
            self._queue.append((cid, data))
            self._cond.notify()

    def _accept_loop(self) -> None:
        while not self._stop.is_set() and self._server is not None:
            try:
                conn, _ = self._server.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with self._cond:
                old = self._client
                self._client = conn
                self._queue.clear()
                self._cond.notify_all()
            if old is not None:
                try:
                    old.close()
                except Exception:  # noqa: BLE001
                    pass
            threading.Thread(
                target=self._read_client,
                args=(conn,),
                name="agx-live-ctrl",
                daemon=True,
            ).start()
            threading.Thread(
                target=self._send_loop,
                args=(conn,),
                name="agx-live-send",
                daemon=True,
            ).start()

    def _drop_client(self, conn: socket.socket) -> None:
        with self._cond:
            if self._client is conn:
                self._client = None
                self._queue.clear()
                self._cond.notify_all()
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass

    def _read_client(self, conn: socket.socket) -> None:
        buf = b""
        try:
            conn.settimeout(0.5)
            while not self._stop.is_set():
                try:
                    chunk = conn.recv(512)
                except socket.timeout:
                    continue
                except OSError:
                    return
                if not chunk:
                    return
                buf += chunk
                if len(buf) > 8192:
                    buf = buf[-1024:]
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    try:
                        msg = json.loads(line.decode("utf-8", "ignore"))
                    except Exception:  # noqa: BLE001 - ignore malformed control line
                        continue
                    if isinstance(msg, dict) and msg.get("preset"):
                        self.set_preset(str(msg["preset"]))
        finally:
            self._drop_client(conn)

    def _send_loop(self, conn: socket.socket) -> None:
        try:
            while not self._stop.is_set():
                with self._cond:
                    while (
                        not self._queue
                        and self._client is conn
                        and not self._stop.is_set()
                    ):
                        self._cond.wait(timeout=0.2)
                    if self._stop.is_set() or self._client is not conn:
                        return
                    cid, frame = self._queue.popleft()
                packet = struct.pack(">IB", len(frame) + 1, cid) + frame
                try:
                    conn.sendall(packet)
                except OSError:
                    return
        finally:
            self._drop_client(conn)

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
            srv = self._server
            client = self._client
            self._server = None
            self._client = None
        for sock in (client, srv):
            if sock is not None:
                try:
                    sock.close()
                except Exception:  # noqa: BLE001
                    pass


class ProviderVisionBridge:
    def __init__(self, attempt_id: str, verbose: bool = False) -> None:
        self.attempt_id = attempt_id
        self.session, self.sidecar, self.env, self.mapping, self.sample = (
            _build_session(attempt_id, verbose=verbose)
        )
        self.sim = self.session.env.sim
        self.names = ("swing", "boom", "arm", "bucket")
        self._seq = 0
        self._pending_capture: bool = False
        self._cached_images: dict[str, Any] | None = None
        self._view_camera: Any = None
        self._view_size: tuple[int, int] | None = None
        self._view_preset_key: str | None = None
        self._view_error: str | None = None
        self._last_live_frame_t: float = 0.0
        self._smooth_beat_index: int = 0
        self._policy_images_seen_at: float = 0.0
        self._active_stream_until: float = 0.0
        self._closed = False
        stream_port = int(os.environ.get("JIUWEN_STREAM_PORT", "9701"))
        self.live_hub = LiveFrameHub("127.0.0.1", stream_port)
        # Serializes socket-driven sim/render work with the optional Qt live
        # window's render tick (AGX is not thread-safe).
        self.sim_lock = threading.RLock()
        self._servo_beats = 0
        self._last_target: dict[str, float] | None = None
        # Material truth mirrors the training side's load rule (ReferencePhaseProvider):
        # free particles >= 10 kg, the bucket clear of the terrain grid, and a
        # stable 0.5 s payload window.  A contact -> clear sequence is required so
        # the t=0 contact particles (bucket parked in the pad, ~59 kg) and the
        # approach artifact (~50 kg while the bucket lifts off) cannot latch.
        self._mat_cache: tuple[float, dict[str, Any]] | None = None
        self._load_samples: deque[tuple[float, float]] = deque()
        self._seen_clear = False
        self._contact = False
        self._loaded = False
        self._load_peak = 0.0
        self._baseline_kg = 0.0
        self._baseline_kg = self._raw_material_kg()

        # Scenario terrain truth for get_terrain (the pad shape is the actual
        # surface; candidates/scan_workface use the measured heightfield).
        scenario = json.loads(
            (SCENARIO_DIR / f"{attempt_id}.scenario.json").read_text(encoding="utf-8")
        )
        terrain = scenario.get("terrain") or {}
        cx, cy = 4.0, 0.0
        try:
            xs = terrain.get("pad_x") or [3.4, 6.6]
            ys = terrain.get("pad_y") or [0.4, 3.6]
            cx = 0.5 * (float(xs[0]) + float(xs[1]))
            cy = 0.5 * (float(ys[0]) + float(ys[1]))
        except (TypeError, ValueError, IndexError):
            pass
        self._piles = [
            {
                "name": "soil_pile_215f",
                "x_m": cx,
                "y_m": cy,
                "z_m": float(terrain.get("pad_top_world_m", 0.9)),
                "volume_m3": float(terrain.get("volume_m3", 2.0) or 2.0),
            }
        ]
        self._init_kinematic_base()

    # -- kinematic undercarriage ---------------------------------------------
    def _init_kinematic_base(self) -> None:
        """Release base_link from the world and make it a kinematic mover.

        Mirrors ``agx_215f_scene.py`` (the viewer scene): the URDF imports
        base_link fixToWorld=True.  Disabling that joint and setting the root
        body KINEMATICS lets the bridge move the whole assembly across the
        world-fixed terrain while preserving all joint angles.
        """
        import agx
        import agxSDK

        sim = self.sim
        base = sim.getRigidBody("base_link")
        if base is None:
            raise RuntimeError("provider scene has no base_link rigid body")
        released: list[str] = []
        for constraint in sim.getConstraints():
            try:
                b0 = constraint.getBodyAt(0)
                b1 = constraint.getBodyAt(1)
            except Exception:  # noqa: BLE001
                continue
            n0 = b0.getName() if b0 is not None else None
            n1 = b1.getName() if b1 is not None else None
            if (n0 == "base_link" and n1 is None) or (
                n1 == "base_link" and n0 is None
            ):
                try:
                    constraint.setEnable(False)
                    released.append(str(constraint.getName()))
                except Exception:  # noqa: BLE001
                    pass
        base.setMotionControl(agx.RigidBody.KINEMATICS)
        cache = getattr(self.env, "_direct_pose_cache", None)
        names = list(cache.keys()) if isinstance(cache, dict) and cache else []
        # Always include the base itself + the URDF mechanism chain; a cache
        # built before/without the root must not leave base_link behind the
        # rigid assembly (otherwise it sinks under gravity while the arm is
        # teleported and the bucket spills its load).
        for required in (
            "base_link",
            "shangche_Link",
            "dongbi_Link",
            "dougan_Link",
            "chandou_Link",
        ):
            if required not in names and sim.getRigidBody(required) is not None:
                names.insert(0, required) if required == "base_link" else names.append(required)
        self._base_body = base
        self._machine_body_names = names
        self._cache_debug = list(cache.keys()) if isinstance(cache, dict) else None
        self._base_move_active = False
        self._base_anchor_pos = [0.0, 0.0, 0.0]
        self._base_anchor_euler = [0.0, 0.0, 0.0]
        self._capture_base_anchor()
        bridge_ref = self

        class _BasePinListener(agxSDK.StepEventListener):
            def __init__(self) -> None:
                super().__init__(agxSDK.StepEventListener.PRE_STEP)

            def pre(self, _time: float) -> None:
                if bridge_ref._base_move_active:
                    return
                try:
                    bridge_ref._pin_base_anchor()
                except Exception:  # noqa: BLE001
                    pass

        self._base_pin_listener = _BasePinListener()
        sim.add(self._base_pin_listener)
        self._base_speed_mps = max(
            0.05, float(os.environ.get("JIUWEN_215F_BASE_MPS", "0.6") or 0.6)
        )
        self._base_turn_rps = max(
            0.05, float(os.environ.get("JIUWEN_215F_BASE_RPS", "0.35") or 0.35)
        )
        self._base_move_serial = 0
        print(
            f"[provider_bridge] kinematic base ready: released={released}, "
            f"bodies={len(names)}",
            flush=True,
        )

    def _capture_base_anchor(self) -> None:
        try:
            p = self._base_body.getPosition()
            e = self._base_body.getRotation().getAsEulerAngles()
            self._base_anchor_pos = [float(p.x()), float(p.y()), float(p.z())]
            self._base_anchor_euler = [float(e.x()), float(e.y()), float(e.z())]
        except Exception:  # noqa: BLE001
            pass

    def _pin_base_anchor(self) -> None:
        import agx

        x, y, z = self._base_anchor_pos
        ex, ey, ez = self._base_anchor_euler
        self._base_body.setPosition(agx.Vec3(x, y, z))
        self._base_body.setRotation(agx.Quat(agx.EulerAngles(ex, ey, ez)))
        self._base_body.setVelocity(agx.Vec3(0.0, 0.0, 0.0))
        self._base_body.setAngularVelocity(agx.Vec3(0.0, 0.0, 0.0))

    def _base_pose_live(self) -> dict[str, float]:
        pos = self._base_body.getPosition()
        rot = self._base_body.getRotation()
        yaw = float(rot.getAsEulerAngles().z())
        return {
            "x_m": float(pos.x()),
            "y_m": float(pos.y()),
            "z_m": float(pos.z()),
            "yaw_rad": yaw,
        }

    def _world_to_base_point(
        self, x_m: float, y_m: float, z_m: float = 0.0
    ) -> tuple[float, float, float]:
        import agx

        local = self._base_body.getFrame().transformPointToLocal(
            agx.Vec3(float(x_m), float(y_m), float(z_m))
        )
        return float(local.x()), float(local.y()), float(local.z())

    def _base_to_world_point(
        self, x_m: float, y_m: float, z_m: float = 0.0
    ) -> tuple[float, float, float]:
        import agx

        world = self._base_body.getFrame().transformPointToWorld(
            agx.Vec3(float(x_m), float(y_m), float(z_m))
        )
        return float(world.x()), float(world.y()), float(world.z())

    def _piles_in_base(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for pile in self._piles:
            item = dict(pile)
            try:
                lx, ly, _lz = self._world_to_base_point(
                    float(pile["x_m"]), float(pile["y_m"]), float(pile.get("z_m", 0.0))
                )
                item["x_m"] = round(lx, 3)
                item["y_m"] = round(ly, 3)
            except Exception:  # noqa: BLE001
                pass
            out.append(item)
        return out

    def _machine_bodies(self) -> list[tuple[str, Any]]:
        out = []
        for name in self._machine_body_names:
            rb = self.sim.getRigidBody(name)
            if rb is not None:
                out.append((name, rb))
        # The separate shovel proxy is locked to the bucket and carries the
        # soil contact geometry; if it is teleported with zero velocity (or
        # left behind) the load falls out during travel.
        proxy = getattr(self.env, "shovel_proxy_body", None)
        if proxy is not None and all(rb is not proxy for _, rb in out):
            out.append((str(proxy.getName()), proxy))
        return out

    def _assembly_pose_at(
        self, goal: dict[str, Any], u: float
    ) -> list[tuple[str, Any, Any, Any]]:
        import agx

        angle = goal["dyaw"] * u
        c, s = math.cos(angle), math.sin(angle)
        rz = agx.Quat(angle, agx.Vec3(0.0, 0.0, 1.0)) if abs(angle) > 0 else None
        pos0 = goal["base_pos0"]
        sx, sy = goal["step_world"]
        tx, ty = sx * u, sy * u
        poses = []
        for name, rb, p0, r0 in goal["bodies"]:
            rel_x = float(p0.x()) - float(pos0.x())
            rel_y = float(p0.y()) - float(pos0.y())
            pos = agx.Vec3(
                float(pos0.x()) + c * rel_x - s * rel_y + tx,
                float(pos0.y()) + s * rel_x + c * rel_y + ty,
                float(p0.z()),
            )
            # World-frame yaw: q_new = rz * q0.  AGX leftMult(other) returns
            # other * this, so call it on r0 (not on rz, which rotates every
            # body around its own local Z and tears the assembly apart).
            rot = r0 if rz is None else r0.leftMult(rz)
            poses.append((name, rb, pos, rot))
        return poses

    def _finish_base_move(self, goal: dict[str, Any]) -> None:
        import agx

        zero = agx.Vec3(0.0, 0.0, 0.0)
        cache = getattr(self.env, "_direct_pose_cache", None)
        for name, rb, pos, rot in self._assembly_pose_at(goal, 1.0):
            rb.setPosition(pos)
            rb.setRotation(rot)
            rb.setVelocity(zero)
            rb.setAngularVelocity(zero)
            if isinstance(cache, dict):
                cache[name] = (pos, rot)
        proxy = getattr(self.env, "shovel_proxy_body", None)
        bucket = getattr(self.env, "bucket_body", None)
        if proxy is not None and bucket is not None:
            try:
                proxy.setTransform(bucket.getTransform())
            except Exception:  # noqa: BLE001
                proxy.setPosition(bucket.getPosition())
                proxy.setRotation(bucket.getRotation())
            proxy.setVelocity(zero)
            proxy.setAngularVelocity(zero)
        try:
            p = self._base_body.getPosition()
            self.env._base_reference_pos = np.array(  # noqa: SLF001
                [float(p.x()), float(p.y()), float(p.z())], dtype=float
            )
        except Exception:  # noqa: BLE001
            pass
        try:
            self.session.read()
        except Exception:  # noqa: BLE001
            pass
        self._mat_cache = None
        self._sync_bev_center()

    def _sync_bev_center(self) -> None:
        vision = getattr(self.sidecar, "vision", None)
        bev = getattr(vision, "bev", None) if vision is not None else None
        if bev is None:
            return
        try:
            pose = self._base_pose_live()
            centre = np.asarray([pose["x_m"], pose["y_m"]], dtype=float)
            bev.centre = centre
            if vision is not None:
                vision.centre_xy = [float(centre[0]), float(centre[1])]
        except Exception:  # noqa: BLE001
            pass

    def _move_base_world(
        self,
        step_world: tuple[float, float],
        dyaw_rad: float,
        *,
        timeout_s: float = 30.0,
    ) -> dict[str, float]:
        """Animate a rigid whole-machine move (rotate + translate) in sim time."""
        import agx

        sim = self.sim
        # Snapshot poses into independent AGX values: getPosition()/getRotation()
        # may return references that follow the live body.  Reusing those inside
        # the per-substep interpolation made the base ratchet downward as the
        # solver settled (observed base z -> -0.65 m and the soil spilled).
        start_bodies: list[tuple[str, Any, Any, Any]] = []
        for name, rb in self._machine_bodies():
            p = rb.getPosition()
            r = rb.getRotation()
            e = r.getAsEulerAngles()
            start_bodies.append(
                (
                    name,
                    rb,
                    agx.Vec3(float(p.x()), float(p.y()), float(p.z())),
                    agx.Quat(agx.EulerAngles(float(e.x()), float(e.y()), float(e.z()))),
                )
            )
        bp = self._base_body.getPosition()
        goal: dict[str, Any] = {
            "bodies": start_bodies,
            "base_pos0": agx.Vec3(float(bp.x()), float(bp.y()), float(bp.z())),
            "step_world": (float(step_world[0]), float(step_world[1])),
            "dyaw": float(dyaw_rad),
        }
        if not goal["bodies"]:
            # Should not happen; move only the base body as a fallback.
            rb = self._base_body
            poses = [(rb.getName(), rb, rb.getPosition(), rb.getRotation())]
            goal["bodies"] = poses
        duration = max(
            math.hypot(goal["step_world"][0], goal["step_world"][1])
            / self._base_speed_mps,
            abs(goal["dyaw"]) / self._base_turn_rps,
            0.15,
        )
        executor = getattr(self.session, "executor", None)
        if executor is not None:
            try:
                executor.stop()
            except Exception:  # noqa: BLE001
                pass
        sim_dt = float(sim.getTimeStep())
        steps = max(1, int(math.ceil(duration / max(sim_dt, 1e-6))))
        hub = getattr(self, "live_hub", None)
        live = hub is not None and hub.has_client()
        self._base_move_serial += 1
        self._base_move_active = True
        # Freeze every mechanism body as KINEMATICS during the travel: the
        # hinge motors are open-loop speed controllers and gravity/soil loads
        # would otherwise sag the arm while the base is being carried across,
        # spilling the load.  Kinematic bodies still push soil particles with
        # the prescribed velocities.
        motion_backup: list[tuple[Any, Any]] = []
        machine_bodies = self._machine_bodies()
        machine_names = {name for name, _ in machine_bodies}
        for _name, rb in machine_bodies:
            try:
                motion_backup.append((rb, rb.getMotionControl()))
                rb.setMotionControl(agx.RigidBody.KINEMATICS)
            except Exception:  # noqa: BLE001
                pass
        constraint_backup: list[tuple[Any, bool]] = []
        for constraint in sim.getConstraints():
            try:
                b0 = constraint.getBodyAt(0)
                b1 = constraint.getBodyAt(1)
                n0 = b0.getName() if b0 is not None else None
                n1 = b1.getName() if b1 is not None else None
                if n0 in machine_names and n1 in machine_names:
                    was = bool(constraint.getEnable())
                    constraint_backup.append((constraint, was))
                    constraint.setEnable(False)
            except Exception:  # noqa: BLE001
                pass
        try:
            for index in range(steps):
                u0 = index / float(steps)
                u1 = min((index + 1) / float(steps), 1.0)
                s0 = u0 * u0 * (3.0 - 2.0 * u0)
                s1 = u1 * u1 * (3.0 - 2.0 * u1)
                poses_now = self._assembly_pose_at(goal, s0)
                poses_next = self._assembly_pose_at(goal, s1)
                spin_z = goal["dyaw"] * (s1 - s0) / max(sim_dt, 1e-9)
                for (_, rb, p, r), (_, _rb2, p2, _r2) in zip(
                    poses_now, poses_next, strict=True
                ):
                    rb.setPosition(p)
                    rb.setRotation(r)
                    rb.setVelocity(
                        agx.Vec3(
                            (p2.x() - p.x()) / max(sim_dt, 1e-9),
                            (p2.y() - p.y()) / max(sim_dt, 1e-9),
                            0.0,
                        )
                    )
                    rb.setAngularVelocity(agx.Vec3(0.0, 0.0, spin_z))
                sim.stepForward()
                if live:
                    if index % 2 == 1 or index == steps - 1:
                        started = time.perf_counter()
                        self._offer_live_frame(
                            force=True,
                            include_cameras=(index % 6 == 5 or index == steps - 1),
                        )
                        _wait_until(started + (1.0 / 30.0))
        finally:
            self._finish_base_move(goal)
            for rb, control in motion_backup:
                try:
                    rb.setMotionControl(control)
                except Exception:  # noqa: BLE001
                    pass
            for constraint, was_enabled in constraint_backup:
                try:
                    constraint.setEnable(was_enabled)
                except Exception:  # noqa: BLE001
                    pass
            self._base_move_active = False
            self._capture_base_anchor()
        return self._base_pose_live()

    def _move_base(
        self,
        dx_m: float,
        dy_m: float = 0.0,
        dyaw_rad: float = 0.0,
        *,
        timeout_s: float = 30.0,
    ) -> dict[str, float]:
        """Turn by dyaw then translate (dx,dy) in the NEW heading (body frame)."""
        pose = self._base_pose_live()
        new_yaw = pose["yaw_rad"] + float(dyaw_rad)
        new_yaw = (new_yaw + math.pi) % (2.0 * math.pi) - math.pi
        c, s = math.cos(new_yaw), math.sin(new_yaw)
        step_world = (
            c * float(dx_m) - s * float(dy_m),
            s * float(dx_m) + c * float(dy_m),
        )
        return self._move_base_world(step_world, float(dyaw_rad), timeout_s=timeout_s)

    # -- helpers -------------------------------------------------------------
    def _joints_dict(self, q_baks: Any) -> dict[str, float]:
        q = [float(v) for v in q_baks]  # [boom, arm, bucket, swing]
        return {
            "swing": q[3],
            "boom": q[0],
            "arm": q[1],
            "bucket": q[2],
        }

    def _target_baks(self, targets: dict[str, Any]) -> list[float]:
        # Bridge targets may be partial (unmentioned joints hold), matching the
        # RemoteSimBackend contract; merge onto the measured joints.
        d = self._joints_native()
        d.update({str(k): float(v) for k, v in targets.items()})
        return [d["boom"], d["arm"], d["bucket"], d["swing"]]

    def _joints_native(self) -> dict[str, float]:
        return self._joints_dict(self.session.q())

    def _material_state(self) -> dict[str, Any]:
        """Fresh (or same-stamp cached) probe reading + load-latch update."""
        try:
            obs = self.session.read()
        except Exception:
            return {"elapsed_s": 0.0, "payload_kg": 0.0, "grid_kg": None}
        material = obs.get("material") or {}
        if not isinstance(material, dict):
            return {
                "elapsed_s": float(obs.get("elapsed_s", 0.0)),
                "payload_kg": 0.0,
                "grid_kg": None,
            }
        try:
            elapsed = float(obs.get("elapsed_s", 0.0))
        except (TypeError, ValueError):
            elapsed = 0.0
        cached = self._mat_cache
        if cached is not None and abs(cached[0] - elapsed) < 1e-9:
            return cached[1]
        payload = 0.0
        for key in ("bucket_payload_kg", "payload_particle_kg", "payload_kg"):
            if material.get(key) is not None:
                try:
                    payload = float(material[key])
                except (TypeError, ValueError):
                    payload = 0.0
                break
        grid_raw = material.get("payload_grid_kg")
        try:
            grid = None if grid_raw is None else float(grid_raw)
        except (TypeError, ValueError):
            grid = None
        state = {
            "elapsed_s": elapsed,
            "payload_kg": payload,
            "grid_kg": grid,
            "particles_inside": material.get("particles_inside"),
        }
        self._mat_cache = (elapsed, state)
        self._update_load_latch(elapsed, payload, grid)
        return state

    def _stable_payload(self, elapsed_s: float, payload: float) -> bool:
        cutoff = float(elapsed_s) - LOAD_STABLE_S
        past = None
        for stamp, value in reversed(self._load_samples):
            if stamp <= cutoff + 1e-9:
                past = (stamp, value)
                break
        if past is None:
            return False
        stamp, value = past
        if elapsed_s - stamp < LOAD_STABLE_S - 0.06:
            return False
        denom = max(abs(payload), abs(value), 1e-9)
        return abs(payload - value) / denom <= LOAD_REL_TOL

    def _update_load_latch(
        self, elapsed_s: float, payload: float, grid: float | None
    ) -> None:
        """Track carried material with the training side's load rule.

        Contact -> clear sequence: the bucket must first leave the terrain grid
        (initial contact particles are not a load), then newly touch it (dig),
        then clear again while holding a stable free-particle payload.  A large
        payload drop (>50 % from the carried peak) or ``mark_scoop(False)``
        clears the latch.
        """
        if grid is not None and grid <= CLEAR_GRID_KG:
            self._seen_clear = True
        if self._seen_clear and grid is not None and grid >= CONTACT_GRID_KG:
            self._contact = True
        self._load_samples.append((float(elapsed_s), float(payload)))
        while self._load_samples and float(elapsed_s) - self._load_samples[0][0] > 2.0:
            self._load_samples.popleft()
        stable = self._stable_payload(float(elapsed_s), float(payload))
        if not self._loaded:
            if (
                self._contact
                and (grid is None or grid <= CLEAR_GRID_KG)
                and payload >= LOAD_MIN_KG
                and stable
            ):
                self._loaded = True
                self._load_peak = float(payload)
                self._contact = False
                print(
                    f"[bridge] load latch ON at elapsed={elapsed_s:.1f}s "
                    f"payload={payload:.1f}kg grid={grid}",
                    flush=True,
                )
        else:
            self._load_peak = max(self._load_peak, float(payload))
            cleared = grid is None or grid <= CLEAR_GRID_KG
            if payload < LOAD_MIN_KG:
                self._loaded = False
                self._load_peak = 0.0
                print(
                    f"[bridge] load latch OFF (payload low) at elapsed={elapsed_s:.1f}s "
                    f"payload={payload:.1f}kg grid={grid}",
                    flush=True,
                )
            elif (
                cleared
                and self._load_peak > 0.0
                and payload < UNLOAD_FRACTION * self._load_peak
            ):
                peak = self._load_peak
                self._loaded = False
                self._load_peak = 0.0
                print(
                    f"[bridge] load latch OFF (dropped) at elapsed={elapsed_s:.1f}s "
                    f"payload={payload:.1f}kg peak={peak:.1f} grid={grid}",
                    flush=True,
                )

    def _raw_material_kg(self) -> float:
        return float(self._material_state().get("payload_kg", 0.0))

    def _scoop(self) -> bool:
        self._material_state()
        return bool(self._loaded)

    def _height_at(self, x_m: float, y_m: float) -> float | None:
        try:
            cell = TERRAIN_SIZE_M / TERRAIN_RES
            half = TERRAIN_RES // 2
            i = int(round(float(x_m) / cell)) + half
            j = int(round(float(y_m) / cell)) + half
            if not (0 <= i < TERRAIN_RES and 0 <= j < TERRAIN_RES):
                return None
            hf = self.env.ground.getHeightField()
            try:
                return float(hf.getHeight(i, j))
            except Exception:
                getter = getattr(self.env.ground, "getHeight", None)
                if getter is None:
                    return None
                import agx

                return float(getter(agx.Vec2i(i, j)))
        except Exception:
            return None

    def _surface(self, points: list[list[float]] | None) -> list[float | None]:
        """Soil height at each BASE-frame (x, y); converts through the base pose."""
        out: list[float | None] = []
        for point in points or []:
            try:
                bx, by = float(point[0]), float(point[1])
                wx, wy, _wz = self._base_to_world_point(bx, by, 0.0)
                out.append(self._height_at(wx, wy))
            except (TypeError, ValueError, IndexError):
                out.append(None)
        return out

    def _tip(self) -> dict[str, Any] | None:
        """Cutting-edge tip (IK frame) plus ACT training lip center.

        Native 215F exposes ``policy_m`` as the cutting-edge tip and
        ``act_lip_*`` as the bucket lip center.  The IK cycle was calibrated on
        the cutting edge, while ACT was trained on the lip center; returning
        the lip as ``policy_m`` made every IK entry target ~1 m away from what
        the controller was aiming at.
        """
        lip_world: list[float] | None = None
        try:
            lip = self.env._get_lip_world()  # noqa: SLF001 - delivered recorder hook
            if lip is not None:
                lip_world = [float(v) for v in lip[0]]
        except Exception:
            lip_world = None
        tip_world: list[float] | None = None
        try:
            import agx

            bucket_body = getattr(self.env, "bucket_body", None)
            if bucket_body is not None:
                w = bucket_body.getFrame().transformPointToWorld(agx.Vec3(*TIP_LOCAL_M))
                tip_world = [float(w.x()), float(w.y()), float(w.z())]
        except Exception:
            tip_world = None
        if tip_world is None:
            tip_world = lip_world
        if tip_world is None:
            return None
        tip_local = self._world_to_base_point(*tip_world)
        tip_policy = [tip_local[i] - ORIGIN[i] for i in range(3)]
        out: dict[str, Any] = {
            "world_m": tip_world,
            "policy_m": tip_policy,
            "base_pose": self._base_pose_live(),
        }
        if lip_world is not None:
            lip_local = self._world_to_base_point(*lip_world)
            out["act_lip_world_m"] = lip_world
            out["act_lip_policy_m"] = [lip_local[i] - ORIGIN[i] for i in range(3)]
        return out

    def _execute(self, target_baks: list[float]) -> dict[str, Any]:
        result = self.session.execute_target(target_baks, 0.1)
        if self._pending_capture:
            try:
                self.sidecar.attach_next_elapsed(
                    self._seq, float(self.sim.getTimeStamp())
                )
            except Exception:
                pass
            self._seq += 1
            self._pending_capture = False
            self._cached_images = None
        return result

    def _execute_step(
        self,
        target_baks: list[float],
        *,
        force_frames: bool = False,
        pace_frames: bool = False,
        single_frame: bool = False,
    ) -> None:
        """Advance one 0.1 s control beat, streaming substep frames when viewed."""
        hub = getattr(self, "live_hub", None)
        executor = getattr(self.session, "executor", None)
        if hub is not None and hub.has_client() and executor is not None:
            self._execute_smooth(
                target_baks,
                executor,
                force_frames=force_frames,
                pace_frames=pace_frames,
                single_frame=single_frame,
            )
            return
        self._execute(target_baks)

    def _execute_smooth(
        self,
        target_baks: list[float],
        executor: Any,
        *,
        force_frames: bool = False,
        pace_frames: bool = False,
        single_frame: bool = False,
    ) -> None:
        """Same 6x(1/60 s) motor substeps as AGXExecutor.execute, with frames.

        The state update, clipping and controller are identical; the only
        difference is that a third-person frame is rendered every other
        substep and offered to the live-view socket so the browser can show
        30 fps motion while the policy still consumes the 10 Hz observation.
        """
        requested = np.asarray(target_baks, dtype=float)
        q_baks = executor.read_native_baks()
        accepted_baks = executor._clip_baks(requested, q_baks)  # noqa: SLF001
        accepted_sbak = np.asarray(
            [accepted_baks[3], accepted_baks[0], accepted_baks[1], accepted_baks[2]],
            dtype=float,
        )
        t0 = float(executor.sim.getTimeStamp())
        max_track_error = 0.0
        steps = int(getattr(provider_v2, "STEPS_PER_CONTROL", 6))
        beat_index = self._smooth_beat_index
        self._smooth_beat_index = beat_index + 1
        # ACT calls policy_images every beat and that path already renders and
        # offers enhanced camera frames from the sidecar record.  IK (no policy
        # capture) samples the two cameras here every control beat.
        del beat_index
        recent_policy = (time.monotonic() - self._policy_images_seen_at) < 1.0
        want_cameras = not recent_policy
        for substep in range(steps):
            q_sbak = np.asarray(executor.read_mapping(), dtype=float)
            errors = accepted_sbak - q_sbak
            speeds = np.clip(
                executor.kp_per_s * errors,
                -executor.caps_rad_s,
                executor.caps_rad_s,
            )
            lo = executor.limits_sbak_native[:, 0]
            hi = executor.limits_sbak_native[:, 1]
            speed_to_low = (lo - q_sbak) / 0.1
            speed_to_high = (hi - q_sbak) / 0.1
            speeds = np.maximum(speed_to_low, np.minimum(speed_to_high, speeds))
            for motor, sign, speed in zip(
                executor.motors, executor.signs, speeds, strict=False
            ):
                motor.setSpeed(float(sign) * float(speed))
            max_track_error = max(
                max_track_error, float(np.max(np.abs(accepted_sbak - q_sbak)))
            )
            executor.sim.stepForward()
            last_substep = substep == steps - 1
            if single_frame:
                should_render = last_substep
            else:
                should_render = substep % 2 == 1 or last_substep
            if should_render:
                render_started = time.monotonic()
                self._offer_live_frame(
                    force=force_frames,
                    include_cameras=(last_substep and want_cameras),
                )
                if pace_frames and not single_frame:
                    # Spread the 3 substep frames evenly across the 0.1 s control
                    # beat (~30 fps wall clock). Rendering costs ~20 ms; waiting
                    # the remainder keeps frame gaps at ~33 ms instead of a burst
                    # followed by a blank gap at each beat boundary.
                    _wait_until(render_started + (1.0 / 30.0))
        t1 = float(executor.sim.getTimeStamp())
        q_after = executor.read_native_baks()
        executor.execute_calls = int(getattr(executor, "execute_calls", 0)) + 1
        executor.last_exec = {
            "requested_native_baks_rad": requested.tolist(),
            "accepted_native_baks_rad": accepted_baks.tolist(),
            "q_before_native_baks_rad": np.asarray(q_baks).tolist(),
            "q_after_native_baks_rad": np.asarray(q_after).tolist(),
            "target_clipped": bool(np.any(np.abs(requested - accepted_baks) > 1e-12)),
            "max_substep_track_error_rad": max_track_error,
            "sim_time_advanced_s": t1 - t0,
            "raw_angle_now_sbak_rad": np.asarray(executor.prev_raw).tolist(),
        }
        try:
            self.session.read()
        except Exception:  # noqa: BLE001 - observation refresh is best effort
            pass
        # Same post-action bookkeeping as _execute(): close the sidecar record
        # for this beat and advance the sequence so the next policy_images call
        # captures a fresh frame instead of returning the cached one forever.
        if self._pending_capture:
            try:
                self.sidecar.attach_next_elapsed(
                    self._seq, float(self.sim.getTimeStamp())
                )
            except Exception:
                pass
            self._seq += 1
            self._pending_capture = False
            self._cached_images = None

    def _prepare_front_view(self) -> None:
        vision = getattr(self.sidecar, "vision", None)
        front = getattr(vision, "front", None) if vision is not None else None
        if front is None:
            return
        try:
            eye, target = front.pose()
            front.cam.set_view(eye, target, [0.0, 0.0, 1.0])
        except Exception:  # noqa: BLE001 - display view is best effort
            pass

    def _camera_display_jpegs(self) -> dict[str, bytes]:
        """Enhanced JPEGs of the two policy cameras for the UI (fresh render)."""
        self._sync_bev_center()
        vision = getattr(self.sidecar, "vision", None)
        if vision is None:
            return {}
        out: dict[str, bytes] = {}
        front = getattr(vision, "front", None)
        if front is not None:
            try:
                arr = np.ascontiguousarray(front.cam.rgb()[:, :, :3], dtype=np.uint8)
                out["front_camera"] = _jpeg_bytes(_enhance_front_rgb(arr), 82)
            except Exception:  # noqa: BLE001 - display is best effort
                pass
        bev = getattr(vision, "bev", None)
        if bev is not None:
            try:
                arr = np.ascontiguousarray(bev.capture(), dtype=np.uint8)
                out["lidar_bev"] = _jpeg_bytes(_enhance_bev_rgb(arr), 82)
            except Exception:  # noqa: BLE001 - display is best effort
                pass
        return out

    def _capture(self) -> dict[str, Any]:
        if self._pending_capture and self._cached_images is not None:
            return self._cached_images
        obs = self.session.read()
        self.sidecar.capture_pre_action(
            self._seq,
            float(obs["elapsed_s"]),
            native_to_act(obs["native_q_baks_rad"]),
            int(obs["phase"]),
            float(self.session.start),
        )
        record = self.sidecar.records[-1]
        frames = {}
        for name in ("front_camera", "lidar_bev"):
            arr = np.ascontiguousarray(record[name])
            frames[name] = {
                "shape": [int(v) for v in arr.shape],
                "dtype": "uint8",
                "data": base64.b64encode(arr.tobytes()).decode("ascii"),
            }
        self._pending_capture = True
        self._cached_images = frames
        self._policy_images_seen_at = time.monotonic()
        hub = getattr(self, "live_hub", None)
        if hub is not None and hub.has_client():
            try:
                hub.offer(
                    _jpeg_bytes(
                        _enhance_front_rgb(np.ascontiguousarray(record["front_camera"])),
                        82,
                    ),
                    "front_camera",
                )
                hub.offer(
                    _jpeg_bytes(
                        _enhance_bev_rgb(np.ascontiguousarray(record["lidar_bev"])),
                        82,
                    ),
                    "lidar_bev",
                )
            except Exception:  # noqa: BLE001 - display is best effort
                pass
        return frames

    def idle_render_tick(self) -> None:
        """Render an extra view frame while waiting for the brain's next command.

        ACT's brain spends ~60-100 ms between beats in observation/model
        inference, during which the bridge command server is idle.  Rendering
        on that wait keeps the ~30 fps view stream going without adding time to
        each control beat.  A short activity lease keeps this off when idle.
        """
        if time.monotonic() > self._active_stream_until:
            return
        hub = getattr(self, "live_hub", None)
        if hub is None or not hub.has_client():
            return
        if not self.sim_lock.acquire(blocking=False):
            return
        try:
            self._offer_live_frame(force=False, include_cameras=False)
        finally:
            self.sim_lock.release()

    def _capture_view_bytes(
        self, width: int = 640, height: int = 360
    ) -> bytes | None:
        if self._view_error is not None:
            return None
        try:
            from vision.cameras import RenderCamera

            size = (max(160, min(int(width), 1280)), max(90, min(int(height), 720)))
            preset_name = "overview"
            hub = getattr(self, "live_hub", None)
            if hub is not None:
                candidate = str(hub.settings().get("preset") or "overview")
                if candidate in VIEW_PRESETS:
                    preset_name = candidate
            spec = VIEW_PRESETS[preset_name]
            if self._view_camera is None or self._view_size != size:
                cam = RenderCamera(self.sidecar.app, size[0], size[1])
                self._view_camera = cam
                self._view_size = size
                self._view_preset_key = None
            if self._view_preset_key != preset_name:
                self._view_camera.set_view(
                    spec["eye"], spec["target"], spec.get("up", (0.0, 0.0, 1.0))
                )
                self._view_camera.set_perspective(float(spec.get("fov", 42.0)), 0.1, 100.0)
                self._view_preset_key = preset_name
            self._prepare_front_view()
            self.sidecar.app.executeOneStepWithGraphics(self.sidecar.timer)
            rgb = np.ascontiguousarray(self._view_camera.rgb())[:, :, :3]
            return _jpeg_bytes(_enhance_view_rgb(rgb), 82)
        except Exception as exc:  # noqa: BLE001 - optional visualisation
            self._view_error = f"{type(exc).__name__}: {exc}"
            return None

    def _offer_live_frame(
        self, *, force: bool = False, include_cameras: bool = False
    ) -> None:
        hub = getattr(self, "live_hub", None)
        if hub is None or not hub.has_client():
            return
        now = time.monotonic()
        if not force and now - self._last_live_frame_t < (1.0 / 30.0):
            return
        data = self._capture_view_bytes(640, 360)
        if data:
            self._last_live_frame_t = now
            hub.offer(data, "view")
        if include_cameras:
            for name, jpeg in self._camera_display_jpegs().items():
                hub.offer(jpeg, name)

    def _capture_view(self, width: int = 640, height: int = 360) -> dict[str, Any]:
        """Render the third-person view on demand (same path as --qt-window)."""
        data = self._capture_view_bytes(width, height)
        if data is None:
            return {"available": False, "error": self._view_error}
        size = self._view_size or (int(width), int(height))
        return {
            "available": True,
            "view": {
                "format": "jpeg",
                "width": int(size[0]),
                "height": int(size[1]),
                "data": base64.b64encode(data).decode("ascii"),
            },
        }

    # -- protocol ------------------------------------------------------------
    def handle(self, req: dict[str, Any]) -> dict[str, Any]:
        cmd = str(req.get("cmd", ""))
        if cmd == "ping":
            return {"pong": True}
        if cmd == "joints":
            return {"joints": self._joints_native()}
        if cmd == "base_pose":
            return {"pose": self._base_pose_live()}
        if cmd == "base_state":
            return {"busy": False, "remaining_s": 0.0}
        if cmd == "terrain":
            return {"piles": self._piles_in_base()}
        if cmd == "material":
            state = self._material_state()
            return {
                "kg": float(state.get("payload_kg", 0.0)),
                "raw_kg": float(state.get("payload_kg", 0.0)),
                "grid_kg": state.get("grid_kg"),
                "baseline_kg": self._baseline_kg,
                "loaded": bool(self._loaded),
            }
        if cmd == "scoop":
            return {"loaded": bool(self._scoop())}
        if cmd == "mark_scoop":
            loaded = bool(req.get("loaded"))
            self._loaded = loaded
            if not loaded:
                self._load_peak = 0.0
                self._contact = False
            return {"loaded": bool(self._loaded)}
        if cmd == "surface":
            return {"surface_m": self._surface(req.get("points"))}
        if cmd == "snapshot":
            points = req.get("points") or []
            out: dict[str, Any] = {
                "joints": self._joints_native(),
                "scoop": bool(self._scoop()),
                "base_pose": self._base_pose_live(),
            }
            if points:
                out["surface_m"] = self._surface(points)
            tip = self._tip()
            if tip is not None:
                out["tip"] = tip
            return out
        if cmd == "policy_images":
            return {"available": True, "images": self._capture()}
        if cmd == "display_images":
            try:
                self._prepare_front_view()
                self.sidecar.app.executeOneStepWithGraphics(self.sidecar.timer)
                jpegs = self._camera_display_jpegs()
            except Exception as exc:  # noqa: BLE001 - display only
                return {
                    "available": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            images: dict[str, Any] = {}
            for name, data in jpegs.items():
                width, height = (480, 270) if name == "front_camera" else (384, 384)
                images[name] = {
                    "format": "jpeg",
                    "width": width,
                    "height": height,
                    "data": base64.b64encode(data).decode("ascii"),
                }
            return {"available": bool(images), "images": images}
        if cmd == "view_frame":
            return self._capture_view(
                int(req.get("width", 640) or 640),
                int(req.get("height", 360) or 360),
            )
        if cmd == "view_preset":
            preset = str(req.get("preset") or "overview")
            ok = False
            hub = getattr(self, "live_hub", None)
            if hub is not None:
                ok = hub.set_preset(preset)
            return {"preset": preset, "available": bool(ok)}
        if cmd in ("move_joints", "servo_joints"):
            targets = req.get("targets") or {}
            target = self._target_baks(targets)
            self._last_target = {
                "swing": target[3],
                "boom": target[0],
                "arm": target[1],
                "bucket": target[2],
            }
            hub_live = getattr(self, "live_hub", None) is not None and self.live_hub.has_client()
            if cmd == "servo_joints":
                self._servo_beats += 1
                self._active_stream_until = time.monotonic() + 0.5
                # Three substep frames evenly paced across the 0.1 s beat give
                # the 30 fps view; ACT also gets camera frames from _capture().
                self._execute_step(
                    target, force_frames=hub_live, pace_frames=hub_live
                )
                return {"joints": self._joints_native()}
            timeout_s = float(req.get("timeout_s", 5.0) or 5.0)
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                started = time.monotonic()
                self._active_stream_until = time.monotonic() + 0.5
                self._execute_step(
                    target, force_frames=hub_live, pace_frames=hub_live
                )
                if hub_live:
                    _wait_until(started + 0.1)
                q = self.session.q()
                if max(abs(float(q[i]) - float(target[i])) for i in range(4)) < 0.01:
                    break
            return {"joints": self._joints_native()}
        if cmd == "play_trajectory":
            frames = req.get("frames") or []
            names = [str(v) for v in (req.get("names") or self.names)]
            rate = float(req.get("rate_hz", 10.0) or 10.0)
            if frames:
                # RemoteSimBackend trajectories are sampled at 60 Hz, but the
                # provider plant advances in 0.1 s control steps.  Playing every
                # 60 Hz row as a 0.1 s step made a 2 s move last 12 s in sim and
                # wrecks the IK closed loop; resample to the 10 Hz control clock.
                control_dt = 0.1
                stride = max(1, int(round(rate * control_dt))) if rate > 0 else 1
                indices = list(range(0, len(frames), stride))
                if indices[-1] != len(frames) - 1:
                    indices.append(len(frames) - 1)
                hub_live = (
                    getattr(self, "live_hub", None) is not None
                    and self.live_hub.has_client()
                )
                for index in indices:
                    row = frames[index]
                    values = {
                        name: float(v) for name, v in zip(names, row, strict=False)
                    }
                    started = time.monotonic()
                    self._active_stream_until = time.monotonic() + 0.5
                    self._execute_step(
                        self._target_baks(values),
                        force_frames=True,
                        pace_frames=hub_live,
                    )
                    if rate > 0:
                        _wait_until(started + control_dt)
            return {"done": True, "frames": len(frames)}
        if cmd == "player_state":
            return {
                "playing": False,
                "done": True,
                "frame": 0,
                "total": 0,
                "rate_hz": 0.0,
            }
        if cmd == "stop_trajectory":
            return {"done": True}
        if cmd == "navigate_relative":
            dx = float(req.get("dx_m", 0.0) or 0.0)
            dyaw = float(req.get("dyaw_rad", 0.0) or 0.0)
            timeout_s = float(req.get("timeout_s", 30.0) or 30.0)
            pose = self._move_base(dx, 0.0, dyaw, timeout_s=timeout_s)
            return {
                "result": {
                    "ok": True,
                    "dx_m": dx,
                    "dyaw_rad": dyaw,
                    "pose": pose,
                    **pose,
                }
            }
        if cmd == "navigate_arc":
            radius = float(req.get("radius_m", 0.0) or 0.0)
            dyaw = float(req.get("dyaw_rad", 0.0) or 0.0)
            timeout_s = float(req.get("timeout_s", 30.0) or 30.0)
            # World-frame chord of the arc in the start heading frame.
            import agx  # noqa: F401 - ensure AGX runtime available
            start = self._base_pose_live()
            c0, s0 = math.cos(start["yaw_rad"]), math.sin(start["yaw_rad"])
            chord_x = radius * math.sin(dyaw)
            chord_y = radius * (1.0 - math.cos(dyaw))
            step_world = (
                c0 * chord_x - s0 * chord_y,
                s0 * chord_x + c0 * chord_y,
            )
            pose = self._move_base_world(step_world, dyaw, timeout_s=timeout_s)
            return {
                "result": {
                    "ok": True,
                    "radius_m": radius,
                    "dyaw_rad": dyaw,
                    "pose": pose,
                    **pose,
                }
            }
        if cmd == "reset":
            # AGX cannot rebuild the scene safely in-process; the console
            # responds by restarting this bridge process to get a fresh scene.
            self._closed = True
            return {"reset": True, "closing": True}
        if cmd == "bye":
            self._closed = True
            return {"bye": True}
        raise ValueError(f"unknown command {cmd!r}")

    def close(self) -> None:
        try:
            self.live_hub.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.sidecar.close()
        except Exception:
            pass
        try:
            self.session.stop()
        except Exception:
            pass


def serve(bridge: ProviderVisionBridge, host: str, port: int) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(16)
    print(f"[provider_bridge] listening on {host}:{port}", flush=True)
    try:
        while True:
            conn, _addr = srv.accept()
            with conn:
                conn.settimeout(0.02)
                buf = b""
                try:
                    while True:
                        try:
                            chunk = conn.recv(65536)
                        except socket.timeout:
                            continue
                        except (ConnectionError, OSError):
                            break
                        if not chunk:
                            break
                        buf += chunk
                        while b"\n" in buf:
                            line, buf = buf.split(b"\n", 1)
                            if not line.strip():
                                continue
                            try:
                                req = json.loads(line)
                                with bridge.sim_lock:
                                    payload = bridge.handle(req)
                                resp = {
                                    "v": int(req.get("v", 1)),
                                    "ok": True,
                                    **payload,
                                }
                            except Exception as exc:  # noqa: BLE001
                                resp = {
                                    "v": 1,
                                    "ok": False,
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                            try:
                                conn.settimeout(2.0)
                                conn.sendall(
                                    (
                                        json.dumps(resp, ensure_ascii=False) + "\n"
                                    ).encode("utf-8")
                                )
                            except (ConnectionError, OSError):
                                break
                            finally:
                                try:
                                    conn.settimeout(0.02)
                                except OSError:
                                    pass
                            if bridge._closed:  # noqa: SLF001
                                break
                        if buf.count(b"\n") or bridge._closed:  # noqa: SLF001
                            if bridge._closed:  # noqa: SLF001
                                break
                finally:
                    pass
            if bridge._closed:  # noqa: SLF001
                break
    finally:
        srv.close()
        bridge.close()


def run_qt_window(bridge: ProviderVisionBridge, host: str, port: int) -> int:
    """Serve the bridge in a worker thread and show a live offscreen-rendered window.

    The native OSG window is broken on this AGX build, so the view reuses the
    session's VisionSidecar offscreen app (1280x720 RenderCamera -> QLabel),
    exactly like the ACT team's `view_v2_live_qt.py` pattern.
    """
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QImage, QPixmap
    from PySide6.QtWidgets import QApplication, QLabel
    from vision.cameras import RenderCamera

    print(
        "[qt_view] sidecar notes:",
        json.dumps(
            {
                key: bridge.sidecar.notes.get(key)
                for key in (
                    "appearance",
                    "terrain_renderer_error",
                    "visuals_created",
                    "channels",
                )
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    def font(size: int, bold: bool = False):
        name = "msyhbd.ttc" if bold else "msyh.ttc"
        try:
            return ImageFont.truetype(str(Path(r"C:\Windows\Fonts") / name), size)
        except OSError:
            return ImageFont.load_default()

    class LiveView(QLabel):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("215F 大脑规划 + ACT 小脑 闭环演示（实时仿真）")
            self.setFixedSize(1280, 720)
            self.setText("building view ...")
            self.show()
            self.cam = RenderCamera(bridge.sidecar.app, 1280, 720)
            # Third-person view over the machine: pad (front-right) and the
            # left dump zone both stay in frame.
            self.cam.set_view([11.5, -11.0, 8.5], [3.2, 0.4, 1.0], [0.0, 0.0, 1.0])
            self.cam.set_perspective(45.0, 0.1, 100.0)
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.tick)
            self.timer.start(50)
            self._last_ok = True

        def tick(self) -> None:
            if not bridge.sim_lock.acquire(blocking=False):
                return  # a bridge request is simulating; keep the last frame
            try:
                bridge.sidecar.app.executeOneStepWithGraphics(bridge.sidecar.timer)
                rgb = np.ascontiguousarray(self.cam.rgb())
                joints = bridge._joints_native()  # noqa: SLF001
                mat = bridge._material_state()  # noqa: SLF001
                loaded = bool(bridge._loaded)  # noqa: SLF001
                beats = int(bridge._servo_beats)  # noqa: SLF001
                last = bridge._last_target  # noqa: SLF001
            except Exception as exc:  # noqa: BLE001
                if self._last_ok:
                    print(f"[qt_view] render error: {exc}", flush=True)
                    self._last_ok = False
                return
            finally:
                bridge.sim_lock.release()
            self._last_ok = True
            im = Image.fromarray(rgb)
            d = ImageDraw.Draw(im, "RGBA")
            d.rectangle([0, 0, 680, 116], fill=(12, 16, 22, 195))
            d.text(
                (14, 8),
                "215F  大脑规划 + ACT 小脑（base_2）闭环 · 实时仿真",
                font=font(19, True),
                fill=(127, 209, 255),
            )
            elapsed = float(mat.get("elapsed_s", 0.0))
            payload = float(mat.get("payload_kg", 0.0))
            grid = mat.get("grid_kg")
            grid_txt = f"{float(grid):.0f}" if grid is not None else "-"
            d.text(
                (14, 38),
                f"t={elapsed:6.1f}s   servo beats={beats:4d}   "
                f"payload={payload:5.1f}kg   grid={grid_txt}kg   loaded={loaded}",
                font=font(16),
                fill=(236, 240, 244),
            )
            d.text(
                (14, 64),
                "joints rad:  "
                f"swing={joints['swing']:+.2f}  boom={joints['boom']:+.2f}  "
                f"arm={joints['arm']:+.2f}  bucket={joints['bucket']:+.2f}",
                font=font(14),
                fill=(200, 220, 235),
            )
            if last:
                d.text(
                    (14, 86),
                    "target rad:  "
                    f"swing={last['swing']:+.2f}  boom={last['boom']:+.2f}  "
                    f"arm={last['arm']:+.2f}  bucket={last['bucket']:+.2f}",
                    font=font(14),
                    fill=(170, 205, 180),
                )
            qimg = QImage(
                im.tobytes(),
                im.width,
                im.height,
                3 * im.width,
                QImage.Format_RGB888,
            ).copy()
            self.setPixmap(QPixmap.fromImage(qimg))

    server = threading.Thread(
        target=serve, args=(bridge, host, port), daemon=True, name="provider-bridge"
    )
    server.start()
    qt = QApplication(sys.argv[:1])
    LiveView()
    code = qt.exec()
    try:
        bridge.close()
    except Exception:
        pass
    return int(code)


def _bridge_already_listening(host: str, port: int) -> bool:
    """Refuse to build a second scene on an already-occupied bridge port."""
    stream_port = int(os.environ.get("JIUWEN_STREAM_PORT", "9701"))
    for probe_port in (int(port), stream_port):
        sock = socket.socket()
        sock.settimeout(0.4)
        try:
            if sock.connect_ex((host, probe_port)) == 0:
                return True
        finally:
            sock.close()
    return False


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attempt", default="v2_000_lll")
    p.add_argument("--host", default=os.environ.get("JIUWEN_BRIDGE_HOST", "127.0.0.1"))
    p.add_argument(
        "--port", type=int, default=int(os.environ.get("JIUWEN_BRIDGE_PORT", "9700"))
    )
    p.add_argument("--verbose", action="store_true")
    p.add_argument(
        "--qt-window",
        action="store_true",
        default=str(os.environ.get("JIUWEN_PROVIDER_QT", "")).lower()
        in ("1", "true", "yes", "on"),
        help="show a live 1280x720 offscreen-rendered simulation window (PySide6)",
    )
    args = p.parse_args()
    if _bridge_already_listening(args.host, args.port):
        print(
            f"[provider_bridge] already running on {args.host}:{args.port} "
            "(or live stream port) — reusing existing process",
            flush=True,
        )
        return 0
    bridge = ProviderVisionBridge(args.attempt, verbose=args.verbose)
    if args.qt_window:
        return run_qt_window(bridge, args.host, args.port)
    serve(bridge, args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
