# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""AGX 桥接服务 —— jiuwensymbiosis 仿真适配器（backend: remote）的对端。

**独立脚本，仅用标准库**：它跑在 AGX 自带的 Python 环境里（与本仓库的依赖
不兼容），因此绝不 import jiuwensymbiosis。协议与
``jiuwensymbiosis/adapters/_common/sim/backend.py::RemoteSimBackend`` 一一对应。

用法：
  # 真实 AGX 场景（实现 AgxSceneAdapter 的 TODO(AGX) 方法后）
  python agx_bridge_server.py --scene scene.agx --joint-map swing=YawHinge,boom=BoomHinge

  # 无 AGX 演示/联调：内置内存机器，行为与 MockSimBackend 一致
  python agx_bridge_server.py --demo --port 9700

  # 代码搭建的机型（215F：交付包是 Python 环境类，不是 .agx 文件）
  python agx_bridge_server.py --machine 215f --port 9700

协议（版本化 JSON 行协议，v=1；一行请求，一行响应）：
  请求  {"v": 1, "cmd": "...", ...}
  响应  {"v": 1, "ok": true, ...}          成功（携带命令各自的载荷字段）
        {"v": 1, "ok": false, "error": ""} 失败
  命令： ping | joints | move_joints{targets,timeout_s}
        navigate_relative{dx_m,dyaw_rad,timeout_s} | navigate_arc{radius_m,dyaw_rad,timeout_s}
        terrain | scoop | mark_scoop{loaded} | frame | inventory | bye

所有角度/坐标的单位由使用方约定（jiuwensymbiosis 侧 config 的 joint_units 与
基座系米，REP-103）；桥接层只透传，不做单位换算。
"""

from __future__ import annotations

import argparse
import base64
import importlib
import json
import math
import os
import socket
import threading
import time
from typing import Any

PROTOCOL_VERSION = 1

# 看门狗：仿真一旦暂停，"每步回调泵"就不再被调用，桥接静默失联——客户端只看到
# 超时，完全看不出原因。这个阈值是"多久没步进就提示"的秒数。
PUMP_STALL_WARN_S = 5.0

# 铲斗"载料"判定阈值（kg）。不能取小值：空斗贴地时 AGX Terrain 会把接触区土壤
# 算进铲斗 aggregate，读数不为 0；而满载一斗（约 0.6 m³ 沙土）是数百公斤量级。
# 实测校准方法：inventory 的 bucket_mass_kg 字段（空斗/满载各读一次）。
LOADED_MASS_THRESHOLD_KG = 50.0

# 演示机器的地形真值（基座系，米）。
DEMO_PILES: list[dict[str, Any]] = [
    {"name": "soil_pile", "x_m": -2.0, "y_m": 1.0, "z_m": 0.0, "volume_m3": 2.0},
]


def pump_stall_state(
    gap_s: float, warned: bool, *, threshold: float = PUMP_STALL_WARN_S
) -> tuple[str | None, bool]:
    """看门狗判定（纯函数，便于测试）：(要打印的消息或 None, 新的 warned 状态)。

    只在"状态变化"时给消息，避免每 2 秒刷屏。
    """
    if gap_s > threshold and not warned:
        return (
            f"[agx_bridge] WARNING: 仿真已暂停 {gap_s:.0f} s —— 泵不再运行，桥接不会"
            "应答（客户端只会看到超时）。在 AGX 窗口里按空格/播放键恢复步进。",
            True,
        )
    if gap_s <= threshold and warned:
        return ("[agx_bridge] 仿真已恢复步进，桥接恢复应答。", False)
    return (None, warned)


# ── 底盘闭环参数（实测标定，2026-09-21，365 挖掘机 + 沙地）──────────────
# 驱动轮 1.0 rad/s 时的真实偏航角速度（原来代码假设 0.5 rad/s，注释写着"近似"）：
#   左=+v, 右=-v → yaw **减小** 0.22 rad/s   ← 旧代码用的就是这个配对（方向反了）
#   左=-v, 右=+v → yaw **增大** 0.15 rad/s
# 两个方向连速率都不对称，还有一个约 1 s 的启动爬升（沙地摩擦），所以固定时长
# 估算必然偏——改成按实际 yaw 误差闭环：什么时候到、什么时候停。
BASE_YAW_TOL_RAD = 0.01  # ≈0.57°。实测每条命令的残差 ≈ 容差 + 停车惯性：
# 0.02 时 9 条累计比目标少约 8°（-2.2%），收到 0.01 后少约 3~5°
BASE_XY_TOL_M = 0.05
BASE_MIN_TRACK_SPEED = 0.25  # 驱动轮 rad/s：再低推不动，容易被土顶住
BASE_MAX_TRACK_SPEED = 1.0
BASE_YAW_RATE_EST = 0.2  # rad/s，仅用于给客户端估 eta（闭环不依赖它）
BASE_SPEED_EST_MPS = 0.3  # m/s，同上
BASE_TRACK_WIDTH_M = 2.0  # 两履带间距（弧线内外速度差用，近似值）


def _wrap_pi(angle: float) -> float:
    """把角度归一化到 (-pi, pi]。"""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def base_track_command(
    pose: dict[str, float],
    goal: dict[str, Any],
    *,
    yaw_tol: float = BASE_YAW_TOL_RAD,
    xy_tol: float = BASE_XY_TOL_M,
) -> tuple[bool, float, float]:
    """底盘闭环的一步：``(是否到位, 左履带速度, 右履带速度)``。

    ``goal`` = ``{"yaw_target": float|None, "xy_target": (x,y)|None}``，
    先转后走（与 headless 的行为一致）。纯函数，便于单测。
    """
    pair = goal.get("track_pair")
    if pair is not None:
        # 弧线：内外履带同号（不是原地转），停不停由 deadline 决定
        return (False, float(pair[0]), float(pair[1]))
    if goal.get("yaw_target") is not None:
        err = _wrap_pi(float(goal["yaw_target"]) - float(pose["yaw_rad"]))
        if abs(err) > yaw_tol:
            speed = min(BASE_MAX_TRACK_SPEED, max(BASE_MIN_TRACK_SPEED, 2.0 * abs(err)))
            # 增大 yaw 用 (左=-v, 右=+v) —— 实测符号
            return (
                False,
                -speed if err > 0 else speed,
                speed if err > 0 else -speed,
            )
    if goal.get("xy_target") is not None:
        tx, ty = (float(v) for v in goal["xy_target"])
        dx, dy = tx - float(pose["x_m"]), ty - float(pose["y_m"])
        if math.hypot(dx, dy) > xy_tol:
            heading = float(pose["yaw_rad"])
            along = dx * math.cos(heading) + dy * math.sin(heading)
            v = min(
                BASE_MAX_TRACK_SPEED,
                max(BASE_MIN_TRACK_SPEED, 1.5 * math.hypot(dx, dy)),
            )
            return (False, v if along >= 0 else -v, v if along >= 0 else -v)
    return (True, 0.0, 0.0)


def base_goal_eta(pose: dict[str, float], goal: dict[str, Any]) -> float:
    """到位的粗略剩余时间（只用于 eta 报告，控制不依赖它）。"""
    remaining = 0.0
    if goal.get("yaw_target") is not None:
        err = abs(_wrap_pi(float(goal["yaw_target"]) - float(pose["yaw_rad"])))
        if err > BASE_YAW_TOL_RAD:
            remaining += err / BASE_YAW_RATE_EST
    if goal.get("xy_target") is not None:
        tx, ty = (float(v) for v in goal["xy_target"])
        dist = math.hypot(tx - float(pose["x_m"]), ty - float(pose["y_m"]))
        if dist > BASE_XY_TOL_M:
            remaining += dist / BASE_SPEED_EST_MPS
    return remaining


def port_busy(host: str, port: int, timeout_s: float = 1.5) -> bool:
    """端口上是否已经有人在监听（能建立 TCP 连接就算）。

    必须检查：Windows 允许 ``SO_REUSEADDR`` 重复绑定同一端口，两个桥接同时监听时
    客户端连到哪一个是**不确定的**（实测踩过：一个暂停的旧实例占着端口，新实例
    又绑上去，命令随机落到不应答的那个）。所以启动前先探测，有人就拒绝启动。
    """
    probe_host = "127.0.0.1" if host in ("", "0.0.0.0", "::") else host
    try:
        with socket.create_connection((probe_host, port), timeout=timeout_s):
            return True  # 能连上 = 端口被占（哪怕对端不应答，比如暂停中的旧桥接）
    except OSError:
        return False


def port_busy_hint(host: str, port: int) -> str:
    """端口被占用时给用户的可操作提示（两个入口共用同一段话）。"""
    return (
        f"端口 {host}:{port} 已被占用 —— 多半是另一个桥接实例（包括暂停中的旧 AGX 窗口）。\n"
        "  先关掉旧的 AGX 窗口，或改 JIUWEN_BRIDGE_PORT 再启动。\n"
        "  两个桥接同时监听同一端口时，客户端连到哪一个是**不确定的**。"
    )


class AgxSceneAdapter:
    """AGX 场景接入点 —— 把仿真器包成 8 个方法，与 SimBackend 语义一致。

    两种运行模式：
      headless —— 独立进程：适配器自己拥有仿真循环（send 后 stepTo 到位）。
      viewer   —— 宿主应用拥有步进与渲染（AGX 自带 python 跑 agx_viewer_bridge.agxPy
                  时的 ExampleApplication，或 agxViewer）：适配器只设伺服目标，
                  网络收发挂在每步回调里非阻塞泵（既不能阻塞渲染主线程，也不能
                  从别的线程碰 AGX 对象）。

    场景两种来源：
      scene_path 加载 .agx 文件（约束按 --joint-map / 自动发现映射）
      excavator=True 程序化搭建 AGX 自带的 365 挖掘机 + 沙地地形
                     （镜像 data/python/agxTerrain/excavator_365_terrain.agxPy）

    关节映射（AGX 自带挖掘机模型，单位混合——hinge 是弧度、液压缸是米）：
      swing  -> cabin_hinge            (Hinge,     rad)
      boom   -> arm_prismatics[0]      (Prismatic, m)
      arm    -> stick_prismatic        (Prismatic, m)
      bucket -> bucket_prismatic       (Prismatic, m)
    joint_map 参数可覆盖任意映射（"swing=CabHinge" 形式）。
    """

    # 挖掘机默认关节映射：名字 -> (模型属性, 索引, 单位)
    EXCAVATOR_JOINT_MAP: dict[str, tuple[str, int, str]] = {
        "swing": ("cabin_hinge", 0, "rad"),
        "boom": ("arm_prismatics", 0, "m"),
        "arm": ("stick_prismatic", 0, "m"),
        "bucket": ("bucket_prismatic", 0, "m"),
    }

    def __init__(
        self,
        joint_names: list[str],
        joint_map: dict[str, str],
        scene_path: str | None,
        *,
        mode: str = "headless",
        build_excavator: bool = False,
        machine: str | None = None,
    ) -> None:
        self.joint_names = joint_names
        self.joint_map = joint_map
        self.scene_path = scene_path
        self.mode = mode
        self.build_excavator = build_excavator
        self.machine = machine
        # viewer 模式走"每步回调泵"：仿真步进与渲染都在宿主主线程，网络收发
        # 不能阻塞它、也不能从别的线程碰 AGX 对象，只能挂在每步回调里。
        self.pump_mode = mode == "viewer"
        self._joints: dict[str, float] = dict.fromkeys(joint_names, 0.0)
        self._scoop = False
        self._piles = [dict(p) for p in DEMO_PILES]
        # AGX 状态（load() 后可用）
        self._sim = None
        self._terrain = None
        self._shovel = None
        self._excavator = None
        self._constraints: dict[str, Any] = {}  # 名字 -> agx 约束对象
        self._units: dict[str, str] = {}  # 名字 -> "rad" | "m"
        self._ranges: dict[str, tuple[float, float]] = {}
        # 外部场景（场景工厂）可选提供的真值；None = 用 365 原逻辑
        self._machine_name: str | None = None
        self._terrain_truth: list[dict[str, Any]] | None = None
        self._terrain_truth_fn: Any = None
        self._load_mass_fn: Any = None
        self._loaded_threshold_kg = LOADED_MASS_THRESHOLD_KG
        # Executor-written scoop truth (mark_scoop) for external 215F scenes:
        # after a validated dump the OBB/aggregate probe can keep residual mass,
        # so hold the executor's False until the next cycle's measurement drops
        # back below threshold, then trust the measurement again.
        self._scoop_override: bool | None = None
        # IK cycles call mark_scoop(True) after curling and mark_scoop(False)
        # after dumping; keep that False authoritative until the next explicit
        # mark_scoop(True) so noisy aggregate mass cannot flip payload state
        # and trigger spurious replans.
        self._scoop_sticky_false = False
        self._tip_fn: Any = None
        self._surface_fn: Any = None
        self._policy_images_fn: Any = None
        self._base: dict[str, Any] | None = None
        # pump 状态（viewer 模式）
        self._listener = None
        self._conn = None
        self._read_buffer = b""
        self._write_buffer = b""  # 非阻塞 send 的未竟字节，pump 每步排空
        self._bridge_session: BridgeSession | None = None
        self._player: dict[str, Any] | None = None  # 平滑轨迹播放器（viewer 每步推进）
        self._drive_goal: dict[str, Any] | None = (
            None  # 底盘闭环目标（见 base_track_command）
        )
        # 看门狗只读这个时间戳（主线程每步刷新），不碰任何 AGX 对象
        self._last_pump_ts = time.monotonic()
        self._watchdog_started = False

    # -- 场景
    def load(self) -> None:
        if self.machine:
            self._load_machine_scene(self.machine)
            return
        if self.build_excavator:
            if self.mode == "headless":
                raise ValueError(
                    "--excavator 需要 viewer 模式（宿主应用拥有步进）：挖掘机模型的"
                    "agxPythonModules 依赖宿主应用的 environment 单例，headless 下不可用。"
                    "改用：scripts/start_agx_bridge.bat（或 --demo / --scene）。"
                )
            self._load_excavator_scene()
            return
        if self.scene_path:
            self._load_scene_file(self.scene_path)
            return
        raise ValueError("--demo / --scene / --excavator / --machine 必须四选一")

    def _require_sim(self):
        if self._sim is None:
            raise RuntimeError("AgxSceneAdapter: load() first")
        return self._sim

    def _load_scene_file(self, path: str) -> None:
        """加载 .agx 场景文件并自动发现铰链/棱柱约束。

        viewer 模式下场景由宿主应用加载（本适配器只做约束发现）；
        headless 模式用 ``agxIO.readFile``（2.42 的场景加载 API）。
        """
        import agxIO
        import agxSDK

        if self.mode == "viewer":
            from agxPythonModules.utils.environment import simulation

            self._sim = simulation()  # 宿主应用拥有仿真（场景已由它加载）
        else:
            self._sim = agxSDK.Simulation()
            if not agxIO.readFile(path, self._sim):
                raise RuntimeError(f"加载场景失败: {path}")
        self._reset_scene_truth()
        self._auto_discover()

    def attach_machine(
        self,
        sim: Any,
        joints: dict[str, Any],
        *,
        units: dict[str, str] | None = None,
        machine_name: str = "scene",
        terrain_truth: list[dict[str, Any]] | None = None,
        terrain_truth_fn: Any = None,
        load_mass_fn: Any = None,
        loaded_threshold_kg: float | None = None,
        tip_fn: Any = None,
        surface_fn: Any = None,
        policy_images_fn: Any = None,
        base: dict[str, Any] | None = None,
    ) -> None:
        """接管一个由 Python 场景工厂搭好的场景（如 215F）。

        ``joints`` 的每个值可以是一个 AGX 约束，也可以是约束列表（成组驱动）。
        单位不传时按 Hinge=rad / Prismatic=m 推断；土堆真值和载料质量是可选的，
        不传就保持 365/内存的原有行为。``tip_fn``/``surface_fn`` 供 3D IK 使用；
        ``base`` 是一个运动学底盘句柄（``pose_fn``/``move_fn``），不传则没有底盘。
        """
        self._sim = sim
        for name in self.joint_names:
            raw = joints.get(name)
            if raw is None:
                raise ValueError(
                    f"attach_machine: joint {name!r} missing from the scene handle "
                    f"(got {sorted(joints)})"
                )
            group = list(raw) if isinstance(raw, (list, tuple)) else [raw]
            unit = (units or {}).get(name)
            if unit is None:
                unit = "rad" if type(group[0]).__name__ == "Hinge" else "m"
            self._constraints[name] = group
            self._units[name] = unit
            range_real = group[0].getRange1D().getRange()
            lo, hi = float(range_real.lower()), float(range_real.upper())
            if lo == float("-inf"):
                lo, hi = (-math.pi, math.pi) if unit == "rad" else (-180.0, 180.0)
            self._ranges[name] = (lo, hi)
        self._machine_name = str(machine_name)
        self._terrain_truth = (
            None if terrain_truth is None else [dict(p) for p in terrain_truth]
        )
        self._terrain_truth_fn = terrain_truth_fn
        self._load_mass_fn = load_mass_fn
        if loaded_threshold_kg is not None:
            self._loaded_threshold_kg = float(loaded_threshold_kg)
        self._tip_fn = tip_fn
        self._surface_fn = surface_fn
        self._policy_images_fn = policy_images_fn
        self._base = base
        # 外部场景没有"内置演示土堆"这回事——没声明真值就报空，别漏 DEMO_PILES。
        self._piles = []
        self._scoop = False
        self._scoop_override = None
        self._scoop_sticky_false = False

    def set_policy_images_fn(self, fn: Any) -> None:
        """Install/clear the camera capture callback (front/BEV frames)."""
        self._policy_images_fn = fn

    def _load_machine_scene(self, machine: str) -> None:
        """从场景工厂模块加载代码搭建的机型（目前只有 215f）。"""
        builders = {"215f": ("agx_215f_scene", "build")}
        try:
            module_name, attr = builders[machine]
        except KeyError as exc:
            raise ValueError(
                f"unknown --machine {machine!r}; known: {sorted(builders)}"
            ) from exc
        handle = getattr(importlib.import_module(module_name), attr)()
        if not isinstance(handle, dict) or handle.get("sim") is None:
            raise ValueError(
                f"{module_name}.{attr}() must return a dict with a 'sim' key"
            )
        self.attach_machine(
            handle["sim"],
            dict(handle.get("joints") or {}),
            units=handle.get("units"),
            machine_name=str(handle.get("machine_name", machine)),
            terrain_truth=handle.get("terrain_truth"),
            terrain_truth_fn=handle.get("terrain_truth_fn"),
            load_mass_fn=handle.get("load_mass_fn"),
            loaded_threshold_kg=handle.get("loaded_threshold_kg"),
            tip_fn=handle.get("tip_fn"),
            surface_fn=handle.get("surface_fn"),
            policy_images_fn=handle.get("policy_images_fn"),
            base=handle.get("base"),
        )

    def _load_excavator_scene(self) -> None:
        """程序化搭建 AGX 自带挖掘机 + 沙地（镜像官方 excavator_365_terrain.agxPy）。"""
        import agx
        import agxCollide
        import agxSDK
        import agxTerrain

        if self.mode == "viewer":
            from agxPythonModules.utils.environment import simulation

            self._sim = simulation()
        else:
            self._sim = agxSDK.Simulation()
        sim = self._sim

        # ---- 地形（平整沙地，50x50 m，最大挖掘深度 5 m）
        resolution, size = (200, 200), (50.0, 50.0)
        hf = agxCollide.HeightField(resolution[0], resolution[1], size[0], size[1])
        terrain = agxTerrain.Terrain.createFromHeightField(hf, 5.0)
        terrain.loadLibraryMaterial("SAND_1")
        sim.add(terrain)
        self._terrain = terrain

        # ---- 渲染（仅 viewer 模式有 root()）
        if self.mode == "viewer":
            import agxOSG
            from agxPythonModules.utils.environment import root

            renderer = agxOSG.TerrainVoxelRenderer(terrain, root())
            renderer.setRenderHeights(True, agx.RangeReal(-1.25, 1.25))
            renderer.setRenderSoilParticlesMesh(True)
            sim.add(renderer)

        # ---- 挖掘机模型（AGX 自带 365；内部加载自身 .agx 并装配履带/液压缸）
        from agxPythonModules.models.excavators.excavator365 import Excavator365

        # JIUWEN_KEYBOARD=1 时启用官方键盘手动控制（noVNC/RDP 里直接按键开挖掘机）
        keyboard = gamepad = None
        if os.environ.get("JIUWEN_KEYBOARD") == "1":
            keyboard = Excavator365.default_keyboard_settings()
            gamepad = Excavator365.default_gamepad_controls()
            print(
                "[agx_bridge] keyboard control ENABLED (a/z bucket, s/x stick, arrows arm+cabin, PgUp/PgDn tracks)",
                flush=True,
            )

        excavator = Excavator365(
            gamepad_controls=gamepad,
            keyboard_controls=keyboard,
            use_low_degree_tracks_model=True,
        )
        excavator.setRotation(terrain.getRotation())
        excavator.setPosition(0.0, 10.0, 0.0)
        sim.add(excavator)
        self._excavator = excavator

        # ---- 铲斗 shovel（切割边 + 挖掘设置，与官方脚本一致）
        terrain_shovel = agxTerrain.Shovel(
            excavator.bucket_body,
            excavator.top_edge,
            excavator.cutting_edge,
            excavator.forward_cutting_vector,
        )
        terrain_shovel.getSettings().setVerticalBladeSoilMergeDistance(0.0)
        terrain_shovel.getAdvancedSettings().setNoMergeExtensionDistance(0.1)
        terrain_shovel.getAdvancedSettings().setContactRegionVerticalLimit(0.2)
        terrain_shovel.getAdvancedSettings().setContactRegionThreshold(0.1)
        terrain.getTerrainMaterial().getExcavationContactProperties().setAggregateStiffnessMultiplier(
            5e-4
        )
        terrain.getProperties().setMaximumParticleActivationVolume(2)
        sim.add(terrain_shovel)
        self._shovel = terrain_shovel

        self._auto_discover()

    def _reset_scene_truth(self) -> None:
        """场景文件不自带地形真值声明——不得把 DEMO_PILES 泄漏给任意场景。"""
        self._piles = []

    def _auto_discover(self) -> None:
        """把词表关节名映射到 AGX 约束组：--joint-map 优先，否则用挖掘机模型属性。

        一个词表关节可能对应一组约束（365 的 boom = 双液压缸 ArmPrismatic1/2，
        官方键盘控制整组同步驱动）——存为列表，伺服时整组设同一目标。
        """
        exc = self._excavator
        for name in self.joint_names:
            if name in self.joint_map:
                constraint = self._as_actuator(
                    self._find_constraint_by_name(self.joint_map[name])
                )
                if constraint is None:
                    print(
                        f"[agx_bridge] WARNING: --joint-map 的 {self.joint_map[name]!r} "
                        "不是 Hinge/Prismatic（Lock 等不可驱动），跳过",
                        flush=True,
                    )
                    continue
                group = [constraint]
                unit = "rad" if type(constraint).__name__ == "Hinge" else "m"
            elif exc is not None and name in self.EXCAVATOR_JOINT_MAP:
                attr, _index, unit = self.EXCAVATOR_JOINT_MAP[name]
                value = getattr(exc, attr)
                group = list(value) if isinstance(value, list) else [value]
            else:
                print(
                    f"[agx_bridge] WARNING: joint {name!r} 无映射（--joint-map 可指定）",
                    flush=True,
                )
                continue
            self._constraints[name] = group
            self._units[name] = unit
            range_real = group[0].getRange1D().getRange()
            lo, hi = float(range_real.lower()), float(range_real.upper())
            if lo == float("-inf"):
                lo, hi = -180.0, 180.0  # 全行程回转：限位按 ±180 报告
            self._ranges[name] = (lo, hi)
            names = [c.getName() for c in group]
            print(
                f"[agx_bridge] joint {name!r} -> {unit} group={names} range={self._ranges[name]}",
                flush=True,
            )

    @staticmethod
    def _as_actuator(constraint: Any):
        """SWIG 下转型：.agx 文件里的约束以基类 Constraint 包装加载，按
        asHinge/asPrismatic 还原成可驱动类型；Lock 等不可驱动约束返回 None。"""
        if type(constraint).__name__ in ("Hinge", "Prismatic"):
            return constraint
        hinge = getattr(constraint, "asHinge", lambda: None)()
        if hinge is not None:
            return hinge
        prismatic = getattr(constraint, "asPrismatic", lambda: None)()
        if prismatic is not None:
            return prismatic
        return None

    def _find_constraint_by_name(self, constraint_name: str):
        sim = self._require_sim()
        for c in sim.getConstraints():
            if c.getName() == constraint_name:
                return c
        raise ValueError(f"约束 {constraint_name!r} 不在场景中（可用名见 inventory）")

    def _step(self, duration_s: float) -> None:
        """headless 模式推进一步；viewer 模式由 agxViewer 步进，这里只等待。"""
        if self.mode == "headless":
            sim = self._require_sim()
            target = sim.getTimeStamp() + duration_s
            while sim.getTimeStamp() < target:
                before = sim.getTimeStamp()
                sim.stepTo(target)
                if sim.getTimeStamp() <= before:  # 仿真被暂停/时间不走 → 防死循环
                    raise RuntimeError("simulation clock is not advancing (paused?)")
        else:
            import time

            time.sleep(duration_s)

    def step_until_settled(self, timeout_s: float) -> None:
        """独立推进仿真（headless 模式的等待实现）。"""
        self._step(min(timeout_s, 1 / 60))

    # -- 关节
    def read_joints(self) -> dict[str, float]:
        return {
            name: float(group[0].getAngle())
            for name, group in self._constraints.items()
        }

    def set_joint_targets(self, targets: dict[str, float]) -> None:
        """立即应用位置伺服目标（Lock1D + 距离自适应阻尼，官方 JointController
        模式）。不等待到达——viewer 模式由仿真每步收敛，headless 由
        send_joint_targets 阻塞轮询。一个词表关节的整组约束设同一目标。"""
        import agx

        for name, target in targets.items():
            group = self._constraints[name]
            for c in group:
                c.getMotor1D().setEnable(False)
                lock = c.getLock1D()
                lock.setEnable(True)
                distance = abs(float(target) - c.getAngle())
                damping = agx.logInterpolate(2 / 100, 1.5, 1 - min(distance * 0.1, 1.0))
                lock.setDamping(max(damping, 2 / 60))
                lock.setForceRange(c.getMotor1D().getForceRange())
                lock.setPosition(float(target))
        self._joints.update({str(k): float(v) for k, v in targets.items()})

    def send_joint_targets(
        self, targets: dict[str, float], timeout_s: float
    ) -> dict[str, float]:
        """headless 模式：应用伺服目标并阻塞到到位/超时。

        viewer 模式不走这里（agxViewer 拥有步进，且线程会被冻结）——
        BridgeSession 对 pump_mode 场景走异步流，客户端轮询到位。
        """
        import time as _time

        self._require_sim()
        self.set_joint_targets(targets)
        dt = 1 / 60
        deadline = _time.monotonic() + float(timeout_s)
        while _time.monotonic() < deadline:
            if all(
                abs(float(targets[name]) - group[0].getAngle())
                < max(1e-3, 0.01 * (self._ranges[name][1] - self._ranges[name][0]))
                for name, group in self._constraints.items()
                if name in targets
            ):
                break
            self._step(dt)
        return self.read_joints()

    # -- 平滑轨迹播放（Phase 4） -----------------------------------------
    def play_trajectory(
        self,
        frames: list[list[float]],
        names: list[str],
        rate_hz: float,
        timeout_s: float,
    ) -> dict[str, Any]:
        """Play a fixed-rate joint trajectory.

        viewer/pump: store it and let :meth:`tick` advance one frame per sim
        step, returning immediately (the render thread owns stepping). headless:
        own the stepping and block until the last frame is applied.
        """
        self._require_sim()
        if not frames:
            raise ValueError("play_trajectory: empty frames")
        if not names:
            raise ValueError("play_trajectory: empty joint names")
        if len(set(names)) != len(names):
            raise ValueError("play_trajectory: duplicate joint names")
        missing = [name for name in names if name not in self._constraints]
        if missing:
            raise ValueError(f"play_trajectory: unknown joints {missing}")
        rate = float(rate_hz)
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"play_trajectory: rate_hz must be > 0, got {rate_hz!r}")
        clean: list[list[float]] = []
        for index, row in enumerate(frames):
            if len(row) != len(names):
                raise ValueError(
                    f"play_trajectory: frame {index} has {len(row)} values, "
                    f"expected {len(names)} ({names})"
                )
            values = [float(v) for v in row]
            if not all(math.isfinite(v) for v in values):
                raise ValueError(
                    f"play_trajectory: frame {index} has non-finite values"
                )
            for name, value in zip(names, values, strict=True):
                low, high = self._ranges.get(name, (-math.inf, math.inf))
                if not (low - 1e-9 <= value <= high + 1e-9):
                    raise ValueError(
                        f"play_trajectory: frame {index} joint {name}={value} "
                        f"outside [{low}, {high}]"
                    )
            clean.append(values)
        if self.pump_mode:
            sim = self._require_sim()
            self._player = {
                "names": list(names),
                "frames": clean,
                "rate_hz": rate,
                "start_s": float(sim.getTimeStamp()),
                "index": -1,
                "done": False,
            }
            self.tick()
            return {
                "async": True,
                "frames": len(clean),
                "rate_hz": rate,
                "duration_s": (len(clean) - 1) / rate,
            }
        deadline = time.monotonic() + max(float(timeout_s), 1.0)
        for row in clean:
            if time.monotonic() > deadline:
                raise TimeoutError("play_trajectory: timed out")
            self.set_joint_targets(dict(zip(names, row, strict=True)))
            self._step(1.0 / rate)
        return {"done": True, "frames": len(clean), "rate_hz": rate}

    def player_state(self) -> dict[str, Any]:
        player = self._player
        if player is None:
            return {
                "playing": False,
                "done": True,
                "frame": 0,
                "total": 0,
                "rate_hz": 0.0,
            }
        return {
            "playing": not player["done"],
            "done": bool(player["done"]),
            "frame": int(player["index"]) + 1 if player["index"] >= 0 else 0,
            "total": len(player["frames"]),
            "rate_hz": float(player["rate_hz"]),
        }

    def stop_trajectory(self) -> dict[str, Any]:
        self._player = None
        return {"stopped": True}

    def tick(self) -> None:
        """Advance the trajectory player and the animated kinematic base; called
        once per sim step by the viewer host (before it steps)."""
        base = self._base
        if base is not None:
            step_fn = base.get("step_fn")
            if callable(step_fn):
                step_fn(float(self._require_sim().getTimeStamp()))
        player = self._player
        if player is None or player["done"]:
            return
        sim = self._require_sim()
        elapsed = float(sim.getTimeStamp()) - float(player["start_s"])
        index = min(int(elapsed * float(player["rate_hz"])), len(player["frames"]) - 1)
        if index < 0:
            index = 0
        if index != player["index"]:
            self.set_joint_targets(
                dict(zip(player["names"], player["frames"][index], strict=True))
            )
            player["index"] = index
        if index >= len(player["frames"]) - 1:
            # Do not report the trajectory finished when only its last target
            # was issued: the plant still has to arrive. Otherwise the next
            # motion (e.g. the IK carry-lift -> closed-swing dump gate) reads
            # lagging measured joints and wrongly declares the dump unreachable.
            final = dict(zip(player["names"], player["frames"][-1], strict=True))
            now = self.read_joints()
            if all(
                abs(float(now.get(name, 1e9)) - float(value)) <= 0.02
                for name, value in final.items()
            ):
                player["done"] = True

    # -- 履带底盘（闭环：按真实位姿驱动，到位才停）
    def _apply_tracks(self, left: float, right: float) -> None:
        """给两条履带的驱动轮设速度（rad/s）。"""
        exc = self._excavator
        if exc is None:
            return
        for h, s in zip(list(exc.sprocket_hinges), (left, right), strict=False):
            h.getLock1D().setEnable(False)
            h.getMotor1D().setEnable(True)
            h.getMotor1D().setSpeed(s)

    def base_pose(self) -> dict[str, float]:
        """底盘世界位姿 ``{x_m, y_m, yaw_rad}``（履带总成 = 场景根刚体）。

        yaw 取欧拉角的 Z 分量 —— 实测约定：``Quat.getAsEulerAngles()`` 的分量就是
        (x, y, z)（rad），用已知旋转验证过。
        """
        if self._base is not None:
            return dict(self._base["pose_fn"]())
        exc = self._excavator
        if exc is None or self._sim is None:
            return {"x_m": 0.0, "y_m": 0.0, "yaw_rad": 0.0}
        body = exc.under_carriage_body
        pos = body.getPosition()
        return {
            "x_m": float(pos.x()),
            "y_m": float(pos.y()),
            "yaw_rad": float(body.getRotation().getAsEulerAngles().z()),
        }

    def _drive_steps(self, goal: dict[str, Any], timeout_s: float) -> None:
        """headless：自己步进，直到到位或超时（与 pump 用同一个闭环判据）。"""
        import time as _time

        deadline = _time.monotonic() + max(float(timeout_s), 1.0)
        while _time.monotonic() < deadline:
            reached, left, right = base_track_command(self.base_pose(), goal)
            self._apply_tracks(left, right)
            if reached:
                break
            self._step(1 / 60)
        self._apply_tracks(0.0, 0.0)
        self._drive_goal = None

    def _set_drive_goal(self, goal: dict[str, Any] | None, timeout_s: float) -> None:
        """挂上/清掉底盘闭环目标；由 pump（或 headless 的 _drive_steps）每步驱动。"""
        if self._drive_goal is not None and goal is not None:
            print(
                "[agx_bridge] WARNING: 上一条底盘命令还没走完就被新命令覆盖 —— "
                "客户端应当轮询 base_state 等到位（否则相对位移会丢失）",
                flush=True,
            )
        if goal is None:
            self._apply_tracks(0.0, 0.0)
            self._drive_goal = None
            return
        goal["deadline"] = float(self._sim.getTimeStamp()) + max(float(timeout_s), 5.0)
        self._drive_goal = goal
        _reached, left, right = base_track_command(self.base_pose(), goal)
        self._apply_tracks(left, right)

    def _advance_kinematic_base(self, timeout_s: float) -> None:
        """headless：自己步进把动画整机移动走完（pump/viewer 模式由 tick 每步推进）。

        旧场景工厂没有 ``step_fn``（瞬移语义）——直接返回，行为不变。
        """
        if self._base is None:
            return
        step_fn = self._base.get("step_fn")
        busy_fn = self._base.get("busy_fn")
        if not callable(step_fn) or not callable(busy_fn):
            return
        import time as _time

        deadline = _time.monotonic() + max(float(timeout_s), 5.0) + 10.0
        sim = self._require_sim()
        while _time.monotonic() < deadline:
            now = float(sim.getTimeStamp())
            step_fn(now)
            if not busy_fn(now).get("busy"):
                return
            self._step(1.0 / 60.0)
        print(
            "[agx_bridge] kinematic base motion TIMEOUT (goal snaps on its own deadline)",
            flush=True,
        )

    def navigate_relative(
        self, dx_m: float, dyaw_rad: float, timeout_s: float
    ) -> dict[str, float]:
        """履带差速相对运动：**先转到位，再走到位**。

        两种模式跑的是同一个闭环（``base_track_command``）：比对**真实底盘位姿**
        与目标，每步给履带速度，到位或超时才停。为什么不用"速度×时间"估算：
        实测驱动轮 1.0 rad/s 时真实偏航只有 0.15~0.22 rad/s（且两个方向不对称、
        还有约 1 s 启动爬升），估算必然短——"让它转一圈只转了一点点"就是这么来的。
        """
        exc = self._excavator
        if exc is None:
            if self._base is not None:
                # 215F: kinematic whole-machine relocation (no articulated tracks).
                fn = self._base.get("move_fn")
                if fn is None:
                    raise RuntimeError("kinematic base has no move_fn")
                result = dict(fn(float(dx_m), 0.0, float(dyaw_rad)))
                if not self.pump_mode:
                    self._advance_kinematic_base(timeout_s)
                    pose_fn = self._base.get("pose_fn")
                    if callable(pose_fn):
                        result.update(pose_fn())  # sync reply carries the ACTUAL pose
                return {"dx_m": float(dx_m), "dyaw_rad": float(dyaw_rad), **result}
            raise RuntimeError("navigate_relative 需要 --excavator 场景（履带驱动轮）")

        if abs(dyaw_rad) <= 1e-4 and abs(dx_m) <= 1e-4:
            if not self.pump_mode:
                self._apply_tracks(0.0, 0.0)
            else:
                self._set_drive_goal(None, timeout_s)
            return {"dx_m": float(dx_m), "dyaw_rad": float(dyaw_rad)}

        pose = self.base_pose()
        goal: dict[str, Any] = {
            "yaw_target": _wrap_pi(pose["yaw_rad"] + float(dyaw_rad))
            if abs(dyaw_rad) > 1e-4
            else None,
            "xy_target": (
                pose["x_m"] + float(dx_m) * math.cos(pose["yaw_rad"]),
                pose["y_m"] + float(dx_m) * math.sin(pose["yaw_rad"]),
            )
            if abs(dx_m) > 1e-4
            else None,
        }
        if self.pump_mode:
            self._set_drive_goal(goal, timeout_s)
        else:
            self._set_drive_goal(goal, timeout_s)
            self._drive_steps(goal, timeout_s)
        return {"dx_m": float(dx_m), "dyaw_rad": float(dyaw_rad)}

    def base_state(self) -> dict[str, Any]:
        """底盘还在动吗？—— pump 模式的底盘命令"发了就走"，客户端靠这个等到位。

        判据是**真实位姿与目标的差距**（不是计时器）：没有它，连发的多条相对命令
        会互相覆盖（实测 9 条 ``rotate_base(0.7)`` 只走出 0.7 rad ≈ 40°）。
        """
        if self._base is not None:
            # 215F kinematic: busy while an ANIMATED whole-machine move is in
            # flight (older scene factories teleport — nothing to wait for).
            busy_fn = self._base.get("busy_fn")
            if callable(busy_fn) and self._sim is not None:
                return dict(busy_fn(float(self._sim.getTimeStamp())))
            return {"busy": False, "remaining_s": 0.0}
        if self._drive_goal is None or self._sim is None:
            return {"busy": False, "remaining_s": 0.0}
        pose = self.base_pose()
        now = float(self._sim.getTimeStamp())
        deadline = float(self._drive_goal.get("deadline", 0.0))
        if self._drive_goal.get("track_pair") is not None:
            remaining = max(0.0, deadline - now)
            return {"busy": remaining > 0.0, "remaining_s": remaining}
        reached, _left, _right = base_track_command(pose, self._drive_goal)
        return {
            "busy": (not reached) and now < deadline,
            "remaining_s": base_goal_eta(pose, self._drive_goal),
        }

    def navigate_arc(
        self, radius_m: float, dyaw_rad: float, *, timeout_s: float = 30.0
    ) -> dict[str, float]:
        """常曲率弧线：内外履带速度差（半径近似，转角闭环）。"""
        exc = self._excavator
        if exc is None:
            if self._base is not None:
                # Kinematic approximation: end at the chord position + rotation.
                fn = self._base.get("move_fn")
                if fn is None:
                    raise RuntimeError("kinematic base has no move_fn")
                dyaw = float(dyaw_rad)
                chord_x = float(radius_m) * math.sin(dyaw)
                chord_y = float(radius_m) * (1.0 - math.cos(dyaw))
                fn(chord_x, chord_y, dyaw)
                if not self.pump_mode:
                    self._advance_kinematic_base(timeout_s)
                return {"radius_m": float(radius_m), "dyaw_rad": dyaw}
            raise RuntimeError("navigate_arc 需要 --excavator 场景")
        speed = BASE_MAX_TRACK_SPEED
        arc_len = abs(radius_m * dyaw_rad)
        duration = arc_len / max(BASE_SPEED_EST_MPS, 1e-6)
        v_out = speed if radius_m >= 0 else -speed
        v_in = (
            v_out
            * (abs(radius_m) - BASE_TRACK_WIDTH_M / 2)
            / max(abs(radius_m) + BASE_TRACK_WIDTH_M / 2, 1e-6)
        )
        pose = self.base_pose()
        goal: dict[str, Any] = {
            "yaw_target": _wrap_pi(pose["yaw_rad"] + float(dyaw_rad)),
            "xy_target": None,
            "track_pair": (v_out, v_in),  # 弧线不是原地转：内外履带同号
        }
        if self.pump_mode:
            self._set_drive_goal(goal, max(duration, timeout_s))
        else:
            self._set_drive_goal(goal, max(duration, timeout_s))
            self._drive_steps(goal, max(duration, timeout_s))
        return {"radius_m": float(radius_m), "dyaw_rad": float(dyaw_rad)}

    # -- 地形 / 铲斗
    def read_terrain(self) -> list[dict[str, Any]]:
        if self._terrain_truth_fn is not None:
            return [dict(p) for p in self._terrain_truth_fn()]
        if self._terrain_truth is not None:
            return [dict(p) for p in self._terrain_truth]
        if self._terrain is not None:
            # 平整沙地场景：土壤无处不在，报告一个"机身前方 3 m"的代表性可挖点
            # （基座系；确保落在可达环带内，LLM 引用它即得到合法 dig 目标）
            return [
                {
                    "name": "soil_field",
                    "x_m": 3.0,
                    "y_m": 0.0,
                    "z_m": 0.0,
                    "volume_m3": 1.0,
                }
            ]
        return [dict(p) for p in self._piles]

    def scoop_state(self) -> bool:
        if self._load_mass_fn is not None:
            if self._scoop_sticky_false:
                return False
            measured = self.bucket_mass_kg() > self._loaded_threshold_kg
            if self._scoop_override is not None:
                if self._scoop_override:
                    if measured:
                        self._scoop_override = None
                    return True
                if not measured:
                    self._scoop_override = None
                return False
            return measured
        if self._shovel is not None:
            return self.bucket_mass_kg() > self._loaded_threshold_kg
        return self._scoop

    def bucket_mass_kg(self) -> float:
        """铲斗内土壤颗粒总质量（kg）。注意空斗贴地时也有读数（接触区土壤被算进
        aggregate），所以"是否载料"必须用远高于该本底噪声的阈值 —— 见
        :data:`LOADED_MASS_THRESHOLD_KG`；实测值可从 inventory 的 bucket_mass_kg 读。"""
        if self._load_mass_fn is not None:
            return float(self._load_mass_fn())
        if self._shovel is None:
            return 0.0
        return float(self._shovel.getSoilParticleAggregate().getTotalAggregateMass())

    def mark_scoop(self, loaded: bool) -> None:
        self._scoop = bool(loaded)
        if self._load_mass_fn is not None:
            if loaded:
                self._scoop_override = True
                self._scoop_sticky_false = False
            else:
                self._scoop_sticky_false = bool(self._scoop_override is True)
                self._scoop_override = False

    # -- 3D 位姿反馈（可选；只有场景工厂注入了 tip_fn/surface_fn 才有）
    def surface(self, points: list[list[float]] | None = None) -> dict[str, Any]:
        points = points or []
        if self._surface_fn is None:
            return {"surface_m": None}
        values = [
            self._safe(
                lambda p=p: self._surface_fn(float(p[0]), float(p[1])),
                default=None,
            )
            for p in points
        ]
        return {"surface_m": values}

    def snapshot(self, points: list[list[float]] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "joints": self.read_joints(),
            "scoop": bool(self._safe(self.scoop_state, False)),
            "base_pose": dict(self._safe(self.base_pose, {}) or {}),
        }
        if self._tip_fn is not None:
            tip = self._safe(self._tip_fn)
            if tip is not None:
                out["tip"] = tip
        if self._surface_fn is not None and points:
            out.update(self.surface(points))
        return out

    # -- 相机（阶段B）
    def grab_frame(self) -> dict[str, Any] | None:
        # TODO(AGX): AGX 渲染一帧 → base64(rgb_jpeg) + base64(depth_f32) + shape
        return None

    # -- 场景清单（探针/验收用；协议 v1 追加命令，向后兼容）
    @staticmethod
    def _safe(call, default=None):
        """任意场景/任意约束的单字段读取都不允许炸掉整个 inventory。"""
        try:
            return call()
        except Exception:  # noqa: BLE001 - 防御式清单
            return default

    def inventory(self) -> dict[str, Any]:
        self._require_sim()  # 未加载即问清单 → 明确报错
        joints = []
        for name, group in self._constraints.items():
            head = group[0]
            motor = self._safe(head.getMotor1D)
            force_range = None
            if motor is not None:
                fr = self._safe(motor.getForceRange)
                if fr is not None:
                    force_range = [float(fr.lower()), float(fr.upper())]
            joints.append(
                {
                    "name": name,
                    "constraint": self._safe(
                        lambda group=group: [c.getName() for c in group], default=[name]
                    ),
                    "type": type(head).__name__,
                    "angle": self._safe(head.getAngle),
                    "range": list(self._ranges.get(name, (0.0, 0.0))),
                    "unit": self._units.get(name, "rad"),
                    "has_motor": motor is not None,
                    "force_range": force_range,
                    "lock_enabled": self._safe(
                        lambda head=head: bool(head.getLock1D().getEnable()),
                        default=False,
                    ),
                }
            )
        terrain = self._safe(self.read_terrain, default=[])
        machine_name = self._machine_name or (
            "excavator365" if self._excavator is not None else "scene"
        )
        return {
            "machines": [
                {
                    "name": machine_name,
                    "joints": joints,
                    "terrain": terrain,
                    # 诊断用：空斗本底 vs 满载各是多少，据此校准载料阈值
                    "bucket_mass_kg": self._safe(self.bucket_mass_kg),
                    "loaded_threshold_kg": self._loaded_threshold_kg,
                    "features": {
                        "snapshot": self._tip_fn is not None
                        or self._surface_fn is not None,
                        "surface": self._surface_fn is not None,
                        "tip": self._tip_fn is not None,
                        "base": self._base is not None or self._excavator is not None,
                    },
                    "scoop_loaded": self._safe(self.scoop_state),
                }
            ]
        }

    # ------------------------------------------------------------------
    # pump 网络（viewer 模式专用）—— 宿主应用拥有步进（主线程），所以网络
    # 收发全部放在 StepEventCallback.pre 的每步回调里非阻塞完成。
    # ------------------------------------------------------------------
    def start_pump(self, host: str, port: int) -> None:
        """绑定非阻塞监听；之后每个仿真步调一次 :meth:`pump`。"""
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, port))
        server.listen(8)
        server.setblocking(False)
        self._listener = server
        self._bridge_session = BridgeSession(self)
        self._start_stall_watchdog()
        print(
            f"[agx_bridge] pump listening on {host}:{port} (protocol v{PROTOCOL_VERSION})",
            flush=True,
        )

    def _start_stall_watchdog(self) -> None:
        """泵停摆的报警线程 —— 只读时间戳，不碰 AGX 对象（跨线程安全）。

        仿真暂停（窗口里按了空格/暂停键）时 ``pump`` 不再被调用，桥接静默失联，
        客户端只看到超时。这条日志把"没反应"变成"能看懂"。
        """
        if self._watchdog_started:
            return
        self._watchdog_started = True

        def _watch() -> None:
            warned = False
            while True:
                time.sleep(2.0)
                message, warned = pump_stall_state(
                    time.monotonic() - self._last_pump_ts, warned
                )
                if message is not None:
                    print(message, flush=True)

        threading.Thread(target=_watch, name="agx-pump-watchdog", daemon=True).start()

    def pump(self) -> None:
        """viewer 每个仿真步调用一次（主线程）：接受连接、读请求、回响应、执行停车计划。"""
        self._last_pump_ts = time.monotonic()  # 看门狗心跳
        if self._listener is None:
            return
        if self._drive_goal is not None:
            reached, left, right = base_track_command(
                self.base_pose(), self._drive_goal
            )
            past_deadline = self._sim.getTimeStamp() >= float(
                self._drive_goal.get("deadline", 0.0)
            )
            if reached or past_deadline:
                self._apply_tracks(0.0, 0.0)
                self._drive_goal = None
                print(
                    f"[agx_bridge] base motion {'reached' if reached else 'TIMEOUT'}"
                    " (speeds zeroed)",
                    flush=True,
                )
            else:
                self._apply_tracks(left, right)
        if self._conn is None:
            try:
                conn, addr = self._listener.accept()
                conn.setblocking(False)
                self._conn = conn
                print(f"[agx_bridge] client {addr} connected (pump)", flush=True)
            except BlockingIOError:
                return
            except OSError:
                return
        self._drain_writes()
        if self._conn is None:
            return
        try:
            data = self._conn.recv(65536)
            if not data:
                raise ConnectionError("client closed")
            self._read_buffer += data
        except BlockingIOError:
            pass
        except (ConnectionError, OSError):
            self._close_conn()
            return
        while b"\n" in self._read_buffer and self._conn is not None:
            line, self._read_buffer = self._read_buffer.split(b"\n", 1)
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError as exc:
                response = {
                    "v": PROTOCOL_VERSION,
                    "ok": False,
                    "error": f"bad json: {exc}",
                }
            else:
                if request.get("cmd") == "bye":
                    self._close_conn()
                    return
                response = self._bridge_session.handle(request)
            self._send_response(response)

    def _send_response(self, response: dict[str, Any]) -> None:
        """非阻塞发送：一次写不完的余量进 _write_buffer，由后续 pump 步排空。

        （之前 sendall 遇 EAGAIN 会把大响应——比如大清单——当成连接错误直接断连。）
        """
        self._write_buffer += (json.dumps(response) + "\n").encode("utf-8")
        self._drain_writes()

    def _drain_writes(self) -> None:
        if self._conn is None or not self._write_buffer:
            return
        try:
            sent = self._conn.send(self._write_buffer)
            self._write_buffer = self._write_buffer[sent:]
            if not self._write_buffer:
                self._write_buffer = b""
        except BlockingIOError:
            pass  # 内核缓冲满了，下一步继续
        except (ConnectionError, OSError):
            self._close_conn()

    def _close_conn(self) -> None:
        try:
            if self._conn is not None:
                self._conn.close()
                print("[agx_bridge] client disconnected (pump)", flush=True)
        finally:
            self._conn = None
            self._read_buffer = b""
            self._write_buffer = b""


class DemoSceneAdapter(AgxSceneAdapter):
    """内存演示机器：即时到位，行为与 MockSimBackend 一致（无需 AGX）。

    覆写全部状态方法为内存字典实现（基类方法面向真实 AGX，会要求先 load）。
    """

    def __init__(self, joint_names: list[str]) -> None:
        super().__init__(joint_names, joint_map={}, scene_path=None)
        self.move_log: list[dict[str, Any]] = []  # 调试/测试断言用

    def load(self) -> None:
        pass  # 内存机器，无事可做

    def read_joints(self) -> dict[str, float]:
        return dict(self._joints)

    def send_joint_targets(
        self, targets: dict[str, float], timeout_s: float
    ) -> dict[str, float]:
        self._joints.update({str(k): float(v) for k, v in targets.items()})
        return dict(self._joints)

    def navigate_relative(
        self, dx_m: float, dyaw_rad: float, timeout_s: float
    ) -> dict[str, float]:
        entry = {"dx_m": float(dx_m), "dyaw_rad": float(dyaw_rad)}
        self.move_log.append({"cmd": "navigate_relative", **entry})
        return entry

    def navigate_arc(
        self, radius_m: float, dyaw_rad: float, timeout_s: float
    ) -> dict[str, float]:
        entry = {"radius_m": float(radius_m), "dyaw_rad": float(dyaw_rad)}
        self.move_log.append({"cmd": "navigate_arc", **entry})
        return entry

    def read_terrain(self) -> list[dict[str, Any]]:
        return [dict(p) for p in self._piles]

    def scoop_state(self) -> bool:
        return self._scoop

    def mark_scoop(self, loaded: bool) -> None:
        self._scoop = bool(loaded)

    def inventory(self) -> dict[str, Any]:
        limits = {
            "swing": (-180.0, 180.0),
            "boom": (-45.0, 60.0),
            "arm": (-135.0, 60.0),
            "bucket": (-160.0, 40.0),
        }
        return {
            "machines": [
                {
                    "name": "demo_excavator",
                    "joints": [
                        {
                            "name": name,
                            "constraint": name,
                            "type": "hinge",
                            "angle": self._joints.get(name, 0.0),
                            "range": list(limits.get(name, (-180.0, 180.0))),
                            "unit": "deg",
                            "has_motor": True,
                        }
                        for name in self.joint_names
                    ],
                    "terrain": [dict(p) for p in self._piles],
                }
            ]
        }


class BridgeSession:
    """One TCP connection: JSON-line request in, JSON-line response out."""

    def __init__(self, scene: AgxSceneAdapter) -> None:
        self._scene = scene

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        version = int(request.get("v", 0))
        if version != PROTOCOL_VERSION:
            return {
                "v": PROTOCOL_VERSION,
                "ok": False,
                "error": f"protocol version {version} unsupported",
            }
        cmd = str(request.get("cmd", ""))
        handler = getattr(self, f"_cmd_{cmd}", None)
        if handler is None:
            return {
                "v": PROTOCOL_VERSION,
                "ok": False,
                "error": f"unknown command {cmd!r}",
            }
        try:
            return {"v": PROTOCOL_VERSION, "ok": True, **handler(request)}
        except Exception as exc:  # noqa: BLE001 - 场景层异常必须变成协议错误响应，
            # 否则会杀掉 pump 回调/viewer 脚本循环（任意模型+任意命令都不能崩桥）
            return {
                "v": PROTOCOL_VERSION,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    def _num(self, request: dict[str, Any], key: str, default: float) -> float:
        return float(request.get(key, default))

    # -- commands
    def _cmd_ping(self, _request: dict[str, Any]) -> dict[str, Any]:
        return {"pong": True}

    def _cmd_joints(self, _request: dict[str, Any]) -> dict[str, Any]:
        return {"joints": self._scene.read_joints()}

    def _cmd_move_joints(self, request: dict[str, Any]) -> dict[str, Any]:
        targets = {
            str(k): float(v) for k, v in dict(request.get("targets") or {}).items()
        }
        # A manual joint command takes over from a playing trajectory. Older
        # scene adapters (and test doubles) may not have the player at all.
        stop_player = getattr(self._scene, "stop_trajectory", None)
        if callable(stop_player):
            stop_player()
        if getattr(self._scene, "pump_mode", False):
            # viewer 泵模式：立即返回，客户端轮询到位（不能阻塞主线程）
            self._scene.set_joint_targets(targets)
            return {
                "joints": self._scene.read_joints(),
                "targets": targets,
                "async": True,
            }
        joints = self._scene.send_joint_targets(
            targets, self._num(request, "timeout_s", 30.0)
        )
        return {"joints": joints}

    def _cmd_play_trajectory(self, request: dict[str, Any]) -> dict[str, Any]:
        frames = [list(row) for row in (request.get("frames") or [])]
        names = [str(name) for name in (request.get("names") or [])]
        return self._scene.play_trajectory(
            frames=frames,
            names=names,
            rate_hz=self._num(request, "rate_hz", 60.0),
            timeout_s=self._num(request, "timeout_s", 30.0),
        )

    def _cmd_player_state(self, _request: dict[str, Any]) -> dict[str, Any]:
        return self._scene.player_state()

    def _cmd_stop_trajectory(self, _request: dict[str, Any]) -> dict[str, Any]:
        return self._scene.stop_trajectory()

    def _base_motion_reply(self, result: dict[str, Any]) -> dict[str, Any]:
        """底盘命令的回复：pump 模式补 ``async`` + 预计耗时，客户端据此等到位。

        不补的话，客户端以为命令瞬间完成（相对位移会互相覆盖），
        ``RemoteSimBackend`` 也就无从轮询 —— 见 ``AgxSceneAdapter.base_state``。
        """
        if not getattr(self._scene, "pump_mode", False):
            return {"result": result}
        state = self._scene.base_state()
        return {"result": result, "async": True, "eta_s": state.get("remaining_s", 0.0)}

    def _cmd_navigate_relative(self, request: dict[str, Any]) -> dict[str, Any]:
        result = self._scene.navigate_relative(
            self._num(request, "dx_m", 0.0),
            self._num(request, "dyaw_rad", 0.0),
            self._num(request, "timeout_s", 30.0),
        )
        return self._base_motion_reply(result)

    def _cmd_navigate_arc(self, request: dict[str, Any]) -> dict[str, Any]:
        result = self._scene.navigate_arc(
            self._num(request, "radius_m", 0.0),
            self._num(request, "dyaw_rad", 0.0),
            self._num(request, "timeout_s", 30.0),
        )
        return self._base_motion_reply(result)

    def _cmd_base_state(self, _request: dict[str, Any]) -> dict[str, Any]:
        return dict(self._scene.base_state())

    def _cmd_base_pose(self, _request: dict[str, Any]) -> dict[str, Any]:
        """底盘世界位姿（x/y 米、yaw 弧度）—— 闭环的观测源，也便于外部核对转了多少。"""
        return {"pose": dict(self._scene.base_pose())}

    def _cmd_terrain(self, _request: dict[str, Any]) -> dict[str, Any]:
        return {"piles": self._scene.read_terrain()}

    def _cmd_scoop(self, _request: dict[str, Any]) -> dict[str, Any]:
        return {"loaded": bool(self._scene.scoop_state())}

    def _cmd_mark_scoop(self, request: dict[str, Any]) -> dict[str, Any]:
        self._scene.mark_scoop(bool(request.get("loaded", False)))
        return {}

    def _cmd_policy_images(self, _request: dict[str, Any]) -> dict[str, Any]:
        """Current synchronized front_camera + lidar_bev frames for the policy.

        The scene factory owns the offscreen camera rig (vision/capture_images.py);
        this command only transports HxWx3 uint8 RGB as base64 so the brain-side
        adapter can build model inputs without importing AGX.
        """
        getter = self._policy_images_fn
        if not callable(getter):
            return {"available": False, "images": {}}
        frames = getter()
        if not isinstance(frames, dict):
            return {"available": False, "images": {}}
        import numpy as _np

        images: dict[str, Any] = {}
        for name, arr in frames.items():
            a = _np.ascontiguousarray(arr)
            if a.ndim != 3 or a.shape[2] != 3:
                continue
            images[str(name)] = {
                "shape": [int(v) for v in a.shape],
                "dtype": str(a.dtype),
                "data": base64.b64encode(a.tobytes()).decode("ascii"),
            }
        return {"available": bool(images), "images": images}

    def _cmd_frame(self, _request: dict[str, Any]) -> dict[str, Any]:
        frame = self._scene.grab_frame()
        if frame is None:
            return {}
        encoded = dict(frame)
        if "rgb_bytes" in encoded:
            encoded["rgb_base64"] = base64.b64encode(encoded.pop("rgb_bytes")).decode(
                "ascii"
            )
        if "depth_bytes" in encoded:
            encoded["depth_base64"] = base64.b64encode(
                encoded.pop("depth_bytes")
            ).decode("ascii")
        return encoded

    def _cmd_inventory(self, _request: dict[str, Any]) -> dict[str, Any]:
        return self._scene.inventory()

    def _cmd_surface(self, request: dict[str, Any]) -> dict[str, Any]:
        return self._scene.surface(points=request.get("points"))

    def _cmd_snapshot(self, request: dict[str, Any]) -> dict[str, Any]:
        return self._scene.snapshot(points=request.get("points"))


def serve(scene: AgxSceneAdapter, host: str, port: int, *, load: bool = True) -> None:
    """Blocking serve loop: load the scene, then accept clients one at a time."""
    if load:
        scene.load()
    if port_busy(host, port):
        print(f"[agx_bridge] {port_busy_hint(host, port)}", flush=True)
        raise SystemExit(1)
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(8)
    print(
        f"[agx_bridge] listening on {host}:{port} (protocol v{PROTOCOL_VERSION}, joints={list(scene.joint_names)})",
        flush=True,
    )
    bridge = BridgeSession(scene)
    while True:
        conn, addr = server.accept()
        print(f"[agx_bridge] client {addr} connected", flush=True)
        try:
            with conn:
                reader = conn.makefile("r", encoding="utf-8", newline="\n")
                writer = conn.makefile("w", encoding="utf-8", newline="\n")
                for line in reader:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        request = json.loads(line)
                    except json.JSONDecodeError as exc:
                        response = {
                            "v": PROTOCOL_VERSION,
                            "ok": False,
                            "error": f"bad json: {exc}",
                        }
                    else:
                        if request.get("cmd") == "bye":
                            break
                        response = bridge.handle(request)
                    writer.write(json.dumps(response) + "\n")
                    writer.flush()
        except (ConnectionError, BrokenPipeError) as exc:
            print(f"[agx_bridge] client {addr} dropped: {exc}", flush=True)
        finally:
            print(f"[agx_bridge] client {addr} disconnected", flush=True)


def build_scene_adapter(args: argparse.Namespace) -> AgxSceneAdapter | DemoSceneAdapter:
    """Construct the right scene adapter from CLI arguments (shared with the
    agxViewer plugin launcher)."""
    joint_names = [j.strip() for j in args.joints.split(",") if j.strip()]
    joint_map = dict(
        part.split("=", 1) for part in args.joint_map.split(",") if "=" in part
    )
    if args.demo:
        return DemoSceneAdapter(joint_names)
    return AgxSceneAdapter(
        joint_names,
        joint_map,
        args.scene,
        mode=getattr(args, "mode", "headless"),
        build_excavator=bool(getattr(args, "excavator", False)),
        machine=getattr(args, "machine", None),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AGX ↔ jiuwensymbiosis 仿真桥接服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9700)
    parser.add_argument(
        "--demo", action="store_true", help="内置内存演示机器（无需 AGX，联调用）"
    )
    parser.add_argument(
        "--scene", default=None, help="AGX 场景文件（.agx；自动发现约束）"
    )
    parser.add_argument(
        "--excavator",
        action="store_true",
        help="程序化搭建 AGX 自带挖掘机+沙地场景（镜像官方 excavator_365_terrain 脚本）",
    )
    parser.add_argument(
        "--machine",
        default=None,
        help="代码搭建的机型场景（目前只有 215f，由 scripts/agx_215f_scene.py 提供）",
    )
    parser.add_argument(
        "--mode",
        default="headless",
        choices=["headless", "viewer"],
        help="headless: 自持仿真循环；viewer: agxViewer 插件（viewer 步进+渲染）",
    )
    parser.add_argument(
        "--joints", default="swing,boom,arm,bucket", help="关节名（逗号分隔）"
    )
    parser.add_argument(
        "--joint-map",
        default="",
        help="关节→AGX约束名映射，如 swing=YawHinge,boom=BoomHinge",
    )
    args = parser.parse_args()

    scene = build_scene_adapter(args)
    serve(scene, args.host, args.port)


if __name__ == "__main__":
    main()
