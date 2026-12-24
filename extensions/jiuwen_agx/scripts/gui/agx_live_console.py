# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Single-page live console: natural language -> brain agents -> ACT cerebellum -> feedback + simulation.

Runs in the repo Python environment (NiceGUI + torch/ACT). The AGX provider
bridge is a separate AGX-Python process on 127.0.0.1:9700; this console speaks
to it through the normal session driver, so there is only ONE bridge client
during a run. Brain events come from ``jiuwen_agx.live`` plus the episode
recorder hook; frames come from the same policy observation and optional
``view_frame`` bridge command.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import html
import io
import json
import logging
import os
import queue
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any

import yaml
from fastapi import WebSocket, WebSocketDisconnect

_REPO_ROOT = Path(__file__).resolve().parents[4]
_EXT_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- path/env helpers
def _resolve(value: str | None) -> str | None:
    if not value:
        return value
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = _REPO_ROOT / path
    return str(path.resolve())


def _clear_proxy_env_early() -> None:
    popped: dict[str, str] = {}
    for key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        value = os.environ.pop(key, None)
        if value is not None:
            popped[key] = value
    proxy = (
        popped.get("https_proxy")
        or popped.get("HTTPS_PROXY")
        or popped.get("http_proxy")
        or popped.get("HTTP_PROXY")
        or popped.get("all_proxy")
        or popped.get("ALL_PROXY")
    )
    if proxy:
        os.environ.setdefault("JIUWEN_LLM_PROXY", proxy)
    os.environ.setdefault("NO_PROXY", "*")
    os.environ.setdefault("no_proxy", "*")


def _prepare_config(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top-level YAML must be a mapping")
    agent_raw = dict(raw.get("agent") or {})
    for key in ("workspace", "episode_dir", "trace_dir", "log_dir"):
        if key in agent_raw:
            agent_raw[key] = _resolve(agent_raw[key])
    return raw, agent_raw


def _configure_openjiuwen_logging(
    agent_raw: dict[str, Any], *, console: bool = False
) -> None:
    log_dir = Path(agent_raw.get("log_dir") or (_EXT_ROOT / "runtime" / "logs"))
    if not log_dir.is_absolute():
        log_dir = _REPO_ROOT / log_dir
    oj_log_dir = log_dir / "openjiuwen"
    try:
        from openjiuwen.core.common.logging.log_config import configure_log_config

        configure_log_config(
            {
                "backend": "default",
                "level": str(agent_raw.get("log_level", "INFO")),
                "log_path": str(oj_log_dir.resolve()) + os.sep,
                "log_file": "run/jiuwen.log",
                "output": ["console", "file"] if console else ["file"],
            }
        )
    except Exception as exc:  # noqa: BLE001 - logging must not block the task
        print(
            f"warning: could not configure openjiuwen logging: {exc}", file=sys.stderr
        )


def _default_config() -> Path:
    local = (
        _EXT_ROOT
        / "configs"
        / "agx_excavator"
        / "agx_excavator.215f.brain-e2e.local.yaml"
    )
    if local.is_file():
        return local
    return (
        _EXT_ROOT
        / "configs"
        / "agx_excavator"
        / "agx_excavator.215f.brain-e2e-act.yaml"
    )


# --------------------------------------------------------------------------- logging -> live queue
class LiveLogHandler(logging.Handler):
    def __init__(self, sink: Any, level: int = logging.INFO) -> None:
        super().__init__(level)
        self._sink = sink

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            if record.exc_info:
                msg = f"{msg}\n{''.join(traceback.format_exception(*record.exc_info)).rstrip()}"
            self._sink(
                {
                    "kind": "log",
                    "level": record.levelname,
                    "logger": record.name,
                    "message": msg,
                }
            )
        except Exception:  # noqa: BLE001
            self.handleError(record)


# --------------------------------------------------------------------------- background task controller
class ConsoleController:
    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        self._lock = threading.Lock()
        self._subscribers: list[queue.Queue[dict[str, Any]]] = []
        self._history: deque[dict[str, Any]] = deque(maxlen=2500)
        self._latest_frames: dict[str, Any] = {}
        self._latest_frame_meta: dict[str, Any] = {}
        self._stream_lock = threading.Lock()
        self._stream_frames: dict[str, tuple[int, bytes]] = {}
        self._stream_seq = 0
        self.stream_hub_connected = False
        self._stream_sock: socket.socket | None = None
        self._stream_sock_lock = threading.Lock()
        self._pending_view_preset: str | None = None
        self.view_preset = "overview"
        self.preview: dict[str, Any] | None = None
        # Live session driver while a task runs: the preview thread reads frames
        # through the SAME single-client socket (serialized by its call lock).
        self.driver: Any = None
        self.engine = "act"
        self._token: Any = None
        self._thread: threading.Thread | None = None
        self._running = False
        self.resetting = False
        self._reset_lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self._running

    def set_stream_frame(self, name: str, data: bytes | None) -> None:
        """Store the newest JPEG bytes for an MJPEG stream channel."""
        if not data:
            return
        with self._stream_lock:
            current = self._stream_frames.get(name)
            if current is not None and current[1] == data:
                return
            self._stream_seq += 1
            self._stream_frames[name] = (self._stream_seq, data)

    def stream_frame(self, name: str) -> tuple[int, bytes | None]:
        with self._stream_lock:
            seq, data = self._stream_frames.get(name, (-1, b""))
        return seq, data

    def set_stream_socket(self, sock: socket.socket | None) -> None:
        with self._stream_sock_lock:
            self._stream_sock = sock
            pending = self._pending_view_preset
            if sock is not None:
                self._pending_view_preset = None
        if sock is not None and pending:
            self._write_stream_json(sock, {"preset": pending})

    def clear_stream_socket(self, sock: socket.socket | None = None) -> None:
        with self._stream_sock_lock:
            if sock is None or self._stream_sock is sock:
                self._stream_sock = None

    @staticmethod
    def _write_stream_json(sock: socket.socket, payload: dict[str, Any]) -> bool:
        try:
            sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            return True
        except OSError:
            return False

    def set_view_preset(self, preset: str) -> str:
        preset = preset if preset in ("overview", "close", "top") else "overview"
        self.view_preset = preset
        with self._stream_sock_lock:
            sock = self._stream_sock
            if sock is None:
                self._pending_view_preset = preset
        if sock is not None and not self._write_stream_json(sock, {"preset": preset}):
            with self._stream_sock_lock:
                self._pending_view_preset = preset
        return preset

    def subscribe(
        self,
    ) -> tuple[
        queue.Queue[dict[str, Any]],
        list[dict[str, Any]],
        dict[str, Any],
        dict[str, Any],
    ]:
        """Register a live page queue; return (queue, history, frames, frame_meta)."""
        subscriber: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=5000)
        with self._lock:
            backlog = [dict(item) for item in self._history]
            frames = dict(self._latest_frames)
            meta = dict(self._latest_frame_meta)
            self._subscribers.append(subscriber)
        return subscriber, backlog, frames, meta

    def push(self, record: dict[str, Any]) -> None:
        """Fan out one event to every subscribed page (never one consumer wins)."""
        try:
            event = dict(record)
            history_item = event
            if event.get("kind") == "cerebellum_frame":
                images = event.get("images")
                # When the provider hub is streaming enhanced camera frames,
                # keep them: the event payload carries the raw 128 px policy
                # inputs, which would otherwise overwrite the crisp view.
                if not self.stream_hub_connected:
                    if isinstance(images, dict) and images:
                        for key, value in images.items():
                            self.set_stream_frame(key, _frame_jpeg_bytes(value))
                    if event.get("view"):
                        self.set_stream_frame("view", _decode_view_bytes(event["view"]))
            with self._lock:
                if event.get("kind") == "cerebellum_frame":
                    images = event.get("images")
                    if isinstance(images, dict) and images:
                        for key, value in images.items():
                            self._latest_frames[key] = value
                    if event.get("view"):
                        self._latest_frames["view"] = event["view"]
                    self._latest_frame_meta = {
                        "kind": "cerebellum_frame",
                        "beat": event.get("beat"),
                        "phase": event.get("phase"),
                        "transaction_id": event.get("transaction_id"),
                    }
                    history_item = {
                        key: value
                        for key, value in event.items()
                        if key not in ("images", "view")
                    }
                    history_item["frame_marker"] = True
                self._history.append(history_item)
                subscribers = list(self._subscribers)
            for subscriber in subscribers:
                try:
                    subscriber.put_nowait(event)
                except queue.Full:
                    try:
                        subscriber.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        subscriber.put_nowait(event)
                    except queue.Full:
                        pass
        except Exception:  # noqa: BLE001
            pass

    def reset_environment(self) -> bool:
        """Restart the provider bridge to get a fresh AGX scene.

        The provider scene cannot be rebuilt safely in-process (AGX/OSG
        state), so the bridge is asked to close and a fresh process is
        launched; the stream client and preview loop reconnect automatically.
        """
        if self._running:
            return False
        if not self._reset_lock.acquire(blocking=False):
            return False
        self.resetting = True
        try:
            self.push({"kind": "environment_reset", "status": "started"})
            host = os.environ.get("JIUWEN_BRIDGE_HOST", "127.0.0.1")
            port = int(os.environ.get("JIUWEN_BRIDGE_PORT", "9700"))
            stream_port = int(os.environ.get("JIUWEN_STREAM_PORT", "9701"))
            if _tcp_open(host, port):
                try:
                    with socket.create_connection((host, port), timeout=3.0) as sock:
                        sock.settimeout(3.0)
                        sock.sendall(b'{"v":1,"cmd":"reset"}\n')
                        try:
                            sock.recv(4096)
                        except OSError:
                            pass
                except OSError:
                    pass
                deadline = time.monotonic() + 15.0
                while time.monotonic() < deadline:
                    if not _tcp_open(host, port) and not _tcp_open(host, stream_port):
                        break
                    time.sleep(0.2)
            bridge_bat = (
                Path(__file__).resolve().parents[1]
                / "start_provider_vision_bridge.bat"
            )
            root = Path(__file__).resolve().parents[4]
            log_dir = root / "extensions" / "jiuwen_agx" / "runtime" / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / "provider_bridge_reset.log"
            flags = 0
            if os.name == "nt":
                flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            with open(log_path, "a", encoding="utf-8") as log:
                subprocess.Popen(
                    ["cmd", "/c", "call", str(bridge_bat)],
                    cwd=str(root),
                    env=dict(os.environ),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    creationflags=flags,
                    close_fds=True,
                )
            deadline = time.monotonic() + 120.0
            while time.monotonic() < deadline:
                if _tcp_open(host, port) and _tcp_open(host, stream_port):
                    break
                time.sleep(0.3)
            else:
                raise TimeoutError("仿真桥在 120s 内没有重新就绪")
            with self._lock:
                self._history.clear()
                self._latest_frames.clear()
                self._latest_frame_meta.clear()
            with self._stream_lock:
                self._stream_frames.clear()
            self.preview = None
            self.stream_hub_connected = False
            self.push({"kind": "environment_reset", "status": "done", "ok": True})
            return True
        except Exception as exc:  # noqa: BLE001
            self.push(
                {
                    "kind": "environment_reset",
                    "status": "done",
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            return False
        finally:
            self.resetting = False
            self._reset_lock.release()

    def start(self, query: str, engine: str = "act") -> None:
        if self._running or self.resetting:
            return
        from jiuwensymbiosis.agent.cancel import CancelToken

        engine = "ik" if str(engine).lower() == "ik" else "act"
        self.engine = engine
        self._token = CancelToken()
        self.preview = None
        with self._lock:
            self._history.clear()
            self._latest_frames.clear()
            self._latest_frame_meta.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._worker,
            args=(query, self._token, engine),
            name="agx-console-run",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        token = self._token
        if token is not None:
            try:
                token.set()
            except Exception:  # noqa: BLE001
                pass
            self.push({"kind": "status", "status": "stopping"})

    def _worker(self, query: str, token: Any, engine: str = "act") -> None:
        from jiuwensymbiosis import run_robot_task
        from jiuwensymbiosis._extensions import discover_adapter_builders
        from jiuwensymbiosis.agent import ModelSpec, RobotAgentConfig
        from jiuwensymbiosis.agent.cancel import RunCancelled
        from jiuwensymbiosis.utils.json_safe import json_safe
        from jiuwensymbiosis.utils.logging import configure_logging

        from jiuwen_agx.live import bind_sink, clear_sink

        handler = LiveLogHandler(self.push)
        loggers = [
            logging.getLogger("jiuwensymbiosis"),
            logging.getLogger("jiuwen_agx"),
        ]
        for logger in loggers:
            logger.addHandler(handler)
        sink_bound = False
        result: dict[str, Any] | None = None
        try:
            raw, agent_raw = _prepare_config(self.config_path)
            if engine == "ik":
                # Single execution-engine switch: IK mode strips the learned
                # policy block and lets the planner use scripted IK actions
                # (dig / dig_soil / dump_soil); everything else is unchanged.
                raw = copy.deepcopy(raw)
                env_cfg = raw.setdefault("env", {}).setdefault("cfg", {})
                low_level = env_cfg.setdefault("low_level", {})
                low_level.pop("policy", None)
                low_level.pop("policy_max_beats", None)
                agent_raw["policy_only"] = False
                agent_raw["max_points_per_segment"] = 1
            configure_logging(
                level=str(agent_raw.get("log_level", "INFO")),
                log_dir=agent_raw.get("log_dir"),
            )
            model_raw = dict(raw.get("model") or {})
            spec = ModelSpec(
                provider=str(model_raw.get("provider", "OpenAI")),
                api_base=str(model_raw.get("api_base", "")),
                api_key=str(model_raw.get("api_key", "")),
                model_name=str(model_raw.get("model_name", "")),
                temperature=float(model_raw.get("temperature", 0.3)),
                max_tokens=int(model_raw.get("max_tokens", 2048)),
                verify_ssl=False,
            )
            agent_cfg = RobotAgentConfig.from_dict(agent_raw)
            agent_cfg.model_spec = spec
            agent_cfg.live_event_sink = self.push
            agent_cfg.enable_episode_trace = True
            adapter = str(raw.get("adapter") or "agx_excavator")
            builders = discover_adapter_builders()
            if adapter not in builders:
                raise ValueError(
                    f"unknown adapter {adapter!r}; available: {sorted(builders)}"
                )
            if engine == "ik":
                session = builders[adapter].from_dict(raw)
            else:
                session = builders[adapter].from_yaml(str(self.config_path))
            session.cancel_token = token
            try:
                session.api.cancel_token = token
            except Exception:  # noqa: BLE001 - optional cooperative cancel hook
                pass
            bind_sink(self.push)
            sink_bound = True
            self.push({"kind": "run_started", "query": query, "engine": engine})
            with session:
                self.driver = getattr(session.env, "driver", None)
                try:
                    result = run_robot_task(
                        session, query, agent_cfg, cancel_token=token
                    )
                except RunCancelled:
                    result = {"ok": False, "cancelled": True, "reason": "cancelled"}
                finally:
                    if token.is_set():
                        try:
                            token.wait_for_idle(timeout=10.0)
                        except Exception:  # noqa: BLE001
                            pass
            safe_result = json_safe(result) if isinstance(result, dict) else result
            ok = bool(safe_result.get("ok")) if isinstance(safe_result, dict) else False
            reason = None
            if isinstance(safe_result, dict):
                reason = safe_result.get("stopped_reason") or safe_result.get("reason")
            self.push(
                {
                    "kind": "task_finished",
                    "ok": ok,
                    "reason": reason,
                    "result": safe_result,
                }
            )
        except Exception as exc:  # noqa: BLE001
            tb = traceback.format_exc(limit=8)
            self.push(
                {"kind": "log", "level": "ERROR", "logger": "console", "message": tb}
            )
            self.push(
                {
                    "kind": "task_finished",
                    "ok": False,
                    "reason": f"{type(exc).__name__}: {exc}",
                    "result": None,
                }
            )
        finally:
            if sink_bound:
                clear_sink(self.push)
            self.driver = None
            for logger in loggers:
                logger.removeHandler(handler)
            self._running = False


# --------------------------------------------------------------------------- HTML renderers
_STATUS_LABEL = {
    "pending": "等待",
    "running": "进行中",
    "done": "完成",
    "failed": "失败",
    "warn": "自动兜底",
}
STAGE_META = {
    "intent": ("01", "意图解析", "理解自然语言任务与目标斗数"),
    "scene": ("02", "场景理解智能体", "读取地形语义摘要与区域"),
    "spatial": ("03", "空间决策智能体", "工具采样 / 校验 / 选择挖点与卸点"),
    "plan": ("04", "计划编译", "生成可执行动作序列"),
    "execute": ("05", "小脑原子执行", "ACT 8 相位完整周期"),
}
PHASE_LABELS = {
    "approach": "接近",
    "lower": "下放",
    "cut_and_curl": "挖掘卷斗",
    "lift": "提升",
    "loaded_swing": "满载回转",
    "approach_dump": "接近卸点",
    "dump_and_shake": "卸料摇斗",
    "retreat": "撤离",
}

_CSS = """
:root{--bg:#050912;--panel:rgba(12,20,36,.9);--panel2:rgba(6,12,24,.62);--line:rgba(148,163,184,.16);--line2:rgba(56,189,248,.22);--text:#eaf2ff;--muted:#8ea2bd;--cyan:#38bdf8;--green:#34d399;--amber:#fbbf24;--red:#fb7185;--purple:#a78bfa}
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:radial-gradient(1100px 520px at 8% -12%,rgba(56,189,248,.18),transparent 60%),radial-gradient(900px 480px at 95% -8%,rgba(34,197,94,.12),transparent 55%),radial-gradient(900px 620px at 55% 110%,rgba(99,102,241,.08),transparent 60%),var(--bg);color:var(--text);font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif;min-height:100vh}
.q-page,.nicegui-content{padding:0!important;max-width:none!important;background:transparent!important}
::-webkit-scrollbar{width:7px;height:7px}::-webkit-scrollbar-thumb{background:rgba(148,163,184,.24);border-radius:99px}::-webkit-scrollbar-track{background:transparent}
.shell{width:100%;max-width:1920px;margin:0 auto;padding:10px 14px 16px;display:flex;flex-direction:column;gap:10px}
.topbar{display:flex;align-items:center;justify-content:space-between;gap:16px;padding:8px 14px;border:1px solid var(--line);border-radius:15px;background:linear-gradient(120deg,rgba(13,22,40,.97),rgba(8,15,30,.86));box-shadow:0 14px 34px rgba(0,0,0,.28)}
.brand{display:flex;align-items:center;gap:11px}
.brand-mark{width:34px;height:34px;border-radius:11px;background:linear-gradient(135deg,#38bdf8,#22c55e);color:#04111f;font-weight:900;display:flex;align-items:center;justify-content:center;letter-spacing:-1px;box-shadow:0 0 22px rgba(56,189,248,.32)}
.brand-title{font-size:16px;font-weight:800;letter-spacing:.2px}
.brand-sub{font-size:11px;color:var(--muted);margin-top:2px;letter-spacing:.35px}
.badges{display:flex;align-items:center;gap:7px;flex-wrap:wrap;justify-content:flex-end}
.badge{display:inline-flex;align-items:center;gap:6px;padding:5px 10px;border-radius:999px;font-size:11.5px;border:1px solid var(--line);background:rgba(10,18,34,.72);color:#cbd5e1;white-space:nowrap}
.badge-dot{width:7px;height:7px;border-radius:50%;background:#64748b}
.badge.ok{border-color:rgba(52,211,153,.38);color:#a7f3d0;background:rgba(6,78,59,.22)}
.badge.ok .badge-dot{background:#34d399;box-shadow:0 0 8px #34d399}
.badge.warn{border-color:rgba(251,191,36,.38);color:#fde68a;background:rgba(120,53,15,.22)}
.badge.warn .badge-dot{background:#fbbf24;box-shadow:0 0 8px #fbbf24}
.badge.err{border-color:rgba(251,113,133,.4);color:#fecdd3;background:rgba(136,19,55,.24)}
.badge.err .badge-dot{background:#fb7185;box-shadow:0 0 8px #fb7185}
.badge.run .badge-dot{animation:pulse 1.1s infinite}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.35;transform:scale(.72)}}
.panel{background:linear-gradient(180deg,rgba(13,22,40,.9),rgba(8,15,29,.86));border:1px solid var(--line);border-radius:15px;padding:11px 12px;box-shadow:0 14px 34px rgba(0,0,0,.2);backdrop-filter:blur(8px)}
.panel-head{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:8px;min-height:20px}
.panel-title{font-size:14px;font-weight:800;letter-spacing:.3px;display:flex;align-items:center;gap:8px;white-space:nowrap}
.panel-title:before{content:"";width:3px;height:15px;border-radius:4px;background:linear-gradient(#38bdf8,#22c55e);display:inline-block;box-shadow:0 0 10px rgba(56,189,248,.35)}
.panel-sub{font-size:11px;color:var(--muted);text-align:right;line-height:1.35}
.command-panel{padding:9px 12px}
.task-input{width:100%}
.task-input .q-field__control{border-radius:11px!important;background:rgba(2,6,23,.66)!important;min-height:46px!important}
.task-input .q-field__native{color:#eaf2ff!important;font-size:13.5px!important}
.task-input .q-field__label{color:#8ea2bd!important;font-weight:300!important}
.actions{display:flex;align-items:center;gap:7px;flex-wrap:wrap;margin-top:6px}
.btn-primary{background:linear-gradient(135deg,#38bdf8,#22c55e)!important;color:#04111f!important;font-weight:800!important;border-radius:10px!important;box-shadow:0 6px 18px rgba(34,197,94,.24);padding:0 14px!important}
.btn-stop{background:rgba(251,113,133,.12)!important;color:#fda4af!important;border:1px solid rgba(251,113,133,.35)!important;border-radius:10px!important}
.btn-reset{background:rgba(251,191,36,.12)!important;color:#fde68a!important;border:1px solid rgba(251,191,36,.35)!important;border-radius:10px!important}
.btn-chip{background:rgba(56,189,248,.08)!important;color:#bae6fd!important;border:1px solid rgba(56,189,248,.22)!important;border-radius:999px!important;font-size:11px!important;padding:2px 10px!important;min-height:26px!important}
.result-pill{font-size:11.5px;color:#cbd5e1;margin-left:4px;padding:4px 9px;border-radius:8px;background:rgba(2,6,23,.4);border:1px solid rgba(148,163,184,.1)}
.engine-label{font-size:11px;color:var(--muted);margin-left:auto}
.engine-toggle{background:rgba(2,6,23,.5)!important;border:1px solid rgba(148,163,184,.16);border-radius:10px;padding:2px 4px}
.engine-toggle .q-btn{font-size:11px!important;min-height:26px!important;padding:0 9px!important}
.main-grid{display:grid;grid-template-columns:minmax(325px,.9fr) minmax(0,1.52fr) minmax(385px,1.04fr);gap:11px;align-items:start}
.col{display:flex;flex-direction:column;gap:13px;min-width:0}
.brain-scroll{max-height:calc(100vh - 226px);min-height:400px;overflow:auto;padding-right:5px}
.exec-col .exec-panel{flex:0 0 auto}
.event-panel{flex:1 1 auto}
.stages{display:flex;flex-direction:column;gap:7px}
.stage-row{display:flex;gap:9px;align-items:flex-start;padding:8px 9px;border:1px solid rgba(148,163,184,.12);border-radius:10px;background:rgba(2,6,23,.32)}
.stage-row.running{border-color:rgba(251,191,36,.4);background:rgba(120,53,15,.16)}
.stage-row.done{border-color:rgba(52,211,153,.24)}
.stage-row.failed{border-color:rgba(251,113,133,.34);background:rgba(136,19,55,.11)}
.stage-row.warn{border-color:rgba(251,191,36,.32);background:rgba(120,53,15,.12)}
.stage-dot{width:23px;height:23px;border-radius:50%;background:rgba(148,163,184,.12);color:#94a3b8;font-size:10px;font-weight:800;display:flex;align-items:center;justify-content:center;flex:0 0 auto;margin-top:1px}
.stage-row.running .stage-dot{background:rgba(251,191,36,.2);color:#fcd34d;animation:pulse 1.2s infinite}
.stage-row.done .stage-dot{background:rgba(52,211,153,.2);color:#6ee7b7}
.stage-row.failed .stage-dot{background:rgba(251,113,133,.2);color:#fda4af}
.stage-row.warn .stage-dot{background:rgba(251,191,36,.2);color:#fcd34d}
.stage-body{min-width:0;flex:1}
.stage-title{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:12px;font-weight:700}
.stage-status{font-size:10px;letter-spacing:.3px;color:var(--muted);white-space:nowrap}
.stage-row.done .stage-status{color:#6ee7b7}.stage-row.running .stage-status{color:#fcd34d}.stage-row.failed .stage-status{color:#fda4af}.stage-row.warn .stage-status{color:#fcd34d}
.stage-detail{font-size:11px;color:#b6c4d8;margin-top:3px;line-height:1.48;word-break:break-word}
.muted{color:#64748b}
.agent-block{margin-top:10px;padding-top:9px;border-top:1px dashed rgba(148,163,184,.16)}
.agent-head{font-size:11px;color:#7dd3fc;font-weight:700;margin-bottom:5px;letter-spacing:.3px}
.agent-item{padding:6px 8px;margin-top:5px;border-left:2px solid rgba(56,189,248,.35);background:rgba(2,6,23,.36);border-radius:0 8px 8px 0;font-size:11px;line-height:1.48;word-break:break-word}
.agent-item.fail{border-left-color:#fb7185;color:#fecdd3}
.agent-round{color:#7dd3fc;font-weight:700;margin-right:5px}
.agent-thought{color:#dbe7f5}
.agent-tool{color:#38bdf8}
.agent-empty{font-size:11px;color:#64748b;padding:4px 0}
.phase-bar{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:5px;margin:4px 0 8px}
.phase-seg{border-radius:8px;padding:7px 3px;text-align:center;font-size:10px;line-height:1.25;border:1px solid transparent;min-width:0;transition:all .18s}
.phase-seg .p-name{font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.phase-seg .p-beats{opacity:.72;font-size:9px;margin-top:2px}
.phase-seg.done{background:rgba(22,163,74,.18);border-color:rgba(52,211,153,.3);color:#bbf7d0}
.phase-seg.active{background:linear-gradient(135deg,#fbbf24,#f59e0b);color:#111827;box-shadow:0 0 14px rgba(245,158,11,.32);transform:translateY(-1px)}
.phase-seg.todo{background:rgba(30,41,59,.55);color:#94a3b8}
.phase-seg.fail{background:rgba(190,18,60,.25);border-color:rgba(251,113,133,.4);color:#fecdd3}
.ik-steps{display:flex;flex-wrap:wrap;gap:5px;margin:4px 0 8px}
.ik-step{border-radius:8px;padding:6px 8px;font-size:10.5px;border:1px solid transparent;background:rgba(30,41,59,.55);color:#94a3b8;line-height:1.22}
.ik-step.active{background:linear-gradient(135deg,#fbbf24,#f59e0b);color:#111827;font-weight:700;box-shadow:0 0 10px rgba(245,158,11,.28)}
.ik-step.done{background:rgba(22,163,74,.18);border-color:rgba(52,211,153,.3);color:#bbf7d0}
.ik-step.fail{background:rgba(190,18,60,.25);border-color:rgba(251,113,133,.4);color:#fecdd3}
.progress-track{height:6px;background:rgba(148,163,184,.15);border-radius:999px;overflow:hidden;margin:5px 0 9px}
.progress-fill{height:100%;background:linear-gradient(90deg,#38bdf8,#22c55e);border-radius:999px;transition:width .15s linear}
.metrics-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:7px}
.metric{background:rgba(2,6,23,.5);border:1px solid rgba(148,163,184,.12);border-radius:9px;padding:7px 8px;min-width:0}
.metric-label{font-size:9.5px;color:var(--muted);letter-spacing:.2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.metric-value{font-size:13px;font-weight:700;color:#f1f5f9;margin-top:3px;word-break:break-word}
.metric.highlight .metric-value{color:#7dd3fc}
.tag-ok{color:#6ee7b7}.tag-bad{color:#fda4af}.tag-idle{color:#94a3b8}
.points-row{font-size:11px;color:#94a3b8;margin-top:8px;line-height:1.55}
.result-box{margin-top:9px;padding:9px 11px;border-radius:10px;border:1px solid;background:rgba(2,6,23,.5);font-size:11.5px;line-height:1.5}
.result-box.ok{border-color:rgba(52,211,153,.4);color:#bbf7d0}.result-box.fail{border-color:rgba(251,113,133,.4);color:#fecdd3}
.screen{position:relative;width:100%;aspect-ratio:16/9;background:radial-gradient(circle at 50% 45%,#13233f,#070d1a 72%);border:1px solid rgba(148,163,184,.18);border-radius:12px;overflow:hidden;box-shadow:inset 0 0 0 1px rgba(255,255,255,.02)}
.screen:fullscreen{width:100vw;height:100vh;aspect-ratio:auto;border-radius:0;border:0;background:#040811}
.screen img,.screen canvas{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;display:block;z-index:1}
.screen:fullscreen canvas{object-fit:contain}
.screen-empty{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:8px;text-align:center;color:#8ca0ba;padding:20px;font-size:12px;z-index:2}
.screen-empty .spinner{width:26px;height:26px;border:2px solid rgba(148,163,184,.22);border-top-color:#38bdf8;border-radius:50%;animation:spin 1s linear infinite}
.screen-empty .hint{font-size:11px;color:#64748b;line-height:1.5}
@keyframes spin{to{transform:rotate(360deg)}}
.view-toolbar{position:absolute;top:9px;right:9px;z-index:4;display:flex;align-items:center;gap:5px;padding:4px;border-radius:10px;background:rgba(2,6,23,.72);border:1px solid rgba(148,163,184,.2);backdrop-filter:blur(8px)}
.view-toolbar .q-btn{font-size:10.5px!important;min-height:24px!important;padding:0 9px!important;border-radius:7px!important;color:#cbd5e1!important;background:transparent!important}
.view-toolbar .q-btn-toggle{border-radius:8px;overflow:hidden;background:transparent!important}
.view-toolbar .q-btn-group{box-shadow:none!important}
.view-toolbar .q-btn-toggle .q-btn.bg-primary,.view-toolbar .q-btn.view-active{background:linear-gradient(135deg,#38bdf8,#22c55e)!important;color:#04111f!important;font-weight:800!important}
.view-toolbar .q-btn.view-btn{background:rgba(15,23,42,.72)!important;color:#cbd5e1!important;border:1px solid rgba(148,163,184,.22)!important}
.view-toolbar .q-btn.view-btn:hover{background:rgba(30,41,59,.9)!important}
.screen-tag{position:absolute;left:10px;bottom:9px;z-index:4;display:flex;align-items:center;gap:5px;font-size:10px;color:#cbd5e1;background:rgba(2,6,23,.66);border:1px solid rgba(148,163,184,.18);border-radius:999px;padding:3px 8px;backdrop-filter:blur(6px);letter-spacing:.4px}
.live-dot{display:inline-block;width:6px;height:6px;border-radius:50%;background:#34d399;box-shadow:0 0 7px #34d399;animation:pulse 1.4s infinite}
.cam-row{display:grid;grid-template-columns:minmax(0,16fr) minmax(0,9fr);gap:9px;margin:9px auto 0;max-width:520px;align-items:start}
.cam-box{background:rgba(2,6,23,.52);border:1px solid rgba(148,163,184,.14);border-radius:10px;padding:7px;min-width:0}
.cam-label{font-size:10.5px;color:#9fb2ca;margin-bottom:6px;display:flex;justify-content:space-between;align-items:center;gap:6px}
.cam-name{font-weight:600;color:#dbe7f5}
.cam-name em{font-style:normal;color:#5f7692;font-size:9.5px;margin-left:4px}
.cam-meta{display:inline-flex;align-items:center;gap:5px;font-size:9.5px;color:#7d93ad;font-variant-numeric:tabular-nums}
.cam-frame{position:relative;width:100%;aspect-ratio:16/9;border-radius:7px;background:radial-gradient(circle at 50% 50%,#0d1b33,#050b16 78%);border:1px solid rgba(148,163,184,.12);overflow:hidden}
.cam-frame.bev{aspect-ratio:1/1}
.cam-frame img,.cam-frame canvas{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;display:block;z-index:2;background:transparent}
.cam-empty{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:10px;color:#475569;z-index:1}
.sim-strip{display:flex;flex-wrap:wrap;gap:6px;margin-top:9px}
.sim-chip{font-size:10.5px;color:#cbd5e1;background:rgba(2,6,23,.48);border:1px solid rgba(148,163,184,.12);border-radius:7px;padding:4px 8px}
.log-box{height:clamp(170px,25vh,300px);overflow:auto;font-size:11px;line-height:1.58;padding-right:5px}
.log-line{color:#dbe7f5;white-space:pre-wrap;padding:1.5px 0;border-bottom:1px solid rgba(148,163,184,.05)}
.log-line.err{color:#fda4af}.log-line.warn{color:#fcd34d}.log-line.info{color:#7dd3fc}.log-line.ok{color:#6ee7b7}
.log-empty{color:#64748b;font-size:11px}
@media(max-width:1430px){.main-grid{grid-template-columns:minmax(300px,.86fr) minmax(0,1.5fr)}.exec-col{grid-column:1/-1;display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);align-items:start}.brain-scroll{max-height:none}}
@media(max-width:1080px){.main-grid{grid-template-columns:1fr}.exec-col{grid-template-columns:1fr}.metrics-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.brain-scroll{min-height:0}}
"""


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return _esc(value)


def _fmt_point(point: Any) -> str:
    if isinstance(point, (list, tuple)) and len(point) >= 3:
        parts = []
        for value in point[:3]:
            try:
                parts.append(f"{float(value):.2f}")
            except (TypeError, ValueError):
                parts.append(str(value))
        return "(" + ", ".join(parts) + ")"
    return _esc(point) if point is not None else "—"


def _stages_html(state: Any) -> str:
    rows: list[str] = []
    for key in ("intent", "scene", "spatial", "plan", "execute"):
        stage = state.stages[key]
        status = stage["status"]
        num, title, hint = STAGE_META[key]
        engine = str(getattr(state, "engine", "act") or "act").lower()
        if key == "execute":
            if engine == "ik":
                title = "小脑执行（IK）"
                hint = "几何逆解 · 挖/卸分阶段执行"
            else:
                title = "小脑执行（ACT）"
                hint = "ACT 8 相位完整周期"
        details = "".join(
            f"<div class='stage-detail'>{_esc(item)}</div>"
            for item in stage["detail"][-2:]
        )
        if not details:
            details = f"<div class='stage-detail muted'>{_esc(hint)}</div>"
        status_text = _STATUS_LABEL.get(status, status)
        started_at = stage.get("started_at")
        ended_at = stage.get("ended_at")
        elapsed = None
        if started_at is not None:
            elapsed = max(0.0, (ended_at or time.time()) - float(started_at))
        if elapsed is not None and status in ("running", "done", "failed", "warn"):
            status_text += f" · {elapsed:.0f}s"
        rows.append(
            f"<div class='stage-row {_esc(status)}'>"
            f"<div class='stage-dot'>{_esc(num)}</div>"
            f"<div class='stage-body'>"
            f"<div class='stage-title'><span>{_esc(title)}</span>"
            f"<span class='stage-status'>{_esc(status_text)}</span></div>"
            f"{details}</div></div>"
        )
    return "<div class='stages'>" + "".join(rows) + "</div>"


def _agent_round_html(rec: dict[str, Any]) -> str:
    if rec.get("event") == "bad_json":
        return (
            "<div class='agent-item fail'>"
            f"<span class='agent-round'>第{_esc(rec.get('round'))}轮</span>"
            f"模型输出非 JSON：{_esc(rec.get('thought', ''))}</div>"
        )
    if "problems" in rec:
        return (
            "<div class='agent-item fail'>"
            f"<span class='agent-round'>第{_esc(rec.get('round'))}轮</span>"
            f"校验被拒：{_esc(json.dumps(rec.get('problems'), ensure_ascii=False)[:260])}</div>"
        )
    if rec.get("tool") and "thought" not in rec:
        color = "tag-ok" if rec.get("ok") else "tag-bad"
        reasons = rec.get("reasons") or rec.get("error") or ""
        return (
            "<div class='agent-item'>"
            f"<span class='agent-round'>工具</span>"
            f"<span class='agent-tool'>{_esc(rec.get('tool'))}</span> "
            f"<span class='{color}'>ok={_esc(rec.get('ok'))}</span> "
            f"{_esc(reasons)[:220]}</div>"
        )
    thought = rec.get("thought") or rec.get("summary") or rec.get("attribution") or ""
    action = ""
    if rec.get("tool"):
        action = (
            f"<span class='agent-tool'>tool={_esc(rec.get('tool'))} "
            f"{_esc(rec.get('args') or '')}</span> "
        )
    elif rec.get("finish"):
        action = "<span class='tag-ok'>finish</span> "
    plan = rec.get("plan")
    if isinstance(plan, dict):
        action += (
            f"<div class='agent-thought'>挖点 {_esc(plan.get('dig_points'))}</div>"
            f"<div class='agent-thought'>卸点 {_esc(plan.get('dump_points'))}</div>"
        )
    return (
        "<div class='agent-item'>"
        f"<span class='agent-round'>第{_esc(rec.get('round'))}轮</span>{action}"
        f"<span class='agent-thought'>{_esc(thought)[:360]}</span></div>"
    )


def _agents_html(state: Any) -> str:
    parts: list[str] = []
    spatial = state.agents.get("spatial") or {}
    if spatial.get("rounds") or spatial.get("outcome"):
        parts.append(
            "<div class='agent-block'><div class='agent-head'>空间决策智能体 · 交互轨迹</div>"
        )
        for rec in spatial.get("rounds", [])[-7:]:
            parts.append(_agent_round_html(rec))
        if state.spatial_plan:
            parts.append(
                "<div class='agent-item'>"
                "<span class='agent-round'>最终方案</span>"
                f"<div class='agent-thought'>挖点 {_esc(state.spatial_plan.get('dig_points'))}</div>"
                f"<div class='agent-thought'>卸点 {_esc(state.spatial_plan.get('dump_points'))}</div>"
                "</div>"
            )
        parts.append("</div>")
    scene = state.agents.get("scene") or {}
    if scene.get("rounds"):
        parts.append(
            "<div class='agent-block'><div class='agent-head'>场景理解智能体</div>"
        )
        for rec in scene.get("rounds", [])[-2:]:
            parts.append(
                f"<div class='agent-item'><span class='agent-thought'>"
                f"{_esc(rec.get('summary') or rec.get('thought') or '')[:260]}</span></div>"
            )
        parts.append("</div>")
    sup = state.agents.get("supervisor") or {}
    if sup.get("rounds"):
        parts.append(
            "<div class='agent-block'><div class='agent-head'>监督 / 诊断智能体</div>"
        )
        for rec in sup.get("rounds", [])[-2:]:
            parts.append(
                f"<div class='agent-item'><span class='agent-thought'>"
                f"{_esc(rec.get('attribution') or rec.get('thought') or '')[:260]}</span></div>"
            )
        parts.append("</div>")
    if not parts:
        return (
            "<div class='agent-block'><div class='agent-empty'>"
            "尚无智能体交互轨迹，开始任务后实时显示。</div></div>"
        )
    return "".join(parts)


def _phase_bar_html(cb: dict[str, Any]) -> str:
    engine = str(cb.get("engine") or "act").lower()
    steps = list(cb.get("phase_steps") or [])
    names = list(cb.get("phase_names") or [])
    if engine == "ik":
        if not names:
            return "<div class='agent-empty'>等待 IK 小脑执行…</div>"
        active = bool(cb.get("active"))
        current = cb.get("phase")
        phases = list(cb.get("ik_phases") or [])
        result = cb.get("result")
        result_ok = result.get("ok") if isinstance(result, dict) else None
        parts: list[str] = []
        for index, name in enumerate(names):
            status = "todo"
            if index < len(phases):
                status = str(phases[index].get("status") or "todo")
            if active and index == current:
                cls = "active"
            elif status == "done":
                cls = "done"
            elif status == "failed":
                cls = "fail"
            elif not active and result_ok is False and index == current:
                cls = "fail"
            elif not active and result_ok is True:
                cls = "done"
            else:
                cls = "todo"
            parts.append(f"<div class='ik-step {cls}'><span>{_esc(name)}</span></div>")
        total = max(1, len(names))
        done = sum(1 for phase in phases if phase.get("status") in ("done", "failed"))
        if active and current is not None:
            done = max(done, min(total, int(current) + 1))
        pct = min(100, int(round(100 * done / total)))
        return (
            "<div class='ik-steps'>"
            + "".join(parts)
            + "</div><div class='progress-track'><div class='progress-fill' "
            + f"style='width:{pct}%'></div></div>"
        )
    if not steps:
        return "<div class='agent-empty'>等待小脑原子周期开始（8 相位 · 337 拍）</div>"
    active = bool(cb.get("active"))
    current = cb.get("phase")
    result = cb.get("result")
    result_ok = result.get("ok") if isinstance(result, dict) else None
    segments: list[str] = []
    for index, count in enumerate(steps):
        raw_name = names[index] if index < len(names) else f"phase {index}"
        label = PHASE_LABELS.get(str(raw_name), str(raw_name))
        if active and index == current:
            cls = "active"
        elif current is not None and index < int(current):
            cls = "done"
        elif not active and result_ok and index <= int(current or 7):
            cls = "done"
        elif not active and result_ok is False and index == current:
            cls = "fail"
        else:
            cls = "todo"
        segments.append(
            f"<div class='phase-seg {cls}' title='{_esc(raw_name)} · {count} 拍'>"
            f"<div class='p-name'>{_esc(label)}</div>"
            f"<div class='p-beats'>{_esc(count)} 拍</div></div>"
        )
    total = max(1, int(cb.get("cycle_beats") or sum(steps)))
    beat = max(0, int(cb.get("beat") or 0))
    pct = min(100, int(round(100 * beat / total)))
    progress = (
        "<div class='progress-track'><div class='progress-fill' "
        f"style='width:{pct}%'></div></div>"
    )
    return "<div class='phase-bar'>" + "".join(segments) + "</div>" + progress


def _bool_tag(value: Any, yes: str = "是", no: str = "否") -> str:
    if value is True:
        return f"<span class='tag-ok'>{_esc(yes)}</span>"
    if value is False:
        return f"<span class='tag-bad'>{_esc(no)}</span>"
    return "<span class='tag-idle'>—</span>"


def _cerebellum_metrics_html(cb: dict[str, Any]) -> str:
    if str(cb.get("engine") or "act").lower() == "ik":
        return _ik_metrics_html(cb)
    if not cb.get("phase_steps") and not cb.get("active"):
        return "<div class='agent-empty'>等待小脑执行反馈…</div>"

    def metric(label: str, value: str, *, highlight: bool = False) -> str:
        cls = "metric highlight" if highlight else "metric"
        return (
            f"<div class='{cls}'><div class='metric-label'>{_esc(label)}</div>"
            f"<div class='metric-value'>{value}</div></div>"
        )

    joints = cb.get("joints") or {}
    bucket_angle = cb.get("bucket_rad")
    bucket_peak = cb.get("bucket_peak_rad")
    phase_name = PHASE_LABELS.get(
        str(cb.get("phase_name") or ""), cb.get("phase_name") or "—"
    )
    phase_value = f"{_esc(phase_name)} {_esc(cb.get('phase_beat') or 0)}/{_esc(cb.get('phase_total') or 0)}"
    metrics = [
        metric(
            "当前拍 / 总拍",
            f"<span class='tag-ok'>{_esc(cb.get('beat') or 0)}</span> / "
            f"{_esc(cb.get('cycle_beats') or '—')}",
            highlight=True,
        ),
        metric("阶段 / 阶段内拍", phase_value),
        metric("装载状态", _bool_tag(cb.get("loaded"), "有载料", "空斗")),
        metric("已装载过", _bool_tag(cb.get("loaded_once"), "是", "否")),
        metric(
            "斗角 / 峰值 rad",
            f"{_fmt(bucket_angle)} / {_fmt(bucket_peak)}",
        ),
        metric("载荷 raw kg", _fmt(cb.get("payload_kg"), 1), highlight=True),
        metric("卸点到达", _bool_tag(cb.get("dump_ready"), "已到达", "未到达")),
        metric("斗唇距卸点 m", _fmt(cb.get("lip_dist"), 2)),
        metric("视觉输入", _bool_tag(cb.get("vision_used"), "双相机", "未使用")),
        metric("仿真时间 s", _fmt(cb.get("sim_time"), 1)),
    ]
    points = (
        "<div class='points-row'>"
        f"<b>挖点</b> {_fmt_point(cb.get('dig_point'))}　"
        f"<b>卸点</b> {_fmt_point(cb.get('dump_point'))}　"
        f"<b>关节</b> "
        f"{_esc(' / '.join(f'{k} {_fmt(v)}' for k, v in joints.items() if k in ('swing', 'boom', 'arm', 'bucket')) or '—')}"
        "</div>"
    )
    result_html = ""
    result = cb.get("result")
    if isinstance(result, dict) and not cb.get("active"):
        ok = result.get("ok")
        cls = "ok" if ok else "fail"
        fb = cb.get("feedback") if isinstance(cb.get("feedback"), dict) else result
        if ok and fb.get("unloaded"):
            title = "周期成功 · 已真实卸载"
        elif ok:
            title = "周期完成 · 卸料动作确认（传感器残料）"
        else:
            title = "周期失败"
        reason = result.get("reason") or result.get("error") or "—"
        result_html = (
            f"<div class='result-box {cls}'>"
            f"<b>{_esc(title)}</b>　{_esc(reason)}"
            f"<div style='margin-top:4px;color:#cbd5e1'>"
            f"beats={_esc(fb.get('beats'))}　loaded={_esc(fb.get('loaded'))}　"
            f"unloaded={_esc(fb.get('unloaded'))}　"
            f"payload={_fmt(fb.get('payload_before_kg'), 1)}→{_fmt(fb.get('payload_after_kg'), 1)} kg　"
            f"bucket_peak={_fmt(fb.get('bucket_peak_rad'), 2)} rad　"
            f"lip_dist={_fmt(fb.get('last_lip_dist_m'), 2)} m"
            "</div></div>"
        )
    return (
        "<div class='metrics-grid'>"
        + "".join(metrics)
        + "</div>"
        + points
        + result_html
    )


def _ik_metrics_html(cb: dict[str, Any]) -> str:
    names = list(cb.get("phase_names") or [])
    active = bool(cb.get("active"))
    current = cb.get("phase")
    phase_name = cb.get("phase_name") or (
        names[current] if current is not None and current < len(names) else "—"
    )
    if not names and not active and not cb.get("result"):
        return "<div class='agent-empty'>等待小脑 IK 执行…</div>"

    def metric(label: str, value: str, *, highlight: bool = False) -> str:
        cls = "metric highlight" if highlight else "metric"
        return (
            f"<div class='{cls}'><div class='metric-label'>{_esc(label)}</div>"
            f"<div class='metric-value'>{value}</div></div>"
        )

    step_txt = (
        f"{int(current) + 1}/{len(names)}" if names and current is not None else "—"
    )
    joints_txt = " / ".join(
        f"{k} {_fmt(v)}"
        for k, v in (cb.get("joints") or {}).items()
        if k in ("swing", "boom", "arm", "bucket")
    )
    metrics = [
        metric("引擎", "<span class='tag-ok'>IK 几何</span>", highlight=True),
        metric("当前步骤 / 总步骤", _esc(step_txt), highlight=True),
        metric("当前阶段", _esc(phase_name)),
        metric("关节", _esc(joints_txt or "—")),
        metric("斗角 rad", _fmt(cb.get("bucket_rad"))),
        metric("装载状态", _bool_tag(cb.get("loaded"), "有载料", "空斗")),
        metric("载荷 raw kg", _fmt(cb.get("payload_kg"), 1)),
        metric("视觉输入", _bool_tag(cb.get("vision_used"), "有", "无")),
    ]
    points = (
        "<div class='points-row'>"
        f"<b>挖点</b> {_fmt_point(cb.get('dig_point'))}　"
        f"<b>卸点</b> {_fmt_point(cb.get('dump_point'))}"
        "</div>"
    )
    result_html = ""
    result = cb.get("result")
    if isinstance(result, dict) and not active:
        ok = result.get("ok", cb.get("error") is None)
        cls = "ok" if ok else "fail"
        title = "IK 执行成功" if ok else "IK 执行失败"
        reason = result.get("error") or cb.get("reason") or cb.get("error") or "—"
        bits = []
        for key in ("cycle_s", "tip_error_m", "loaded", "volume_m3"):
            if result.get(key) is not None:
                bits.append(f"{key}={_fmt(result.get(key), 3)}")
        details = (
            "<div style='margin-top:4px;color:#cbd5e1'>" + "　".join(bits) + "</div>"
            if bits
            else ""
        )
        result_html = f"<div class='result-box {cls}'><b>{_esc(title)}</b>　{_esc(reason)}{details}</div>"
    return (
        "<div class='metrics-grid'>"
        + "".join(metrics)
        + "</div>"
        + points
        + result_html
    )


def _badges_html(state: Any) -> str:
    status = str(state.status or "idle")
    status_map = {
        "idle": ("", "待命"),
        "starting": ("warn run", "启动中"),
        "running": ("warn run", "运行中"),
        "stopping": ("warn run", "停止中"),
        "done": ("ok", "已完成"),
        "failed": ("err", "失败"),
    }
    status_cls, status_text = status_map.get(status, ("", status))
    connected = bool(state.sim.get("connected"))
    bridge_cls = "ok" if connected else "err"
    bridge_text = "仿真桥已连接" if connected else "仿真桥未连接"
    badges = [
        f"<span class='badge {status_cls}'><span class='badge-dot'></span>状态：{_esc(status_text)}</span>",
        f"<span class='badge {bridge_cls}'><span class='badge-dot'></span>{_esc(bridge_text)}</span>",
    ]
    cb = state.cerebellum or {}
    engine = str(getattr(state, "engine", cb.get("engine") or "act") or "act").upper()
    badges.append(
        f"<span class='badge'><span class='badge-dot'></span>小脑引擎：{_esc(engine)}</span>"
    )
    if (
        cb.get("active")
        or cb.get("phase_steps")
        or (str(cb.get("engine") or "act").lower() == "ik" and cb.get("phase_names"))
    ):
        if str(cb.get("engine") or "act").lower() == "ik":
            names = list(cb.get("phase_names") or [])
            current = cb.get("phase")
            phase = cb.get("phase_name") or (
                names[current] if current is not None and current < len(names) else "—"
            )
            progress = (
                f"{int(current) + 1}/{len(names)}"
                if names and current is not None
                else "—"
            )
            badge_cls = "warn run" if cb.get("active") else ""
            badges.append(
                f"<span class='badge {badge_cls}'><span class='badge-dot'></span>"
                f"小脑 IK · {_esc(phase)} · {_esc(progress)}</span>"
            )
        else:
            phase = PHASE_LABELS.get(
                str(cb.get("phase_name") or ""), cb.get("phase_name") or "—"
            )
            beat = cb.get("beat") or 0
            total = cb.get("cycle_beats") or "—"
            badge_cls = "warn run" if cb.get("active") else ""
            badges.append(
                f"<span class='badge {badge_cls}'><span class='badge-dot'></span>"
                f"小脑 ACT · {_esc(phase)} · {_esc(beat)}/{_esc(total)} 拍</span>"
            )
    if state.rolling.get("segment"):
        badges.append(
            f"<span class='badge'><span class='badge-dot'></span>滚动段 "
            f"{_esc(state.rolling.get('segment'))}/{_esc(state.rolling.get('max_segments') or '—')} · "
            f"累计 {_esc(state.rolling.get('total_digs', 0))} 斗</span>"
        )
    return "<div class='badges'>" + "".join(badges) + "</div>"


def _sim_placeholder_html(state: Any) -> str:
    connected = bool(state.sim.get("connected"))
    error = state.sim.get("error")
    if connected:
        title = "仿真桥已连接，正在获取同步画面…"
        hint = "AGX provider_v2_vision · 127.0.0.1:9700"
        return (
            "<div class='screen-empty'><div class='spinner'></div>"
            f"<div>{_esc(title)}</div><div class='hint'>{_esc(hint)}</div></div>"
        )
    return (
        "<div class='screen-empty'><div class='spinner'></div>"
        "<div>正在等待仿真环境连接…</div>"
        f"<div class='hint'>127.0.0.1:9700 未连接{(': ' + _esc(error)) if error else ''}<br>"
        "请确认已运行 start_agx_demo.bat，或查看仿真桥最小化窗口</div></div>"
    )


def _sim_chips_html(state: Any) -> str:
    cb = state.cerebellum or {}
    chips: list[str] = []
    if cb.get("phase_steps"):
        phase = PHASE_LABELS.get(
            str(cb.get("phase_name") or ""), cb.get("phase_name") or "—"
        )
        chips.append(
            f"phase {_esc(phase)} · {_esc(cb.get('beat') or 0)}/{_esc(cb.get('cycle_beats') or '—')}"
        )
        chips.append(f"payload {_fmt(cb.get('payload_kg'), 1)} kg")
        chips.append(f"loaded {_esc(cb.get('loaded'))}")
        if cb.get("sim_time") is not None:
            chips.append(f"sim {_fmt(cb.get('sim_time'), 1)} s")
    sim = state.sim or {}
    if not chips:
        if sim.get("connected"):
            chips.append("仿真桥在线")
            if sim.get("loaded") is False:
                chips.append("空斗")
            elif sim.get("payload_kg") is not None:
                chips.append(f"payload {_fmt(sim.get('payload_kg'), 1)} kg")
            if sim.get("loaded") is not None:
                chips.append(f"loaded {_esc(sim.get('loaded'))}")
        else:
            chips.append("等待连接 9700")
    joints = cb.get("joints") or sim.get("joints") or {}
    bucket = joints.get("bucket") if isinstance(joints, dict) else None
    if bucket is not None:
        chips.append(f"bucket {_fmt(bucket)} rad")
    return (
        "<div class='sim-strip'>"
        + "".join(f"<span class='sim-chip'>{chip}</span>" for chip in chips)
        + "</div>"
    )


def _feedback_html(state: Any) -> str:
    lines = list(state.feedback)[-180:]
    if not lines:
        return "<div class='log-empty'>尚无事件，开始任务后实时显示。</div>"
    out: list[str] = []
    for line in lines:
        cls = ""
        if any(tag in line for tag in ("[ERROR]", "[CRITICAL]", "失败", "拒绝")):
            cls = "err"
        elif "[WARNING]" in line:
            cls = "warn"
        elif line.startswith("[小脑]") or "空间智能体" in line or "场景智能体" in line:
            cls = "info"
        elif line.startswith("[开始]") or line.startswith("[任务结束]"):
            cls = "ok"
        out.append(f"<div class='log-line {cls}'>{_esc(line)}</div>")
    return "".join(out)


def _decode_view_bytes(view: Any) -> bytes | None:
    if not isinstance(view, dict):
        return None
    if view.get("format") == "jpeg" and view.get("data"):
        try:
            return base64.b64decode(str(view["data"]))
        except Exception:  # noqa: BLE001
            return None
    return None


def _frame_jpeg_bytes(value: Any) -> bytes | None:
    try:
        if isinstance(value, dict):
            if value.get("format") == "jpeg" and value.get("data"):
                return base64.b64decode(str(value["data"]))
            if value.get("data") and value.get("shape"):
                import numpy as np

                raw = base64.b64decode(value["data"])
                value = np.frombuffer(raw, dtype=np.uint8).reshape(
                    tuple(value["shape"])
                )
            else:
                return None
        if value is None:
            return None
        import numpy as np
        from PIL import Image

        arr = np.asarray(value)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.shape[-1] > 3:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        im = Image.fromarray(np.ascontiguousarray(arr))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=84)
        return buf.getvalue()
    except Exception:  # noqa: BLE001
        return None


def _frame_data_uri(value: Any) -> str | None:
    try:
        if isinstance(value, dict):
            if value.get("format") == "jpeg" and value.get("data"):
                return "data:image/jpeg;base64," + str(value["data"])
            if value.get("data") and value.get("shape"):
                import numpy as np

                raw = base64.b64decode(value["data"])
                arr = np.frombuffer(raw, dtype=np.uint8).reshape(tuple(value["shape"]))
                value = arr
            else:
                return None
        if value is None:
            return None
        import numpy as np
        from PIL import Image

        arr = np.asarray(value)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.shape[-1] > 3:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        im = Image.fromarray(np.ascontiguousarray(arr))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=84)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(
            "ascii"
        )
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- idle / live bridge preview
def _tcp_open(host: str, port: int, timeout: float = 0.4) -> bool:
    sock = socket.socket()
    sock.settimeout(timeout)
    try:
        return sock.connect_ex((host, int(port))) == 0
    finally:
        sock.close()


def _bridge_ask_commands(
    commands: list[str],
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Run one short-lived bridge connection; return responses or an error."""
    import socket

    host = os.environ.get("JIUWEN_BRIDGE_HOST", "127.0.0.1")
    port = int(os.environ.get("JIUWEN_BRIDGE_PORT", "9700"))
    responses: dict[str, dict[str, Any]] = {}
    try:
        with socket.create_connection((host, port), timeout=1.5) as sock:
            sock.settimeout(3.0)
            f = sock.makefile("rwb")
            for cmd in commands:
                f.write((json.dumps({"v": 1, "cmd": cmd}) + "\n").encode("utf-8"))
                f.flush()
                line = f.readline()
                if not line:
                    raise ConnectionError("bridge closed connection")
                resp = json.loads(line.decode("utf-8"))
                if not resp.get("ok"):
                    raise RuntimeError(str(resp.get("error") or f"{cmd} failed"))
                responses[cmd] = resp
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass
        return responses, None
    except Exception as exc:  # noqa: BLE001
        return responses, f"{type(exc).__name__}: {exc}"


def _bridge_view_once() -> dict[str, Any]:
    responses, error = _bridge_ask_commands(["view_frame"])
    if error is not None:
        return {"connected": False, "error": error}
    view = responses.get("view_frame") or {}
    return {
        "connected": True,
        "view": view.get("view") if view.get("available") else None,
    }


def _bridge_aux_once() -> dict[str, Any]:
    responses, error = _bridge_ask_commands(
        ["display_images", "policy_images", "material", "joints"]
    )
    out: dict[str, Any] = {"connected": error is None}
    if error is not None:
        out["error"] = error
    display = responses.get("display_images") or {}
    if display.get("available") and display.get("images"):
        out["images"] = display["images"]
    else:
        images = responses.get("policy_images") or {}
        if images.get("available") and images.get("images"):
            out["images"] = images["images"]
    material = responses.get("material") or {}
    if material:
        out["material"] = {
            "kg": material.get("kg"),
            "loaded": material.get("loaded"),
        }
    joints = responses.get("joints") or {}
    if isinstance(joints.get("joints"), dict):
        out["joints"] = joints["joints"]
    return out


def _bridge_preview() -> dict[str, Any]:
    """One full idle preview snapshot (view + optional cameras/telemetry)."""
    view = _bridge_view_once()
    if not view.get("connected"):
        return {
            "kind": "preview",
            "connected": False,
            "error": view.get("error") or "bridge unavailable",
        }
    aux = _bridge_aux_once()
    event: dict[str, Any] = {"kind": "preview", "connected": True}
    if view.get("view"):
        event["view"] = view["view"]
    for key in ("images", "material", "joints"):
        if aux.get(key) is not None:
            event[key] = aux[key]
    return event


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        part = sock.recv(remaining)
        if not part:
            raise ConnectionError("stream closed")
        chunks.append(part)
        remaining -= len(part)
    return b"".join(chunks)


def _stream_client_loop(controller: ConsoleController) -> None:
    """Receive 30 fps view + 10 Hz camera frames from bridge port 9701."""
    host = os.environ.get("JIUWEN_STREAM_HOST", "127.0.0.1")
    port = int(os.environ.get("JIUWEN_STREAM_PORT", "9701"))
    channel_names = {0: "view", 1: "front_camera", 2: "lidar_bev"}
    while True:
        try:
            with socket.create_connection((host, port), timeout=1.5) as sock:
                sock.settimeout(None)
                controller.set_stream_socket(sock)
                controller.stream_hub_connected = True
                try:
                    while True:
                        header = _recv_exact(sock, 4)
                        length = struct.unpack(">I", header)[0]
                        if length <= 1 or length > 8 * 1024 * 1024:
                            raise ValueError(f"bad live frame size {length}")
                        body = _recv_exact(sock, length)
                        name = channel_names.get(body[0])
                        if name is not None and len(body) > 1:
                            controller.set_stream_frame(name, body[1:])
                finally:
                    controller.clear_stream_socket(sock)
        except Exception:  # noqa: BLE001 - bridge not up / restarted
            controller.stream_hub_connected = False
            time.sleep(1.0)
        finally:
            controller.clear_stream_socket()
            controller.stream_hub_connected = False


# --------------------------------------------------------------------------- NiceGUI page
def run_ui(
    config_path: Path,
    *,
    host: str,
    port: int,
    no_browser: bool,
    default_engine: str = "act",
) -> None:
    from nicegui import ui

    from jiuwen_agx.live_console_state import ConsoleState

    controller = ConsoleController(config_path)

    def preview_loop() -> None:
        aux_cache: dict[str, Any] = {}
        next_aux = 0.0
        while True:
            if getattr(controller, "resetting", False):
                time.sleep(0.1)
                continue
            if controller.running:
                if getattr(controller, "stream_hub_connected", False):
                    if controller.preview is None or not controller.preview.get(
                        "connected"
                    ):
                        controller.preview = {"kind": "preview", "connected": True}
                    time.sleep(0.05)
                    continue
                # Fallback for an older bridge without the 9701 live stream:
                # read the third-person view through the live session socket.
                driver = controller.driver
                if driver is not None:
                    view = None
                    getter = getattr(driver, "grab_view_frame", None)
                    if callable(getter):
                        try:
                            view = getter()
                        except Exception:  # noqa: BLE001
                            view = None
                    if view:
                        controller.preview = {
                            "kind": "preview",
                            "connected": True,
                            "view": view,
                        }
                        controller.set_stream_frame("view", _decode_view_bytes(view))
                time.sleep(0.07)
                continue
            now = time.monotonic()
            if now >= next_aux:
                aux = _bridge_aux_once()
                if aux.get("connected"):
                    aux_cache = aux
                    for key, value in (aux.get("images") or {}).items():
                        controller.set_stream_frame(key, _frame_jpeg_bytes(value))
                elif not aux_cache:
                    aux_cache = {"connected": False, "error": aux.get("error")}
                next_aux = now + 1.5
            view = _bridge_view_once()
            if view.get("connected"):
                event = {
                    "kind": "preview",
                    "connected": True,
                    **{
                        key: value
                        for key, value in aux_cache.items()
                        if key not in ("connected", "error")
                    },
                }
                if view.get("view"):
                    event["view"] = view["view"]
                    controller.set_stream_frame(
                        "view", _decode_view_bytes(view["view"])
                    )
            else:
                event = {
                    "kind": "preview",
                    "connected": False,
                    "error": view.get("error") or "bridge unavailable",
                }
            controller.preview = event
            time.sleep(0.08 if view.get("connected") else 1.0)

    threading.Thread(target=preview_loop, name="agx-idle-preview", daemon=True).start()
    threading.Thread(
        target=_stream_client_loop,
        args=(controller,),
        name="agx-stream-client",
        daemon=True,
    ).start()

    from nicegui import app as nicegui_app

    @nicegui_app.websocket("/api/video/{name}")
    async def stream_ws(websocket: WebSocket, name: str) -> None:
        if name not in ("view", "front_camera", "lidar_bev"):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        last_seq = -1
        try:
            while True:
                seq, data = controller.stream_frame(name)
                if data and seq != last_seq:
                    last_seq = seq
                    await websocket.send_bytes(data)
                await asyncio.sleep(0.012)
        except WebSocketDisconnect:
            return
        except Exception:  # noqa: BLE001 - page closed / transport reset
            try:
                await websocket.close()
            except Exception:  # noqa: BLE001
                pass

    @ui.page("/")
    def index() -> None:
        state = ConsoleState()
        state.engine = "ik" if str(default_engine).lower() == "ik" else "act"
        events_q, backlog, latest_frames, frame_meta = controller.subscribe()
        for event in backlog:
            state.apply(event)
        if latest_frames:
            state.frames.update(latest_frames)
            state.frame_seq += 1
            if frame_meta.get("beat") is not None:
                state.cerebellum["beat"] = frame_meta.get("beat")
                state.cerebellum["phase"] = frame_meta.get("phase")
        # Seed the first render with a live/idle bridge snapshot so the page
        # never opens as an empty "not connected" shell when the bridge is up.
        preview = controller.preview
        if not controller.running and preview is None:
            preview = _bridge_preview()
            controller.preview = preview
        if not controller.running and preview is not None:
            state.apply(preview)
        state.view_preset = str(getattr(controller, "view_preset", "overview") or "overview")
        ui.add_head_html(f"<style>{_CSS}</style>")
        with ui.element("div").classes("shell"):
            with ui.element("div").classes("topbar"):
                ui.html(
                    "<div class='brand'>"
                    "<div class='brand-mark'>AGX</div>"
                    "<div><div class='brand-title'>215F 挖掘智能体控制台</div>"
                    "<div class='brand-sub'>大脑规划 · ACT / IK 小脑执行 · 三视角实时仿真闭环</div></div>"
                    "</div>"
                )
                badges_html = ui.html("")

            with ui.element("div").classes("panel command-panel"):
                query_input = (
                    ui.textarea(
                        "自然语言任务",
                        value="",
                        placeholder="例如：把土堆挖一斗倒到左边",
                    )
                    .props("outlined rows=2")
                    .classes("task-input")
                )
                with ui.element("div").classes("actions"):
                    run_btn = ui.button("开始任务").classes("btn-primary")
                    stop_btn = ui.button("停止").classes("btn-stop")
                    stop_btn.disable()

                    def on_reset() -> None:
                        if controller.running or getattr(controller, "resetting", False):
                            return
                        threading.Thread(
                            target=controller.reset_environment, daemon=True
                        ).start()

                    reset_btn = ui.button("重置环境", on_click=on_reset).classes("btn-reset")
                    result_html = ui.html("").classes("result-pill")

                    def fill_query(text: str) -> None:
                        try:
                            query_input.set_value(text)
                        except Exception:  # noqa: BLE001
                            query_input.value = text

                    ui.button(
                        "挖一斗 · 左侧卸料",
                        on_click=lambda: fill_query("把土堆挖一斗倒到左边"),
                    ).classes("btn-chip")
                    ui.button(
                        "挖两斗", on_click=lambda: fill_query("把土堆挖两斗倒到左边")
                    ).classes("btn-chip")

                    def fill_move_task() -> None:
                        fill_query("把土堆挖一斗倒到左边8米处")
                        try:
                            engine_toggle.set_value("ik")
                            state.engine = "ik"
                        except Exception:  # noqa: BLE001
                            pass

                    ui.button(
                        "挖土 → 移动 → 卸土（IK）",
                        on_click=fill_move_task,
                    ).classes("btn-chip")
                    ui.html("<span class='engine-label'>执行引擎</span>")
                    engine_toggle = (
                        ui.toggle(
                            {"act": "ACT 学习小脑", "ik": "IK 几何小脑"},
                            value=state.engine,
                        )
                        .props("inline no-caps dense")
                        .classes("engine-toggle")
                    )

            with ui.element("div").classes("main-grid"):
                # ---- left column: brain planning ----
                with ui.element("div").classes("col brain-col"):
                    with ui.element("div").classes("panel brain-panel"):
                        ui.html(
                            "<div class='panel-head'><div class='panel-title'>大脑规划</div>"
                            "<div class='panel-sub'>意图解析 · 场景理解 · 空间决策 · 计划编译</div></div>"
                        )
                        with ui.element("div").classes("brain-scroll"):
                            stages_html = ui.html("")
                            agents_html = ui.html("")

                # ---- center column: simulation views ----
                with ui.element("div").classes("col sim-col"):
                    with ui.element("div").classes("panel sim-panel"):
                        ui.html(
                            "<div class='panel-head'><div class='panel-title'>仿真环境</div>"
                            "<div class='panel-sub'>provider_v2_vision · 三视角实时同步</div></div>"
                        )
                        with ui.element("div").classes("screen").props("id=sim-screen"):
                            ui.html(
                                "<canvas id='stream-view' width='768' height='432'></canvas>"
                            )
                            view_placeholder = ui.html("")
                            with ui.element("div").classes("view-toolbar"):
                                view_toggle = (
                                    ui.toggle(
                                        {
                                            "overview": "全景",
                                            "close": "近景",
                                            "top": "俯视",
                                        },
                                        value=state.view_preset,
                                    )
                                    .props("inline no-caps dense unelevated")
                                    .classes("view-toggle")
                                )

                                def on_view_change(event: Any) -> None:
                                    key = str(event.value or "overview")
                                    state.view_preset = controller.set_view_preset(key)

                                view_toggle.on_value_change(on_view_change)

                                def on_fullscreen() -> None:
                                    try:
                                        ui.run_javascript(
                                            "(() => { const el=document.getElementById('sim-screen');"
                                            " if(!el) return;"
                                            " if(document.fullscreenElement){ document.exitFullscreen && document.exitFullscreen(); }"
                                            " else if(el.requestFullscreen){ el.requestFullscreen(); } })()"
                                        )
                                    except Exception:  # noqa: BLE001 - cosmetic
                                        pass

                                ui.button("全屏", on_click=on_fullscreen).classes("view-btn")
                            ui.html(
                                "<div class='screen-tag'><span class='live-dot'></span>"
                                "LIVE · <span id='fps-view'>--</span> fps</div>"
                            )
                        with ui.element("div").classes("cam-row"):
                            for label, key, extra_cls in (
                                ("前视相机", "front_camera", ""),
                                ("俯视点云", "lidar_bev", "bev"),
                            ):
                                with ui.element("div").classes("cam-box"):
                                    ui.html(
                                        "<div class='cam-label'>"
                                        f"<span class='cam-name'>{label} <em>{key}</em></span>"
                                        "<span class='cam-meta'><span class='live-dot'></span>"
                                        f"<span id='fps-{key}'>--</span> fps</span></div>"
                                    )
                                    with ui.element("div").classes(
                                        f"cam-frame {extra_cls}".strip()
                                    ):
                                        ui.html(
                                            f"<canvas id='stream-{key}'></canvas>"
                                            f"<div class='cam-empty'>{label}</div>"
                                        )
                        sim_chips = ui.html("")

                # ---- right column: cerebellum execution + events ----
                with ui.element("div").classes("col exec-col"):
                    with ui.element("div").classes("panel exec-panel"):
                        initial_sub = (
                            "IK 几何逆解 · 挖/卸分阶段执行"
                            if str(state.engine).lower() == "ik"
                            else "ACT · 8 相位 · 10 Hz · 337 拍完整周期"
                        )
                        ui.html(
                            "<div class='panel-head'><div class='panel-title'>小脑原子执行</div>"
                            f"<div class='panel-sub' id='cerebellum-sub'>{initial_sub}</div></div>"
                        )
                        phase_html = ui.html("")
                        metrics_html = ui.html("")
                    with ui.element("div").classes("panel event-panel"):
                        ui.html(
                            "<div class='panel-head'><div class='panel-title'>实时事件</div>"
                            "<div class='panel-sub'>大脑 · 智能体 · 小脑 · 系统</div></div>"
                        )
                        events_html = ui.html("").classes("log-box")

        ui.add_body_html(
            """
<script>
(function () {
  const streams = [
    ["stream-view", "view"],
    ["stream-front_camera", "front_camera"],
    ["stream-lidar_bev", "lidar_bev"]
  ];
  const stats = {};
  function noteFrame(key) {
    const now = performance.now();
    const st = stats[key] || (stats[key] = {times: [], last: 0});
    st.times.push(now);
    while (st.times.length && now - st.times[0] > 1000) st.times.shift();
    if (now - st.last > 450) {
      st.last = now;
      const el = document.getElementById("fps-" + key);
      if (el) el.textContent = st.times.length ? String(st.times.length) : "--";
    }
  }
  function start() {
    streams.forEach(function (pair) {
      const canvas = document.getElementById(pair[0]);
      if (!canvas) return;
      const key = pair[1];
      const ctx = canvas.getContext("2d");
      let ws = null;
      function draw(buffer) {
        const blob = new Blob([buffer], {type: "image/jpeg"});
        if (window.createImageBitmap) {
          createImageBitmap(blob).then(function (bmp) {
            if (canvas.width !== bmp.width || canvas.height !== bmp.height) {
              canvas.width = bmp.width; canvas.height = bmp.height;
            }
            ctx.drawImage(bmp, 0, 0);
            noteFrame(key);
            bmp.close && bmp.close();
          }).catch(function () {});
        } else {
          const img = new Image();
          const url = URL.createObjectURL(blob);
          img.onload = function () {
            if (canvas.width !== img.width || canvas.height !== img.height) {
              canvas.width = img.width; canvas.height = img.height;
            }
            ctx.drawImage(img, 0, 0);
            noteFrame(key);
            URL.revokeObjectURL(url);
          };
          img.src = url;
        }
      }
      function connect() {
        try {
          const proto = location.protocol === "https:" ? "wss://" : "ws://";
          ws = new WebSocket(proto + location.host + "/api/video/" + key);
          ws.binaryType = "arraybuffer";
          ws.onmessage = function (ev) { if (ev.data) draw(ev.data); };
          ws.onclose = function () { setTimeout(connect, 1200); };
          ws.onerror = function () { try { ws.close(); } catch (e) {} };
        } catch (e) { setTimeout(connect, 1500); }
      }
      connect();
    });
  }
  function boot() {
    if (!document.getElementById("stream-view")) { setTimeout(boot, 200); return; }
    start();
  }
  boot();
})();
</script>
"""
        )

        last_log_seq = -1
        last_sim_state: tuple[Any, Any] | None = None
        last_cerebellum_sub = ""
        run_enabled = True
        stop_enabled = False
        reset_enabled = True
        reset_busy = False

        def refresh() -> None:
            nonlocal last_log_seq, last_sim_state, run_enabled, stop_enabled, last_cerebellum_sub
            nonlocal reset_enabled, reset_busy
            badges_html.set_content(_badges_html(state))
            stages_html.set_content(_stages_html(state))
            agents_html.set_content(_agents_html(state))
            phase_html.set_content(_phase_bar_html(state.cerebellum))
            metrics_html.set_content(_cerebellum_metrics_html(state.cerebellum))
            sim_chips.set_content(_sim_chips_html(state))
            desired_sub = (
                "IK 几何逆解 · 挖/卸分阶段执行"
                if str(getattr(state, "engine", "act")).lower() == "ik"
                else "ACT · 8 相位 · 10 Hz · 337 拍完整周期"
            )
            if desired_sub != last_cerebellum_sub:
                last_cerebellum_sub = desired_sub
                try:
                    ui.run_javascript(
                        "(() => { const el=document.getElementById('cerebellum-sub');"
                        f" if(el) el.textContent={json.dumps(desired_sub)}; }})()"
                    )
                except Exception:  # noqa: BLE001 - cosmetic label only
                    pass
            if last_log_seq != state.log_seq:
                events_html.set_content(_feedback_html(state))
                last_log_seq = state.log_seq
                try:
                    ui.run_javascript(
                        "(() => { const b=document.querySelector('.log-box');"
                        " if(b) b.scrollTop=b.scrollHeight; })()"
                    )
                except Exception:  # noqa: BLE001 - cosmetic
                    pass
            if state.result is not None:
                r = state.result
                result_html.set_content(
                    "<span class='tag-ok'>任务结束</span> "
                    f"ok={_esc(r.get('ok'))} goal_done={_esc(r.get('goal_done'))} "
                    f"total_digs={_esc(r.get('total_digs'))} "
                    f"reason={_esc(r.get('stopped_reason') or r.get('reason') or '—')}"
                )
            elif state.error:
                result_html.set_content(
                    f"<span class='tag-bad'>{_esc(state.error)}</span>"
                )
            else:
                result_html.set_content("")

            sim_key = (state.sim.get("connected"), state.sim.get("error"))
            if sim_key != last_sim_state:
                last_sim_state = sim_key
                if state.sim.get("connected"):
                    view_placeholder.set_visibility(False)
                else:
                    view_placeholder.set_content(_sim_placeholder_html(state))
                    view_placeholder.set_visibility(True)

            busy_reset = bool(getattr(controller, "resetting", False))
            if busy_reset != reset_busy:
                reset_busy = busy_reset
                reset_btn.set_text("重置中…" if busy_reset else "重置环境")
            desired_run = not state.running and not busy_reset
            desired_stop = state.running
            desired_reset = not state.running and not busy_reset
            if desired_run != run_enabled:
                run_enabled = desired_run
                run_btn.enable() if desired_run else run_btn.disable()
                engine_toggle.enable() if desired_run else engine_toggle.disable()
            if desired_stop != stop_enabled:
                stop_enabled = desired_stop
                stop_btn.enable() if desired_stop else stop_btn.disable()
            if desired_reset != reset_enabled:
                reset_enabled = desired_reset
                reset_btn.enable() if desired_reset else reset_btn.disable()

        def on_start() -> None:
            nonlocal last_log_seq, last_sim_state
            query = (query_input.value or "").strip()
            if not query:
                ui.notify("请输入自然语言任务", type="warning")
                return
            if controller.running:
                return
            while True:
                try:
                    events_q.get_nowait()
                except queue.Empty:
                    break
            engine = (
                "ik" if str(engine_toggle.value or "act").lower() == "ik" else "act"
            )
            previous_sim = dict(state.sim)
            previous_view = state.view_preset
            state.reset()
            state.sim = previous_sim
            state.view_preset = previous_view
            state.engine = engine
            state.query = query
            state.running = True
            state.status = "running"
            result_html.set_content("")
            last_log_seq = -1
            last_sim_state = None
            controller.start(query, engine)
            refresh()

        def on_stop() -> None:
            state.status = "stopping"
            controller.stop()
            refresh()

        last_preview: dict[str, Any] | None = None
        last_tick_refresh = 0.0

        def tick() -> None:
            nonlocal last_preview, last_tick_refresh
            changed = False
            try:
                while True:
                    try:
                        record = events_q.get_nowait()
                    except queue.Empty:
                        break
                    state.apply(record)
                    changed = True
                preview = controller.preview
                if preview is not None and preview is not last_preview:
                    last_preview = preview
                    state.apply(preview)
                    changed = True
                if changed or (
                    state.running and time.monotonic() - last_tick_refresh >= 0.25
                ):
                    refresh()
                    last_tick_refresh = time.monotonic()
            except Exception:  # noqa: BLE001 - never let a UI update kill the timer
                traceback.print_exc()

        def on_engine_change(event: Any) -> None:
            state.engine = "ik" if str(event.value or "act").lower() == "ik" else "act"
            if not state.running:
                refresh()

        engine_toggle.on_value_change(on_engine_change)
        run_btn.on_click(on_start)
        stop_btn.on_click(on_stop)
        ui.timer(0.05, tick)
        refresh()

    if os.environ.get("JIUWEN_CONSOLE_DEBUG_ROUTES"):
        print(
            "ROUTES",
            [getattr(r, "path", str(r)) for r in nicegui_app.routes],
            flush=True,
        )
    ui.run(
        host=host,
        port=port,
        show=not no_browser,
        reload=False,
        title="215F 挖掘智能体控制台",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AGX 215F brain + ACT live console")
    parser.add_argument("--config", default=str(_default_config()))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8771)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--engine", choices=("act", "ik"), default="act")
    parser.add_argument("--openjiuwen-console", action="store_true")
    args = parser.parse_args(argv)
    config_path = Path(args.config).expanduser().resolve()
    if not config_path.is_file():
        parser.error(f"config not found: {config_path}")

    _clear_proxy_env_early()
    raw, agent_raw = _prepare_config(config_path)
    del raw
    _configure_openjiuwen_logging(agent_raw, console=args.openjiuwen_console)
    run_ui(
        config_path,
        host=str(args.host),
        port=int(args.port),
        no_browser=bool(args.no_browser),
        default_engine=str(args.engine),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
