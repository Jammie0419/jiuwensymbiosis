# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""215F 桥接进程控制器：选点 A/B 实验的自动重启工具。

对 215F 桥接做 stop / start / restart，等待端口就绪后返回；选点方法与记录
走环境变量注入（每轮重启即恢复初始料堆 + 清粘滞指针 + 切换方法，三合一）。

模式（``--mode``）：
  viewer   默认。``agx_viewer_bridge_215f.agxPy`` + AGX 窗口（pump 由 viewer
           驱动）——挖掘 IK/伺服在此模式下实测可靠；headless 模式的 dig 入土段
           会系统性卡死（铲尖误差停滞），只用于协议冒烟，不用于挖 experiment。
  headless ``agx_bridge_server.py --machine 215f``，无窗口。

用法::

    python extensions/jiuwen_agx/scripts/eval/bridge_ctl.py restart \\
        --select zone --select-log extensions/jiuwen_agx/runtime/eval/select_zone.jsonl
    python extensions/jiuwen_agx/scripts/eval/bridge_ctl.py restart \\
        --select highest --select-log .../select_highest.jsonl --no-pile   # S3

桥接 stdout/stderr 落 ``runtime/eval/bridge.log``（追加）。停止时按命令行匹配
杀 agxViewer/桥接 python，再按端口兜底。
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPTS_DIR = REPO_ROOT / "extensions" / "jiuwen_agx" / "scripts"
BRIDGE = SCRIPTS_DIR / "agx_bridge_server.py"
VIEWER_SCRIPT = SCRIPTS_DIR / "agx_viewer_bridge_215f.agxPy"
EVAL_DIR = REPO_ROOT / "extensions" / "jiuwen_agx" / "runtime" / "eval"
BRIDGE_LOG = EVAL_DIR / "bridge.log"
AGX_DIR = Path(os.environ.get("AGX_DIR", r"E:\AGX-2.42.2.1"))
PORT = int(os.environ.get("JIUWEN_BRIDGE_PORT", "9700"))
HOST = os.environ.get("JIUWEN_BRIDGE_HOST", "127.0.0.1")
START_TIMEOUT_S = 300.0  # 场景含可变形土壤，冷启动要等
STOP_TIMEOUT_S = 30.0


def _port_open(timeout_s: float = 1.0) -> bool:
    sock = socket.socket()
    sock.settimeout(timeout_s)
    try:
        sock.connect((HOST, PORT))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _listener_pids() -> set[str]:
    """占用桥接端口的 LISTENING 进程 PID（netstat 解析；中文 Windows 输出 GBK）。"""
    out = subprocess.run(
        ["netstat", "-ano"], capture_output=True, check=False
    ).stdout.decode("gbk", errors="replace")
    pids: set[str] = set()
    for line in out.splitlines():
        if f":{PORT}" in line and "LISTENING" in line.upper():
            parts = line.split()
            if parts and parts[-1].isdigit():
                pids.add(parts[-1])
    return pids


def stop() -> int:
    # 先按命令行匹配杀 agxViewer/桥接 python（viewer 的窗口进程可能不占端口），
    # 再按端口兜底。
    ps = (
        "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "
        "'*agx_viewer_bridge_215f*' -or $_.CommandLine -like '*agx_bridge_server.py*' } "
        "| ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, check=False)
    time.sleep(1.0)
    pids = _listener_pids()
    for pid in pids:
        subprocess.run(["taskkill", "/F", "/PID", pid], capture_output=True, check=False)
        print(f"[bridge_ctl] killed pid {pid}")
    deadline = time.monotonic() + STOP_TIMEOUT_S
    while _port_open(0.5):
        if time.monotonic() > deadline:
            print(f"[bridge_ctl] WARNING: port {PORT} still open after kill")
            return 1
        time.sleep(0.5)
    return 0


def start(select: str, select_log: str, no_pile: bool, mode: str, settle_s: float = 0.0) -> int:
    if _port_open(0.5):
        print(f"[bridge_ctl] port {PORT} already in use; stop first")
        return 1
    agx_py = AGX_DIR / "python-x64"
    env = dict(os.environ)
    env["PATH"] = (
        str(agx_py) + ";" + str(agx_py / "Scripts") + ";" + str(AGX_DIR / "bin" / "x64")
        + ";" + env.get("PATH", "")
    )
    env["PYTHONHOME"] = str(agx_py)
    env["PYTHONPATH"] = (
        str(AGX_DIR / "bin" / "x64" / "agxpy") + ";" + str(AGX_DIR / "data" / "python" / "modules")
    )
    env["JIUWEN_SCRIPTS_DIR"] = str(SCRIPTS_DIR) + os.sep
    if select:
        env["JIUWEN_215F_SELECT"] = select
    else:
        env.pop("JIUWEN_215F_SELECT", None)
    if select_log:
        env["JIUWEN_215F_SELECT_LOG"] = str(Path(select_log).resolve())
    else:
        env.pop("JIUWEN_215F_SELECT_LOG", None)
    if no_pile:
        env["JIUWEN_215F_NO_PILE"] = "1"
    else:
        env.pop("JIUWEN_215F_NO_PILE", None)
    BRIDGE_LOG.parent.mkdir(parents=True, exist_ok=True)
    agx_py_exe = str(agx_py / "python.exe")
    if mode == "viewer":
        cmd = [agx_py_exe, str(VIEWER_SCRIPT)]  # 端口读 JIUWEN_BRIDGE_PORT 环境
    else:
        cmd = [agx_py_exe, str(BRIDGE), "--machine", "215f", "--port", str(PORT)]
    # CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS：控制器退出后桥接继续活着
    flags = 0x00000200 | 0x00000008
    with open(BRIDGE_LOG, "ab") as fh:
        subprocess.Popen(  # noqa: S603 — 固定参数，无 shell
            cmd,
            env=env,
            stdout=fh,
            stderr=fh,
            cwd=str(REPO_ROOT),
            creationflags=flags,
        )
    print(f"[bridge_ctl] launching {mode} bridge (select={select or 'default'}), log: {BRIDGE_LOG}")
    deadline = time.monotonic() + START_TIMEOUT_S
    while not _port_open(1.0):
        if time.monotonic() > deadline:
            print(f"[bridge_ctl] ERROR: bridge not ready in {START_TIMEOUT_S:.0f}s; see {BRIDGE_LOG}")
            return 1
        time.sleep(1.0)
    print(f"[bridge_ctl] bridge ready on {HOST}:{PORT}")
    if settle_s > 0:
        # 新场景的土壤颗粒要沉降：height field（控制真值）初始是解析形状，
        # 颗粒未沉稳时两者不一致——首斗会"切太浅"（铲尖悬在实际上方空切）。
        print(f"[bridge_ctl] settling soil for {settle_s:.0f}s ...")
        time.sleep(settle_s)
        print("[bridge_ctl] settle done")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "stop", "restart", "status"))
    parser.add_argument(
        "--mode",
        default="viewer",
        choices=("viewer", "headless"),
        help="viewer=AGX 窗口（挖掘实测可靠）；headless=无窗口（dig 会卡，仅冒烟）",
    )
    parser.add_argument("--select", default="zone", help="JIUWEN_215F_SELECT（zone|highest|off；off=智能体臂：地形真值不出推荐点）")
    parser.add_argument("--select-log", default="", help="JIUWEN_215F_SELECT_LOG 路径（空串=不设）")
    parser.add_argument("--no-pile", action="store_true", help="S3 平地对照（JIUWEN_215F_NO_PILE=1）")
    parser.add_argument(
        "--settle-s",
        type=float,
        default=90.0,
        help="桥接就绪后等待土壤沉降的秒数（0 = 不等；首斗'切太浅'就加长）",
    )
    args = parser.parse_args()

    if args.action == "status":
        print("online" if _port_open() else "offline")
        return 0
    if args.action == "stop":
        return stop()
    if args.action == "start":
        return start(args.select, args.select_log, args.no_pile, args.mode, args.settle_s)
    rc = stop()
    if rc:
        return rc
    time.sleep(1.0)
    return start(args.select, args.select_log, args.no_pile, args.mode, args.settle_s)


if __name__ == "__main__":
    raise SystemExit(main())
