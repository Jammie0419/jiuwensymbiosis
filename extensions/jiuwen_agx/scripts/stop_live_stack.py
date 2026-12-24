# coding: utf-8
"""Stop the AGX live stack processes and release its local ports.

Used by start_agx_demo.bat / restart_agx_demo.bat so every launch starts from
a clean bridge process and fresh simulation scene (no stale listener or
duplicate process holding 9700/9701/8771).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time


def _ports() -> list[int]:
    return [
        int(os.environ.get("JIUWEN_BRIDGE_PORT", "9700")),
        int(os.environ.get("JIUWEN_STREAM_PORT", "9701")),
        int(os.environ.get("JIUWEN_CONSOLE_PORT", "8771")),
    ]


def _listener_pids(ports: list[int]) -> set[int]:
    pids: set[int] = set()
    if os.name == "nt":
        try:
            out = subprocess.check_output(
                ["netstat", "-ano"], text=True, errors="replace", timeout=15
            )
        except Exception:
            out = ""
        for line in out.splitlines():
            parts = line.split()
            if len(parts) < 5 or parts[0].upper() != "TCP":
                continue
            local, state, pid = parts[1], parts[3].upper(), parts[4]
            if state != "LISTENING" or not pid.isdigit():
                continue
            for port in ports:
                if local.endswith(f":{port}"):
                    pids.add(int(pid))
    else:
        for port in ports:
            try:
                out = subprocess.check_output(
                    ["lsof", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"],
                    text=True,
                    errors="replace",
                    timeout=10,
                )
                pids.update(int(v) for v in out.split() if v.isdigit())
            except Exception:
                pass
    return pids


def _script_pids() -> set[int]:
    """Python processes running our bridge/console script (incl. parent shim)."""
    pids: set[int] = set()
    if os.name == "nt":
        ps = (
            "Get-CimInstance Win32_Process | Where-Object { "
            "$_.Name -eq 'python.exe' -and $_.CommandLine -match "
            "'agx_live_console.py|agx_provider_vision_bridge.py' "
            "} | ForEach-Object { $_.ProcessId }"
        )
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps],
                text=True,
                errors="replace",
                timeout=20,
            )
            for token in out.split():
                if token.strip().isdigit():
                    pids.add(int(token.strip()))
        except Exception:
            pass
    return pids


def _kill(pid: int) -> None:
    if pid == os.getpid():
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
    else:
        try:
            os.kill(pid, 9)
        except OSError:
            pass


def stop_all(*, wait_s: float = 15.0, quiet: bool = False) -> bool:
    ports = _ports()
    pids = _script_pids() | _listener_pids(ports)
    # Never kill the interpreter running this helper.
    pids.discard(os.getpid())
    for pid in sorted(pids):
        _kill(pid)
    if not quiet and pids:
        print(f"[stop_stack] stopped PIDs: {sorted(pids)}")
    deadline = time.monotonic() + max(1.0, float(wait_s))
    while time.monotonic() < deadline:
        still = _listener_pids(ports) - {os.getpid()}
        still = {p for p in still if p in _script_pids() or p in pids}
        # Re-check raw listeners: ports must be completely free.
        if not _listener_pids(ports):
            if not quiet:
                print(f"[stop_stack] ports free: {ports}")
            return True
        # A listener we did not start (foreign process) -> report and fail.
        time.sleep(0.3)
    leftover = sorted(_listener_pids(ports) - {os.getpid()})
    # One final attempt on remaining port listeners (our ports are dedicated).
    for pid in leftover:
        _kill(pid)
    time.sleep(0.5)
    ok = not _listener_pids(ports)
    if not quiet:
        if ok:
            print(f"[stop_stack] ports free: {ports}")
        else:
            print(f"[stop_stack] ports still busy: {ports} pids={leftover}")
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--wait", type=float, default=15.0)
    args = parser.parse_args(argv)
    return 0 if stop_all(wait_s=args.wait, quiet=args.quiet) else 1


if __name__ == "__main__":
    raise SystemExit(main())
