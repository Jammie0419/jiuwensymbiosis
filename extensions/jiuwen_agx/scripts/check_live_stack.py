# coding: utf-8
"""Small connectivity helper for start_agx_demo.bat / manual startup checks.

Exit 0 when the requested local service port is accepting TCP connections.
"""

from __future__ import annotations

import argparse
import socket
import sys
import time


def port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.4) -> bool:
    sock = socket.socket()
    sock.settimeout(timeout)
    try:
        return sock.connect_ex((host, int(port))) == 0
    finally:
        sock.close()


def bridge_open(timeout: float = 0.0) -> bool:
    ports = (
        int(__import__("os").environ.get("JIUWEN_BRIDGE_PORT", "9700")),
        int(__import__("os").environ.get("JIUWEN_STREAM_PORT", "9701")),
    )
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        # 9701 is the live-stream hub (no short-poll churn), so check it first.
        for port in (ports[1], ports[0]):
            if port_open(port):
                return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)


def console_open(timeout: float = 0.0) -> bool:
    port = int(__import__("os").environ.get("JIUWEN_CONSOLE_PORT", "8771"))
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        if port_open(port):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bridge", action="store_true")
    parser.add_argument("--console", action="store_true")
    parser.add_argument("--wait", type=float, default=0.0)
    args = parser.parse_args(argv)
    if args.bridge:
        return 0 if bridge_open(args.wait) else 1
    if args.console:
        return 0 if console_open(args.wait) else 1
    parser.error("choose --bridge or --console")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
