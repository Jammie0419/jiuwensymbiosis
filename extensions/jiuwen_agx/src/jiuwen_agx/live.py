# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Process-local live event stream for the AGX brain/cerebellum console.

The console runs the brain in the same Python process as the UI, so it can
install one sink before a task and render events as they happen. The sink must
never block or break a robot control loop: ``emit`` is best-effort and swallows
sink errors. Payloads may contain small numpy frames; consumers should copy or
encode them off the control thread.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

__all__ = ["bind_sink", "clear_sink", "emit"]

_sink: Callable[[dict[str, Any]], None] | None = None
_lock = threading.Lock()


def bind_sink(sink: Callable[[dict[str, Any]], None] | None) -> None:
    """Install the active event sink (``None`` or previous sink unbinds)."""
    global _sink
    with _lock:
        _sink = sink


def clear_sink(sink: Callable[[dict[str, Any]], None] | None = None) -> None:
    """Clear the sink; when ``sink`` is given, only if it is still active."""
    global _sink
    with _lock:
        if sink is None or _sink is sink:
            _sink = None


def emit(kind: str, **payload: Any) -> None:
    """Publish one event to the installed sink; never raises into the robot."""
    with _lock:
        sink = _sink
    if sink is None:
        return
    record: dict[str, Any] = {
        "kind": str(kind),
        "ts": time.time(),
    }
    for key, value in payload.items():
        if value is not None:
            record[key] = value
    try:
        sink(record)
    except Exception as exc:  # noqa: BLE001 - observability must never stop motion
        logger.debug("[live] sink rejected %s: %s", kind, exc)
