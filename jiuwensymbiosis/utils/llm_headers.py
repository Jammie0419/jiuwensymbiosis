# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Shared HTTP headers for OpenAI-compatible LLM calls.

Most providers need only ``Authorization`` + ``Content-Type``. Gateways such
as OpenCode Zen additionally require a stable conversation id in
``x-opencode-session`` (and a real ``User-Agent``) so requests can be routed
and prompt-cached; without it they answer 400 ``MissingSessionID``. Keep one
helper so the planner and the excavator's specialist agents cannot drift.
"""

from __future__ import annotations

import os

__all__ = ["llm_http_headers"]

_USER_AGENT = "jiuwensymbiosis/1.0"


def llm_http_headers(api_base: str, api_key: str = "") -> dict[str, str]:
    """Headers for one chat-completions request.

    ``x-opencode-session`` is added only for OpenCode endpoints (other
    providers ignore unknown headers, but there is no reason to send a
    vendor-specific one to them). Override the session id with
    ``JIUWEN_LLM_SESSION`` when one process serves several conversations.
    """
    headers = {
        "Content-Type": "application/json",
        "User-Agent": _USER_AGENT,
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if "opencode.ai" in (api_base or ""):
        headers["x-opencode-session"] = os.environ.get("JIUWEN_LLM_SESSION", "jiuwensymbiosis")
    return headers
