# -*- coding: utf-8 -*-
"""LLM HTTP headers: OpenCode needs a stable session header; others don't."""

from __future__ import annotations

from jiuwensymbiosis.utils.llm_headers import llm_http_headers


def test_opencode_headers_add_session_and_user_agent():
    headers = llm_http_headers("https://opencode.ai/zen/go/v1", "sk-test")
    assert headers["Authorization"] == "Bearer sk-test"
    assert headers["x-opencode-session"]
    assert headers["User-Agent"].startswith("jiuwensymbiosis/")


def test_other_providers_do_not_get_opencode_header():
    headers = llm_http_headers("https://example.com/v1", "sk-test")
    assert "x-opencode-session" not in headers
    assert headers["Authorization"] == "Bearer sk-test"
