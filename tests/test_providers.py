"""Tests for HttpChatProvider (using local http.server) and ReplayProvider."""

from __future__ import annotations

import http.server
import json
import threading
from typing import Any

import pytest

from fde_harness.models import ModelConfig
from fde_harness.providers import HttpChatProvider, ProviderError, ReplayProvider


class _MockState:
    def __init__(self) -> None:
        self.calls: int = 0
        self.last_auth: str | None = None
        self.last_path: str = ''
        self.mode: str = 'chat_ok'


def _start_mock_server(state: _MockState) -> tuple[http.server.ThreadingHTTPServer, str]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            state.calls += 1
            state.last_auth = self.headers.get("Authorization")
            state.last_path = self.path
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)

            if state.mode == "retry_then_ok" and state.calls == 1:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"overloaded")
                return

            if state.mode == "bad_request":
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"invalid model")
                return

            if state.mode == "ollama_ok":
                payload = {
                    "message": {"role": "assistant", "content": "{\"status\": \"ok\"}"},
                    "prompt_eval_count": 44,
                    "eval_count": 12,
                }
            else:
                payload = {
                    "choices": [{"message": {"role": "assistant", "content": "{\"status\": \"ok\"}"}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 15},
                }
            body = json.dumps(payload).encode('utf-8')
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def test_http_chat_provider_success_and_bearer_header(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _MockState()
    server, url = _start_mock_server(state)
    monkeypatch.setenv("TEST_GROK_KEY", "secret-key-123")
    try:
        cfg = ModelConfig(
            name="test-http",
            provider="http_chat",
            model_id="grok-3-mini-fast",
            base_url=url,
            api_key_env="TEST_GROK_KEY",
        )
        resp = HttpChatProvider(cfg).complete("hello")
        assert resp.text == '{"status": "ok"}'
        assert resp.prompt_tokens == 50
        assert resp.completion_tokens == 15
        assert state.last_auth == "Bearer secret-key-123"
        assert state.last_path == "/v1/chat/completions"
    finally:
        server.shutdown()


def test_http_chat_provider_ollama_endpoint() -> None:
    state = _MockState()
    state.mode = "ollama_ok"
    server, url = _start_mock_server(state)
    try:
        cfg = ModelConfig(name="local-ollama", provider="ollama", model_id="qwen2.5:7b", base_url=url)
        resp = HttpChatProvider(cfg).complete("hello")
        assert state.last_path == "/api/chat"
        assert resp.prompt_tokens == 44 and resp.completion_tokens == 12
    finally:
        server.shutdown()


def test_http_chat_provider_retries_503_and_recovers() -> None:
    state = _MockState()
    state.mode = "retry_then_ok"
    server, url = _start_mock_server(state)
    try:
        cfg = ModelConfig(name="retry-test", provider="http_chat", model_id="m", base_url=url, max_retries=2)
        resp = HttpChatProvider(cfg).complete("hello")
        assert state.calls == 2
        assert resp.text == '{"status": "ok"}'
    finally:
        server.shutdown()


def test_http_chat_provider_does_not_retry_400() -> None:
    state = _MockState()
    state.mode = "bad_request"
    server, url = _start_mock_server(state)
    try:
        cfg = ModelConfig(name="bad-req", provider="http_chat", model_id="m", base_url=url, max_retries=2)
        with pytest.raises(ProviderError, match='HTTP 400'):
            HttpChatProvider(cfg).complete("hello")
        assert state.calls == 1
    finally:
        server.shutdown()


def test_replay_provider_is_deterministic_and_errors_when_missing() -> None:
    cfg = ModelConfig(
        name="rep",
        provider="replay",
        model_id="rep-1",
        replay_profile={"base_latency_ms": 200.0, "latency_jitter_ms": 20.0, "responses": {"c1": {"ok": True}}},
    )
    p = ReplayProvider(cfg)
    r1 = p.complete("p", case_id="c1")
    r2 = p.complete("p", case_id="c1")
    assert r1.latency_ms == r2.latency_ms
    assert json.loads(r1.text) == {"ok": True}
    with pytest.raises(ProviderError):
        p.complete("p", case_id="unknown")
