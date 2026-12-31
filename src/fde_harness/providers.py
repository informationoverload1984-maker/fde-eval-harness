"""HTTP chat completion and deterministic replay providers built on Python stdlib."""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Protocol

from fde_harness.models import ModelConfig, ProviderResponse


class ProviderError(RuntimeError):
    """Raised when an inference provider call fails after retries."""


class Provider(Protocol):
    """Minimal chat completion interface."""

    def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        case_id: str | None = None,
    ) -> ProviderResponse:
        ...


def _estimate_tokens(text: str) -> int:
    """Rough deterministic token count fallback when server omits usage."""
    words = len(text.split())
    return max(1, int(words * 1.35))


class HttpChatProvider:
    """Standard /v1/chat/completions and Ollama /api/chat client using urllib.request.

    Works with vLLM, llama.cpp server, Ollama, and the Grok API
    (https://api.grok.com/v1/chat/completions) with zero third-party SDK dependencies.
    """

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        if not config.base_url:
            raise ValueError(f"Model '{config.name}' requires base_url for provider '{config.provider}'.")
        self.base_url = config.base_url.rstrip("/")
        self.is_ollama = config.provider == "ollama"

    def _endpoint_url(self) -> str:
        if self.is_ollama:
            if self.base_url.endswith("/api/chat"):
                return self.base_url
            return f"{self.base_url}/api/chat"
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.config.api_key_env:
            api_key = os.environ.get(self.config.api_key_env)
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _build_payload(self, prompt: str, system_prompt: str | None) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        effective_system = system_prompt or self.config.system_prompt
        if effective_system:
            messages.append({"role": "system", "content": effective_system})
        messages.append({"role": "user", "content": prompt})

        if self.is_ollama:
            return {
                "model": self.config.model_id,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": self.config.temperature,
                    "num_predict": self.config.max_tokens,
                },
            }

        return {
            "model": self.config.model_id,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": False,
        }

    def _parse_response(
        self,
        raw: dict[str, Any],
        latency_ms: float,
        prompt: str,
    ) -> ProviderResponse:
        if self.is_ollama:
            message = raw.get("message") or {}
            text = str(message.get("content", ""))
            prompt_tokens = int(raw.get("prompt_eval_count") or _estimate_tokens(prompt))
            completion_tokens = int(raw.get("eval_count") or _estimate_tokens(text))
            return ProviderResponse(
                text=text,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                raw=raw,
            )

        choices = raw.get("choices") or []
        if not choices:
            raise ProviderError(f"Empty choices returned by {self._endpoint_url()}: {raw}")
        message = choices[0].get("message") or {}
        text = str(message.get("content", ""))
        usage = raw.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or _estimate_tokens(prompt))
        completion_tokens = int(usage.get("completion_tokens") or _estimate_tokens(text))
        return ProviderResponse(
            text=text,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            raw=raw,
        )

    def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        case_id: str | None = None,
    ) -> ProviderResponse:
        url = self._endpoint_url()
        payload = self._build_payload(prompt, system_prompt)
        body = json.dumps(payload).encode("utf-8")
        headers = self._headers()

        last_exc: Exception | None = None
        attempts = max(1, self.config.max_retries + 1)

        for attempt in range(attempts):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            start = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                    raw_bytes = resp.read()
                latency_ms = (time.perf_counter() - start) * 1000.0
                try:
                    raw_json = json.loads(raw_bytes.decode("utf-8"))
                except json.JSONDecodeError as exc:
                    raise ProviderError(f"Malformed JSON from {url}: {exc}") from exc
                return self._parse_response(raw_json, latency_ms, prompt)
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                last_exc = ProviderError(f"HTTP {exc.code} from {url}: {err_body}")
                retryable = exc.code in {429, 500, 502, 503, 504}
                if not retryable or attempt == attempts - 1:
                    raise last_exc from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = ProviderError(f"Network error calling {url}: {exc}")
                if attempt == attempts - 1:
                    raise last_exc from exc

            backoff_s = min(2.0, 0.1 * (2**attempt))
            time.sleep(backoff_s)

        raise last_exc or ProviderError(f"Unknown failure calling {url}")


class ReplayProvider:
    """Deterministic local replay provider for offline demos, benchmarks, and CI tests.

    Reads realistic pre-recorded responses and token/latency profiles from
    ModelConfig.replay_profile so the full harness runs cleanly without a GPU.
    """

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.profile = config.replay_profile

    def _deterministic_jitter(self, key: str, spread: float) -> float:
        digest = hashlib.sha256(f"{self.config.name}:{key}".encode("utf-8")).digest()
        unit = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
        return (unit * 2.0 - 1.0) * spread

    def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        case_id: str | None = None,
    ) -> ProviderResponse:
        responses: dict[str, Any] = self.profile.get("responses", {})
        judge_responses: dict[str, Any] = self.profile.get("judge_responses", {})

        entry: Any = None
        if case_id and case_id in responses:
            entry = responses[case_id]
        elif "RUBRIC" in prompt.upper() and case_id and case_id in judge_responses:
            entry = judge_responses[case_id]
        elif "RUBRIC" in prompt.upper() and "default_judge_response" in self.profile:
            entry = self.profile["default_judge_response"]
        elif "default_response" in self.profile:
            entry = self.profile["default_response"]
        else:
            raise ProviderError(
                f"ReplayProvider '{self.config.name}' has no response configured for case_id='{case_id}'."
            )

        base_latency = float(self.profile.get("base_latency_ms", 250.0))
        jitter_ms = float(self.profile.get("latency_jitter_ms", 25.0))
        base_prompt_tokens = int(self.profile.get("base_prompt_tokens", _estimate_tokens(prompt)))
        base_completion_tokens = int(self.profile.get("base_completion_tokens", 120))

        if isinstance(entry, dict) and "text" in entry:
            text = entry["text"] if isinstance(entry["text"], str) else json.dumps(entry["text"])
            latency_ms = float(entry.get("latency_ms", base_latency))
            prompt_tokens = int(entry.get("prompt_tokens", base_prompt_tokens))
            completion_tokens = int(entry.get("completion_tokens", _estimate_tokens(text)))
        else:
            text = entry if isinstance(entry, str) else json.dumps(entry)
            latency_ms = max(
                10.0,
                base_latency + self._deterministic_jitter(case_id or prompt[:32], jitter_ms),
            )
            prompt_tokens = base_prompt_tokens
            completion_tokens = max(base_completion_tokens, _estimate_tokens(text))

        return ProviderResponse(
            text=text,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            raw={"replay": True, "candidate": self.config.name, "case_id": case_id},
        )


def build_provider(config: ModelConfig) -> Provider:
    """Instantiate the appropriate provider for a ModelConfig."""
    kind = config.provider.lower().strip()
    if kind in {"http_chat", "ollama"}:
        return HttpChatProvider(config)
    if kind == "replay":
        return ReplayProvider(config)
    raise ValueError(f"Unsupported provider '{config.provider}' for model '{config.name}'.")
