"""llm_provider.py -- which LLM service every stage talks to: Groq or OpenRouter.

Every LLM call in the project goes through a `groq.Groq` SDK client
(stages 3 and 5 directly, stage 4 through ChatGroq's injected client), so
switching provider happens here, where those clients are built. Key
rotation, retries, replay, monitoring and the stage 4 agent stay unchanged.

OpenRouter speaks the same OpenAI-style chat API (tool calls included),
at https://openrouter.ai/api/v1 instead of Groq's
https://api.groq.com/openai/v1. With OpenRouter selected the Groq SDK
client is pointed at openrouter.ai and a small transport rewrites the
path prefix, so the SDK's request and response handling is reused as is.

Choosing the provider (in .env):
  LLM_PROVIDER=openrouter|groq   explicit choice
  otherwise                      OpenRouter when OPENROUTER_API_KEY is set, else Groq

Keys: OPENROUTER_API_KEY (or OPENROUTER_API_KEY_1, _2, ... to rotate),
like GROQ_API_KEY / GROQ_API_KEY_N. Model names are shared: the defaults
(openai/gpt-oss-20b, openai/gpt-oss-120b) have the same ids on both.
OPENROUTER_MODEL_NAME / OPENROUTER_EDITOR_MODEL_NAME override them for
OpenRouter only, e.g. to try another model there.
"""
from __future__ import annotations

import os
from typing import Optional

import httpx

GROQ = "groq"
OPENROUTER = "openrouter"
PROVIDERS = (GROQ, OPENROUTER)

OPENROUTER_HOST = "https://openrouter.ai"
_GROQ_PREFIX = "/openai/v1"  # what the Groq SDK puts before every path
_OPENROUTER_PREFIX = "/api/v1"

_LABELS = {GROQ: "Groq", OPENROUTER: "OpenRouter"}
_KEY_VARS = {GROQ: "GROQ_API_KEY", OPENROUTER: "OPENROUTER_API_KEY"}


def current_provider() -> str:
    explicit = (os.getenv("LLM_PROVIDER") or "").strip().lower()
    if explicit:
        if explicit not in PROVIDERS:
            raise ValueError(f"LLM_PROVIDER must be one of {PROVIDERS}, got {explicit!r}")
        return explicit
    return OPENROUTER if (os.getenv("OPENROUTER_API_KEY") or "").strip() else GROQ


def provider_label(provider: Optional[str] = None) -> str:
    return _LABELS[provider or current_provider()]


def key_variable(provider: Optional[str] = None) -> str:
    """The single-key variable name: GROQ_API_KEY or OPENROUTER_API_KEY.
    Numbered rotation keys are this name plus _1, _2, ..."""
    return _KEY_VARS[provider or current_provider()]


def model_override(kind: str = "pipeline") -> Optional[str]:
    """OPENROUTER_MODEL_NAME / OPENROUTER_EDITOR_MODEL_NAME, when OpenRouter
    is in use and one is set; None otherwise (the shared GROQ_* names and
    defaults then apply)."""
    if current_provider() != OPENROUTER:
        return None
    name = "OPENROUTER_EDITOR_MODEL_NAME" if kind == "editor" else "OPENROUTER_MODEL_NAME"
    return (os.getenv(name) or "").strip() or None


DEFAULT_PROVIDER_ORDER = "groq"


def openrouter_provider_order() -> list:
    """Hosting providers OpenRouter should try first (OPENROUTER_PROVIDER_ORDER,
    comma-separated; empty = let OpenRouter choose). Defaults to Groq: every
    measured result in this project came from Groq's gpt-oss, and a Dec 2026
    full run routed freely across providers returned garbled tool-call
    arguments and more wrong verdicts. Other providers remain the fallback."""
    raw = os.getenv("OPENROUTER_PROVIDER_ORDER")
    raw = DEFAULT_PROVIDER_ORDER if raw is None else raw
    return [p.strip() for p in raw.split(",") if p.strip()]


class _OpenRouterTransport(httpx.BaseTransport):
    """Sends the Groq SDK's /openai/v1/... requests to OpenRouter's /api/v1/...,
    adding OpenRouter's provider preference to chat requests."""

    def __init__(self):
        self._inner = httpx.HTTPTransport()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.startswith(_GROQ_PREFIX + "/"):
            path = _OPENROUTER_PREFIX + path[len(_GROQ_PREFIX):]
            request.url = request.url.copy_with(path=path)
        order = openrouter_provider_order()
        if order and request.method == "POST" and path.endswith("/chat/completions"):
            import json

            body = json.loads(request.read() or b"{}")
            body.setdefault("provider", {"order": order, "allow_fallbacks": True})
            headers = {k: v for k, v in request.headers.items() if k.lower() != "content-length"}
            request = httpx.Request(request.method, request.url, headers=headers,
                                    content=json.dumps(body).encode(), extensions=request.extensions)
        return self._inner.handle_request(request)

    def close(self) -> None:
        self._inner.close()


# The Groq SDK's own default is 600 s per attempt, retried twice. The rotating
# multi-key client has no with_options(), so callers that set a shorter timeout
# that way (the editor's harness) silently kept the default: one stalled request
# froze a benchmark gap for about half an hour. No single call needs > 2 minutes.
REQUEST_TIMEOUT = httpx.Timeout(120.0, connect=10.0)


def sdk_client(api_key: str):
    """A `groq.Groq` client for the current provider."""
    from groq import Groq

    if current_provider() == OPENROUTER:
        return Groq(api_key=api_key, base_url=OPENROUTER_HOST,
                    http_client=httpx.Client(transport=_OpenRouterTransport(), timeout=REQUEST_TIMEOUT))
    return Groq(api_key=api_key, timeout=REQUEST_TIMEOUT)
