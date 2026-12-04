"""llm_provider.py tests -- no network: OpenRouter is played by an
httpx.MockTransport that records every request."""
from __future__ import annotations

import json

import httpx
import pytest

from common import llm_provider
from common.groq_rotation import load_credentials
from common.llm_client import build_groq_client, has_credentials, resolve_model_name


@pytest.fixture
def openrouter(monkeypatch):
    for name in ("GROQ_API_KEY", "OPENROUTER_MODEL_NAME", "OPENROUTER_EDITOR_MODEL_NAME", "GROQ_MODEL_NAME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("LLM_PROVIDER")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/api/v1/models":
            return httpx.Response(200, json={"data": [{"id": "openai/gpt-oss-20b"}, {"id": "openai/gpt-oss-120b"}]})
        body = json.loads(request.content)
        message = ({"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "get_slides", "arguments": json.dumps({"slide_ids": [3]})}}]}
            if body.get("tools") else {"role": "assistant", "content": "OK"})
        return httpx.Response(200, json={
            "id": "gen-1", "object": "chat.completion", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if body.get("tools") else "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}})

    monkeypatch.setattr(llm_provider._OpenRouterTransport, "__init__",
                        lambda self: setattr(self, "_inner", httpx.MockTransport(handler)))
    return seen


def test_provider_is_chosen_by_key_or_explicitly(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert llm_provider.current_provider() == "groq"
    monkeypatch.setenv("OPENROUTER_API_KEY", "  ")  # an empty slot in .env keeps Groq
    assert llm_provider.current_provider() == "groq"
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    assert llm_provider.current_provider() == "openrouter"
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert llm_provider.current_provider() == "groq"
    monkeypatch.setenv("LLM_PROVIDER", "other")
    with pytest.raises(ValueError):
        llm_provider.current_provider()


def test_openrouter_requests_go_to_its_api_with_the_key(openrouter):
    client = build_groq_client()
    reply = client.chat.completions.create(model="openai/gpt-oss-20b", messages=[{"role": "user", "content": "hi"}])
    assert reply.choices[0].message.content == "OK"
    request = openrouter[-1]
    assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer or-test-key"
    assert has_credentials()


def test_openrouter_tool_calls_work_through_chatgroq(openrouter):
    # Stage 4's agent: ChatGroq.bind_tools() over the rotating client.
    from langchain_core.tools import tool

    from common.llm_client import get_validated_chat_groq

    @tool
    def get_slides(slide_ids: list) -> list:
        """Returns slides."""
        return []

    reply = get_validated_chat_groq().bind_tools([get_slides]).invoke("read slide 3")
    assert reply.tool_calls[0]["name"] == "get_slides" and reply.tool_calls[0]["args"] == {"slide_ids": [3]}
    paths = [r.url.path for r in openrouter]
    assert "/api/v1/models" in paths and paths[-1] == "/api/v1/chat/completions"  # model validated, then called


def test_openrouter_keys_and_model_overrides(openrouter, monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY_2", "or-two")
    monkeypatch.setenv("GROQ_API_KEY_1", "groq-one")  # ignored while on OpenRouter
    assert [c.value for c in load_credentials(path=tmp_path / "none")] == ["or-two"]
    monkeypatch.setenv("GROQ_MODEL_NAME", "groq-model")
    assert resolve_model_name() == "groq-model"  # shared name applies unless overridden
    monkeypatch.setenv("OPENROUTER_MODEL_NAME", "anthropic/some-model")
    assert resolve_model_name() == "anthropic/some-model"


def test_openrouter_chat_requests_prefer_groq_unless_configured(openrouter, monkeypatch):
    client = build_groq_client()
    client.chat.completions.create(model="openai/gpt-oss-20b", messages=[{"role": "user", "content": "hi"}])
    assert json.loads(openrouter[-1].content)["provider"] == {"order": ["groq"], "allow_fallbacks": True}
    monkeypatch.setenv("OPENROUTER_PROVIDER_ORDER", "")  # empty: OpenRouter chooses
    client.chat.completions.create(model="openai/gpt-oss-20b", messages=[{"role": "user", "content": "hi"}])
    assert "provider" not in json.loads(openrouter[-1].content)
