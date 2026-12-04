"""Project-wide pytest setup."""
import pytest


@pytest.fixture(autouse=True)
def _pin_llm_provider_to_groq(monkeypatch):
    """Tests are written against Groq's key names. Several entry points load
    .env on import, so a real OPENROUTER_API_KEY there would otherwise switch
    the provider (common/llm_provider.py) under every test. Tests of the
    OpenRouter path set LLM_PROVIDER themselves."""
    monkeypatch.setenv("LLM_PROVIDER", "groq")
