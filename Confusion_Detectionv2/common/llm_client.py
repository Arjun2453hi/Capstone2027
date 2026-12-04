"""llm_client.py — shared Groq client construction + startup model
validation.

Any stage that calls Groq (03_question_mapping's ambiguous-question
fallback, 04_gap_reporting_agent's investigation loop) builds its
client through here, once -- so a future model-lineup drift (already
happened once: llama-3.3-70b-versatile was silently removed from
Groq's hosted lineup) is caught in one place, not re-diagnosed and
re-patched per stage. This is `common/`'s job per the project root
CLAUDE.md: shared interfaces/contracts multiple stages depend on, no
stage owning logic another stage needs.
"""
from __future__ import annotations

import os
from typing import Optional

# Groq's hosted lineup changes over time -- llama-3.3-70b-versatile is
# gone entirely as of this build. openai/gpt-oss-20b: a solid
# instruction-following size for classification/investigation tasks,
# without the larger 120b variant's cost/latency on every call. Kept
# here only as the last-resort default -- GROQ_MODEL_NAME in .env is
# the real, expected source, precisely so a future drift is a one-line
# config change, not a code change.
DEFAULT_MODEL = "openai/gpt-oss-20b"


def resolve_model_name(model_name: Optional[str] = None) -> str:
    from .llm_provider import model_override

    return model_name or model_override("pipeline") or os.getenv("GROQ_MODEL_NAME") or DEFAULT_MODEL


class _RotatingClient:
    """groq.Groq look-alike whose chat completions rotate across every
    configured key (GROQ_API_KEY_1, _2, ...) when one hits its limit."""

    def __init__(self, credentials):
        from .groq_rotation import RotatingCompletions
        from .llm_provider import sdk_client

        self.chat = type("Chat", (), {})()
        self.chat.completions = RotatingCompletions(credentials)
        self.models = sdk_client(credentials[0].value).models


def has_credentials() -> bool:
    """True when any key for the current provider (Groq or OpenRouter,
    see llm_provider.py) is configured, single or numbered."""
    from .groq_rotation import load_credentials
    from .llm_provider import key_variable

    return bool((os.getenv(key_variable()) or "").strip() or load_credentials())


def build_groq_client(api_key: Optional[str] = None):
    """Constructs a Groq client. An explicit api_key is used alone.
    Otherwise numbered keys (GROQ_API_KEY_1, _2, ... in .env or
    .env.groq-rotation) are rotated, falling back to GROQ_API_KEY.
    Raises RuntimeError if no key is configured -- fails fast at
    construction time rather than on the first real call."""
    from .groq_rotation import Credential, load_credentials
    from .llm_replay import current_mode, wrap_client

    from .llm_provider import key_variable, sdk_client

    if api_key:
        return wrap_client(sdk_client(api_key))
    credentials = load_credentials()
    single = (os.getenv(key_variable()) or "").strip()
    if single and single not in {c.value for c in credentials}:
        credentials = [Credential("PRIMARY", single)] + credentials
    if not credentials:
        if current_mode() == "replay":
            # Replay needs no key: every response comes from recordings.
            return wrap_client(None)
        raise RuntimeError(
            f"No API key set. Put {key_variable()} (or {key_variable()}_1, _2, ...) in .env -- see .env.example."
        )
    if len(credentials) == 1:
        # LLM_REPLAY_MODE=off (default) returns the plain client unchanged.
        return wrap_client(sdk_client(credentials[0].value))
    return wrap_client(_RotatingClient(credentials))


def validate_model(client, model_name: str) -> None:
    """Fails loudly if `model_name` isn't in Groq's current model
    lineup -- one cheap API call, so a drifted model name surfaces
    immediately and clearly instead of as a 404 the first time a real
    call actually needs it.

    Deliberately narrow: only a model-list call that *succeeds* but
    doesn't contain the configured model raises. A model-list call that
    itself fails (bad key, no network) is left alone -- that's the same
    failure mode a real call would hit, and callers already have their
    own established, tested contract for degrading gracefully on that
    (e.g. 03_question_mapping's GroqAmbiguityResolver.resolve() returns
    None rather than raising) -- this check must not become a second,
    stricter way to fail on exactly that case.
    """
    try:
        available = {m.id for m in client.models.list().data}
    except Exception as e:
        from .llm_monitoring import sanitize_text

        print(f"[warn] Could not verify model availability ({sanitize_text(e)}); skipping startup model check.")
        return
    if model_name not in available:
        from .llm_provider import OPENROUTER, current_provider, provider_label

        where = ("OPENROUTER_MODEL_NAME / OPENROUTER_EDITOR_MODEL_NAME in .env -- see https://openrouter.ai/models"
                 if current_provider() == OPENROUTER else
                 "GROQ_MODEL_NAME in .env -- see https://console.groq.com/docs/models")
        raise RuntimeError(
            f"Configured model '{model_name}' is not in {provider_label()}'s current model "
            f"lineup ({len(available)} models available). Update {where} for available models."
        )


def get_validated_groq_client(api_key: Optional[str] = None, model_name: Optional[str] = None, client=None):
    """Returns (client, model_name): a constructed (or injected, for
    tests -- pass `client`) Groq client with the configured model
    already validated against its live lineup. The one place every
    Groq-calling stage in this project should get its client from."""
    resolved_model = resolve_model_name(model_name)
    resolved_client = client if client is not None else build_groq_client(api_key)
    validate_model(resolved_client, resolved_model)
    return resolved_client, resolved_model


# Generous headroom for a tool-calling response whose JSON arguments
# include a multi-paragraph report_text -- observed in practice
# (04_gap_reporting_agent): a verbose response with no explicit cap
# occasionally got cut off mid-generation, and Groq rejects the
# resulting truncated JSON as a 400 "tool_use_failed" error rather than
# returning a shorter, well-formed response. Combined with a prompt
# nudge toward conciseness (that stage's SYSTEM_PROMPT), not a
# substitute for it -- a token cap alone can't stop a model from trying
# to write something long, only reduce how badly it gets cut off if it
# does.
#
# Not higher than this, though: Groq counts the reserved output against
# the per-minute token limit of the request itself, and rejects any
# single request whose input + max_tokens exceeds it (HTTP 413, no
# retry can fix it). Measured on a free-tier key, every chat model is
# limited to 8000 tokens/minute, so the earlier 4096 left under 3900
# tokens for system prompt + tools + slides + history -- less than one
# large topic's own slide text. The longest real response observed in
# this stage was 1791 tokens.
DEFAULT_CHAT_MAX_TOKENS = 2048


def get_validated_chat_groq(
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = DEFAULT_CHAT_MAX_TOKENS,
):
    """Returns a langchain_groq.ChatGroq instance for 04_gap_reporting_agent's
    tool-calling investigation loop, with the configured model validated
    against Groq's live lineup first via the same raw-client check
    get_validated_groq_client uses -- so a drifted model name fails
    loudly at startup here too, not as a LangChain-wrapped exception
    three tool calls into a real investigation."""
    from .groq_rotation import RotatingCompletions, load_credentials
    from .llm_provider import key_variable, provider_label
    from .llm_replay import current_mode, wrap_completions

    credentials = load_credentials(fallback_key=api_key or (os.getenv(key_variable()) or "").strip() or None)
    if api_key:
        # Explicit dependency injection takes precedence over file credentials.
        from .groq_rotation import Credential

        credentials = [Credential("PRIMARY", api_key)]
    resolved_model = resolve_model_name(model_name)
    from langchain_groq import ChatGroq

    if not credentials:
        if current_mode() == "replay":
            print("[groq] replay mode, no key: every response comes from recordings")
            return ChatGroq(model=resolved_model, api_key="replay-mode", temperature=temperature,
                            max_tokens=max_tokens, client=wrap_completions(None))
        raise RuntimeError(
            f"No API key configured. Set {key_variable()} (or {key_variable()}_1, _2, ...) in .env."
        )
    resolved_key = credentials[0].value
    validate_model(build_groq_client(resolved_key), resolved_model)

    adapter = RotatingCompletions(credentials)
    print(f"[llm] provider: {provider_label()}, model: {resolved_model}")
    print(f"[groq] {len(credentials)} configured key(s); quota independence unverified")
    print(f"[groq] monitoring: {adapter.monitor.path}")
    if current_mode() != "off":
        print(f"[groq] LLM_REPLAY_MODE={current_mode()}")
    # LLM_REPLAY_MODE=off (default) leaves the adapter unwrapped.
    return ChatGroq(model=resolved_model, api_key=resolved_key, temperature=temperature,
                    max_tokens=max_tokens, client=wrap_completions(adapter))
