"""agent.py tests: the routing loop, the max_iterations cap +
forced-conclusion behavior, and rate-limit retry/backoff -- all
deterministic, via a scripted fake chat model. Mirrors claude.md
Section 11's testing requirement (mock a 429, assert backoff/retry and
the clearly-marked failed report) and Section 12's cap test."""
from __future__ import annotations

import pytest

from ..src import agent as agent_module
from ..src.agent import MAX_ITERATIONS, run_topic_investigation
from .fixtures.mock_groq_responses import (
    FakeRateLimitError,
    ScriptedChatModel,
    ai_text,
    ai_tool_call,
    make_dossier,
    make_fake_context,
)


@pytest.fixture(autouse=True)
def _no_real_sleeping(monkeypatch):
    """agent.py deliberately paces real calls with time.sleep (both the
    per-step pacing delay and rate-limit backoff) -- none of that should
    slow down this fast, deterministic test file."""
    monkeypatch.setattr(agent_module.time, "sleep", lambda seconds: None)


def test_normal_completion_stops_as_soon_as_write_report_is_called():
    ctx = make_fake_context()
    model = ScriptedChatModel(
        [
            ai_tool_call("get_topic_slides", {"topic_id": 0}, "c1"),
            ai_tool_call(
                "write_report",
                {"topic_id": 0, "slide_ids_examined": [0, 1], "gap_type": "covered", "confidence": 0.9, "report_text": "all good"},
                "c2",
            ),
        ]
    )

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate topic 0")

    assert result["outcome"] == "completed"
    assert result["report"].gap_type == "covered"
    assert result["report"].confidence == 0.9
    assert result["n_tool_calls"] == 2
    assert model.call_count == 2  # stopped immediately -- no extra invoke after write_report


def test_plain_text_reply_is_nudged_back_instead_of_ending_the_investigation():
    ctx = make_fake_context()
    model = ScriptedChatModel(
        [
            ai_text("Let me think about this."),
            ai_tool_call(
                "write_report",
                {"topic_id": 0, "slide_ids_examined": [], "gap_type": "covered", "confidence": 0.5, "report_text": "ok"},
                "c1",
            ),
        ]
    )

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate")

    assert result["outcome"] == "completed"  # recovered after the nudge, did not crash or stop early


def test_hitting_max_iterations_forces_a_capped_confidence_conclusion():
    ctx = make_fake_context()
    # MAX_ITERATIONS non-terminal tool calls, then one more (forced-
    # conclusion) response that DOES call write_report with a
    # deliberately high confidence -- must be clamped to <= 0.4.
    non_terminal = [ai_tool_call("get_topic_slides", {"topic_id": 0}, f"c{i}") for i in range(MAX_ITERATIONS)]
    forced = ai_tool_call(
        "write_report",
        {"topic_id": 0, "slide_ids_examined": [], "gap_type": "shallow_coverage", "confidence": 0.95, "report_text": "cut short"},
        "cf",
    )
    model = ScriptedChatModel(non_terminal + [forced])

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate")

    assert result["outcome"] == "cap_hit"
    assert result["report"].confidence <= 0.4  # capped regardless of what the model sent
    assert model.call_count == MAX_ITERATIONS + 1


def test_hitting_max_iterations_without_any_write_report_call_produces_a_flagged_report():
    ctx = make_fake_context()
    non_terminal = [ai_tool_call("get_topic_slides", {"topic_id": 0}, f"c{i}") for i in range(MAX_ITERATIONS)]
    still_no_report = ai_tool_call("get_matched_questions", {"topic_id": 0}, "cf")  # ignores the forced-conclusion nudge
    model = ScriptedChatModel(non_terminal + [still_no_report])

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate")

    assert result["outcome"] == "cap_hit"
    assert result["report"].confidence == 0.0
    assert "cut short" in result["report"].report_text


class _FakeRateLimitErrorWithHeaders(Exception):
    """Reproduces Groq's real 429 shape: an exception carrying a
    .response with real rate-limit headers -- measured in practice
    (see agent.py's _retry_after_seconds docstring): a naive fixed
    guess was nowhere near the account's real retry-after value."""

    status_code = 429

    def __init__(self, retry_after_header: str):
        super().__init__("429 rate limited")
        self.response = type("FakeResponse", (), {"headers": {"retry-after": retry_after_header}})()


def test_retry_after_seconds_prefers_the_real_header_over_the_guessed_schedule():
    exc = _FakeRateLimitErrorWithHeaders("128")
    assert agent_module._retry_after_seconds(exc, attempt=1) == 128.0


def test_retry_after_seconds_falls_back_to_exponential_guess_without_a_header():
    exc = FakeRateLimitError("429, no headers here")
    assert agent_module._retry_after_seconds(exc, attempt=3) == 8.0  # 2**3


def test_rate_limit_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr(agent_module.time, "sleep", lambda seconds: None)  # no real delay in tests
    ctx = make_fake_context()
    model = ScriptedChatModel(
        [
            FakeRateLimitError("429 rate limited"),
            ai_tool_call(
                "write_report",
                {"topic_id": 0, "slide_ids_examined": [], "gap_type": "covered", "confidence": 0.8, "report_text": "ok"},
                "c1",
            ),
        ]
    )

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate")

    assert result["outcome"] == "completed"
    assert model.call_count == 2  # one failed attempt, one successful retry


class _FakeToolCallParseError(Exception):
    status_code = 400

    def __str__(self):
        return "Error code: 400 - tool_use_failed: Failed to parse tool call arguments as JSON"


def test_malformed_tool_call_json_is_nudged_and_retried_within_the_loop():
    # Reproduces a real failure hit against the actual Groq API: a
    # write_report call whose report_text was long enough to get cut
    # off mid-generation, making the JSON invalid. Groq surfaces this
    # as an HTTP 400 "tool_use_failed" -- distinct from a rate limit,
    # and retrying the *same* messages would just reproduce it, so this
    # must append a corrective nudge and continue, not blindly retry.
    ctx = make_fake_context()
    model = ScriptedChatModel(
        [
            _FakeToolCallParseError(),
            ai_tool_call(
                "write_report",
                {"topic_id": 0, "slide_ids_examined": [], "gap_type": "covered", "confidence": 0.8, "report_text": "concise now"},
                "c1",
            ),
        ]
    )

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate")

    assert result["outcome"] == "completed"
    assert result["report"].report_text == "concise now"
    assert model.call_count == 2  # one malformed attempt, one successful retry -- no backoff sleep needed


def test_malformed_tool_call_json_during_forced_conclusion_falls_back_to_flagged_report():
    ctx = make_fake_context()
    non_terminal = [ai_tool_call("get_topic_slides", {"topic_id": 0}, f"c{i}") for i in range(MAX_ITERATIONS)]
    model = ScriptedChatModel(non_terminal + [_FakeToolCallParseError(), _FakeToolCallParseError()])  # the shorter retry fails too

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate")

    assert result["outcome"] == "cap_hit"
    assert result["report"].confidence == 0.0
    assert "did not conclude" in result["report"].report_text or "cut short" in result["report"].report_text


def test_omission_claim_without_any_search_tool_call_is_rejected():
    # The exact fabrication pattern Phase 3 remediation targets: a
    # confident "not covered" / "found it in topic 79" style claim with
    # zero search_similar_slides/search_expanding_context calls
    # anywhere in the trace must be rejected, not accepted as final --
    # regardless of how specific-sounding the claim is.
    ctx = make_fake_context()
    model = ScriptedChatModel(
        [
            ai_tool_call(
                "write_report",
                {
                    "topic_id": 0,
                    "gap_type": "complete_omission",
                    "confidence": 0.9,
                    "report_text": "This concept is not covered here; I found it in topic 79 instead.",
                },
                "c1",
            ),
            ai_tool_call("search_similar_slides", {"query_text": "the concept in question"}, "c2"),
            ai_tool_call(
                "write_report",
                {
                    "topic_id": 0,
                    "gap_type": "complete_omission",
                    "confidence": 0.9,
                    "report_text": "Confirmed via search: this concept is not covered anywhere in the deck.",
                },
                "c3",
            ),
        ]
    )

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate")

    assert result["outcome"] == "completed"
    assert result["report"].gap_type == "complete_omission"
    assert model.call_count == 3  # the first write_report was rejected, forcing the search + retry


def test_forced_conclusion_omission_claim_without_search_is_discarded_not_accepted():
    ctx = make_fake_context()
    non_terminal = [ai_tool_call("get_topic_slides", {"topic_id": 0}, f"c{i}") for i in range(MAX_ITERATIONS)]
    forced_omission = ai_tool_call(
        "write_report",
        {"topic_id": 0, "gap_type": "complete_omission", "confidence": 0.9, "report_text": "Not covered anywhere."},
        "cf",
    )
    model = ScriptedChatModel(non_terminal + [forced_omission])

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate")

    assert result["outcome"] == "cap_hit"
    assert result["report"].gap_type == "shallow_coverage"  # the omission claim was discarded, not accepted
    assert result["report"].confidence == 0.0


def test_invalid_gap_type_is_rejected_and_retried_not_crashed():
    ctx = make_fake_context()
    model = ScriptedChatModel(
        [
            ai_tool_call(
                "write_report",
                {"topic_id": 0, "gap_type": "not_a_real_gap_type", "confidence": 0.5, "report_text": "x"},
                "c1",
            ),
            ai_tool_call(
                "write_report",
                {"topic_id": 0, "gap_type": "covered", "confidence": 0.5, "report_text": "fixed"},
                "c2",
            ),
        ]
    )

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate")

    assert result["outcome"] == "completed"
    assert result["report"].gap_type == "covered"
    assert result["report"].report_text == "fixed"
    assert model.call_count == 2  # rejected once, then a valid retry


def test_assigned_and_discovered_slide_ids_come_from_real_tracking_not_the_model():
    # write_report's own arguments no longer even include a slide-ids
    # field (a model self-report could claim slides it never looked
    # at) -- assigned_slide_ids must come from this topic's own known
    # range (ctx), and discovered_slide_ids from the real return value
    # of an actual search tool call, tracked as it happens.
    dossier = make_dossier(topic_id=0, slide_ids=[10, 11, 12], window_text="assigned content")
    ctx = make_fake_context(dossiers=[dossier])
    model = ScriptedChatModel(
        [
            ai_tool_call("search_similar_slides", {"query_text": "anything", "top_k": 3}, "c1"),
            ai_tool_call(
                "write_report",
                {"topic_id": 0, "gap_type": "covered", "confidence": 0.9, "report_text": "fine"},
                "c2",
            ),
        ]
    )

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate")

    assert result["report"].assigned_slide_ids == [10, 11, 12]
    assert len(result["report"].discovered_slide_ids) > 0
    assert all(isinstance(sid, int) for sid in result["report"].discovered_slide_ids)


def test_rate_limit_exhausted_produces_a_clearly_marked_failed_report(monkeypatch):
    monkeypatch.setattr(agent_module.time, "sleep", lambda seconds: None)
    ctx = make_fake_context()
    model = ScriptedChatModel([FakeRateLimitError("429") for _ in range(agent_module.MAX_RATE_LIMIT_RETRIES)])

    result = run_topic_investigation(model, ctx, topic_id=3, kickoff_message="investigate")

    assert result["outcome"] == "rate_limit_failed"
    assert result["report"].confidence == 0.0
    assert result["report"].topic_id == 3
    assert "rate limit" in result["report"].report_text.lower()
    assert model.call_count == agent_module.MAX_RATE_LIMIT_RETRIES  # never crashed the whole run


def test_oversized_request_drops_earlier_tool_results_and_continues():
    """A provider with a small per-request limit rejects the grown
    conversation outright. That must not crash the run (it used to
    abort every remaining topic): earlier tool results are dropped,
    keeping the topic's own slides, and the investigation carries on."""
    from common.groq_rotation import GroqRequestTooLarge

    dossier = make_dossier(topic_id=0, slide_ids=[0, 1], window_text="the topic's own slides")
    ctx = make_fake_context(dossiers=[dossier])
    seen = []

    class _Recording(ScriptedChatModel):
        def invoke(self, messages):
            seen.append([m.content for m in messages if m.type == "tool"])
            return super().invoke(messages)

    model = _Recording(
        [
            ai_tool_call("get_topic_slides", {"topic_id": 0}, "c1"),
            ai_tool_call("search_similar_slides", {"query_text": "x"}, "c2"),
            ai_tool_call("get_slides", {"slide_ids": [5]}, "c3"),
            GroqRequestTooLarge("too large"),
            ai_tool_call("write_report", {"topic_id": 0, "gap_type": "covered", "confidence": 0.8, "report_text": "ok"}, "c4"),
        ]
    )

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate topic 0")

    assert result["outcome"] == "completed"
    before, after = seen[3], seen[4]
    assert len(before) == len(after) == 3
    assert after[0] == before[0] and "the topic's own slides" in after[0]  # own slides kept
    assert after[1] == agent_module.ELIDED_TOOL_RESULT  # earlier search dropped
    assert after[2] == before[2]  # most recent round kept
    assert result["report"].discovered_slide_ids  # telemetry survives the drop


def test_oversized_request_with_nothing_left_to_drop_fails_only_that_topic():
    from common.groq_rotation import GroqRequestTooLarge

    ctx = make_fake_context()
    model = ScriptedChatModel([GroqRequestTooLarge("too large")])

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate topic 0")

    assert result["outcome"] == "request_too_large"
    assert result["report"].confidence == 0.0


def test_model_is_told_when_it_reaches_its_last_step_and_can_conclude_uncapped():
    """Nine searches then a report on the tenth step: the model is
    warned before that step, and a report written there is a normal
    completion with the model's own confidence, not a capped one."""
    ctx = make_fake_context()
    seen_last_messages = []

    class _Recording(ScriptedChatModel):
        def invoke(self, messages):
            seen_last_messages.append(messages[-1].content)
            return super().invoke(messages)

    searches = [ai_tool_call("search_similar_slides", {"query_text": f"q{i}"}, f"c{i}") for i in range(MAX_ITERATIONS - 1)]
    final = ai_tool_call(
        "write_report", {"topic_id": 0, "gap_type": "complete_omission", "confidence": 0.85, "report_text": "searched, nothing"}, "cf"
    )
    model = _Recording(searches + [final])

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate topic 0")

    assert [m == agent_module.LAST_STEP_NOTICE for m in seen_last_messages] == [False] * (MAX_ITERATIONS - 1) + [True]
    assert result["outcome"] == "completed"
    assert result["report"].confidence == 0.85


def test_truncated_forced_conclusion_gets_one_shorter_retry():
    ctx = make_fake_context()
    non_terminal = [ai_tool_call("get_topic_slides", {"topic_id": 0}, f"c{i}") for i in range(MAX_ITERATIONS)]
    short = ai_tool_call("write_report", {"topic_id": 0, "gap_type": "covered", "confidence": 0.9, "report_text": "short"}, "w")
    model = ScriptedChatModel(non_terminal + [_FakeToolCallParseError(), short])

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate")

    assert result["outcome"] == "cap_hit"
    assert result["report"].report_text == "short" and result["report"].confidence == 0.4  # capped, not lost


# --- Malformed tool calls seen through OpenRouter (Dec 2026 full run) --------
# Some providers return gpt-oss tool calls with garbled argument names
# ('query_text!!', 'topic!<|constrain|>json...') instead of an HTTP 400. Each
# of these used to abandon the whole topic with no report.

def _report_call(call_id, **args):
    return ai_tool_call("write_report", {"topic_id": 0, "gap_type": "covered", "confidence": 0.8,
                                         "report_text": "fine", **args}, call_id)


def test_tool_called_with_garbled_argument_names_gets_the_error_back_not_a_crash():
    ctx = make_fake_context()
    model = ScriptedChatModel([
        ai_tool_call("search_similar_slides", {"query_text!!": "unshare", "top_k!": 5}, "c1"),
        ai_tool_call("get_topic_slides", {"topic!<|constrain|>json": 0}, "c2"),
        _report_call("c3"),
    ])

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate")

    assert result["outcome"] == "completed" and result["report"].report_text == "fine"
    assert model.call_count == 3


def test_write_report_missing_gap_type_is_rejected_and_retried():
    ctx = make_fake_context()
    model = ScriptedChatModel([
        ai_tool_call("write_report", {"topic_id": 0, "confidence": 0.8, "report_text": "no type"}, "c1"),
        _report_call("c2"),
    ])

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate")

    assert result["outcome"] == "completed" and result["report"].gap_type == "covered"


class _FakeForwardedGroqToolError(Exception):
    status_code = 400

    def __str__(self):
        return ("Error code: 400 - {'error': {'message': \"Upstream error from Groq: Tool call validation failed: "
                "tool call validation failed: attempted to call tool 'get_topic_slides' which does not match request.tool_choice\"}}")


def test_tool_validation_error_forwarded_by_openrouter_is_retried():
    ctx = make_fake_context()
    model = ScriptedChatModel([_FakeForwardedGroqToolError(), _report_call("c1")])

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate")

    assert result["outcome"] == "completed" and model.call_count == 2


# --- Omission claims checked against unread matching slides -----------------

def _evidence_ctx():
    from .fixtures.mock_groq_responses import QuestionMatch, make_fake_deck

    deck = make_fake_deck(10)
    q = "How many sensitive instructions?"
    # Slide 8 answers q; the topic only owns slides 0-2.
    vectors = {s.raw_text: [1.0, 0.0, 0.0] if s.slide_id == 8 else [0.0, 1.0, 0.0] for s in deck.slides}
    vectors[q] = [1.0, 0.0, 0.0]
    dossier = make_dossier(0, [0, 1, 2], "own slides",
                           matched_questions=[QuestionMatch(question=q, score=0.8, method="semantic", best_slide_id=1)])
    return make_fake_context(deck=deck, dossiers=[dossier], vectors_by_text=vectors, found_threshold=0.6)


def _omission_report(call_id, verdict="complete_omission"):
    return ai_tool_call("write_report", {"topic_id": 0, "gap_type": verdict, "confidence": 0.8, "report_text": "x",
                                         "question_verdicts": [{"n": 1, "verdict": verdict}]}, call_id)


def test_omission_with_an_unread_matching_slide_is_sent_back_to_read_it():
    ctx = _evidence_ctx()
    model = ScriptedChatModel([
        ai_tool_call("search_similar_slides", {"query_text": "sensitive instructions"}, "c0"),  # lists slide 8, doesn't read it
        _omission_report("c1"),
        ai_tool_call("get_slides", {"slide_ids": [8]}, "c2"),
        _omission_report("c3", verdict="covered"),
    ])

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate")

    assert result["outcome"] == "completed" and result["report"].gap_type == "covered"
    challenge = model.received[2][-1]
    assert "unverified_omission" in challenge.content and '"slide_id": 8' in challenge.content


def test_omission_is_accepted_once_the_matching_slide_was_read():
    ctx = _evidence_ctx()
    model = ScriptedChatModel([
        ai_tool_call("search_similar_slides", {"query_text": "sensitive instructions"}, "c0"),
        ai_tool_call("get_slides", {"slide_ids": [8]}, "c1"),
        _omission_report("c2"),  # read it and still disagrees: the model's call
    ])

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate")

    assert result["outcome"] == "completed" and result["report"].gap_type == "complete_omission"
    assert model.call_count == 3


def test_forced_conclusion_omission_with_unread_matching_slide_is_marked_unverified(monkeypatch):
    monkeypatch.setattr(agent_module, "MAX_ITERATIONS", 2)
    ctx = _evidence_ctx()
    model = ScriptedChatModel([
        ai_tool_call("search_similar_slides", {"query_text": "sensitive instructions"}, "c0"),
        ai_tool_call("get_topic_slides", {"topic_id": 0}, "c1"),
        _omission_report("c2"),  # the forced conclusion
    ])

    result = run_topic_investigation(model, ctx, topic_id=0, kickoff_message="investigate")

    assert result["outcome"] == "cap_hit"
    assert result["report"].confidence <= agent_module.UNVERIFIED_OMISSION_CONFIDENCE
    assert "Unverified" in result["report"].report_text and "slides 9" in result["report"].report_text
