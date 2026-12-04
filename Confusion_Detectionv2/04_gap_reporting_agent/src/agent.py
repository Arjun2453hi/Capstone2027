"""agent.py — builds and runs one topic's investigation loop.

**Deviation from claude.md Section 3, flagged explicitly**: the spec
names `create_tool_calling_agent` + `AgentExecutor` as the agent
framework. Both were removed from LangChain in the 1.0 rewrite (this
project installed langchain 1.3.18 -- current at build time) in favor
of LangGraph-based agents. Rather than pin an old, unmaintained
LangChain version to match a spec written against a now-superseded API
-- exactly the kind of stale-assumption bug this project has already
hit twice (Groq's model lineup, this stage's own claude.md assuming a
"common/llm_client.py" that didn't exist yet) -- this hand-rolls the
same loop directly against `ChatGroq.bind_tools()`. This isn't a
compromise: claude.md Section 8 already describes the orchestrator as
"the dumb dispatcher... look at which tool the model chose to call and
route accordingly," which a hand-rolled loop matches more directly than
either the removed AgentExecutor or LangGraph's create_react_agent
(neither has an obvious "this specific tool is terminal" concept built
in). LangSmith tracing still works transparently -- it instruments
every ChatGroq call made through langchain-core, with no dependency on
AgentExecutor specifically.
"""
from __future__ import annotations

import json
import time

import numpy as np
from typing import List, Optional
from uuid import uuid4

from common.groq_rotation import GroqRequestTooLarge
from common.llm_monitoring import invoke_monitored

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import TypeAdapter, ValidationError

from .prompts import FORCED_CONCLUSION_NUDGE, SYSTEM_PROMPT
from .schema import UNMATCHED_TOPIC_ID, GapReport, QuestionVerdict, group_gap_type
from .tools import InvestigationContext, build_tools

MAX_ITERATIONS = 10  # claude.md Section 3: AgentExecutor(max_iterations=10) -- same cap, hand-rolled
MAX_RATE_LIMIT_RETRIES = 5  # claude.md Section 11: "e.g. 3 attempts" -- raised after measuring the real backoff needed

# A per-minute limit clears in under a minute. A wait longer than this
# is a per-day quota: measured on a real run, Groq asked for ~640s on
# every attempt once the daily token limit was reached, so 5 retries
# would have spent ~50 minutes per topic only to fail anyway.
MAX_RATE_LIMIT_WAIT_SECONDS = 120.0

# Remediation (Phase 3): the agent must not claim a concept is missing
# from the deck without having actually searched for it. Checked
# against both gap_type and report_text -- a model could technically
# set gap_type="shallow_coverage" while still asserting in prose that
# some specific concept is "not covered," which is the same unverified
# claim under a different label.
SEARCH_TOOL_NAMES = {"search_similar_slides", "search_expanding_context"}
OMISSION_KEYWORDS = [
    "not covered",
    "not addressed",
    "omitted",
    "completely absent",
    "does not cover",
    "doesn't cover",
    "no mention of",
    "not mentioned",
    "isn't covered",
    "isn't addressed",
    "not present in",
    "not found in the slides",
]
OMISSION_GUARD_NUDGE = (
    "You claimed something is not covered, omitted, or missing, but you haven't made any "
    "search_similar_slides or search_expanding_context call in this investigation yet. You "
    "must actually search before concluding something is missing -- it may exist elsewhere "
    "in the deck, or just outside this topic's slide range. Investigate further with one of "
    "those tools, then call write_report again."
)


UNREAD_EVIDENCE_TOP_K = 3
UNVERIFIED_OMISSION_CONFIDENCE = 0.3


def _unread_evidence(ctx, report, read_slide_ids) -> dict:
    """For each question the report calls a complete omission: deck slides
    that match it at least as well as this run's adaptive found_threshold
    (the same bar search_expanding_context uses for "found") but that the
    investigation never read. Plain retrieval, no LLM. Measured on the real
    deck: a part covering slides 90-98 called "how many sensitive but
    unprivileged instructions did x86 have" an omission; slide 104 says 17."""
    if ctx is None or getattr(ctx, "deck_embeddings", None) is None or not len(ctx.deck_embeddings):
        return {}
    read = set(read_slide_ids)
    slides = [s for s in ctx.deck.slides if s.raw_text.strip()]
    found = {}
    for v in report.question_verdicts or []:
        if v.verdict != "complete_omission":
            continue
        q = ctx.embed(v.question)
        norm = float(np.linalg.norm(q)) or 1.0
        scored = sorted(((float(ctx.deck_embeddings[s.slide_id] @ q) / norm, s) for s in slides),
                        key=lambda pair: pair[0], reverse=True)[:UNREAD_EVIDENCE_TOP_K]
        unread = [{"slide_id": s.slide_id, "title": s.title, "score": round(score, 3)}
                  for score, s in scored if score >= ctx.found_threshold and s.slide_id not in read]
        if unread:
            found[v.question] = unread
    return found


def _claims_unverified_omission(gap_type: str, report_text: str) -> bool:
    if gap_type == "complete_omission":
        return True
    lowered = (report_text or "").lower()
    return any(kw in lowered for kw in OMISSION_KEYWORDS)


def _is_rate_limit_error(exc: Exception) -> bool:
    try:
        from groq import RateLimitError as GroqRateLimitError

        if isinstance(exc, GroqRateLimitError):
            return True
    except ImportError:
        pass
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    return status == 429 or "429" in str(exc) or "rate_limit" in str(exc).lower()


def _retry_after_seconds(exc: Exception, attempt: int) -> float:
    """Prefer Groq's own real retry-after response header (claude.md
    Section 11: "Groq returns a standard HTTP 429 with retry-after
    information") over a fixed guessed exponential schedule -- measured
    in practice on a real 24-topic run: a naive 2s/4s guess was nowhere
    near enough for the account's actual per-minute quota, and every
    topic after the first two failed as a result. Falls back to
    exponential backoff only when the header genuinely isn't present."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is not None:
        raw_ms = headers.get("retry-after-ms")
        if raw_ms is not None:
            try:
                return float(raw_ms) / 1000
            except ValueError:
                pass
        raw = headers.get("retry-after")
        if raw is not None:
            try:
                return float(raw)
            except ValueError:
                pass
    return float(2**attempt)


def _is_tool_call_parse_error(exc: Exception) -> bool:
    """Groq returns HTTP 400 "tool_use_failed" when the model's own
    generated tool-call arguments aren't valid JSON -- observed in
    practice when report_text is long enough that generation gets cut
    off mid-string. Distinct from a rate limit: retrying the *same*
    messages would just reproduce the same truncation, so this needs a
    corrective nudge, not a backoff."""
    status = getattr(exc, "status_code", None)
    text = str(exc)
    # "output_parse_failed": Groq could not parse the model's output at all
    # (seen with an empty failed_generation). Same remedy: ask again.
    # "Tool call validation failed": the model called a tool other than the
    # forced one, or with malformed arguments -- also how Groq phrases it when
    # OpenRouter forwards Groq's error ("Upstream error from Groq: ...").
    return status == 400 and any(marker in text for marker in (
        "tool_use_failed", "Failed to parse tool call", "output_parse_failed", "could not be parsed",
        "Tool call validation failed"))


TOOL_CALL_PARSE_ERROR_NUDGE = (
    "Your last tool call could not be parsed as valid JSON -- most likely it was too long "
    "and got truncated mid-generation. Call write_report again with report_text under 150 "
    "words, and question_verdicts citing questions by number ({\"n\": 1, \"verdict\": ...}), "
    "not by their full text."
)


ELIDED_TOOL_RESULT = json.dumps(
    {"elided": "Removed to keep the request within the provider's size limit. Call the tool again if you still need it."}
)


def _elide_old_tool_results(messages: List) -> bool:
    """The whole conversation is resent on every step, so it only
    grows; a provider with a small per-request token limit eventually
    rejects it outright (GroqRequestTooLarge -- retrying the same
    messages can never succeed). Drops the content of every earlier
    tool result except the two the rest of the investigation depends
    on: the first one (the topic's own slides) and the most recent
    round. Returns False if there was nothing left to drop."""
    tool_rows = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
    last_ai_row = max((i for i, m in enumerate(messages) if isinstance(m, AIMessage)), default=-1)
    elided_any = False
    for i in tool_rows[1:]:
        if i > last_ai_row or messages[i].content == ELIDED_TOOL_RESULT:
            continue
        messages[i] = ToolMessage(content=ELIDED_TOOL_RESULT, tool_call_id=messages[i].tool_call_id)
        elided_any = True
    return elided_any


def _request_too_large_report(topic_id: int, assigned_slide_ids: List[int], discovered_slide_ids: List[int]) -> GapReport:
    return GapReport(
        topic_id=topic_id,
        assigned_slide_ids=assigned_slide_ids,
        discovered_slide_ids=sorted(set(discovered_slide_ids)),
        gap_type="shallow_coverage",
        confidence=0.0,
        report_text=(
            "Investigation failed because the request exceeded the provider's per-request size "
            "limit even after dropping earlier tool results; this is not a content judgment."
        ),
    )


# Sent before the last regular step. The system prompt states the step
# budget once, up front, but the model does not count its own calls:
# measured on the real deck, the parts that hit the cap were mostly the
# ones with a real gap -- the agent kept searching for content that is
# not in the deck until the budget ran out, and its (correct) finding
# was then capped at confidence 0.4 as "cut short". Nine steps of
# searching is an investigation, not a cut-short one; this lets the
# model conclude it on its own terms. The forced-conclusion path and
# its confidence cap still apply if it ignores this.
LAST_STEP_NOTICE = (
    "This is your last tool call before the step limit. Call write_report now, based on "
    "everything you have gathered. Searches that found nothing relevant are evidence too: "
    "say what you searched for and set confidence according to how thoroughly you checked."
)


def _bind_forcing_report(chat_model, tools):
    """The same tools, but the model MUST call write_report (Groq
    tool_choice). Used on the last step and the forced conclusion: asked
    nicely, the model sometimes made one more search instead, and the
    topic ended with an empty confidence-0 report (seen on 3 of 13 topics
    of a new deck). A model wrapper without tool_choice support (test
    fakes) falls back to plain binding."""
    try:
        return chat_model.bind_tools(tools, tool_choice="write_report")
    except TypeError:
        return chat_model.bind_tools(tools)


def _invoke_with_retry(model_with_tools, messages, topic_label: str, *, topic_id=None, invocation_number=None):
    """Exponential backoff on a detected rate limit (claude.md Section
    11): detect specifically, retry a small bounded number of times,
    logged clearly each attempt -- never silently and never
    infinitely.

    This is the ONLY real Groq call site in this stage's investigation
    loop -- confirmed by review: none of the 5 tools (tools.py) make
    their own Groq call. search_expanding_context/search_similar_slides
    call ctx.embed(), which goes to the injected embedding model (a
    local sentence-transformers/BGE model, no network call at all), not
    Groq. The only OTHER real Groq call in this whole stage is
    common/llm_client.py's one-time startup model-list validation
    (get_validated_chat_groq), which runs once per orchestrator run
    (not per topic) and already degrades gracefully on its own failure
    (warns and skips validation, never raises) -- it doesn't need this
    same retry/backoff treatment since it isn't on the per-investigation
    critical path.
    """
    request_id = uuid4().hex
    for attempt in range(1, MAX_RATE_LIMIT_RETRIES + 1):
        try:
            return invoke_monitored(
                model_with_tools, messages, topic_id=topic_id, topic_attempt=1,
                invocation_number=invocation_number, application_retry_attempt=attempt,
                request_id=request_id,
            )
        except Exception as e:
            if not _is_rate_limit_error(e) or attempt == MAX_RATE_LIMIT_RETRIES:
                raise
            wait = _retry_after_seconds(e, attempt)
            if wait > MAX_RATE_LIMIT_WAIT_SECONDS:
                print(f"[warn] rate limit on {topic_label} needs a {wait:.0f}s wait -- daily quota exhausted, not retrying")
                raise
            print(f"[warn] rate limit hit on {topic_label} -- waiting {wait:.1f}s, attempt {attempt}/{MAX_RATE_LIMIT_RETRIES}")
            time.sleep(wait)
    raise RuntimeError("unreachable")  # the loop above always returns or re-raises


def _rate_limit_failed_report(topic_id: int, assigned_slide_ids: List[int], discovered_slide_ids: List[int], when: str) -> GapReport:
    return GapReport(
        topic_id=topic_id,
        assigned_slide_ids=assigned_slide_ids,
        discovered_slide_ids=discovered_slide_ids,
        gap_type="shallow_coverage",
        confidence=0.0,
        report_text=(
            f"Investigation failed due to persistent Groq rate limiting {when} "
            f"after {MAX_RATE_LIMIT_RETRIES} retries; this is not a content judgment."
        ),
    )


def _extract_discovered_slide_ids(tool_name: str, result) -> List[int]:
    """Real telemetry, not a model self-report: pulls the actual
    slide_ids a tool's result actually returned. Only
    search_expanding_context, search_similar_slides and get_slides
    contribute here
    -- get_topic_slides returns the topic's ASSIGNED range (tracked
    separately, from ctx, not from tool output) and
    get_matched_questions/write_report don't reference slides at all."""
    if tool_name == "search_expanding_context" and isinstance(result, dict):
        return [sid for sid in result.get("window_slide_ids", []) if isinstance(sid, int)]
    if tool_name in ("search_similar_slides", "get_slides") and isinstance(result, list):
        return [item["slide_id"] for item in result if isinstance(item, dict) and "slide_id" in item and "error" not in item]
    return []


def _snap_verdicts(verdicts, known_questions):
    """Point each verdict at the real question it is about: the model
    sometimes paraphrases or trims the question text."""
    import difflib

    if not known_questions:
        return verdicts
    lowered = {q.lower(): q for q in known_questions}
    out = []
    for v in verdicts:
        match = lowered.get(v.question.strip().lower()) or next(
            iter(difflib.get_close_matches(v.question, known_questions, n=1, cutoff=0.6)), None)
        out.append(QuestionVerdict(question=match or v.question, verdict=v.verdict))
    return out


def _known_questions(ctx, topic_id: int) -> List[str]:
    if ctx is None:
        return []
    if topic_id == UNMATCHED_TOPIC_ID:
        return [getattr(u, "question", u) for u in (getattr(ctx, "unmatched_questions", None) or [])]
    dossier = (getattr(ctx, "dossiers_by_id", None) or {}).get(topic_id)
    return [getattr(m, "question", m) for m in (dossier.matched_questions if dossier else [])]


def _build_report(topic_id: int, args: dict, assigned_slide_ids: List[int], discovered_slide_ids: List[int],
                  ctx=None, require_verdicts: bool = True) -> GapReport:
    # The investigation's own topic_id is authoritative: a model that
    # writes the wrong topic_id must not file its report under another topic.
    # TypeAdapter raises ValidationError on malformed verdicts, which the
    # loop turns into a retry nudge like any other bad argument.
    known = _known_questions(ctx, topic_id)
    raw = []
    for v in args.get("question_verdicts") or []:
        if isinstance(v, dict) and "question" not in v and v.get("n") is not None:
            try:
                n = int(v["n"])
            except (TypeError, ValueError):
                raise ValueError(f"question_verdicts: 'n' must be a question number, got {v['n']!r}")
            if not 1 <= n <= len(known):
                raise ValueError(f"question_verdicts: question number {n} is not in the list (1-{len(known)})")
            v = {"question": known[n - 1], "verdict": v.get("verdict")}
        raw.append(v)
    verdicts = TypeAdapter(List[QuestionVerdict]).validate_python(raw)
    verdicts = _snap_verdicts(verdicts, known)
    gap_type = args["gap_type"]
    if topic_id == UNMATCHED_TOPIC_ID and not verdicts and require_verdicts:
        # pydantic's ValidationError is a ValueError: both become a retry nudge.
        raise ValueError("The unmatched-questions report needs question_verdicts: one "
                         '{"question": ..., "verdict": ...} entry per question.')
    if verdicts:
        # The report's verdict is derived from the per-question ones by
        # plain code, so it cannot disagree with them.
        gap_type = group_gap_type(verdicts, topic_id)
    return GapReport(
        topic_id=topic_id,
        assigned_slide_ids=assigned_slide_ids,
        discovered_slide_ids=sorted(set(discovered_slide_ids)),
        gap_type=gap_type,
        confidence=args["confidence"],
        report_text=args["report_text"],
        question_verdicts=verdicts,
        slide_refs="number",
    )


def run_topic_investigation(chat_model, ctx: InvestigationContext, topic_id: int, kickoff_message: str) -> dict:
    """Runs one topic's fresh, isolated investigation -- no memory
    shared with any other topic (claude.md Section 5). Returns
    {"report": GapReport, "outcome": "completed" | "cap_hit" |
    "rate_limit_failed" | "request_too_large", "n_tool_calls": int}."""
    tools = build_tools(ctx, own_topic_id=topic_id)
    tool_lookup = {t.name: t for t in tools}
    model_with_tools = chat_model.bind_tools(tools)
    must_report = _bind_forcing_report(chat_model, tools)

    dossier = ctx.dossiers_by_id.get(topic_id)
    assigned_slide_ids: List[int] = list(dossier.slide_ids) if dossier is not None else []
    discovered_slide_ids: List[int] = []
    search_tool_calls_made = 0
    read_slide_ids: List[int] = []  # slides read in full with get_slides (any part of the deck)
    evidence_checked = False

    messages: List = [
        SystemMessage(content=SYSTEM_PROMPT.format(MAX_STEPS=MAX_ITERATIONS)),
        HumanMessage(content=kickoff_message),
    ]
    topic_label = f"topic {topic_id}"

    for step in range(1, MAX_ITERATIONS + 1):
        if step == MAX_ITERATIONS:
            messages.append(HumanMessage(content=LAST_STEP_NOTICE))
        try:
            response: AIMessage = _invoke_with_retry(
                must_report if step == MAX_ITERATIONS else model_with_tools,
                messages, topic_label, topic_id=topic_id, invocation_number=step
            )
        except Exception as e:
            if _is_rate_limit_error(e):
                return {
                    "report": _rate_limit_failed_report(topic_id, assigned_slide_ids, discovered_slide_ids, f"at step {step}"),
                    "outcome": "rate_limit_failed",
                    "n_tool_calls": step - 1,
                }
            if _is_tool_call_parse_error(e):
                print(f"[warn] malformed tool-call JSON on {topic_label}, step {step} -- asking for a more concise retry")
                messages.append(HumanMessage(content=TOOL_CALL_PARSE_ERROR_NUDGE))
                continue
            if isinstance(e, GroqRequestTooLarge):
                if _elide_old_tool_results(messages):
                    print(f"[warn] request too large on {topic_label}, step {step} -- dropped earlier tool results, retrying")
                    continue
                return {
                    "report": _request_too_large_report(topic_id, assigned_slide_ids, discovered_slide_ids),
                    "outcome": "request_too_large",
                    "n_tool_calls": step - 1,
                }
            raise

        messages.append(response)
        tool_calls = getattr(response, "tool_calls", None) or []

        write_report_call = next((c for c in tool_calls if c["name"] == "write_report"), None)
        if write_report_call is not None:
            args = write_report_call["args"]
            if _claims_unverified_omission(args.get("gap_type", ""), args.get("report_text", "")) and search_tool_calls_made == 0:
                print(f"[warn] {topic_label}: rejected an unverified omission claim (no search tool calls made yet)")
                # Respond to the pending tool_call_id with a rejection
                # (not a duplicate AIMessage) -- every tool_call in an
                # AIMessage needs a matching ToolMessage response before
                # the next AIMessage, or the API rejects the next call.
                messages.append(
                    ToolMessage(
                        content=json.dumps({"error": "rejected", "reason": OMISSION_GUARD_NUDGE}),
                        tool_call_id=write_report_call["id"],
                    )
                )
                continue
            try:
                report = _build_report(topic_id, args, assigned_slide_ids, discovered_slide_ids, ctx=ctx)
            except (ValueError, KeyError, TypeError) as e:  # ValueError includes pydantic ValidationError; KeyError: a missing argument
                # e.g. an invalid gap_type -- GapReportArgs types it as
                # a plain str (the tool schema can't express the
                # Literal constraint as a hard reject), so this is
                # where an invalid value actually surfaces. Reject and
                # retry, same shape as the other corrective nudges --
                # must not crash the whole investigation over one bad
                # argument.
                print(f"[warn] {topic_label}: write_report arguments failed validation -- asking for a retry")
                messages.append(
                    ToolMessage(
                        content=json.dumps({"error": "invalid_arguments", "reason": str(e)}),
                        tool_call_id=write_report_call["id"],
                    )
                )
                continue
            if not evidence_checked:
                evidence_checked = True  # once per investigation: the model may still disagree after reading
                # Only slides whose text the model saw count as read: its own range and get_slides.
                # Search results give ids, titles and scores, not the slide text.
                unread = _unread_evidence(ctx, report, assigned_slide_ids + read_slide_ids)
                if unread:
                    print(f"[warn] {topic_label}: omission claimed for {len(unread)} question(s) with unread matching slides -- asking to read them first")
                    messages.append(ToolMessage(
                        content=json.dumps({
                            "error": "unverified_omission",
                            "reason": ("These questions were marked complete_omission, but the deck has closely matching "
                                       "slides you have not read. Read them with get_slides, then call write_report again "
                                       "with your verdicts updated to what those slides actually say."),
                            "unread_matching_slides": unread}),
                        tool_call_id=write_report_call["id"]))
                    continue
            return {"report": report, "outcome": "completed", "n_tool_calls": step}

        if not tool_calls:
            # Plain-text reply instead of a tool call -- nudge back
            # toward the checklist rather than silently treating a
            # non-terminal message as the end of the investigation.
            messages.append(HumanMessage(content="Continue your investigation, or call write_report to conclude."))
            continue

        for call in tool_calls:
            tool_fn = tool_lookup.get(call["name"])
            if tool_fn is None:
                result = {"error": f"unknown tool {call['name']}"}
            else:
                try:
                    result = tool_fn.invoke(call["args"])
                except (ValueError, KeyError, TypeError) as e:  # ValueError includes pydantic ValidationError
                    # Malformed arguments, e.g. garbled names like "query_text!!" that some
                    # providers return for gpt-oss: tell the model and let it call again,
                    # instead of abandoning the whole topic.
                    print(f"[warn] {topic_label}: {call['name']} called with invalid arguments -- returned the error to the model")
                    result = {"error": "invalid_arguments",
                              "reason": f"{type(e).__name__}: {str(e)[:300]}",
                              "hint": "Call the tool again using exactly the argument names in its schema."}
            if call["name"] in SEARCH_TOOL_NAMES:
                search_tool_calls_made += 1
            discovered_slide_ids.extend(_extract_discovered_slide_ids(call["name"], result))
            if call["name"] == "get_slides" and isinstance(result, list):
                read_slide_ids.extend(r["slide_id"] for r in result if isinstance(r, dict) and isinstance(r.get("slide_id"), int))
            messages.append(ToolMessage(content=json.dumps(result, default=str), tool_call_id=call["id"]))

    # Hit MAX_ITERATIONS without the model calling write_report on its own.
    messages.append(HumanMessage(content=FORCED_CONCLUSION_NUDGE))
    response = None
    try:
        response = _invoke_with_retry(
            must_report, messages, topic_label, topic_id=topic_id, invocation_number=MAX_ITERATIONS + 1
        )
    except Exception as e:
        if _is_rate_limit_error(e):
            return {
                "report": _rate_limit_failed_report(
                    topic_id, assigned_slide_ids, discovered_slide_ids, "during forced conclusion"
                ),
                "outcome": "rate_limit_failed",
                "n_tool_calls": MAX_ITERATIONS,
            }
        if not (_is_tool_call_parse_error(e) or isinstance(e, GroqRequestTooLarge)):
            raise
        response = None
        if _is_tool_call_parse_error(e):
            # Most often the report was cut off for length: one shorter try.
            print(f"[warn] truncated forced conclusion on {topic_label} -- one retry with a shorter report")
            messages.append(HumanMessage(content=TOOL_CALL_PARSE_ERROR_NUDGE))
            try:
                response = _invoke_with_retry(
                    must_report, messages, topic_label, topic_id=topic_id, invocation_number=MAX_ITERATIONS + 2
                )
            except Exception as retry_error:
                if not (_is_tool_call_parse_error(retry_error) or isinstance(retry_error, GroqRequestTooLarge)):
                    raise
        if response is None:
            # Fall through to the "model didn't conclude" flagged report
            # below rather than raising past the step budget.
            print(f"[warn] {type(e).__name__} on {topic_label} during forced conclusion -- giving up on this topic")

    tool_calls = getattr(response, "tool_calls", None) or []
    write_report_call = next((c for c in tool_calls if c["name"] == "write_report"), None)
    if write_report_call is not None:
        args = dict(write_report_call["args"])
        args["confidence"] = min(float(args.get("confidence", 0.4)), 0.4)  # cap enforced regardless of what the model sent
        # An unverified omission claim is rejected here too -- there's no
        # further loop iteration to nudge into, so it falls through to
        # the generic cut-short report below instead of being accepted.
        if not (_claims_unverified_omission(args.get("gap_type", ""), args.get("report_text", "")) and search_tool_calls_made == 0):
            try:
                report = _build_report(topic_id, args, assigned_slide_ids, discovered_slide_ids, ctx=ctx, require_verdicts=False)
                # No step left to send it back, so an omission the deck may answer on slides the
                # model never read is kept but marked unverified, below the editor's 0.6 bar.
                unread = _unread_evidence(ctx, report, assigned_slide_ids + read_slide_ids)
                if unread:
                    listed = "; ".join(f"'{q[:80]}': slides {', '.join(str(s['slide_id'] + 1) for s in hits)}"
                                       for q, hits in unread.items())
                    print(f"[warn] {topic_label}: forced conclusion claims omissions with unread matching slides -- marked unverified")
                    report = report.model_copy(update={
                        "confidence": min(report.confidence, UNVERIFIED_OMISSION_CONFIDENCE),
                        "report_text": report.report_text.rstrip() + "\n\nUnverified: these questions were called "
                                       f"omissions, but closely matching slides were not read before the step limit -- {listed}."})
                return {"report": report, "outcome": "cap_hit", "n_tool_calls": MAX_ITERATIONS + 1}
            except (ValueError, KeyError, TypeError):  # ValueError includes pydantic ValidationError
                # No further loop iteration to retry into here either --
                # fall through to the generic cut-short report below.
                print(f"[warn] {topic_label}: forced-conclusion write_report arguments failed validation -- discarded")
        else:
            print(f"[warn] {topic_label}: forced-conclusion write_report claimed unverified omission -- discarded")

    # Model still didn't call write_report even after the forced nudge
    # (or its forced conclusion was an unverified omission claim, which
    # is not accepted either) -- construct a minimal, clearly-flagged
    # report ourselves rather than crash or silently drop this topic.
    report = GapReport(
        topic_id=topic_id,
        assigned_slide_ids=assigned_slide_ids,
        discovered_slide_ids=sorted(set(discovered_slide_ids)),
        gap_type="shallow_coverage",
        confidence=0.0,
        report_text=(
            "Investigation was cut short at the maximum step count and the model did not "
            "conclude with a verifiable report even after a forced-conclusion nudge."
        ),
    )
    return {"report": report, "outcome": "cap_hit", "n_tool_calls": MAX_ITERATIONS + 1}
