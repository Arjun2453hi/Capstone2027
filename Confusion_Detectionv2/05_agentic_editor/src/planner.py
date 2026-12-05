"""planner.py — turns one topic's gap report into proposed SlideEdits.

One LLM call per topic, behind the EditGenerator interface so tests and
the applier never need a real model. The planner decides nothing about
whether an edit is acceptable -- that is checker.py's job -- but it does
decide which reports are worth planning for at all.
"""
from __future__ import annotations

import difflib
import json
import os
from abc import ABC, abstractmethod
from typing import List, Optional

from .grounding import slide_context
from .schema import APPEND_BULLETS, INSERT_SLIDE_AFTER, SlideEdit

# A report below this is not acted on. Reports cut short at the step
# cap are written at <= 0.40, and a part-merged topic with one capped
# part lands around 0.55-0.68, so this bar lets through topics whose
# gap finding the agent actually concluded.
MIN_REPORT_CONFIDENCE = 0.6
MAX_EDITS_PER_TOPIC = 2
# gpt-oss spends part of its output budget on hidden reasoning before the
# JSON. At 1500 the two largest topics (6 and 16) ran out mid-JSON and
# Groq rejected the response (json_validate_failed). 3000 fits them while
# the largest prompt (~4.2k tokens) + this stays under 8k tokens/minute.
MAX_OUTPUT_TOKENS = 3000
# The model is told to copy cited questions exactly but sometimes slips
# ("What is" for "What's", a dropped word). A citation this close to one
# real question is that question; anything looser is left as written for
# the checker to reject as not one of the topic's questions.
MIN_QUESTION_MATCH = 0.9
# The editor writes content students will read, so it defaults to the
# larger model rather than the pipeline-wide GROQ_MODEL_NAME (the 20b
# model the mapping fallback uses). Every editor result so far was
# measured with this one. Validated at startup like any other model.
EDITOR_MODEL_ENV = "GROQ_EDITOR_MODEL_NAME"
DEFAULT_EDITOR_MODEL = "openai/gpt-oss-120b"


def editor_model_name() -> str:
    """OPENROUTER_EDITOR_MODEL_NAME when on OpenRouter and set, else
    GROQ_EDITOR_MODEL_NAME, else the default (same id on both providers)."""
    from common.llm_provider import model_override

    return model_override("editor") or os.getenv(EDITOR_MODEL_ENV) or DEFAULT_EDITOR_MODEL

SYSTEM_PROMPT = """You write new lecture slides that close gaps found in an existing deck.

You are given one topic's gap report, the slides in that topic, and the
student questions that exposed the gap. Write the slide content itself
-- the actual example, steps, comparison or explanation a student is
missing -- not advice to the instructor about what to add.

Rules:
- Only cover what the report says is missing or thin. Do not restate
  what the slides already explain.
- At most {max_edits} edits. Fewer is better; return none if the report
  identifies nothing that can be added.
- Each edit is one of two operations:
  * "insert_slide_after": a new slide with a short title and 3 to 6
    bullets, placed directly after slide after_slide_id. Use this for
    anything substantial.
  * "append_bullets": 1 to 3 bullets added to the end of slide
    after_slide_id itself, when the missing piece is a small detail
    that belongs on that exact slide and the slide is not already full
    of text. Its title is ignored (give "").
- Every bullet is one plain sentence of at most 30 words.
- after_slide_id must be one of the listed slide ids.
- addresses_questions must be copied exactly from the question list.
- Stay consistent with the slides. Where they describe how something
  works, follow their account; never substitute a different one.
- Do not state a specific number, threshold, percentage or limit as a
  rule unless the slides give it. A value used purely as an
  illustration must say so ("for example, a 512 MB limit").

Before writing, decide what a complete answer needs:
- For each slide, list in "essential_points" the 2 to 4 things a student
  must take away to answer the questions: the mechanism, the key
  limitation or condition, and the common misconception, as relevant.
  Then make sure the bullets state every one of them.
- When the gap or the questions name a specific system, product,
  protocol or algorithm, describe how THAT one works, in its own terms.
  Never describe a generic textbook technique as if it were that
  system's mechanism. If you are not sure how the named system does
  something, leave that point out rather than guess.
- When a question asks how something works, how much, or what happens
  in a failure case, include a small worked example with concrete
  values marked as an example ("for example, with 3 replicas ...").
  Use the second edit for it if one slide cannot hold both.
- For failure and recovery steps, state exactly what each party does
  and what it must never do (e.g. which decisions may not be reversed).
- Say when a statement holds. Avoid unqualified "always", "never",
  "guarantees", "eliminates" or "automatically" unless it is true
  without exception.

Respond with strict JSON only:
{{"edits": [{{"operation": "insert_slide_after" | "append_bullets", "after_slide_id": <int>, "title": "<str>", "essential_points": ["<str>", ...], "bullets": ["<str>", ...], "addresses_questions": ["<str>", ...]}}]}}"""


class EditGenerator(ABC):
    @abstractmethod
    def generate(self, system: str, user: str) -> str:
        """Returns the model's raw text for one planning call."""
        raise NotImplementedError


class GroqEditGenerator(EditGenerator):
    """Client construction and startup model validation come from
    common/llm_client.py, like every other Groq-calling stage."""

    max_tokens = MAX_OUTPUT_TOKENS  # reply budget; see with_max_tokens()

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None, client=None):
        from common.llm_client import build_groq_client, get_validated_groq_client
        from .harness import HarnessPolicy, RequestRuntime

        model_name = model_name or editor_model_name()
        candidate = client if client is not None else build_groq_client(api_key)
        if hasattr(candidate, "with_options"):
            candidate = candidate.with_options(max_retries=0, timeout=HarnessPolicy.from_env().request_timeout_seconds)
        self._client, self.model = get_validated_groq_client(api_key=api_key, model_name=model_name, client=candidate)
        self.last_error: Optional[str] = None  # why the most recent call returned "", for callers to show
        # The harness owns retries, budgets and timeout accounting. Disable
        # SDK retries before both model validation and generation.
        self.runtime = RequestRuntime()

    def generate(self, system: str, user: str) -> str:
        from .harness import RequestRuntime
        if not hasattr(self, "runtime"):
            self.runtime = RequestRuntime()
        raw = self.runtime.generate(self._client, self.model, system, user, output_budget(self.max_tokens))
        self.last_error = self.runtime.last_error
        return json_only(raw)


def output_budget(max_tokens: int) -> int:
    """The reply budget for one call. The small budgets (3000 writer, 1500
    fact-check) exist to wait less on Groq's free-tier tokens-per-minute
    limit; elsewhere they truncated replies -- gpt-oss's hidden reasoning
    counts against them, and grounded prompts reason longer -- so off Groq
    they are doubled."""
    from common.llm_provider import GROQ, current_provider

    return max_tokens if current_provider() == GROQ else max_tokens * 2


def json_only(raw: Optional[str]) -> Optional[str]:
    """The JSON object in a reply. Some models (e.g. Claude, used as the
    fact-checker) wrap it in ``` fences or add a sentence around it even
    when asked for JSON only; the parsers expect the bare object."""
    if not raw:
        return raw
    text = raw.strip()
    if text.startswith("{"):
        return text
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if 0 <= start < end else text


def with_max_tokens(generator, max_tokens: int):
    """The same generator (same client, model, key) with a smaller reply
    budget. Groq counts the budget against the 8k tokens/minute limit, so
    a call whose answer is short (the fact-check's list of problems) waits
    less when it asks for less. Generators without a budget are returned
    as they are."""
    import copy

    if not hasattr(generator, "max_tokens"):
        return generator
    smaller = copy.copy(generator)
    smaller.max_tokens = max_tokens
    return smaller


VERIFIER_MODEL_ENV = "EDITOR_VERIFIER_MODEL_NAME"


def verifier_model_name() -> Optional[str]:
    """The fact-check model, when one is configured separately from the
    writer: OPENROUTER_VERIFIER_MODEL_NAME (on OpenRouter), else
    EDITOR_VERIFIER_MODEL_NAME. A checker from another model family does
    not share the writer's blind spots -- in a golden-set evaluation the
    writer's own model passed slides that described generic techniques as
    a named system's mechanism."""
    from common.llm_provider import OPENROUTER, current_provider

    name = os.getenv("OPENROUTER_VERIFIER_MODEL_NAME") if current_provider() == OPENROUTER else None
    return (name or os.getenv(VERIFIER_MODEL_ENV) or "").strip() or None


def verifier_generator(writer, max_tokens: int):
    """The generator the fact-check uses: the configured verifier model,
    or the writer itself with a smaller reply budget."""
    name = verifier_model_name()
    if not name or name == getattr(writer, "model", None):
        return with_max_tokens(writer, max_tokens)
    checker = GroqEditGenerator(model_name=name)
    checker.max_tokens = max_tokens
    return checker


REFERENCE_NOTE = """

Reference passages from trusted sources (official documentation,
encyclopedia articles) follow the questions. Use them for how a named
system or protocol actually works -- its algorithm, defaults, terms and
failure handling -- and for the worked examples. Prefer them over your
memory when they differ. Do not copy their sentences; write for students."""


def reference_evidence(references, report, dossier, per_question: int = 2, overall: int = 3, max_words: int = 1100) -> str:
    """Passages for one gap: the closest to the gap as a whole, then to each
    student question (one retrieval hop per question)."""
    if references is None:
        return ""
    from .references import evidence_block

    gap = report.report_text.strip().split("\n")[0][:300]
    groups = [(None, references.search(gap, k=overall))]
    groups += [(None, references.search(m.question, k=per_question)) for m in dossier.matched_questions]
    return evidence_block(groups, max_words=max_words)


def skip_reason(report, dossier, min_confidence: float = MIN_REPORT_CONFIDENCE) -> Optional[str]:
    """Why this report gets no edits, or None if it should be planned."""
    if dossier is None or not dossier.slide_ids:
        return "no slide range to insert into (the unmatched-questions report)"
    if report.gap_type == "covered":
        return "covered: nothing to add"
    if report.confidence < min_confidence:
        return f"confidence {report.confidence:.2f} is below {min_confidence:.2f}"
    return None


def build_user_prompt(report, dossier, deck) -> str:
    lines = [
        f"Topic {report.topic_id} -- gap type: {report.gap_type} (confidence {report.confidence:.2f})",
        "",
        "Gap report:",
        report.report_text.strip()[:2400] + ("\n[Report excerpt truncated by context budget]" if len(report.report_text.strip()) > 2400 else ""),
        "",
        "Slides in this topic:",
        slide_context(deck, dossier.slide_ids, query=" ".join(m.question for m in dossier.matched_questions)),
        "",
        "Student questions matched to this topic:",
    ]
    lines += [f"- {m.question}" for m in dossier.matched_questions]
    return "\n".join(lines)


def snap_to_known_questions(cited: List[str], known: List[str]) -> List[str]:
    snapped = []
    for question in cited:
        ratios = [(difflib.SequenceMatcher(None, question.lower(), k.lower()).ratio(), k) for k in known]
        ratio, closest = max(ratios, default=(0.0, question))
        snapped.append(closest if ratio >= MIN_QUESTION_MATCH else question)
    return snapped


def parse_edits(raw: Optional[str], report) -> List[SlideEdit]:
    """Malformed output yields no edits rather than an exception: one bad
    planning call must not take down a run over every topic. Anything
    structurally an edit is passed on as-is -- judging it is the
    checker's job, and it must see bad edits to report them."""
    if not raw:
        return []
    try:
        items = json.loads(raw.strip()).get("edits", [])
    except (json.JSONDecodeError, AttributeError, TypeError):
        return []
    edits = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        anchor = item.get("after_slide_id")
        if isinstance(anchor, str) and anchor.strip().isdigit():
            anchor = int(anchor)  # models sometimes quote numbers in JSON
        if not isinstance(anchor, int) or isinstance(anchor, bool):
            continue
        bullets = item.get("bullets")
        questions = item.get("addresses_questions")
        points = item.get("essential_points")
        operation = item.get("operation") or INSERT_SLIDE_AFTER  # older plans had no operation field
        edits.append(
            SlideEdit(
                topic_id=report.topic_id,
                after_slide_id=anchor,
                title=str(item.get("title") or "").strip(),
                bullets=[str(b).strip() for b in bullets] if isinstance(bullets, list) else [],
                addresses_questions=[str(q).strip() for q in questions] if isinstance(questions, list) else [],
                operation=str(operation),
                gap_type=report.gap_type,
                report_confidence=report.confidence,
                essential_points=[str(x).strip() for x in points if str(x).strip()] if isinstance(points, list) else [],
            )
        )
    return edits


PDF_ONLY_NOTE = """
This deck is a PDF: existing slides cannot be changed. Use only
"insert_slide_after"; never "append_bullets"."""


class EditPlanner:
    def __init__(self, generator: EditGenerator, min_confidence: float = MIN_REPORT_CONFIDENCE,
                 max_edits_per_topic: int = MAX_EDITS_PER_TOPIC, insert_only: bool = False, references=None):
        self.generator = generator
        self.references = references  # references.ReferenceStore, or None to write from the deck alone
        self.min_confidence = min_confidence
        self.max_edits_per_topic = max_edits_per_topic
        # PDF decks: the applier can only insert pages, so the model is told so up front.
        self.insert_only = insert_only

    def plan_topic(self, report, dossier, deck) -> List[SlideEdit]:
        if skip_reason(report, dossier, self.min_confidence) is not None:
            return []
        system = SYSTEM_PROMPT.format(max_edits=self.max_edits_per_topic) + (PDF_ONLY_NOTE if self.insert_only else "")
        user = build_user_prompt(report, dossier, deck)
        if self.references is not None:
            from .references import fit_prompt

            def with_evidence(words):
                evidence = reference_evidence(self.references, report, dossier, max_words=words) if words else ""
                return user + ("\n\nReference passages (trusted sources):\n" + evidence if evidence else "")

            grounded = system + REFERENCE_NOTE
            user = fit_prompt(with_evidence, grounded, output_budget(getattr(self.generator, "max_tokens", MAX_OUTPUT_TOKENS)), 1100)
            if "Reference passages (trusted sources):" in user:
                system = grounded
        raw = self.generator.generate(system, user)
        edits = parse_edits(raw, report)[: self.max_edits_per_topic]
        known = [m.question for m in dossier.matched_questions]
        for edit in edits:
            edit.addresses_questions = snap_to_known_questions(edit.addresses_questions, known)
            anchor = deck.get(edit.after_slide_id)
            if edit.operation == APPEND_BULLETS and anchor is not None:
                edit.title = anchor.title or ""  # the slide keeps its own title; recorded for the change log
        return edits
