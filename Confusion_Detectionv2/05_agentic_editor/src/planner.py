"""planner.py — turns one topic's gap report into proposed SlideEdits.

One LLM call per topic, behind the EditGenerator interface so tests and
the applier never need a real model. The planner decides nothing about
whether an edit is acceptable -- that is checker.py's job -- but it does
decide which reports are worth planning for at all.
"""
from __future__ import annotations

import difflib
import json
import re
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

Respond with strict JSON only:
{{"edits": [{{"operation": "insert_slide_after" | "append_bullets", "after_slide_id": <int>, "title": "<str>", "bullets": ["<str>", ...], "addresses_questions": ["<str>", ...]}}]}}"""


# A report split into gaps gets one edit per gap. One run plans at most
# this many (the gaps with the most questions first) so the plan, its
# fact-checks and their revisions stay inside one run's call budget.
MAX_GAPS_PER_RUN = 3
# ...and at most this many questions in one planning call, unless a single
# gap has more (it then gets a call of its own). Three big unit 3 gaps
# (36-65 questions) in one call ran out of reply tokens mid-reasoning.
MAX_QUESTIONS_PER_RUN = 12

GAPS_SYSTEM_PROMPT = """You write new lecture slides that close gaps found in an existing deck.

You are given one topic's gap report, the slides in that topic, and a
list of gaps. Each gap is one thing the deck explains badly, with the
student questions that exposed it. Write the slide content itself --
the actual example, steps, comparison or explanation a student is
missing -- not advice to the instructor about what to add.

Rules:
- Write at most one edit per gap, and give each edit the gap_id of the
  gap it closes. Skip a gap only if nothing sensible can be added.
- An edit answers the questions of ITS gap only. addresses_questions
  lists the NUMBERS of the questions it answers (e.g. ["Q3", "Q7"]),
  taken from that gap's list -- not the question text.
- Each edit is one of two operations:
  * "insert_slide_after": a new slide with a short title and 3 to 6
    bullets, placed directly after slide after_slide_id. Use this for
    anything substantial.
  * "append_bullets": 1 to 3 bullets added to the end of slide
    after_slide_id itself, when the missing piece is a small detail
    that belongs on that exact slide and the slide is not already full
    of text. Its title is ignored (give "").
- Every bullet is one plain sentence of at most 30 words.
- after_slide_id must be one of the listed slide ids; prefer the gap's
  related slides.
- Do not restate what the slides already explain.
- Stay consistent with the slides. Where they describe how something
  works, follow their account; never substitute a different one.
- Do not state a specific number, threshold, percentage or limit as a
  rule unless the slides give it. A value used purely as an
  illustration must say so ("for example, a 512 MB limit").

Respond with strict JSON only:
{"edits": [{"gap_id": "<str>", "operation": "insert_slide_after" | "append_bullets", "after_slide_id": <int>, "title": "<str>", "bullets": ["<str>", ...], "addresses_questions": ["Q<number>", ...]}]}"""


def with_gap_questions(dossiers_by_id: dict, reports_by_id: dict) -> dict:
    """Dossiers whose matched questions also include every question of
    their report's gaps. The grouped gap reporter files a gap under the
    topic of the slide its fix follows, so a gap may hold questions
    Stage 3 mapped to a neighbouring topic; without this the checker
    would reject them as "not matched to this topic"."""
    import dataclasses

    from ._upstream import QuestionMatch

    out = dict(dossiers_by_id)
    for topic_id, report in reports_by_id.items():
        dossier = out.get(topic_id)
        if dossier is None:
            continue
        known = {m.question for m in dossier.matched_questions}
        extra = [QuestionMatch(question=q, score=0.0, method="gap", best_slide_id=None)
                 for g in getattr(report, "gaps", None) or [] for q in g.questions if q not in known]
        if extra:
            matches = list(dossier.matched_questions) + list({m.question: m for m in extra}.values())
            out[topic_id] = dataclasses.replace(dossier, matched_questions=matches, cluster_size=len(matches))
    return out


def report_gaps(report, gap_ids: Optional[List[str]] = None) -> list:
    """The report's gaps the editor plans for, most questions first.
    `gap_ids` narrows to those gaps (unknown ids are ignored); without it,
    low-priority gaps (a single question behind them) are left out."""
    gaps = list(getattr(report, "gaps", None) or [])
    if gap_ids is not None:
        wanted = set(gap_ids)
        gaps = [g for g in gaps if g.gap_id in wanted]
    else:
        gaps = [g for g in gaps if getattr(g, "priority", "normal") != "low"]
    return sorted(gaps, key=lambda g: -len(g.questions))


def gap_chunks(gaps: list) -> List[list]:
    """Gaps split into planning calls: up to MAX_GAPS_PER_RUN gaps and
    MAX_QUESTIONS_PER_RUN questions each; a bigger gap goes alone."""
    chunks: List[list] = []
    for gap in gaps:
        last = chunks[-1] if chunks else None
        if (last is not None and len(last) < MAX_GAPS_PER_RUN
                and sum(len(g.questions) for g in last) + len(gap.questions) <= MAX_QUESTIONS_PER_RUN):
            last.append(gap)
        else:
            chunks.append([gap])
    return chunks


def text_with_slide_ids(text: str) -> str:
    """Gap text written for people numbers slides from 1 ("after slide
    58"); the planner works with slide ids from 0. Rewrite the numbers as
    ids so "slide 58" is not taken as id 58, one slide later."""
    return re.sub(r"(\bslides?\s+)(?=(\d+))\2(?:(\s*[-–]\s*)(\d+))?",
                  lambda m: f"{m.group(1)}{int(m.group(2)) - 1}" + (f"{m.group(3)}{int(m.group(4)) - 1}" if m.group(4) else ""),
                  text or "", flags=re.IGNORECASE)


def find_gap(report, gap_id: Optional[str]):
    return next((g for g in getattr(report, "gaps", None) or [] if g.gap_id == gap_id), None) if gap_id else None


def attach_gap(edit: SlideEdit, gaps: list) -> None:
    """Ties `edit` to the gap it closes, and keeps only that gap's
    questions in its citations. The model's gap_id is used when it is a
    real one; otherwise the gap whose questions it cites most. An edit
    that matches no gap is left with gap_id None (the planner drops it)."""
    gap = next((g for g in gaps if g.gap_id == edit.gap_id), None)
    if gap is None:
        scored = [(sum(1 for q in snap_to_known_questions(edit.addresses_questions, g.questions) if q in g.questions), g) for g in gaps]
        best, gap = max(scored, key=lambda pair: pair[0], default=(0, None))
        if not best:
            edit.gap_id, edit.gap_title = None, None
            return
    edit.gap_id, edit.gap_title = gap.gap_id, gap.title
    edit.addresses_questions = list(dict.fromkeys(q for q in snap_to_known_questions(edit.addresses_questions, gap.questions) if q in gap.questions))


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

        model_name = model_name or os.getenv(EDITOR_MODEL_ENV) or DEFAULT_EDITOR_MODEL
        rotating = None
        if client is None and api_key is None:
            # Several keys in .env.groq-rotation: rotate across them, so a
            # long run is not held to one key's 8k tokens per minute.
            from common.groq_rotation import RotatingClient, usable_credentials
            credentials = usable_credentials()
            if len(credentials) > 1:
                rotating = RotatingClient(credentials)
                api_key = credentials[0].value
        candidate = client if client is not None else build_groq_client(api_key)
        if hasattr(candidate, "with_options"):
            candidate = candidate.with_options(max_retries=0, timeout=HarnessPolicy.from_env().request_timeout_seconds)
        self._client, self.model = get_validated_groq_client(api_key=api_key, model_name=model_name, client=candidate)
        if rotating is not None:
            self._client = rotating
        self.last_error: Optional[str] = None  # why the most recent call returned "", for callers to show
        # The harness owns retries, budgets and timeout accounting. Disable
        # SDK retries before both model validation and generation.
        self.runtime = RequestRuntime()

    def generate(self, system: str, user: str) -> str:
        from .harness import RequestRuntime
        if not hasattr(self, "runtime"):
            self.runtime = RequestRuntime()
        raw = self.runtime.generate(self._client, self.model, system, user, self.max_tokens)
        self.last_error = self.runtime.last_error
        return raw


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


def skip_reason(report, dossier, min_confidence: float = MIN_REPORT_CONFIDENCE) -> Optional[str]:
    """Why this report gets no edits, or None if it should be planned."""
    if dossier is None or not dossier.slide_ids:
        return "no slide range to insert into (the unmatched-questions report)"
    if report.gap_type == "covered":
        return "covered: nothing to add"
    if report.confidence < min_confidence:
        return f"confidence {report.confidence:.2f} is below {min_confidence:.2f}"
    return None


def numbered_questions(gaps: list) -> List[str]:
    """The gaps' questions in prompt order: Q1 is index 0."""
    return [q for g in gaps for q in g.questions]


def build_gaps_prompt(report, gaps: list, dossier, deck) -> str:
    asked = numbered_questions(gaps)
    number = {q: i for i, q in enumerate(asked, start=1)}
    lines = [
        f"Topic {report.topic_id} -- gap type: {report.gap_type} (confidence {report.confidence:.2f})",
        "",
        "Gap report:",
        report.report_text.strip()[:1800] + ("\n[Report excerpt truncated by context budget]" if len(report.report_text.strip()) > 1800 else ""),
        "",
        "Slides in this topic:",
        slide_context(deck, dossier.slide_ids, query=" ".join(asked)),
        "",
        "Gaps to close (one edit per gap):",
    ]
    for g in gaps:
        lines += ["", f"gap_id {g.gap_id} -- {g.title} ({g.gap_type})"]
        if g.explanation:
            lines.append(f"What is missing: {text_with_slide_ids(g.explanation)}")
        if g.suggested_fix:
            lines.append(f"Suggested fix: {text_with_slide_ids(g.suggested_fix)}")
        if g.related_slide_ids:
            lines.append("Related slides: " + ", ".join(str(s) for s in g.related_slide_ids if s in dossier.slide_ids))
        lines.append("Questions:")
        lines += [f"Q{number[q]}. {q}" for q in g.questions]
    return "\n".join(lines)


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


def _cited(value, numbered: Optional[List[str]]) -> str:
    """A cited question: "Q3" / 3 -> the numbered question's exact text,
    anything else as written (snapped to a real question later)."""
    if numbered:
        match = re.fullmatch(r"\s*Q?\s*(\d+)\s*\.?\s*", str(value), flags=re.IGNORECASE)
        if match and 0 < int(match.group(1)) <= len(numbered):
            return numbered[int(match.group(1)) - 1]
    return str(value).strip()


def parse_edits(raw: Optional[str], report, numbered: Optional[List[str]] = None) -> List[SlideEdit]:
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
        operation = item.get("operation") or INSERT_SLIDE_AFTER  # older plans had no operation field
        edits.append(
            SlideEdit(
                topic_id=report.topic_id,
                after_slide_id=anchor,
                title=str(item.get("title") or "").strip(),
                bullets=[str(b).strip() for b in bullets] if isinstance(bullets, list) else [],
                addresses_questions=[_cited(q, numbered) for q in questions] if isinstance(questions, list) else [],
                operation=str(operation),
                gap_type=report.gap_type,
                report_confidence=report.confidence,
                gap_id=str(item["gap_id"]).strip() if item.get("gap_id") not in (None, "") else None,
            )
        )
    return edits


class EditPlanner:
    def __init__(self, generator: EditGenerator, min_confidence: float = MIN_REPORT_CONFIDENCE, max_edits_per_topic: int = MAX_EDITS_PER_TOPIC):
        self.generator = generator
        self.min_confidence = min_confidence
        self.max_edits_per_topic = max_edits_per_topic

    def plan_topic(self, report, dossier, deck, gap_ids: Optional[List[str]] = None) -> List[SlideEdit]:
        """Edits for one report. A report split into gaps gets at most one
        edit per gap (`gap_ids` picks which), each tied to its gap and
        citing only that gap's questions. A report without gaps (written
        before they existed) is planned as a whole, as before."""
        if skip_reason(report, dossier, self.min_confidence) is not None:
            return []
        chunks = gap_chunks(report_gaps(report, gap_ids))
        gaps = chunks[0] if chunks else []
        if getattr(report, "gaps", None) and not gaps:
            return []  # the requested gaps are not in this report, or only low-priority ones are
        if gaps:
            raw = self.generator.generate(GAPS_SYSTEM_PROMPT, build_gaps_prompt(report, gaps, dossier, deck))
            edits, seen = [], set()
            for edit in parse_edits(raw, report, numbered_questions(gaps)):
                attach_gap(edit, gaps)
                if edit.gap_id is None or edit.gap_id in seen:
                    continue  # every edit closes one gap, and each gap gets one edit
                seen.add(edit.gap_id)
                edits.append(edit)
            edits = edits[: len(gaps)]
        else:
            system = SYSTEM_PROMPT.format(max_edits=self.max_edits_per_topic)
            raw = self.generator.generate(system, build_user_prompt(report, dossier, deck))
            edits = parse_edits(raw, report)[: self.max_edits_per_topic]
            known = [m.question for m in dossier.matched_questions]
            for edit in edits:
                edit.addresses_questions = snap_to_known_questions(edit.addresses_questions, known)
        for edit in edits:
            anchor = deck.get(edit.after_slide_id)
            if edit.operation == APPEND_BULLETS and anchor is not None:
                edit.title = anchor.title or ""  # the slide keeps its own title; recorded for the change log
        return edits
