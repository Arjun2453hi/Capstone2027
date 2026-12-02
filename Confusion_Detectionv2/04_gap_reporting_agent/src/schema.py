"""schema.py — GapReport, the terminal output of one topic's agentic
investigation (claude.md Section 6's write_report tool schema).

topic_id == -1 is the synthetic "unmatched questions" investigation
(claude.md Section 9) -- a real GapReport like any other, not a
second-class side file.

assigned_slide_ids / discovered_slide_ids (remediation, replacing the
old single slide_ids_examined field): the model is no longer trusted
to self-report what it "examined" -- write_report's own tool schema no
longer even accepts a slide-ids argument. assigned_slide_ids is filled
in by agent.py from this topic's own known slide range (ctx, not the
model); discovered_slide_ids is filled in by agent.py from the ACTUAL
slide_ids returned by real search_expanding_context/search_similar_slides
tool calls made during this investigation, tracked as they happen --
never from the model's own claims. This closes a real gap: a model
could previously claim it "examined" slides it never actually looked
at, since slide_ids_examined was just another argument it filled in
itself.

gaps (added later): the topic-level gap_type and report_text say what
the investigation found overall; `gaps` splits that into the individual
things the deck explains badly, each with the questions behind it. The
editor plans one change per gap, so every slide it adds can say which
questions it was added for.
"""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

GapType = Literal["complete_omission", "shallow_coverage", "fragmented_context", "covered"]
# A gap is something the deck fails to explain, so "covered" is never one.
OpenGapType = Literal["complete_omission", "shallow_coverage", "fragmented_context"]


class Gap(BaseModel):
    """One thing the deck explains badly, and the student questions that
    exposed it. Questions confused about the same missing piece share one
    gap; a question sits in at most one gap of its report, and a question
    the deck already answers sits in none.

    `questions` are always exact copies of the topic's matched questions
    (agent.py snaps and filters what the model wrote), so the editor and
    the frontend can trace every edit back to the questions behind it.
    `related_slide_ids` are the best-matching slides of those questions,
    from Stage 3 -- not the model's claim.

    `grouped_by` records who decided the grouping: "agent" when the
    investigating model wrote it, "similarity" when the questions were
    grouped by embedding similarity alone (the fallback when the model
    gave no usable gaps, and the backfill of reports written before gaps
    existed). A "similarity" gap has not been judged by the agent.
    "backfill" marks gaps rebuilt for reports written before gaps existed,
    from the reviewed suggestions that answer them (backfill_gaps.py)."""

    gap_id: str  # stable within the report: "t06-g1"; "unmatched-g1" for topic -1
    title: str
    gap_type: OpenGapType
    questions: List[str] = Field(default_factory=list)
    explanation: str = ""
    suggested_fix: str = ""
    related_slide_ids: List[int] = Field(default_factory=list)
    grouped_by: Literal["agent", "similarity", "backfill"] = "agent"
    # "low": backed by a single question. One confused student is a weak
    # signal for changing a deck, so the editor skips these unless a gap
    # is asked for by id (grouped.py sets it; older reports are "normal").
    priority: Literal["normal", "low"] = "normal"
    # The slide a new slide closing this gap should follow (grouped.py);
    # None in reports written before it was recorded.
    anchor_slide_id: Optional[int] = None


class GapReport(BaseModel):
    topic_id: int
    assigned_slide_ids: List[int] = Field(default_factory=list)
    discovered_slide_ids: List[int] = Field(default_factory=list)
    gap_type: GapType
    confidence: float = Field(ge=0.0, le=1.0)
    report_text: str
    # Empty for a covered topic, and in reports written before gaps existed.
    gaps: List[Gap] = Field(default_factory=list)


def gap_id_for(topic_id: int, number: int) -> str:
    return f"unmatched-g{number}" if topic_id == -1 else f"t{topic_id:02d}-g{number}"
