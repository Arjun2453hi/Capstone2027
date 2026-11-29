"""tools.py — the 6 tools each topic-investigation agent can call.

Each is a thin wrapper over logic that already exists elsewhere in this
pipeline: get_topic_slides/get_matched_questions read Stage 3's own
consolidated gap_verification_input.json (via InvestigationContext,
already assembled per-topic content + matches -- nothing to
re-derive); search_expanding_context reuses 02_topic_segmentation's own
block_similarity/depth_score as its switch signal; search_similar_slides
reuses the same injected embedding model + cosine_similarity everywhere
else in this project uses. This module does not reimplement retrieval,
embedding, or boundary-scoring logic (claude.md Section 6).
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from ._upstream import block_similarity, cosine_similarity, depth_score
from .grouping import group_similar_questions, similarity_threshold

MAX_RADIUS = 8  # claude.md Section 6: "pin MAX_RADIUS, e.g. 8"

# get_slides returns full slide text, so it is bounded per call: the
# whole conversation is resent on every step and has to stay inside the
# provider's per-request token limit (see common/llm_client.py).
MAX_SLIDES_PER_CALL = 3


def l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return embeddings / norms


class InvestigationContext:
    """Everything the 5 tools need, injected once per orchestrator run
    -- not global state, so tests construct a small fake context
    instead of loading the real deck. `found_threshold`/
    `switch_threshold` must already be computed adaptively by the
    caller (see orchestrator.py) -- this class just holds and uses
    them, it doesn't compute them itself."""

    def __init__(
        self,
        deck,
        dossiers_by_id: dict,
        unmatched_questions,
        embedding_model,
        found_threshold: float,
        switch_threshold: float,
        deck_embeddings: Optional[np.ndarray] = None,
    ):
        self.deck = deck
        self.dossiers_by_id = dossiers_by_id  # topic_id -> TopicDossier
        self.unmatched_questions = unmatched_questions
        self.embedding_model = embedding_model
        self.found_threshold = found_threshold
        self.switch_threshold = switch_threshold
        # Precomputed once (whole-deck embed is cheap relative to doing
        # it per search_expanding_context call) -- lazily built from
        # embedding_model if the caller didn't already supply it.
        self.deck_embeddings = (
            deck_embeddings
            if deck_embeddings is not None
            else l2_normalize(np.asarray(embedding_model.embed([s.raw_text for s in deck.slides])))
        )
        self._embedding_cache: dict = {}
        self._question_threshold: Optional[float] = None

    def embed(self, text: str) -> np.ndarray:
        if not text.strip():
            return np.zeros(self.deck_embeddings.shape[1] if self.deck_embeddings.size else 1)
        if text not in self._embedding_cache:
            vec = np.asarray(self.embedding_model.embed([text])[0], dtype=float)
            self._embedding_cache[text] = vec
        return self._embedding_cache[text]

    @property
    def question_group_threshold(self) -> float:
        """Similarity above which two questions count as alike, from the
        pairs of questions that share a topic (grouping.similarity_threshold).
        Computed once; part contexts (copy.copy) share the value."""
        if self._question_threshold is None:
            topics = [[m.question for m in d.matched_questions] for d in self.dossiers_by_id.values()]
            topics.append([u.question for u in self.unmatched_questions])
            self._question_threshold = similarity_threshold(
                [np.vstack([self.embed(q) for q in qs]) for qs in topics if len(qs) > 1]
            )
        return self._question_threshold

    def group_questions(self, questions: List[str]) -> List[List[int]]:
        """Indices of `questions`, alike ones grouped (largest first)."""
        if not questions:
            return []
        vectors = np.vstack([self.embed(q) for q in questions])
        return group_similar_questions(vectors, self.question_group_threshold)

    def boundary_switch_signal(self, anchor_row: int, radius: int) -> Optional[float]:
        """depth_k(i) at the boundary nearest the anchor slide, scale
        pinned to the current search radius -- claude.md Section 6:
        "reuse 02_topic_segmentation's own boundary-scoring function as
        the switch signal, do not reimplement." NaN (similarity.py's
        own edge-handling / insufficient-window signal) surfaces as
        None -- "no reliable switch signal here" is a real, distinct
        answer, not zero."""
        sim = block_similarity(self.deck_embeddings, radius)
        depth = depth_score(sim, radius)
        if len(depth) == 0:
            return None
        boundary_i = min(max(anchor_row, 0), len(depth) - 1)
        value = depth[boundary_i]
        return None if np.isnan(value) else float(value)


class GapReportArgs(BaseModel):
    """Deliberately does NOT include slide_ids_examined -- a model
    self-reporting what it "examined" could claim slides it never
    actually looked at. assigned_slide_ids/discovered_slide_ids are
    filled in by agent.py from real data (this topic's own known slide
    range, and the actual slide_ids returned by real
    search_expanding_context/search_similar_slides tool calls made
    during this investigation) after write_report is called, not from
    the model's own arguments."""

    # topic_id and report_text are optional: with a gaps list to write,
    # the model sometimes left them out, and Groq then rejected the whole
    # call (tool_use_failed) -- on the last step that lost the topic.
    # agent.py knows the topic id and builds a write-up from the gaps.
    topic_id: Optional[int] = Field(default=None, description="This topic's id (optional)")
    gap_type: str
    confidence: float
    report_text: str = Field(default="", description="A few paragraphs: what you checked, what you found")
    gaps: List["GapArgs"] = Field(
        default_factory=list,
        description=(
            "Each separate thing the deck explains badly, with the questions that exposed it. "
            "Put questions confused about the same missing piece in ONE gap. A question goes in "
            "at most one gap; a question the deck already answers goes in none. Empty only when "
            "gap_type is covered."
        ),
    )


class GapArgs(BaseModel):
    """One gap inside write_report. The model writes the grouping; agent.py
    checks every question against the topic's real matched questions."""

    title: str = Field(description="Short name of what is missing or thin, e.g. 'How EPT removes shadow page tables'")
    gap_type: str = Field(description="complete_omission, shallow_coverage or fragmented_context (never covered)")
    questions: List[str] = Field(description="The student questions behind this gap, copied exactly from the list you were given")
    explanation: str = Field(description="One or two sentences: what the deck says, and what is missing for these questions")
    suggested_fix: str = Field(default="", description="One sentence: what to add, and after which slide")


GapReportArgs.model_rebuild()


def build_tools(ctx: InvestigationContext, own_topic_id: Optional[int] = None) -> list:
    """own_topic_id: the topic this investigation is about. When given,
    get_topic_slides only serves that topic -- a real run fetched two
    neighbouring topics' entire text this way (~3000 tokens each) just
    to read a couple of slides, which is what get_slides is for."""

    @tool
    def get_topic_slides(topic_id: int) -> dict:
        """Returns {"slide_ids": [...], "text": "..."} -- the topic's
        own slide range's stitched text (Stage 1's parsed content within
        Stage 2's topic boundaries, already assembled by Stage 3) along
        with the exact slide_ids that text came from. Pass -1 for the
        synthetic unmatched-questions "topic" (which has no assigned
        slide range and returns an empty list/string). Always the
        obvious first call in any real-topic investigation."""
        if own_topic_id is not None and topic_id != own_topic_id:
            return {
                "error": f"This investigation is about topic {own_topic_id}. To read slides outside it, "
                "call get_slides with the specific slide_ids a search returned."
            }
        dossier = ctx.dossiers_by_id.get(topic_id)
        if dossier is None or not dossier.slide_ids:
            return {"slide_ids": [], "text": ""}
        return {"slide_ids": list(dossier.slide_ids), "text": dossier.window_text}

    @tool
    def get_slides(slide_ids: List[int]) -> List[dict]:
        """Returns the full text of specific slides anywhere in the
        deck, at most 3 per call. search_similar_slides and
        search_expanding_context only tell you WHICH slides look
        relevant (ids, titles, scores) -- call this to actually read
        them before you say what they do or don't explain."""
        slides = []
        for slide_id in slide_ids[:MAX_SLIDES_PER_CALL]:
            slide = ctx.deck.get(slide_id)
            if slide is None:
                slides.append({"slide_id": slide_id, "error": "no such slide"})
            else:
                slides.append({"slide_id": slide.slide_id, "title": slide.title, "text": slide.raw_text})
        return slides

    @tool
    def get_matched_questions(topic_id: int) -> List[dict]:
        """Returns the real student questions matched to this topic by
        Stage 3's semantic similarity + LLM fallback, each with its
        score. Pass -1 for the synthetic unmatched-questions "topic" to
        get every question that didn't confidently match any real
        topic."""
        if topic_id == -1:
            return [{"question": u.question, "score": u.best_score} for u in ctx.unmatched_questions]
        dossier = ctx.dossiers_by_id.get(topic_id)
        if dossier is None:
            return []
        return [{"question": m.question, "score": m.score, "method": m.method} for m in dossier.matched_questions]

    @tool
    def search_expanding_context(anchor_slide_id: int, what_am_i_looking_for: str) -> dict:
        """Grows an examination window outward from an anchor slide,
        checking at each radius whether the described content has been
        found, or whether expansion has crossed into a genuinely
        different topic. Use this when a topic's own slides seem to
        only partially address something -- construct
        what_am_i_looking_for from what you've specifically noticed is
        missing or thin (e.g. "explanation of how dropout works during
        training vs inference"), not a generic restatement of the
        topic's title."""
        target_vec = ctx.embed(what_am_i_looking_for)
        deck_slides = ctx.deck.slides
        n = len(deck_slides)
        anchor_row = next((i for i, s in enumerate(deck_slides) if s.slide_id == anchor_slide_id), None)
        if anchor_row is None:
            return {"status": "gave_up_at_max_radius", "window_slide_ids": []}

        radius = 1
        window_slide_ids: List[int] = []
        while radius <= MAX_RADIUS:
            lo, hi = max(0, anchor_row - radius), min(n - 1, anchor_row + radius)
            window = deck_slides[lo : hi + 1]
            window_slide_ids = [s.slide_id for s in window]
            window_text = "\n\n".join(s.raw_text for s in window if s.raw_text.strip())
            window_vec = ctx.embed(window_text)
            relevance = cosine_similarity(window_vec, target_vec)
            switch_signal = ctx.boundary_switch_signal(anchor_row, radius)

            if relevance > ctx.found_threshold:
                return {"status": "found", "window_slide_ids": window_slide_ids, "relevance": float(relevance)}
            if switch_signal is not None and switch_signal > ctx.switch_threshold:
                return {
                    "status": "hit_topic_switch",
                    "window_slide_ids": window_slide_ids,
                    "relevance": float(relevance),
                }
            radius += 1

        return {"status": "gave_up_at_max_radius", "window_slide_ids": window_slide_ids}

    @tool
    def search_similar_slides(query_text: str, top_k: int = 5) -> List[dict]:
        """Full-deck semantic search over every slide's own content,
        independent of topic boundaries. Use this when a question seems
        entirely unaddressed by this topic and its neighbors, to check
        the rest of the deck before concluding it's a true omission
        rather than a segmentation error. Freely searchable across the
        whole deck, including slides that belong to other topics'
        ranges -- that's expected, not a bug."""
        query_vec = ctx.embed(query_text)
        scored = []
        for s in ctx.deck.slides:
            if not s.raw_text.strip():
                continue
            score = cosine_similarity(ctx.embed(s.raw_text), query_vec)
            scored.append((score, s))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [{"slide_id": s.slide_id, "title": s.title, "score": float(score)} for score, s in scored[:top_k]]

    @tool(args_schema=GapReportArgs)
    def write_report(gap_type: str, confidence: float, report_text: str = "", topic_id: Optional[int] = None, gaps: list = None) -> dict:
        """Terminal tool -- ends this topic's investigation. Call this
        only after you've actually investigated per the system prompt's
        checklist. gap_type must be one of: complete_omission,
        shallow_coverage, fragmented_context, covered. Do not set
        gap_type to complete_omission, or claim in report_text that a
        concept is "not covered" or "omitted," unless you have actually
        called search_similar_slides or search_expanding_context at
        least once in this investigation to verify that -- an
        unverified omission claim will be rejected and you'll be asked
        to actually search first. gaps lists each separate thing the
        deck explains badly, with the exact student questions behind it:
        similar questions share one gap, and answered questions are in
        no gap."""
        return {
            "topic_id": topic_id,
            "gap_type": gap_type,
            "confidence": confidence,
            "report_text": report_text,
            "gaps": [g.model_dump() if hasattr(g, "model_dump") else g for g in (gaps or [])],
        }

    return [
        get_topic_slides,
        get_matched_questions,
        get_slides,
        search_expanding_context,
        search_similar_slides,
        write_report,
    ]
