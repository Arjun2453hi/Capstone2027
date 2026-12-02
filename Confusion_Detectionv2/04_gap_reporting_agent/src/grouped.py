"""grouped.py — gap reporting by question group, a few LLM calls in all.

Replaces the per-topic investigation agent for real question sets. The
agent spent ~10 calls on every 8 questions (one investigation per part
of a topic), resending a growing conversation each time; on the 410
questions of unit 3 that was ~500 calls, and big topics ran out of
steps. Here the evidence gathering the agent did with tools is done in
plain code, once, and the model is only asked to judge:

1. Group the questions (plain code). Complete-linkage grouping of
   question embeddings across the WHOLE question list, not per topic:
   questions about the same thing that Stage 3 sent to neighbouring
   topics still meet. Threshold from grouping.similarity_threshold.
2. Evidence (plain code). For each group, the slides that best match its
   questions anywhere in the deck -- not a fixed window round one topic,
   which is the failure the agent was built to avoid.
3. Batch (plain code). Groups sorted by the slide they point at, packed
   into calls up to a size budget. Fragments of one subject (the
   grouping is strict, so a subject often comes out as several groups)
   point at the same slides and so share a call.
4. Judge (one LLM call per batch, JSON out, no tool calls). For each
   group: answered by the shown slides, or part of a gap. Gaps may merge
   several groups that miss the same piece.
5. Re-check (plain code, then one call per affected batch). A
   "complete_omission" is only kept after a keyword search of the whole
   deck: slides outside the evidence that share the gap's rare terms are
   shown to the model, which keeps, softens or drops the gap.
6. Reports. Each gap goes to the topic of its anchor slide, so the
   editor (which inserts inside a topic) can act on it. One GapReport
   per topic, written like the agent's, gaps carrying their questions.

Everything the model returns is checked like the agent's gaps were
(grouping.normalize_gaps): questions snapped to real ones or dropped, a
question in at most one gap, anchors limited to slides it was shown.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .grouping import _l2, most_severe_gap_type, normalize_gaps, renumber, similarity_threshold
from .schema import Gap, GapReport

# Slides shown per group, and per question when ranking them.
EVIDENCE_PER_QUESTION = 3
EVIDENCE_PER_GROUP = 5
# Slide text is cut to this in a prompt; titles are always kept.
SLIDE_CHARS = 650
# Serialized prompt budget (system + user). Groq's free tier allows 8000
# tokens per minute per request including the reserved output, and the
# rotation adapter estimates tokens as UTF-8 bytes / 3, so 12000 chars
# (~4000 tokens) leaves room for MAX_OUTPUT_TOKENS.
PROMPT_CHAR_BUDGET = 12000
# The reply (gpt-oss reasons before its JSON) is the tight side: a
# 28-question batch overran 3500 tokens and Groq rejected the truncated
# JSON (json_validate_failed). Measured inputs are ~2400 tokens, so 4500
# still fits the 8000-token request limit. Batches are also capped by
# question count, and a failed batch is split and retried (run()).
MAX_OUTPUT_TOKENS = 4500
MAX_QUESTIONS_PER_BATCH = 18
# A gap backed by fewer questions is kept but marked low priority.
MIN_QUESTIONS_FOR_PRIORITY = 2
# Keyword re-check: a term is "rare" if it appears on at most this many
# slides; a slide is worth showing if it has at least MIN_SHARED of the
# gap's rare terms.
RARE_TERM_MAX_SLIDES = 12
MIN_SHARED_TERMS = 2
RECHECK_SLIDES = 4

STOPWORDS = set(
    """a an the and or but if then than so of to in on for with by from at as is are was were be been being do does did
    doing have has had having it its it's this that these those there here what which who whom whose when where why how
    can could should would will shall may might must not no yes i me my we our you your they them their he she his her
    about into over under after before between through during without within also just only very more most less least
    much many some any each every all both either neither such same other another one two three use used using get gets
    explain example examples give show simple step steps walk mean means meaning happen happens happened work works
    difference differ different between versus vs compare compared slide slides say says said really actually exactly""".split()
)

SYSTEM_PROMPT = """You review a lecture deck against the questions students asked about it.

You are given some slides from the deck and groups of student questions.
Each group holds questions that look alike; the slides shown are the ones
that match those questions best in the WHOLE deck.

Give EVERY question a verdict: each question is either in an answered
group or in a gap. Do not skip any.

For every group decide one of:
- answered: the shown slides answer its questions well enough for a
  student. Name the slides.
- part of a gap: something a student needs to answer these questions is
  missing or too thin in the deck.

A gap is what ONE new slide would fix: the explanation a teacher would add
at one place in the deck. Rules:
- Think in slides to add, not in individual questions. All questions
  about one subject that one new slide would answer -- its mechanism,
  its examples, its failure cases, its trade-offs -- go in ONE gap, even
  across groups and even when they ask different sub-questions.
- Prefer few broad gaps. Usually a batch has one gap per subject, rarely
  more than three or four gaps in all. A gap with a single question is
  only right when that question is about something no other question
  here touches.
- Keep two gaps apart only when they need different new slides, at
  different places in the deck.
- A question goes in at most one gap. Copy questions exactly.
- gap_type: "shallow_coverage" (named on the slides but not explained
  well enough to answer), "fragmented_context" (the answer is in the deck
  but split across slides that do not refer to each other), or
  "complete_omission" (nothing on the shown slides addresses it).
- anchor_slide: the shown slide a new slide explaining this should follow.
- confidence: 0 to 1, how sure you are this is a real gap for students.
- Judge only from the slides shown. Do not call a gap "complete_omission"
  just because the slides use different words for the same idea.

Respond with strict JSON only:
{"answered": [{"group": "<id>", "slides": [<slide number>, ...]}],
 "gaps": [{"title": "<what is missing, short>", "gap_type": "<type>", "questions": ["<exact question>", ...],
           "explanation": "<one or two sentences: what the slides say, what is missing>",
           "suggested_fix": "<one sentence: what to add>", "anchor_slide": <slide number>, "confidence": <0-1>}]}"""

RECHECK_PROMPT = """You earlier judged these gaps "complete_omission" (nothing in the deck
addresses them). A keyword search of the whole deck found the extra slides
below, which you had not been shown. For each gap decide again:
- "keep": still nothing in the deck addresses it.
- "shallow_coverage" or "fragmented_context": the extra slides touch it,
  but not well enough / not where a student would find it.
- "drop": the extra slides answer it.

Respond with strict JSON only:
{"decisions": [{"title": "<gap title, as given>", "decision": "keep" | "shallow_coverage" | "fragmented_context" | "drop",
                "anchor_slide": <slide number, may be one of the extra slides>}]}"""


@dataclass
class QuestionGroup:
    group_id: str
    questions: List[str]
    evidence: List[int]  # slide ids, best first
    topics: List[int] = field(default_factory=list)  # Stage 3 topics of its questions


# ---- 1. grouping -----------------------------------------------------------


def group_questions(questions: Sequence[str], vectors: np.ndarray, threshold: float) -> List[List[int]]:
    """Complete-linkage groups of row indices, largest first. scipy's
    hierarchical clustering: the pure-Python version in grouping.py is
    fine for one topic's questions but cubic over a whole question list."""
    from scipy.cluster.hierarchy import fcluster, linkage

    if len(questions) == 0:
        return []
    if len(questions) == 1:
        return [[0]]
    labels = fcluster(linkage(_l2(vectors), method="complete", metric="cosine"), t=1 - threshold, criterion="distance")
    groups: Dict[int, List[int]] = defaultdict(list)
    for i, label in enumerate(labels):
        groups[int(label)].append(i)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


# ---- 2. evidence -------------------------------------------------------------


def evidence_slides(question_vectors: np.ndarray, slide_vectors: np.ndarray, slide_ids: Sequence[int],
                    per_question: int = EVIDENCE_PER_QUESTION, per_group: int = EVIDENCE_PER_GROUP) -> List[int]:
    """Slides that best match a group's questions, deck-wide: each
    question votes for its top `per_question` slides (weighted by
    similarity), best `per_group` kept."""
    sims = _l2(question_vectors) @ _l2(slide_vectors).T
    score: Dict[int, float] = defaultdict(float)
    for row in sims:
        for j in np.argsort(-row)[:per_question]:
            score[slide_ids[j]] += float(row[j])
    return [sid for sid, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:per_group]]


def build_groups(questions: Sequence[str], embed: Callable[[List[str]], np.ndarray], deck, topic_of: Dict[str, int],
                 threshold: Optional[float] = None) -> List[QuestionGroup]:
    """Groups with their evidence. `topic_of`: question -> Stage 3 topic
    (used to calibrate the threshold and to label groups)."""
    questions = list(dict.fromkeys(q for q in questions if q.strip()))
    q_vectors = _l2(np.asarray(embed(questions), dtype=float))
    if threshold is None:
        by_topic: Dict[int, List[int]] = defaultdict(list)
        for i, q in enumerate(questions):
            by_topic[topic_of.get(q, -1)].append(i)
        threshold = similarity_threshold([q_vectors[ix] for ix in by_topic.values() if len(ix) > 1])
    slides = [s for s in deck.slides if (s.raw_text or "").strip()]
    s_vectors = _l2(np.asarray(embed([s.raw_text for s in slides]), dtype=float))
    slide_ids = [s.slide_id for s in slides]
    groups = []
    for n, rows in enumerate(group_questions(questions, q_vectors, threshold), start=1):
        members = [questions[i] for i in rows]
        groups.append(QuestionGroup(
            group_id=f"G{n}",
            questions=members,
            evidence=evidence_slides(q_vectors[rows], s_vectors, slide_ids),
            topics=sorted({topic_of[q] for q in members if q in topic_of}),
        ))
    return groups


# ---- 3. batching -------------------------------------------------------------


def _slide_block(deck, sid: int) -> str:
    slide = deck.get(sid)
    title = (slide.title or "").strip() if slide else ""
    text = re.sub(r"\s+", " ", (slide.raw_text or "") if slide else "").strip()
    if len(text) > SLIDE_CHARS:
        text = text[:SLIDE_CHARS].rstrip() + " [...]"
    return f"[slide {sid + 1}] {title}\n{text}"


def _group_block(group: QuestionGroup) -> str:
    return f"{group.group_id} ({len(group.questions)} questions):\n" + "\n".join(f"- {q}" for q in group.questions)


def batch_user_prompt(batch: Sequence[QuestionGroup], deck) -> str:
    slide_ids = sorted({sid for g in batch for sid in g.evidence})
    return "\n\n".join(
        ["SLIDES"] + [_slide_block(deck, sid) for sid in slide_ids] + ["QUESTION GROUPS"] + [_group_block(g) for g in batch]
    )


def make_batches(groups: Sequence[QuestionGroup], deck, budget: int = PROMPT_CHAR_BUDGET,
                 max_questions: int = MAX_QUESTIONS_PER_BATCH) -> List[List[QuestionGroup]]:
    """Groups ordered by the slide they point at most, packed greedily
    while the serialized prompt stays under `budget`. A group too big
    for a call on its own still gets its own call (its slides are cut
    to fit by dropping its weakest evidence)."""
    ordered = sorted(groups, key=lambda g: (g.evidence[0] if g.evidence else 10**6, g.group_id))
    batches: List[List[QuestionGroup]] = []
    current: List[QuestionGroup] = []
    for group in ordered:
        candidate = current + [group]
        too_many = sum(len(g.questions) for g in candidate) > max_questions
        if current and (too_many or len(SYSTEM_PROMPT) + len(batch_user_prompt(candidate, deck)) > budget):
            batches.append(current)
            candidate = [group]
        while len(candidate) == 1 and len(group.evidence) > 1 and len(SYSTEM_PROMPT) + len(batch_user_prompt(candidate, deck)) > budget:
            group.evidence = group.evidence[:-1]
        current = candidate
    if current:
        batches.append(current)
    return batches


# ---- 4. judging ----------------------------------------------------------------


def parse_json(raw: Optional[str]) -> Optional[dict]:
    if not raw:
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def _slide_id(value, allowed: set) -> Optional[int]:
    """A slide number from the model (1-indexed, as shown) -> slide_id,
    only if it was one of the slides shown."""
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    sid = value - 1
    return sid if sid in allowed else None


@dataclass
class BatchResult:
    gaps: List[dict]  # cleaned raw gaps: title, gap_type, questions (exact), explanation, suggested_fix, anchor, confidence
    answered: Dict[str, List[int]]  # group id -> slide ids the model named
    unjudged: List[str]  # questions the model neither answered nor put in a gap
    ok: bool  # False when the reply could not be parsed at all


def judge_batch(batch: Sequence[QuestionGroup], deck, generate: Callable[[str, str], str]) -> BatchResult:
    questions = [q for g in batch for q in g.questions]
    shown = {sid for g in batch for sid in g.evidence}
    reply = parse_json(generate(SYSTEM_PROMPT, batch_user_prompt(batch, deck)))
    if reply is None:
        return BatchResult([], {}, questions, ok=False)

    gaps = []
    for raw, clean in zip(*_clean_gaps(reply.get("gaps"), questions)):
        anchor = _slide_id(raw.get("anchor_slide"), shown)
        if anchor is None:  # the gap's own questions' best shown slide
            anchor = next((sid for g in batch if set(g.questions) & set(clean["questions"]) for sid in g.evidence), None)
        try:
            confidence = min(max(float(raw.get("confidence", 0.6)), 0.0), 1.0)
        except (TypeError, ValueError):
            confidence = 0.6
        gaps.append({**clean, "anchor": anchor, "confidence": confidence})

    group_ids = {g.group_id for g in batch}
    answered = {}
    for item in reply.get("answered") or []:
        if isinstance(item, dict) and str(item.get("group")) in group_ids:
            answered[str(item["group"])] = [s for s in (_slide_id(v, shown) for v in item.get("slides") or []) if s is not None]
    in_gaps = {q for gap in gaps for q in gap["questions"]}
    answered_questions = {q for g in batch if g.group_id in answered for q in g.questions}
    unjudged = [q for q in questions if q not in in_gaps and q not in answered_questions]
    return BatchResult(gaps, answered, unjudged, ok=True)


def _clean_gaps(raw_gaps, questions: Sequence[str]):
    """(raw dicts, cleaned dicts) for the gaps that survive
    grouping.normalize_gaps' checks, one at a time so a question already
    claimed by an earlier gap is never offered to a later one."""
    raws, cleaned, used = [], [], set()
    for raw in raw_gaps if isinstance(raw_gaps, list) else []:
        if not isinstance(raw, dict):
            continue
        result = normalize_gaps([raw], 0, [q for q in questions if q not in used], {})
        if not result:
            continue
        gap = result[0]
        used |= set(gap.questions)
        raws.append(raw)
        cleaned.append({"title": gap.title, "gap_type": gap.gap_type, "questions": gap.questions,
                        "explanation": gap.explanation, "suggested_fix": gap.suggested_fix})
    return raws, cleaned


# ---- 5. keyword re-check of omissions -----------------------------------------


def _terms(text: str) -> set:
    return {w for w in re.findall(r"[a-z][a-z0-9+\-]{2,}", text.lower()) if w not in STOPWORDS}


def keyword_candidates(gap: dict, deck, shown: set, rare_max: int = RARE_TERM_MAX_SLIDES,
                       min_shared: int = MIN_SHARED_TERMS, limit: int = RECHECK_SLIDES) -> List[int]:
    """Slides NOT shown to the model that share at least `min_shared` of
    the gap's rare terms (terms on at most `rare_max` slides)."""
    slide_terms = {s.slide_id: _terms(s.raw_text or "") for s in deck.slides}
    frequency = Counter(t for terms in slide_terms.values() for t in terms)
    wanted = {t for t in _terms(" ".join(gap["questions"]) + " " + gap["title"]) if 0 < frequency[t] <= rare_max}
    scored = [(len(terms & wanted), sid) for sid, terms in slide_terms.items() if sid not in shown]
    scored = [(n, sid) for n, sid in scored if n >= min_shared]
    return [sid for n, sid in sorted(scored, key=lambda x: (-x[0], x[1]))[:limit]]


def recheck_omissions(gaps: List[dict], batch: Sequence[QuestionGroup], deck, generate) -> List[dict]:
    """Returns `gaps` with every complete_omission that has keyword
    candidates re-judged by one extra call (kept, softened or dropped)."""
    shown = {sid for g in batch for sid in g.evidence}
    suspects = [(gap, keyword_candidates(gap, deck, shown)) for gap in gaps if gap["gap_type"] == "complete_omission"]
    suspects = [(gap, extra) for gap, extra in suspects if extra]
    if not suspects:
        return gaps
    extra_ids = sorted({sid for _, extra in suspects for sid in extra})
    user = "\n\n".join(
        ["EXTRA SLIDES"] + [_slide_block(deck, sid) for sid in extra_ids] + ["GAPS"]
        + [f"title: {gap['title']}\nexplanation: {gap['explanation']}\nquestions:\n" + "\n".join(f"- {q}" for q in gap["questions"])
           for gap, _ in suspects]
    )
    reply = parse_json(generate(RECHECK_PROMPT, user)) or {}
    decisions = {str(d.get("title", "")).strip().lower(): d for d in reply.get("decisions") or [] if isinstance(d, dict)}
    allowed = shown | set(extra_ids)
    kept = []
    for gap in gaps:
        decision = decisions.get(gap["title"].strip().lower()) if any(gap is s for s, _ in suspects) else None
        if decision is None:
            kept.append(gap)
            continue
        verdict = str(decision.get("decision", "keep")).strip()
        if verdict == "drop":
            continue
        new = dict(gap, rechecked=True)
        if verdict in ("shallow_coverage", "fragmented_context"):
            new["gap_type"] = verdict
        anchor = _slide_id(decision.get("anchor_slide"), allowed)
        if anchor is not None:
            new["anchor"] = anchor
        kept.append(new)
    return kept


# ---- 5b. merging duplicate gaps across batches --------------------------------

CONSOLIDATE_PROMPT = """These gaps were found in separate passes over one part of a lecture deck.
A teacher will fix each gap by adding ONE new slide, so a gap should be
everything one new slide would explain. Several of these gaps are pieces
of the same subject (its mechanism, examples, failure cases, trade-offs)
and should become one gap, especially when they point at the same or
neighbouring slides.

Combine every set of gaps that one new slide would fix together, and
give each combined gap a short title for that slide. Keep a gap apart
only if it needs its own slide at a different place in the deck.

Respond with strict JSON only:
{"merge": [{"gaps": [<gap number>, ...], "title": "<title of the combined gap>"}, ...]}
(gaps not listed stay as they are; an empty list if nothing combines)"""

SEVERITY = {"complete_omission": 3, "fragmented_context": 2, "shallow_coverage": 1}


def consolidate(gaps: List[dict], generate) -> List[dict]:
    """One small call (titles and explanations only) naming duplicate
    gaps; each named set becomes one gap holding all their questions,
    with the biggest member's title, explanation and anchor."""
    if len(gaps) < 2:
        return gaps
    user = "\n\n".join(
        f"{n}. {g['title']} ({g['gap_type']}, {len(g['questions'])} questions"
        f"{', fix after slide ' + str(g['anchor'] + 1) if g.get('anchor') is not None else ''})\n{g['explanation']}\n"
        + "\n".join(f"- {q}" for q in g["questions"][:3])
        for n, g in enumerate(gaps, start=1)
    )
    reply = parse_json(generate(CONSOLIDATE_PROMPT, user)) or {}
    taken, merged = set(), []
    for entry in reply.get("merge") or []:
        title = entry.get("title") if isinstance(entry, dict) else None
        members = entry.get("gaps") if isinstance(entry, dict) else entry
        if not isinstance(members, list):
            continue
        idx = sorted({m - 1 for m in members if isinstance(m, int) and not isinstance(m, bool) and 0 < m <= len(gaps)} - taken)
        if len(idx) < 2:
            continue
        taken |= set(idx)
        parts = [gaps[i] for i in idx]
        lead = max(parts, key=lambda g: len(g["questions"]))
        merged.append({
            **lead,
            "title": str(title).strip() if isinstance(title, str) and title.strip() else lead["title"],
            "questions": list(dict.fromkeys(q for g in parts for q in g["questions"])),
            "gap_type": max((g["gap_type"] for g in parts), key=lambda t: SEVERITY.get(t, 0)),
            "confidence": max(g["confidence"] for g in parts),
            "rechecked": any(g.get("rechecked") for g in parts),
            "merged_from": len(parts),
        })
    return merged + [g for i, g in enumerate(gaps) if i not in taken]


# ---- 6. reports -----------------------------------------------------------------


def topic_for(gap: dict, topic_slides: Dict[int, List[int]], topic_of: Dict[str, int]) -> int:
    """The topic whose slides hold the gap's anchor; failing that, the
    Stage 3 topic most of its questions were mapped to."""
    for topic_id, slide_ids in topic_slides.items():
        if gap.get("anchor") is not None and gap["anchor"] in slide_ids:
            return topic_id
    votes = Counter(topic_of[q] for q in gap["questions"] if q in topic_of)
    return votes.most_common(1)[0][0] if votes else -1


def build_reports(gaps: List[dict], answered_groups: List[QuestionGroup], unjudged: List[str], topic_slides: Dict[int, List[int]],
                  topic_of: Dict[str, int], best_slide: Dict[str, Optional[int]]) -> Dict[int, GapReport]:
    """One GapReport per topic that has questions. Topics with no gap are
    "covered"; a topic's confidence is the mean of its gaps'."""
    by_topic: Dict[int, List[dict]] = defaultdict(list)
    for gap in gaps:
        by_topic[topic_for(gap, topic_slides, topic_of)].append(gap)
    questions_by_topic: Dict[int, List[str]] = defaultdict(list)
    for q, t in topic_of.items():
        questions_by_topic[t].append(q)
    answered_by_topic: Dict[int, List[QuestionGroup]] = defaultdict(list)
    for group in answered_groups:
        votes = Counter(topic_of[q] for q in group.questions if q in topic_of)
        if votes:
            answered_by_topic[votes.most_common(1)[0][0]].append(group)

    reports = {}
    for topic_id in sorted(set(questions_by_topic) | set(by_topic)):
        topic_gaps = renumber([
            Gap(gap_id="tmp", title=g["title"], gap_type=g["gap_type"], questions=g["questions"],
                explanation=g["explanation"], suggested_fix=g["suggested_fix"],
                related_slide_ids=sorted({sid for sid in [g.get("anchor")] + [best_slide.get(q) for q in g["questions"]] if sid is not None}),
                anchor_slide_id=g.get("anchor"),
                grouped_by="agent", priority="low" if len(g["questions"]) < MIN_QUESTIONS_FOR_PRIORITY else "normal")
            for g in sorted(by_topic.get(topic_id, []), key=lambda g: -len(g["questions"]))
        ], topic_id)
        # Topic confidence from its main gaps; low-priority ones only if that is all there is.
        main = [g for g in by_topic.get(topic_id, []) if len(g["questions"]) >= MIN_QUESTIONS_FOR_PRIORITY]
        confidences = [g["confidence"] for g in (main or by_topic.get(topic_id, []))]
        lines = [f"Judged by question group (grouped.py): {len(questions_by_topic.get(topic_id, []))} matched questions."]
        for gap, raw in zip(topic_gaps, sorted(by_topic.get(topic_id, []), key=lambda g: -len(g["questions"]))):
            anchor = f", after slide {raw['anchor'] + 1}" if raw.get("anchor") is not None else ""
            lines.append(f"Gap {gap.gap_id} ({gap.gap_type}{', low priority' if gap.priority == 'low' else ''}, confidence {raw['confidence']:.2f}{anchor}"
                         f"{', re-checked against a deck-wide keyword search' if raw.get('rechecked') else ''}): "
                         f"{gap.title}. {gap.explanation} Fix: {gap.suggested_fix}")
        for group in answered_by_topic.get(topic_id, []):
            lines.append(f"Answered by the deck: {group.group_id} ({len(group.questions)} questions, e.g. "
                         f"\"{group.questions[0]}\").")
        left = [q for q in unjudged if topic_of.get(q) == topic_id]
        if left:
            lines.append(f"Not judged (no verdict in the reply): {len(left)} question(s).")
        reports[topic_id] = GapReport(
            topic_id=topic_id,
            assigned_slide_ids=list(topic_slides.get(topic_id, [])),
            discovered_slide_ids=sorted({g["anchor"] for g in by_topic.get(topic_id, []) if g.get("anchor") is not None}),
            gap_type=most_severe_gap_type(topic_gaps, "covered"),
            confidence=round(float(np.mean(confidences)), 3) if confidences else 0.9,
            report_text="\n\n".join(lines),
            gaps=topic_gaps,
        )
    return reports


# ---- the whole run ---------------------------------------------------------------


def run(groups: List[QuestionGroup], deck, generate, topic_slides, topic_of, best_slide,
        progress: Callable[[str], None] = print) -> dict:
    """Judges every batch, re-checks omissions, builds the reports.
    Returns {"reports", "batches", "calls", "failed_batches", "gaps", "answered", "unjudged"}."""
    batches = make_batches(groups, deck)
    calls = 0

    def counted(system, user):
        nonlocal calls
        calls += 1
        return generate(system, user)

    def judge_with_split(batch) -> BatchResult:
        """A reply that fails (usually cut off mid-JSON) is retried as two
        smaller batches, down to single groups."""
        result = judge_batch(batch, deck, counted)
        if result.ok or len(batch) == 1:
            return result
        half = len(batch) // 2
        progress(f"  reply failed for {len(batch)} groups; retrying as {half} + {len(batch) - half}")
        parts = [judge_with_split(batch[:half]), judge_with_split(batch[half:])]
        return BatchResult(
            gaps=[g for p in parts for g in p.gaps],
            answered={k: v for p in parts for k, v in p.answered.items()},
            unjudged=[q for p in parts for q in p.unjudged],
            ok=any(p.ok for p in parts),
        )

    def judge_skipped(batch, result) -> BatchResult:
        """One retry for questions the reply gave no verdict, shown on
        their own with the same evidence slides."""
        if not result.ok or not result.unjudged:
            return result
        left = set(result.unjudged)
        retry = [QuestionGroup(g.group_id, [q for q in g.questions if q in left], g.evidence, g.topics)
                 for g in batch if left & set(g.questions)]
        again = judge_batch(retry, deck, counted)
        if not again.ok:
            return result
        progress(f"  re-asked {len(left)} question(s) left without a verdict; {len(again.unjudged)} still left")
        return BatchResult(
            gaps=result.gaps + again.gaps,
            answered={**result.answered, **again.answered},
            unjudged=again.unjudged,
            ok=True,
        )

    all_gaps, answered_groups, unjudged, failed = [], [], [], []
    for n, batch in enumerate(batches, start=1):
        result = judge_with_split(batch)
        result = judge_skipped(batch, result)
        if not result.ok:
            failed.append(n)
            unjudged += result.unjudged
            progress(f"batch {n}/{len(batches)}: reply could not be parsed ({sum(len(g.questions) for g in batch)} questions unjudged)")
            continue
        gaps = recheck_omissions(result.gaps, batch, deck, counted)
        all_gaps += gaps
        answered_groups += [g for g in batch if g.group_id in result.answered]
        unjudged += result.unjudged
        progress(f"batch {n}/{len(batches)}: {sum(len(g.questions) for g in batch)} questions, "
                 f"{len(gaps)} gap(s), {len(result.answered)} group(s) answered, {len(result.unjudged)} unjudged")
    by_topic: Dict[int, List[dict]] = defaultdict(list)
    for gap in all_gaps:
        by_topic[topic_for(gap, topic_slides, topic_of)].append(gap)
    before = len(all_gaps)
    all_gaps = [gap for topic_id in sorted(by_topic) for gap in consolidate(by_topic[topic_id], counted)]
    progress(f"merged duplicate gaps across batches: {before} -> {len(all_gaps)}")
    reports = build_reports(all_gaps, answered_groups, unjudged, topic_slides, topic_of, best_slide)
    return {"reports": reports, "batches": batches, "calls": calls, "failed_batches": failed,
            "gaps": all_gaps, "answered": answered_groups, "unjudged": unjudged}
