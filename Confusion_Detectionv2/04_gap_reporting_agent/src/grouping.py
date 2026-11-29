"""grouping.py — turns a topic's student questions into gaps.

Two pieces, both plain code:

- `group_similar_questions`: average-linkage grouping of question
  embeddings. Questions confused about the same thing tend to be phrased
  alike, so the groups are handed to the agent in its kickoff message as
  a starting point ("these look alike"), and are the fallback grouping
  when the agent gives no usable gaps. The merge threshold is not a
  guessed constant: `similarity_threshold` takes it from the real
  distribution of pairwise similarities between questions of the same
  topic (claude.md Section 6's lesson, same as the search thresholds).
- `normalize_gaps`: cleans the gaps the model wrote into its report.
  The model is not trusted with the question text: every question is
  snapped to one of the topic's real matched questions (or dropped),
  a question is kept in only the first gap that claims it, and a gap's
  related slides come from Stage 3's best matches, not the model.
"""
from __future__ import annotations

import difflib
import re
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from .schema import Gap, gap_id_for
from .severity import GAP_TYPE_WEIGHT

OPEN_GAP_TYPES = ("complete_omission", "shallow_coverage", "fragmented_context")

# Two questions are "alike" when their similarity is in the top quarter
# of question pairs that share a topic. Pairs from the same topic, not the
# whole deck: questions in one topic all sit close together (the deck-wide
# 90th percentile, 0.67 on bge-small, chained 11 namespace and veth
# questions of topic 11 into one group). Measured on the 140 real
# questions this gives 0.74, which keeps the three "how do I set up a
# veth pair" questions together and apart from "chroot vs pivot_root".
SIMILARITY_PERCENTILE = 75.0
# The model sometimes slips copying a question ("What is" for "What's").
# A copy this close to one real question is that question.
MIN_QUESTION_MATCH = 0.9
MAX_TITLE_CHARS = 90


def _l2(embeddings: np.ndarray) -> np.ndarray:
    embeddings = np.asarray(embeddings, dtype=float)
    if embeddings.ndim != 2 or embeddings.size == 0:
        return embeddings.reshape(len(embeddings), -1) if embeddings.size else np.zeros((0, 1))
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return embeddings / norms


def similarity_threshold(groups: List[np.ndarray], percentile: float = SIMILARITY_PERCENTILE) -> float:
    """The cosine similarity above which two questions count as alike,
    from every pair of questions that share a group (topic). `groups`:
    one embedding matrix per topic. 1.0 (nothing merges) without pairs."""
    pairs = []
    for embeddings in groups:
        unit = _l2(embeddings)
        if len(unit) > 1:
            pairs.append((unit @ unit.T)[np.triu_indices(len(unit), k=1)])
    if not pairs:
        return 1.0
    return float(np.percentile(np.concatenate(pairs), percentile))


def group_similar_questions(embeddings: np.ndarray, threshold: float) -> List[List[int]]:
    """Complete-linkage agglomerative grouping: repeatedly merge the two
    groups whose least similar pair is most similar, while that is at
    least `threshold` -- so every pair in a group is alike. Returns lists of row indices, largest group first
    (ties: earliest question first), each list in input order."""
    unit = _l2(embeddings)
    n = len(unit)
    if n == 0:
        return []
    sims = unit @ unit.T
    groups: List[List[int]] = [[i] for i in range(n)]
    while len(groups) > 1:
        best, pair = -np.inf, None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                # Complete linkage: a group's weakest pair decides. Average
                # linkage chained a topic's 13 namespace/veth questions
                # into one group, since within a topic they all sit close.
                score = float(sims[np.ix_(groups[a], groups[b])].min())
                if score > best:
                    best, pair = score, (a, b)
        if pair is None or best < threshold:
            break
        a, b = pair
        groups[a] = sorted(groups[a] + groups[b])
        del groups[b]
    groups.sort(key=lambda g: (-len(g), g[0]))
    return groups


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (text or "").lower())).strip()


def snap_question(question: str, known: Sequence[str], min_ratio: float = MIN_QUESTION_MATCH) -> Optional[str]:
    """The real question `question` is a copy of, or None."""
    wanted = _normalize(question)
    if not wanted:
        return None
    for k in known:
        if _normalize(k) == wanted:
            return k
    ratio, closest = max(((difflib.SequenceMatcher(None, wanted, _normalize(k)).ratio(), k) for k in known), default=(0.0, None))
    return closest if ratio >= min_ratio else None


def _short(text: str, limit: int = MAX_TITLE_CHARS) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _related(questions: Iterable[str], best_slide_by_question: Dict[str, Optional[int]]) -> List[int]:
    return sorted({best_slide_by_question[q] for q in questions if best_slide_by_question.get(q) is not None})


def normalize_gaps(
    raw_gaps,
    topic_id: int,
    known_questions: Sequence[str],
    best_slide_by_question: Dict[str, Optional[int]],
) -> List[Gap]:
    """The model's gaps, made safe to act on. Dropped: anything that is
    not a dict, a gap type that is not an open gap ("covered" is not a
    gap), and a gap left with no real question. Never raises."""
    gaps: List[Gap] = []
    used = set()
    for raw in raw_gaps if isinstance(raw_gaps, list) else []:
        if not isinstance(raw, dict):
            continue
        gap_type = str(raw.get("gap_type") or "").strip()
        if gap_type not in OPEN_GAP_TYPES:
            continue
        questions = []
        cited = raw.get("questions")
        for q in cited if isinstance(cited, list) else []:
            real = snap_question(str(q), known_questions)
            if real is not None and real not in used:
                used.add(real)
                questions.append(real)
        if not questions:
            continue
        gaps.append(
            Gap(
                gap_id=gap_id_for(topic_id, len(gaps) + 1),
                title=_short(raw.get("title") or questions[0]),
                gap_type=gap_type,
                questions=questions,
                explanation=str(raw.get("explanation") or "").strip(),
                suggested_fix=str(raw.get("suggested_fix") or "").strip(),
                related_slide_ids=_related(questions, best_slide_by_question),
                grouped_by="agent",
            )
        )
    return gaps


def similarity_gaps(
    topic_id: int,
    questions: Sequence[str],
    embed: Callable[[str], np.ndarray],
    threshold: float,
    gap_type: str,
    best_slide_by_question: Dict[str, Optional[int]],
    explanation: str,
) -> List[Gap]:
    """Gaps made by grouping `questions` by similarity alone -- for when
    no agent judgement of which questions belong together exists. Each
    gap is titled with its most central question."""
    questions = list(dict.fromkeys(q for q in questions if q))
    if not questions or gap_type not in OPEN_GAP_TYPES:
        return []
    vectors = _l2(np.vstack([np.asarray(embed(q), dtype=float) for q in questions]))
    gaps = []
    for group in group_similar_questions(vectors, threshold):
        members = [questions[i] for i in group]
        centre = vectors[group].mean(axis=0)
        central = members[int(np.argmax(vectors[group] @ centre))]
        gaps.append(
            Gap(
                gap_id=gap_id_for(topic_id, len(gaps) + 1),
                title=_short(central),
                gap_type=gap_type,
                questions=members,
                explanation=explanation,
                related_slide_ids=_related(members, best_slide_by_question),
                grouped_by="similarity",
            )
        )
    return gaps


def renumber(gaps: List[Gap], topic_id: int) -> List[Gap]:
    """Same gaps, ids reassigned 1..n (after merging part reports)."""
    return [g.model_copy(update={"gap_id": gap_id_for(topic_id, i)}) for i, g in enumerate(gaps, start=1)]


def most_severe_gap_type(gaps: List[Gap], fallback: str) -> str:
    if not gaps:
        return fallback
    return max((g.gap_type for g in gaps), key=lambda t: GAP_TYPE_WEIGHT.get(t, 0.0))


def format_question_groups(questions: List[dict], groups: List[List[int]]) -> str:
    """The kickoff message's question list, with alike questions listed
    together. `questions`: dicts with "question" and "score"."""
    if not questions:
        return "(none)"
    lines = []
    alike = [g for g in groups if len(g) > 1]
    single = [g[0] for g in groups if len(g) == 1]
    for n, group in enumerate(alike, start=1):
        lines.append(f"Similar group {n} ({len(group)} questions):")
        lines += [f"- {questions[i]['question']} (score {questions[i].get('score', 0):.3f})" for i in group]
    if single:
        if alike:
            lines.append("Not similar to any other question:")
        lines += [f"- {questions[i]['question']} (score {questions[i].get('score', 0):.3f})" for i in single]
    return "\n".join(lines)
