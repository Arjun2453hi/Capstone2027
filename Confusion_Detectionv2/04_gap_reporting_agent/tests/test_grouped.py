"""grouped.py: question groups, deck-wide evidence, batching, the judge's
JSON checked like the agent's gaps, the keyword re-check of omissions,
duplicate merging, and per-topic reports -- all with a scripted model."""
from __future__ import annotations

import json

import numpy as np

from ..src import grouped
from ..src._upstream import Deck, Slide

TEXTS = [
    "Thin provisioning\nCapacity is allocated on demand from a shared pool.",
    "Lustre\nMetadata server MDS and object storage servers OSS.",
    "Quorums\nWrite to w nodes, read from r nodes.",
    "Over-subscription\nThin pools can promise more capacity than the disks hold; alerts warn admins.",
]
DECK = Deck(source_pdf="x.pdf", num_pages=4, slides=[
    Slide(slide_id=i, slide_number=i + 1, title=t.splitlines()[0], title_font_size=18.0, raw_text=t) for i, t in enumerate(TEXTS)
])
THIN = ["What is thin provisioning?", "How does thin provisioning allocate space?"]
LUSTRE = ["How does a Lustre client read a file?"]
VEC = {
    THIN[0]: [1, 0, 0], THIN[1]: [0.95, 0.1, 0], LUSTRE[0]: [0, 1, 0],
    TEXTS[0]: [1, 0, 0], TEXTS[1]: [0, 1, 0], TEXTS[2]: [0, 0, 1], TEXTS[3]: [0.6, 0, 0.2],
}


def embed(texts):
    return np.array([VEC[t] for t in texts], dtype=float)


class Script:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, system, user):
        self.calls.append((system, user))
        return json.dumps(self.replies.pop(0)) if self.replies else ""


TOPIC_OF = {THIN[0]: 0, THIN[1]: 0, LUSTRE[0]: 1}
TOPIC_SLIDES = {0: [0, 3], 1: [1, 2]}


def groups():
    return grouped.build_groups(THIN + LUSTRE, embed, DECK, TOPIC_OF, threshold=0.8)


def test_alike_questions_group_and_evidence_comes_from_the_whole_deck():
    gs = groups()
    assert [g.questions for g in gs] == [THIN, LUSTRE]
    assert gs[0].evidence[0] == 0 and 3 in gs[0].evidence  # slide 3 is outside nothing: deck-wide ranking
    assert gs[1].evidence[0] == 1


def test_batches_stay_under_the_prompt_budget_and_keep_every_group():
    gs = groups()
    small = grouped.make_batches(gs, DECK, budget=len(grouped.SYSTEM_PROMPT) + 250)
    assert sorted(g.group_id for b in small for g in b) == ["G1", "G2"] and len(small) == 2
    assert len(grouped.make_batches(gs, DECK)) == 1


def test_judge_keeps_real_questions_shown_anchors_and_reports_unjudged():
    gs = groups()
    script = Script({
        "answered": [{"group": "G2", "slides": [2]}],
        "gaps": [
            {"title": "Running out of space", "gap_type": "shallow_coverage", "questions": [THIN[0].lower(), "invented?"],
             "explanation": "pool exhaustion not covered", "suggested_fix": "add a slide", "anchor_slide": 1, "confidence": 0.8},
            {"title": "Covered is not a gap", "gap_type": "covered", "questions": [THIN[1]]},
            {"title": "Bad anchor", "gap_type": "shallow_coverage", "questions": [THIN[0]], "anchor_slide": 99},
        ],
    })
    result = grouped.judge_batch(gs, DECK, script)
    assert [g["questions"] for g in result.gaps] == [[THIN[0]]]  # snapped; invented dropped; THIN[0] not reused
    assert result.gaps[0]["anchor"] == 0 and result.gaps[0]["confidence"] == 0.8
    assert result.answered == {"G2": [1]}
    assert result.unjudged == [THIN[1]]


def test_unparseable_reply_marks_the_batch_failed():
    result = grouped.judge_batch(groups(), DECK, Script())
    assert not result.ok and result.unjudged == THIN + LUSTRE


def test_claimed_omission_is_rechecked_against_slides_found_by_keyword():
    gs = [g for g in groups() if g.group_id == "G1"]
    gs[0].evidence = [0]  # the over-subscription slide was not shown
    gap = {"title": "Pool runs out", "gap_type": "complete_omission", "questions": ["What happens when a thin pool promises more capacity than the disks hold?"],
           "explanation": "", "suggested_fix": "", "anchor": 0, "confidence": 0.9}
    assert grouped.keyword_candidates(gap, DECK, {0}) == [3]
    script = Script({"decisions": [{"title": "Pool runs out", "decision": "shallow_coverage", "anchor_slide": 4}]})
    out = grouped.recheck_omissions([gap], gs, DECK, script)
    assert out[0]["gap_type"] == "shallow_coverage" and out[0]["anchor"] == 3 and out[0]["rechecked"]
    assert "[slide 4] Over-subscription" in script.calls[0][1]
    dropped = grouped.recheck_omissions([gap], gs, DECK, Script({"decisions": [{"title": "pool runs out", "decision": "drop"}]}))
    assert dropped == []


def test_duplicate_gaps_from_different_batches_are_merged():
    a = {"title": "Thin pools", "gap_type": "shallow_coverage", "questions": [THIN[0]], "explanation": "x", "anchor": 0, "confidence": 0.6}
    b = {"title": "Thin provisioning space", "gap_type": "complete_omission", "questions": THIN[1:], "explanation": "y", "anchor": 3, "confidence": 0.9}
    c = {"title": "Lustre", "gap_type": "shallow_coverage", "questions": LUSTRE, "explanation": "z", "anchor": 1, "confidence": 0.7}
    out = grouped.consolidate([a, b, c], Script({"merge": [[1, 2], [3, 3]]}))
    assert out[0]["questions"] == THIN and out[0]["gap_type"] == "complete_omission" and out[0]["confidence"] == 0.9
    assert out[1] is c


def test_whole_run_writes_one_report_per_topic_with_gaps_tied_to_questions():
    reply = {
        "answered": [{"group": "G2", "slides": [2]}],
        "gaps": [{"title": "Thin provisioning in depth", "gap_type": "shallow_coverage", "questions": THIN,
                  "explanation": "only defined", "suggested_fix": "worked example", "anchor_slide": 1, "confidence": 0.8}],
    }
    script = Script(reply)
    result = grouped.run(groups(), DECK, script, TOPIC_SLIDES, TOPIC_OF, {THIN[0]: 0, THIN[1]: 0, LUSTRE[0]: 1}, progress=lambda m: None)

    assert result["calls"] == 1  # one batch, no omission, a single gap per topic: nothing to merge
    thin, lustre = result["reports"][0], result["reports"][1]
    assert thin.gap_type == "shallow_coverage" and thin.gaps[0].gap_id == "t00-g1" and thin.gaps[0].questions == THIN
    assert thin.confidence == 0.8 and thin.gaps[0].related_slide_ids == [0]
    assert lustre.gap_type == "covered" and lustre.gaps == [] and "Answered by the deck: G2" in lustre.report_text


def test_a_failed_reply_is_split_and_retried_instead_of_losing_the_batch():
    script = Script(None, {"answered": [{"group": "G1", "slides": [1]}], "gaps": []},
                    {"answered": [], "gaps": [{"title": "Lustre read path", "gap_type": "shallow_coverage", "questions": LUSTRE, "anchor_slide": 2}]})
    script.replies[0] = "not json"  # first reply unusable
    original = script.__call__

    def call(system, user):
        reply = script.replies.pop(0) if script.replies else ""
        script.calls.append((system, user))
        return reply if isinstance(reply, str) else json.dumps(reply)

    result = grouped.run(groups(), DECK, call, TOPIC_SLIDES, TOPIC_OF, {}, progress=lambda m: None)
    assert len(script.calls) == 3 and not result["failed_batches"]
    assert result["reports"][1].gaps[0].questions == LUSTRE and result["unjudged"] == []


def test_batches_are_capped_by_question_count():
    assert [len(b) for b in grouped.make_batches(groups(), DECK, max_questions=2)] == [1, 1]


def test_questions_left_without_a_verdict_are_asked_again():
    first = {"answered": [{"group": "G2", "slides": [2]}], "gaps": [
        {"title": "Thin provisioning", "gap_type": "shallow_coverage", "questions": [THIN[0]], "anchor_slide": 1}]}
    second = {"answered": [], "gaps": [
        {"title": "Allocation", "gap_type": "shallow_coverage", "questions": [THIN[1]], "anchor_slide": 1}]}
    script = Script(first, second, {"merge": [{"gaps": [1, 2], "title": "How thin provisioning allocates space"}]})
    result = grouped.run(groups(), DECK, script, TOPIC_SLIDES, TOPIC_OF, {}, progress=lambda m: None)

    assert THIN[0] not in script.calls[1][1] and THIN[1] in script.calls[1][1]  # only the skipped question re-asked
    assert result["unjudged"] == []
    gap = result["reports"][0].gaps[0]
    assert gap.questions == THIN and gap.title == "How thin provisioning allocates space" and gap.priority == "normal"


def test_a_gap_backed_by_one_question_is_low_priority():
    reply = {"answered": [{"group": "G1", "slides": [1]}], "gaps": [
        {"title": "Lustre read path", "gap_type": "shallow_coverage", "questions": LUSTRE, "anchor_slide": 2, "confidence": 0.7}]}
    result = grouped.run(groups(), DECK, Script(reply), TOPIC_SLIDES, TOPIC_OF, {}, progress=lambda m: None)
    assert result["reports"][1].gaps[0].priority == "low"
