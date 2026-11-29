"""Gaps: similar questions grouped into one gap, the model's gaps checked
against the topic's real questions, and the agent loop asking for gaps
(then falling back to similarity) when a gap finding has none."""
from __future__ import annotations

import json

import numpy as np

from ..src.agent import MAX_ITERATIONS, run_topic_investigation
from ..src.grouping import (
    format_question_groups,
    group_similar_questions,
    normalize_gaps,
    similarity_threshold,
    snap_question,
)
from ..src.orchestrator import merge_part_results
from ..src.schema import Gap, GapReport
from .fixtures.mock_groq_responses import (
    QuestionMatch,
    ScriptedChatModel,
    ai_tool_call,
    make_dossier,
    make_fake_context,
)

# Two confusions: three phrasings of "what is EPT", two of "veth pairs".
EPT = ["What is EPT?", "How does EPT work?", "Why is EPT faster than shadow paging?"]
VETH = ["What is a veth pair?", "How do veth pairs connect namespaces?"]
VECTORS = {
    EPT[0]: [1.0, 0.05, 0.0],
    EPT[1]: [0.97, 0.1, 0.0],
    EPT[2]: [0.92, 0.2, 0.05],
    VETH[0]: [0.0, 0.1, 1.0],
    VETH[1]: [0.05, 0.15, 0.96],
}


def _vectors(questions):
    return np.array([VECTORS[q] for q in questions])


def test_alike_questions_share_a_group_and_different_confusions_stay_apart():
    questions = EPT + VETH
    groups = group_similar_questions(_vectors(questions), threshold=0.8)
    as_text = [[questions[i] for i in g] for g in groups]
    assert as_text == [EPT, VETH]  # largest group first, each in input order


def test_threshold_comes_from_pairs_within_a_topic_not_a_constant():
    ept, veth = _vectors(EPT), _vectors(VETH)
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    within = np.concatenate([(unit(v) @ unit(v).T)[np.triu_indices(len(v), k=1)] for v in (ept, veth)])
    assert similarity_threshold([ept, veth], percentile=50) == float(np.percentile(within, 50))
    assert similarity_threshold([ept[:1]]) == 1.0  # no pairs: nothing merges


def test_model_gaps_are_snapped_to_real_questions_and_never_share_one():
    known = EPT + VETH
    best = {q: i for i, q in enumerate(known)}
    raw = [
        {"title": "EPT", "gap_type": "shallow_coverage", "questions": ["what is EPT", EPT[1], "An invented question"]},
        {"title": "Covered is not a gap", "gap_type": "covered", "questions": [VETH[0]]},
        {"title": "Veth", "gap_type": "complete_omission", "questions": [EPT[0], VETH[0], VETH[1]]},
        {"title": "Nothing real", "gap_type": "shallow_coverage", "questions": ["made up"]},
        "not a dict",
    ]
    gaps = normalize_gaps(raw, 6, known, best)

    assert [g.gap_id for g in gaps] == ["t06-g1", "t06-g2"]
    assert gaps[0].questions == [EPT[0], EPT[1]]  # slipped copy snapped, invented one dropped
    assert gaps[1].questions == [VETH[0], VETH[1]]  # EPT[0] already belongs to gap 1
    assert gaps[1].related_slide_ids == [3, 4]
    assert all(g.grouped_by == "agent" for g in gaps)
    assert snap_question("Totally different", known) is None


def test_kickoff_lists_alike_questions_together():
    questions = [{"question": q, "score": 0.8} for q in EPT + VETH[:1]]
    text = format_question_groups(questions, [[0, 1, 2], [3]])
    assert text.index("Similar group 1 (3 questions)") < text.index(EPT[0]) < text.index("Not similar to any other question")


def _context():
    matches = [QuestionMatch(question=q, score=0.8, method="semantic", best_slide_id=i) for i, q in enumerate(EPT + VETH)]
    dossier = make_dossier(0, list(range(6)), "slides", matched_questions=matches)
    ctx = make_fake_context(dossiers=[dossier], vectors_by_text=dict(VECTORS))
    # Five questions are too few for a meaningful percentile; the
    # threshold itself is tested above, so the loop tests pin it.
    ctx._question_threshold = 0.8
    return ctx


def _report_call(call_id, gaps=None, gap_type="shallow_coverage"):
    args = {"topic_id": 0, "gap_type": gap_type, "confidence": 0.8, "report_text": "checked"}
    if gaps is not None:
        args["gaps"] = gaps
    return ai_tool_call("write_report", args, call_id)


def test_report_keeps_the_agents_gaps_and_takes_the_most_serious_type():
    gaps = [
        {"title": "How EPT works", "gap_type": "shallow_coverage", "questions": EPT, "explanation": "only named"},
        {"title": "Veth pairs", "gap_type": "complete_omission", "questions": VETH},
    ]
    result = run_topic_investigation(ScriptedChatModel([_report_call("c1", gaps)]), _context(), 0, "investigate")

    report = result["report"]
    assert result["outcome"] == "completed"
    assert [g.title for g in report.gaps] == ["How EPT works", "Veth pairs"]
    assert report.gaps[0].questions == EPT and report.gaps[0].explanation == "only named"
    assert report.gap_type == "complete_omission"


def test_gap_finding_without_gaps_is_sent_back_once_then_grouped_by_similarity():
    model = ScriptedChatModel([_report_call("c1"), _report_call("c2")])
    result = run_topic_investigation(model, _context(), 0, "investigate")

    assert model.call_count == 2  # asked once for the missing gaps
    report = result["report"]
    assert [g.questions for g in report.gaps] == [EPT, VETH]
    assert all(g.grouped_by == "similarity" for g in report.gaps)


def test_covered_topic_needs_no_gaps():
    result = run_topic_investigation(ScriptedChatModel([_report_call("c1", gap_type="covered")]), _context(), 0, "x")
    assert result["report"].gap_type == "covered" and result["report"].gaps == []


def test_report_on_the_last_step_without_gaps_falls_back_instead_of_asking():
    steps = [ai_tool_call("get_topic_slides", {"topic_id": 0}, f"s{i}") for i in range(MAX_ITERATIONS - 1)]
    model = ScriptedChatModel(steps + [_report_call("last")])
    result = run_topic_investigation(model, _context(), 0, "investigate")
    assert result["outcome"] == "completed"
    assert result["report"].gaps and result["report"].gaps[0].grouped_by == "similarity"


def test_part_reports_merge_their_gaps_with_fresh_ids():
    dossier = make_dossier(5, list(range(10)), "slides")
    part_a = make_dossier(5, [0, 1], "a", matched_questions=[QuestionMatch(q, 0.8, "semantic", 0) for q in EPT])
    part_b = make_dossier(5, [8, 9], "b", matched_questions=[QuestionMatch(q, 0.8, "semantic", 9) for q in VETH])

    def result(gap):
        report = GapReport(topic_id=5, gap_type=gap.gap_type, confidence=0.8, report_text="part", gaps=[gap])
        return {"report": report, "outcome": "completed", "n_tool_calls": 3}

    merged = merge_part_results(
        dossier,
        [
            (part_a, result(Gap(gap_id="t05-g1", title="EPT", gap_type="shallow_coverage", questions=EPT))),
            (part_b, result(Gap(gap_id="t05-g1", title="Veth", gap_type="complete_omission", questions=VETH))),
        ],
    )["report"]
    assert [(g.gap_id, g.title) for g in merged.gaps] == [("t05-g1", "EPT"), ("t05-g2", "Veth")]
    assert merged.gap_type == "complete_omission"


class _ToolUseFailed(Exception):
    """Groq's 400 tool_use_failed, carrying the model's rejected call."""

    status_code = 400

    def __init__(self, generation: str):
        super().__init__("Error code: 400 - tool_use_failed")
        self.body = {"error": {"code": "tool_use_failed", "failed_generation": generation}}


def test_report_rejected_by_the_provider_is_recovered_with_its_gaps():
    # Seen on the unit 3 deck: the model left out topic_id and report_text,
    # Groq rejected the call, and the whole topic part was lost.
    rejected = json.dumps({"name": "write_report", "arguments": {
        "gap_type": "shallow_coverage", "confidence": 0.8,
        "gaps": [{"title": "Veth pairs", "gap_type": "shallow_coverage", "questions": VETH, "explanation": "never shown"}]}})
    model = ScriptedChatModel([_ToolUseFailed(rejected)])
    result = run_topic_investigation(model, _context(), 0, "investigate")

    report = result["report"]
    assert result["outcome"] == "completed" and report.topic_id == 0
    assert [g.questions for g in report.gaps] == [VETH]
    assert report.report_text == "Veth pairs: never shown"  # built from the gaps


def test_forced_conclusion_rejected_by_the_provider_is_recovered_capped():
    rejected = json.dumps({"name": "write_report", "arguments": {
        "gap_type": "shallow_coverage", "confidence": 0.9, "report_text": "cut short",
        "gaps": [{"title": "EPT", "gap_type": "shallow_coverage", "questions": EPT}]}})
    steps = [ai_tool_call("get_topic_slides", {"topic_id": 0}, f"s{i}") for i in range(MAX_ITERATIONS)]
    result = run_topic_investigation(ScriptedChatModel(steps + [_ToolUseFailed(rejected)]), _context(), 0, "x")

    assert result["outcome"] == "cap_hit"
    assert result["report"].confidence == 0.4 and result["report"].gaps[0].questions == EPT


def test_write_report_tool_accepts_a_call_without_topic_id_or_report_text():
    from ..src.tools import GapReportArgs
    args = GapReportArgs(gap_type="covered", confidence=0.9)
    assert args.topic_id is None and args.report_text == "" and args.gaps == []
