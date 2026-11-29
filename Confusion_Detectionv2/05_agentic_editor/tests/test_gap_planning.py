"""The editor plans one change per gap, and every change carries the gap
and the gap's questions it was added for."""
from __future__ import annotations

import json

from ..src._upstream import GapReport
from ..src.planner import EditPlanner, attach_gap
from ..src.revise import revise_edit
from ..src.schema import SlideEdit
from .fixtures.sample_inputs import ScriptedGenerator, make_deck, make_dossier

import importlib

Gap = importlib.import_module("04_gap_reporting_agent.src.schema").Gap

DECK = make_deck(["Cgroups\nlimits and accounting", "Hierarchy\ncgroups are hierarchical", "Limits\nmemory, cpu"])
HIERARCHY = ["Can you show a cgroup hierarchy example?", "How do nested cgroups inherit limits?"]
MEMORY = ["What happens when a cgroup hits its memory limit?"]
QUESTIONS = HIERARCHY + MEMORY


def report_with_gaps():
    return GapReport(
        topic_id=0, gap_type="shallow_coverage", confidence=0.85, report_text="Two things are thin.",
        gaps=[
            Gap(gap_id="t00-g1", title="Cgroup hierarchy", gap_type="shallow_coverage", questions=HIERARCHY, related_slide_ids=[1]),
            Gap(gap_id="t00-g2", title="Memory limit behaviour", gap_type="complete_omission", questions=MEMORY, related_slide_ids=[2]),
        ],
    )


def edit(gap_id, questions, after=1, title="A worked hierarchy"):
    return {"gap_id": gap_id, "operation": "insert_slide_after", "after_slide_id": after, "title": title,
            "bullets": ["one two three", "four five six", "seven eight nine"], "addresses_questions": questions}


def plan(response, **kwargs):
    generator = ScriptedGenerator(json.dumps({"edits": response}))
    edits = EditPlanner(generator).plan_topic(report_with_gaps(), make_dossier(questions=QUESTIONS), DECK, **kwargs)
    return edits, generator


def test_each_gap_gets_one_change_carrying_its_gap_and_questions():
    edits, generator = plan([edit("t00-g1", HIERARCHY), edit("t00-g2", MEMORY, after=2, title="Hitting the limit")])

    assert [(e.gap_id, e.gap_title) for e in edits] == [("t00-g1", "Cgroup hierarchy"), ("t00-g2", "Memory limit behaviour")]
    assert edits[0].addresses_questions == HIERARCHY and edits[1].addresses_questions == MEMORY
    prompt = generator.calls[0][1]
    assert "gap_id t00-g1 -- Cgroup hierarchy" in prompt and MEMORY[0] in prompt


def test_citations_outside_the_gap_are_dropped_and_a_second_change_for_a_gap_is_not_kept():
    edits, _ = plan([edit("t00-g1", HIERARCHY + MEMORY), edit("t00-g1", HIERARCHY[:1], title="Another")])
    assert len(edits) == 1
    assert edits[0].addresses_questions == HIERARCHY  # the memory question belongs to gap 2


def test_a_change_with_no_or_wrong_gap_id_is_matched_by_the_questions_it_answers():
    edits, _ = plan([edit(None, MEMORY), edit("t99-g7", ["no such question"])])
    assert [(e.gap_id, e.addresses_questions) for e in edits] == [("t00-g2", MEMORY)]  # the unmatched one is dropped


def test_a_run_can_ask_for_one_gap_only():
    edits, generator = plan([edit("t00-g2", MEMORY, after=2)], gap_ids=["t00-g2"])
    assert [e.gap_id for e in edits] == ["t00-g2"]
    assert "t00-g1" not in generator.calls[0][1]
    assert plan([], gap_ids=["t00-g9"])[1].calls == []  # an unknown gap costs no call


def test_attach_gap_snaps_slightly_misquoted_questions():
    e = SlideEdit(topic_id=0, after_slide_id=1, title="t", bullets=[], addresses_questions=["can you show a cgroup hierarchy example"])
    attach_gap(e, report_with_gaps().gaps)
    assert e.gap_id == "t00-g1" and e.addresses_questions == [HIERARCHY[0]]


def test_a_revision_keeps_its_gap_and_that_gaps_questions():
    flagged = SlideEdit(topic_id=0, after_slide_id=1, title="t", bullets=["a"], addresses_questions=HIERARCHY,
                        gap_id="t00-g1", gap_title="Cgroup hierarchy")
    generator = ScriptedGenerator(json.dumps({"edits": [edit(None, HIERARCHY[:1] + MEMORY)]}))
    revised = revise_edit(flagged, ["fact-check: wrong"], make_dossier(questions=QUESTIONS), DECK, report_with_gaps(), generator)

    assert (revised.gap_id, revised.gap_title) == ("t00-g1", "Cgroup hierarchy")
    assert revised.addresses_questions == HIERARCHY[:1]
    assert "Student questions behind the gap this slide closes (Cgroup hierarchy)" in generator.calls[0][1]


def test_low_priority_gaps_are_planned_only_when_asked_for_by_id():
    report = report_with_gaps()
    report.gaps[1] = report.gaps[1].model_copy(update={"priority": "low"})
    generator = ScriptedGenerator(json.dumps({"edits": [edit("t00-g1", HIERARCHY), edit("t00-g2", MEMORY, after=2)]}))
    edits = EditPlanner(generator).plan_topic(report, make_dossier(questions=QUESTIONS), DECK)
    assert [e.gap_id for e in edits] == ["t00-g1"] and "t00-g2" not in generator.calls[0][1]
    asked = EditPlanner(ScriptedGenerator(json.dumps({"edits": [edit("t00-g2", MEMORY, after=2)]}))).plan_topic(
        report, make_dossier(questions=QUESTIONS), DECK, gap_ids=["t00-g2"])
    assert [e.gap_id for e in asked] == ["t00-g2"]


def test_changes_cite_questions_by_number_and_get_the_exact_text_back():
    edits, generator = plan([edit("t00-g1", ["Q2", "q1"]), edit("t00-g2", [3], after=2)])
    assert "Q1. " + HIERARCHY[0] in generator.calls[0][1] and "Q3. " + MEMORY[0] in generator.calls[0][1]
    assert edits[0].addresses_questions == [HIERARCHY[1], HIERARCHY[0]]
    assert edits[1].addresses_questions == MEMORY


def test_big_gaps_get_their_own_planning_call_and_small_ones_share():
    from types import SimpleNamespace as G
    from ..src.planner import gap_chunks
    gaps = [G(questions=["q"] * 25), G(questions=["q"] * 4), G(questions=["q"] * 4), G(questions=["q"] * 4), G(questions=["q"] * 2)]
    assert [[len(g.questions) for g in c] for c in gap_chunks(gaps)] == [[25], [4, 4, 4], [2]]


def test_slide_numbers_in_gap_text_become_slide_ids():
    from ..src.planner import text_with_slide_ids
    assert text_with_slide_ids("Add a slide after slide 58; see slides 160–161.") == "Add a slide after slide 57; see slides 159–160."
    assert text_with_slide_ids("RAID 5 needs 3 disks") == "RAID 5 needs 3 disks"
