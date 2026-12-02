"""scoring.py: each metric on a small hand-checked case."""
from __future__ import annotations

import json

import pytest

from ..src import scoring

RAID = ["What is RAID 0?", "What is RAID 1?", "How does RAID 5 use parity?", "Which RAID level for a database?"]
THIN = ["What is thin provisioning?", "What happens when a thin pool fills?"]
BACKGROUND = ["What is a VM?", "What is a container?", "What is Docker?", "What is Kubernetes?"]
ALL = RAID + THIN + BACKGROUND


def key(tmp_path, **raid):
    payload = {"seeded_gaps": [
        {"id": "S1", "name": "RAID", "slides": [10], "seed_question": RAID[0], **({"questions": RAID} if not raid else raid)},
        {"id": "S2", "name": "Thin", "slides": [28], "seed_question": THIN[1], "questions": THIN},
    ]}
    path = tmp_path / "key.json"
    path.write_text(json.dumps(payload))
    return scoring.load_key(str(path), ALL)


def gap(gid, questions, anchor, priority="normal"):
    return {"gap_id": gid, "title": gid, "questions": questions, "anchor": anchor, "related_slide_ids": [], "priority": priority, "topic_id": 0}


def test_every_metric_on_a_known_case(tmp_path):
    k = key(tmp_path)
    gaps = [
        gap("g1", RAID[:3], anchor=9),           # slide 10: RAID found, 3/4 of the family
        gap("g2", [THIN[0]], anchor=40),         # thin provisioning, but far from slide 28
        gap("g3", [THIN[1]], anchor=27, priority="low"),
        gap("g4", BACKGROUND[:2], anchor=60),    # a gap the key does not seed
    ]
    run = scoring.score_run(gaps, k, tolerance=2, majority=0.5)
    s1, s2 = run["seeds"]
    assert (s1["found_majority"], s1["found_seed_question"], s1["placement_distance"]) == (True, True, 0)
    assert s1["question_recall"] == 0.75 and s1["gaps_touching"] == 1 and s1["biggest_share"] == 0.75
    # thin provisioning: split over two gaps; the biggest (a tie, first wins) sits 12 slides away
    assert s2["gaps_touching"] == 2 and s2["biggest_share"] == 0.5 and not s2["found_majority"]
    assert s2["found_seed_question"]  # the seed question's own gap is at slide 28
    assert run["gap_recall_majority"] == 0.5 and run["gap_recall_seed_question"] == 1.0
    assert run["question_recall"] == round(5 / 6, 3)  # 5 of 6 family questions in gaps
    assert run["background_false_positive_rate"] == 0.5
    assert run["main_gaps"] == 3 and run["gap_precision"] == round(2 / 3, 3)
    assert [g["gap_id"] for g in run["unmatched_main_gaps"]] == ["g4"]


def test_triage_labels_adjust_precision(tmp_path):
    gaps = [gap("g1", RAID, anchor=9), gap("g4", BACKGROUND[:2], anchor=60), gap("g5", BACKGROUND[2:], anchor=70)]
    run = scoring.score_run(gaps, key(tmp_path), triage={"g4": "real", "g5": "false_alarm"})
    assert run["gap_precision"] == round(1 / 3, 3) and run["gap_precision_with_triage"] == round(2 / 3, 3)


def test_keyword_families_are_marked_approximate(tmp_path):
    k = key(tmp_path, keywords=r"\braid\b")
    assert k.approximate and k.seeds[0].questions == RAID
    assert set(k.background) == set(BACKGROUND)


def test_anchor_is_read_from_report_text_when_not_recorded(tmp_path):
    report = {"topic_id": 1, "report_text": "Gap t01-g1 (shallow_coverage, confidence 0.90, after slide 11): RAID.",
              "gaps": [{"gap_id": "t01-g1", "title": "RAID", "questions": RAID, "priority": "normal", "related_slide_ids": []}]}
    (tmp_path / "topic_01_report.json").write_text(json.dumps(report))
    assert scoring.load_gaps(str(tmp_path))[0]["anchor"] == 10


def test_runs_aggregate_to_mean_and_spread(tmp_path):
    k = key(tmp_path)
    a = scoring.score_run([gap("g1", RAID, anchor=9), gap("g2", THIN, anchor=27)], k)
    b = scoring.score_run([gap("g1", RAID, anchor=9)], k)
    summary = scoring.aggregate([a, b])
    assert summary["gap_recall_majority"]["mean"] == pytest.approx(0.75) and summary["gap_recall_majority"]["runs"] == 2
