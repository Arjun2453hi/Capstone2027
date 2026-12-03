"""deck_evaluation.py on the committed Unit 3 decks (before and after
inserting the editor's slides). The numbers are the saved runs' own."""
from __future__ import annotations

from pathlib import Path

import pytest

from ..src import deck_evaluation
from ..src.web_api import create_app, load_dataset

ROOT = Path(__file__).resolve().parents[2] / "datasets"
ORIGINAL, EDITED = ROOT / "cc-unit3", ROOT / "cc-unit3-edited"
pytestmark = pytest.mark.skipif(not (EDITED / "reports").exists(), reason="edited Unit 3 run not present")


@pytest.fixture(scope="module")
def result():
    return deck_evaluation.before_after(str(ORIGINAL), str(EDITED), key_path=None)


def test_gap_reduction_matches_the_saved_runs(result):
    g = result["gap_reduction"]
    assert (g["before"]["gaps"], g["after"]["gaps"]) == (47, 36)
    assert (g["before"]["main_gaps"], g["after"]["main_gaps"]) == (30, 14)
    assert (g["before"]["questions_in_gaps"], g["after"]["questions_in_gaps"]) == (271, 118)
    assert g["after"]["total_severity"] < g["before"]["total_severity"]


def test_question_outcomes_add_up_and_cited_questions_close_most(result):
    qa = result["questions_answered"]
    assert sum(qa["overall"].values()) == result["questions"] == 410
    assert sum(row["questions"] for row in qa["by_group"].values()) == 410
    cited = qa["by_group"]["cited_by_inserted_slide"]
    assert cited["rate_before"] == 1.0 and cited["rate_after"] < 0.2
    assert qa["newly_flagged_cited_by_inserted"] == 0


def test_content_retrieval_and_traceability(result):
    c, r, t = result["content"], result["retrieval"], result["traceability"]
    assert (c["slides_before"], c["slides_after"], c["slides_added"]) == (163, 188, 25)
    assert c["editor_passed_checks"] == 25 and sum(c["editor_blocked_reasons"].values()) == 5
    assert 0 < c["mean_new_wording_share"] <= 1
    assert r["mean_best_score_after"] >= r["mean_best_score_before"]
    assert t["slides_whose_questions_were_all_in_a_gap"] == t["slides"] == 25
    assert sum(row["questions"] for row in result["by_topic"]) == 410
    assert result["seeded"] is None  # no key passed


def test_endpoint_serves_it_for_a_dataset_linked_to_its_edited_run(tmp_path):
    from fastapi.testclient import TestClient

    with TestClient(create_app(state_dir=tmp_path, dataset=load_dataset(ORIGINAL))) as client:
        data = client.get("/api/evaluation/before-after").json()
    assert data["available"] and data["gap_reduction"]["after"]["gaps"] == 36


def test_endpoint_says_unavailable_without_an_edited_run(tmp_path):
    from fastapi.testclient import TestClient

    with TestClient(create_app(state_dir=tmp_path)) as client:  # Unit 2: no edited run
        assert client.get("/api/evaluation/before-after").json()["available"] is False
