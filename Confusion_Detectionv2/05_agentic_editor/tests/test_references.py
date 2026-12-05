"""references.py and its use by the fact-check, writer and reviser -- no
network, no real embedding model: a bag-of-words fake stands in."""
from __future__ import annotations

import numpy as np

from ..src.references import ReferenceStore, evidence_block
from ..src.schema import CheckedEdit
from .fixtures.sample_inputs import make_deck, make_dossier, make_edit

VOCAB = ["swift", "md5", "partition", "top", "bits", "replica", "delete", "marker", "s3", "version", "raid", "parity"]


class BagOfWords:
    name = "bag-of-words"

    def embed(self, texts):
        return np.array([[t.lower().count(w) + 1e-3 for w in VOCAB] for t in texts], dtype=float)

    embed_query = embed


def _store(tmp_path):
    (tmp_path / "swift.txt").write_text(
        "Source: https://docs.example/swift\nLicense: test\n\n"
        + "Swift takes the top bits of the md5 hash to pick the partition of an object. " * 8, encoding="utf-8")
    (tmp_path / "s3.txt").write_text(
        "Source: https://docs.example/s3\n\n" + "In s3 a delete adds a delete marker to the version history. " * 8,
        encoding="utf-8")
    return ReferenceStore(tmp_path, embedding_model=BagOfWords(), cache_dir=tmp_path / "cache")


def test_passages_keep_their_source_and_search_finds_the_right_document(tmp_path):
    store = _store(tmp_path)
    assert {p.source for p in store.passages} == {"https://docs.example/swift", "https://docs.example/s3"}
    hits = store.search("swift md5 partition top bits", k=1, min_score=0.5)
    assert hits and hits[0].name == "swift"
    assert store.search("raid parity", k=2, min_score=0.9) == []  # nothing relevant: no evidence


def test_evidence_block_numbers_each_passage_once_and_says_which_bullet_it_serves(tmp_path):
    store = _store(tmp_path)
    hit = store.search("swift md5 partition", k=1, min_score=0.5)
    block = evidence_block([("bullet 1", hit), ("bullet 2", hit)])
    assert block.count("[R1]") == 1 and "closest to bullet 1: R1" in block and "closest to bullet 2: R1" in block


def test_grounded_fact_check_sees_passages_and_unconfirmed_claims_become_notes(tmp_path):
    from ..src.verifier import EditVerifier, attach_findings

    prompts = []

    class Gen:
        def generate(self, system, user):
            prompts.append((system, user))
            return '{"problems": [{"where": "unverified", "issue": "cannot confirm the default replica count"}]}'

    edit = make_edit(title="Swift partitions", bullets=["Swift takes the top bits of the md5 hash.",
                                                        "Each partition has a replica on three devices.",
                                                        "The ring maps partitions to devices."])
    checked = CheckedEdit(edit=edit)
    attach_findings(EditVerifier(Gen(), references=_store(tmp_path)), checked, make_dossier(),
                    make_deck(["A\nx", "B\ny", "C\nz"]))
    system, user = prompts[0]
    assert "trusted references" in system and "Reference passages (trusted sources):" in user and "[R1]" in user
    assert checked.accepted and checked.notes == ["fact-check, unverified: cannot confirm the default replica count"]


def test_writer_gets_reference_passages_for_the_gap(tmp_path):
    from ..src.planner import EditPlanner

    prompts = []

    class Gen:
        def generate(self, system, user):
            prompts.append((system, user))
            return '{"edits": []}'

    class Report:
        topic_id, gap_type, confidence = 0, "shallow_coverage", 0.9
        report_text = "Gap: how Swift picks a partition from the md5 hash."

    EditPlanner(Gen(), references=_store(tmp_path)).plan_topic(Report(), make_dossier(), make_deck(["A\nx", "B\ny", "C\nz"]))
    system, user = prompts[0]
    assert "Reference passages from trusted sources" in system and "swift" in user.lower() and "[R1]" in user


def test_the_documents_a_slide_was_checked_against_are_recorded_for_the_reviewer(tmp_path):
    from ..src.verifier import EditVerifier, attach_findings

    class Gen:
        def generate(self, system, user):
            return '{"problems": []}'

    edit = make_edit(title="Swift partitions", bullets=["Swift takes the top bits of the md5 hash.",
                                                        "In s3 a delete adds a delete marker.",
                                                        "The ring maps partitions to devices."])
    checked = CheckedEdit(edit=edit)
    attach_findings(EditVerifier(Gen(), references=_store(tmp_path)), checked, make_dossier(),
                    make_deck(["A\nx", "B\ny", "C\nz"]))
    assert {s["url"] for s in checked.sources} == {"https://docs.example/swift", "https://docs.example/s3"}


def test_evidence_shrinks_until_the_request_fits_and_goes_only_as_a_last_resort(monkeypatch):
    from ..src.harness import estimate_tokens
    from ..src.references import fit_prompt

    monkeypatch.setenv("EDITOR_HARNESS_MAX_REQUEST_TOKENS", "3000")
    base = "question " * 200
    make = lambda words: base + "evidence " * words
    user = fit_prompt(make, "system", 1000, start_words=4000)
    assert 0 < user.count("evidence") < 4000  # trimmed, not dropped
    assert estimate_tokens("system", user, 1000) <= 3000
    assert fit_prompt(lambda words: "x" * 20000 + "evidence " * words, "system", 1000, 4000).count("evidence") == 0
