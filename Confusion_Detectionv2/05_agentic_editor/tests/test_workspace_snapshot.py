import json

import pytest

from ..src.workspace_store import WorkspaceStore
from .. import workspace_snapshot


def _reviewed(tmp_path):
    store = WorkspaceStore(tmp_path / "a")
    run = store.create_run("gap", target_id=6, message="Queued")
    store.update_run(run["id"], status="completed")
    store.event(run["id"], "checkpoint_saved", proposal_count=2)
    ids = store.add_proposals([{"title": "Kept", "bullets": ["x"]}, {"title": "Dropped", "bullets": ["y"]}], run["id"])
    store.decide(ids[0], "approved")
    store.decide(ids[1], "rejected")
    (store.directory / "teacher_labels.json").write_text(json.dumps({"Q?": {"gap_type": "thin"}}), encoding="utf-8")
    return store, run, ids


def test_a_snapshot_restores_the_same_reviewed_workspace_elsewhere(tmp_path):
    store, run, ids = _reviewed(tmp_path)
    snapshot = json.loads(json.dumps(store.snapshot()))  # through JSON, as the committed file is
    fresh = WorkspaceStore(tmp_path / "b")
    assert fresh.restore(snapshot) == {"proposals": 2, "runs": 1, "events": 1}
    assert fresh.proposals() == store.proposals()  # ids, decisions, text and order
    assert fresh.runs() == store.runs() and fresh.events(run["id"]) == store.events(run["id"])
    assert json.loads((fresh.directory / "teacher_labels.json").read_text()) == {"Q?": {"gap_type": "thin"}}


def test_loading_never_silently_overwrites_local_work(tmp_path):
    store, _, _ = _reviewed(tmp_path)
    snapshot = store.snapshot()
    other = WorkspaceStore(tmp_path / "b")
    other.add_proposals([{"title": "Local work", "bullets": ["z"]}], "local")
    with pytest.raises(ValueError):
        other.restore(snapshot)
    assert [p["title"] for p in other.proposals()] == ["Local work"]
    other.restore(snapshot, replace=True)
    assert sorted(p["title"] for p in other.proposals()) == ["Dropped", "Kept"]


def test_a_snapshot_cannot_write_outside_the_workspace(tmp_path):
    snapshot = {**_reviewed(tmp_path)[0].snapshot(), "files": {"../escape.json": {}}}
    with pytest.raises(ValueError):
        WorkspaceStore(tmp_path / "b").restore(snapshot)
    assert not (tmp_path / "escape.json").exists()


def test_the_committed_cc_unit2_snapshot_loads_with_its_approved_slides(tmp_path):
    assert workspace_snapshot.main(["load", "--deck", "cc-unit2", "--state-dir", str(tmp_path)]) == 0
    rows = WorkspaceStore(tmp_path / "cc-unit2").proposals()
    approved = [p for p in rows if p["decision"] == "approved"]
    assert approved and all(p["accepted"] and not p["problems"] for p in approved)
    assert workspace_snapshot.main(["load", "--deck", "cc-unit2", "--state-dir", str(tmp_path)]) == 1  # not twice
