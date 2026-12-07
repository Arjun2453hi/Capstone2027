"""Save or load a deck's reviewed workspace (suggestions, decisions, edited
wording, fact-check results, run history, teacher labels) as one JSON file
that is committed to git, so another machine opens the same reviewed state.

    python 05_agentic_editor/workspace_snapshot.py load              # on a new machine
    python 05_agentic_editor/workspace_snapshot.py save              # after reviewing, to share
    python 05_agentic_editor/workspace_snapshot.py load --replace    # overwrite local work

The file is decks/<deck>/editor/reviewed_workspace.json. Stop the server
before loading.
"""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import deck_workspace  # noqa: E402

store_module = importlib.import_module("05_agentic_editor.src.workspace_store")
SNAPSHOT_NAME = "reviewed_workspace.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["save", "load"])
    parser.add_argument("--deck", default=None, help="deck id (default: $DECK_ID, else the only deck)")
    parser.add_argument("--state-dir", type=Path, default=None,
                        help="the same root given to serve.py --state-dir (default: the deck's editor/workspace)")
    parser.add_argument("--file", type=Path, default=None, help=f"snapshot path (default: decks/<deck>/editor/{SNAPSHOT_NAME})")
    parser.add_argument("--replace", action="store_true", help="load over a workspace that already has work in it")
    args = parser.parse_args(argv)

    ws = deck_workspace.resolve(args.deck or os.getenv("DECK_ID"))
    state = args.state_dir / ws.deck_id if args.state_dir else ws.editor_state
    path = args.file or ws.editor_dir / SNAPSHOT_NAME
    store = store_module.WorkspaceStore(state)

    if args.action == "save":
        snapshot = store.snapshot()
        path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        decided = sum(p["decision"] == "approved" for p in snapshot["proposals"])
        print(f"Saved {len(snapshot['proposals'])} suggestions ({decided} approved), {len(snapshot['runs'])} runs to {path}")
        return 0
    if not path.exists():
        print(f"No snapshot at {path}", file=sys.stderr)
        return 1
    try:
        counts = store.restore(json.loads(path.read_text(encoding="utf-8")), replace=args.replace)
    except ValueError as exc:
        print(f"{exc}. Use --replace to overwrite the local workspace (its current work is lost).", file=sys.stderr)
        return 1
    print(f"Loaded {counts['proposals']} suggestions, {counts['runs']} runs and {counts['events']} events into {state}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
