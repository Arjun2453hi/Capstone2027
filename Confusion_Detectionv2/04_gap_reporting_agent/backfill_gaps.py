"""backfill_gaps.py — adds gaps to reports written before gaps existed.

Rerunning stage 4 (run_gap_reporting.py) is the real way to get gaps:
the agent groups the questions itself. That takes hundreds of Groq calls,
so this script gives the saved reports gaps without any model call, from
evidence already in the repo:

- Every saved suggestion for a topic (05_agentic_editor/output/
  reviewed_suggestions.json, all read by a person) names the student
  questions it answers. The questions one suggestion answers become one
  gap; suggestions that share a question share a gap.
- Questions no suggestion answers are left outside every gap.
- Each gap is marked grouped_by="backfill", so the editor and the
  frontend can say it was not grouped by the agent.

It then tags each saved suggestion (reviewed_suggestions.json and
edit_plan.json) with the gap it answers, and refreshes index.json.
Reports that already have gaps, and covered reports, are left alone.

    python 04_gap_reporting_agent/backfill_gaps.py           # writes the files
    python 04_gap_reporting_agent/backfill_gaps.py --dry-run # prints only
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

schema = importlib.import_module("04_gap_reporting_agent.src.schema")
grouping = importlib.import_module("04_gap_reporting_agent.src.grouping")
severity_module = importlib.import_module("04_gap_reporting_agent.src.severity")

REPORTS_DIR = _PROJECT_ROOT / "04_gap_reporting_agent" / "output"
GAP_INPUT = _PROJECT_ROOT / "03_question_mapping" / "gap_verification_input.json"
EDITOR_OUTPUT = _PROJECT_ROOT / "05_agentic_editor" / "output"
SUGGESTION_FILES = (EDITOR_OUTPUT / "reviewed_suggestions.json", EDITOR_OUTPUT / "edit_plan.json")

BACKFILL_NOTE = (
    "Rebuilt from the reviewed suggestion that answers these questions; this report was written "
    "before reports had gaps. Rerun stage 4 for the agent's own grouping."
)
OPERATION_LABEL = {"insert_slide_after": "New slide after slide", "append_bullets": "Bullets added to slide"}


def _load(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save(payload, path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")


def _suggestions_by_topic(reviewed: dict) -> dict:
    return {int(t): items for t, items in reviewed.get("topics", {}).items()}


def backfill_report(report: dict, matches: list, suggestions: list) -> list:
    """Gaps for one report dict from its topic's saved suggestions."""
    known = [m["question"] for m in matches]
    best_slides = {m["question"]: m.get("best_slide_id") for m in matches}
    seeds = []  # [(questions, suggestion)]
    for item in suggestions:
        questions = [q for q in (grouping.snap_question(c, known) for c in item.get("addresses_questions", [])) if q]
        questions = list(dict.fromkeys(questions))
        if questions:
            seeds.append((questions, item))
    # Suggestions that share a question answer the same gap.
    merged = []  # [[questions, [items]]]
    for questions, item in seeds:
        target = next((m for m in merged if set(m[0]) & set(questions)), None)
        if target is None:
            merged.append([list(questions), [item]])
        else:
            target[0] += [q for q in questions if q not in target[0]]
            target[1].append(item)
    gaps = []
    for questions, items in merged:
        lead = next((i for i in items if i.get("accepted")), items[0])
        title = lead.get("title") or questions[0]
        if lead.get("operation") == "append_bullets":
            title = f"More detail on {title}"
        fix = f"{OPERATION_LABEL.get(lead.get('operation'), 'Change at slide')} {lead['after_slide_id'] + 1}: {lead.get('title', '')}".strip()
        gaps.append(
            schema.Gap(
                gap_id=schema.gap_id_for(report["topic_id"], len(gaps) + 1),
                title=grouping._short(title),
                gap_type=report["gap_type"],
                questions=questions,
                explanation=BACKFILL_NOTE,
                suggested_fix=fix,
                related_slide_ids=sorted({best_slides[q] for q in questions if best_slides.get(q) is not None}),
                grouped_by="backfill",
            ).model_dump()
        )
    return gaps


def tag_suggestions(items: list, gaps: list) -> int:
    """Sets gap_id/gap_title on each saved suggestion: the gap holding
    most of the questions it answers. Returns how many were tagged."""
    tagged = 0
    for item in items:
        cited = set(item.get("addresses_questions", []))
        best = max(gaps, key=lambda g: len(cited & set(g["questions"])), default=None)
        if best is not None and cited & set(best["questions"]):
            item["gap_id"], item["gap_title"] = best["gap_id"], best["title"]
            tagged += 1
    return tagged


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    gap_input = _load(GAP_INPUT)
    matches_by_topic = {t["topic_id"]: t["matched_questions"] for t in gap_input["topics"]}
    reviewed_path = SUGGESTION_FILES[0]
    reviewed = _load(reviewed_path) if reviewed_path.exists() else {"topics": {}}
    suggestions = _suggestions_by_topic(reviewed)

    gaps_by_topic = {}
    for path in sorted(REPORTS_DIR.glob("topic_*_report.json")):
        report = _load(path)
        topic_id = report["topic_id"]
        if report.get("gaps"):
            gaps_by_topic[topic_id] = report["gaps"]
            print(f"topic {topic_id}: already has {len(report['gaps'])} gap(s), left alone")
            continue
        if report["gap_type"] == "covered":
            continue
        gaps = backfill_report(report, matches_by_topic.get(topic_id, []), suggestions.get(topic_id, []))
        if not gaps:
            print(f"topic {topic_id}: no saved suggestion to rebuild gaps from ({report['gap_type']}, confidence {report['confidence']})")
            continue
        gaps_by_topic[topic_id] = gaps
        print(f"topic {topic_id}: {len(gaps)} gap(s)")
        for g in gaps:
            print(f"    {g['gap_id']} ({len(g['questions'])} questions): {g['title']}")
        if not args.dry_run:
            report["gaps"] = gaps
            schema.GapReport(**report)  # fail loudly before writing anything malformed
            _save(report, path)

    for path in SUGGESTION_FILES:
        if not path.exists():
            continue
        payload = _load(path)
        if "topics" in payload:
            groups = [(int(t), items) for t, items in payload["topics"].items()]
        else:
            by_topic = {}
            for item in payload.get("edits", []):
                by_topic.setdefault(item["topic_id"], []).append(item)
            groups = list(by_topic.items())
        tagged = sum(tag_suggestions(items, gaps_by_topic.get(t, [])) for t, items in groups)
        print(f"{path.name}: {tagged} suggestion(s) tagged with their gap")
        if not args.dry_run:
            _save(payload, path)

    index_path = REPORTS_DIR / "index.json"
    if index_path.exists() and not args.dry_run:
        index = _load(index_path)
        for entry in index:
            report = _load(REPORTS_DIR / entry["filename"])
            entry["gaps"] = severity_module.gap_entries(report, report["confidence"])
        _save(index, index_path)
        print(f"{index_path.name}: gap entries refreshed")


if __name__ == "__main__":
    main()
