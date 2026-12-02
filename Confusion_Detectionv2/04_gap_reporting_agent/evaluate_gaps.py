"""evaluate_gaps.py — score gap reports against an answer key.

    python 04_gap_reporting_agent/evaluate_gaps.py \\
        --key datasets/cc-unit3/evaluation/answer_key.json \\
        --questions datasets/cc-unit3/data/u3_questions.txt \\
        --reports datasets/cc-unit3/reports \\
        --out datasets/cc-unit3/evaluation

Pass --reports several times (one folder per run of the gap reporter) to
get each run's scores plus the mean and standard deviation across runs.
Writes scores.json, scores.md and triage.json: the main gaps that match
no seeded gap, for a person to label "real" or "false_alarm"; pass that
file back with --triage to get the adjusted precision.

The answer key is never read by the pipeline. Keep it out of git:
datasets/*/evaluation/ is ignored.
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

scoring = importlib.import_module("04_gap_reporting_agent.src.scoring")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--key", type=Path, required=True, help="Answer key JSON (see src/scoring.py)")
    parser.add_argument("--questions", type=Path, required=True, help="The deck's question file, one per line")
    parser.add_argument("--reports", type=Path, action="append", required=True, help="A run's reports folder; repeatable")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tolerance", type=int, default=2, help="Slides a gap's anchor may be from a seeded slide")
    parser.add_argument("--majority", type=float, default=0.5, help="Share of a family its biggest gap must hold")
    parser.add_argument("--triage", type=Path, default=None, help='{"gap_id": "real" | "false_alarm"} labels')
    args = parser.parse_args()

    questions = list(dict.fromkeys(q.strip() for q in args.questions.read_text(encoding="utf-8-sig").splitlines() if q.strip()))
    key = scoring.load_key(str(args.key), questions)
    triage = json.loads(args.triage.read_text(encoding="utf-8")) if args.triage else None
    names = [p.name for p in args.reports]
    runs = [scoring.score_run(scoring.load_gaps(str(p)), key, args.tolerance, args.majority, triage) for p in args.reports]
    summary = scoring.aggregate(runs)

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {"key": str(args.key), "approximate_key": key.approximate, "missing_key_questions": key.missing,
               "family_sizes": {s.id: len(s.questions) for s in key.seeds}, "background": len(key.background),
               "runs": dict(zip(names, runs)), "summary": summary}
    (args.out / "scores.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out / "scores.md").write_text(scoring.render_markdown(runs, names, summary, key), encoding="utf-8")
    template = {g["gap_id"]: (triage or {}).get(g["gap_id"]) for run in runs for g in run["unmatched_main_gaps"]}
    triage_path = args.out / "triage.json"
    if not triage_path.exists():  # never overwrite labels a person wrote
        triage_path.write_text(json.dumps(template, indent=2), encoding="utf-8")
    print((args.out / "scores.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
