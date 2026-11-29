"""run_grouped_reporting.py — gap reporting by question group (src/grouped.py).

A few LLM calls for a whole deck instead of one agent loop per topic:

    python 04_gap_reporting_agent/run_grouped_reporting.py \\
        --deck datasets/cc-unit3/parsed_deck.json \\
        --gap-input datasets/cc-unit3/gap_verification_input.json \\
        --output-dir datasets/cc-unit3/reports

Writes one topic_XX_report.json per topic (same format as the agent's,
so the editor reads them unchanged), index.json, groups.json (every
question group with its evidence slides) and run_summary.json.
--dry-run builds the groups and batches and prints the plan, no calls.

Model: GROQ_GAP_MODEL_NAME, default openai/gpt-oss-120b -- with ~20
calls per deck the larger model fits a free key's daily quota. Keys:
.env.groq-rotation (or GROQ_API_KEY); keys Groq rejects are skipped.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(_PROJECT_ROOT / ".env")

grouped = importlib.import_module("04_gap_reporting_agent.src.grouped")
severity_module = importlib.import_module("04_gap_reporting_agent.src.severity")
mapping_export = importlib.import_module("03_question_mapping.src.export")
deck_storage = importlib.import_module("01_deck_parsing.src.storage")
common_emb = importlib.import_module("common.embeddings")

DEFAULT_MODEL = "openai/gpt-oss-120b"
MAX_WAITS = 6  # times to wait out a per-minute limit on every key before giving up on a call


def usable_credentials():
    from common.groq_rotation import usable_credentials as usable

    good = usable()
    if not good:
        raise RuntimeError("No usable Groq key: set GROQ_API_KEY in .env or keys in .env.groq-rotation")
    return good


def make_generator(model: str):
    from common.groq_rotation import RotatingCompletions

    credentials = usable_credentials()
    adapter = RotatingCompletions(credentials)
    print(f"[groq] {len(credentials)} usable key(s), model {model}; monitoring: {adapter.monitor.path}")

    def generate(system: str, user: str) -> str:
        for attempt in range(MAX_WAITS + 1):
            try:
                response = adapter.create(
                    model=model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    temperature=0,
                    max_tokens=grouped.MAX_OUTPUT_TOKENS,
                    response_format={"type": "json_object"},
                    reasoning_effort="medium",
                )
                return response.choices[0].message.content or ""
            except Exception as exc:  # noqa: BLE001
                text = str(exc)
                if attempt < MAX_WAITS and ("rate_limit" in text or "429" in text or "Rate limit" in text):
                    wait = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", text)
                    seconds = (int(wait.group(1) or 0) * 60 + float(wait.group(2))) if wait else 30.0
                    seconds = min(max(seconds, 5.0), 120.0)
                    print(f"[groq] every key is rate limited; waiting {seconds:.0f}s (attempt {attempt + 1}/{MAX_WAITS})")
                    time.sleep(seconds)
                    continue
                print(f"[groq] call failed: {type(exc).__name__}: {text[:200]}")
                return ""
        return ""

    return generate


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--deck", type=Path, required=True)
    parser.add_argument("--gap-input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=None, help="Grouping similarity threshold (default: from the data)")
    parser.add_argument("--dry-run", action="store_true", help="Build groups and batches, make no LLM call")
    args = parser.parse_args()

    deck = deck_storage.load_deck_json(args.deck)
    gap_input = mapping_export.load_gap_verification_input_json(args.gap_input)
    topic_of, best_slide = {}, {}
    for topic in gap_input.topics:
        for match in topic.matched_questions:
            if match.question not in topic_of or match.score > best_slide.get(("score", match.question), -1):
                topic_of[match.question] = topic.topic_id
                best_slide[match.question] = match.best_slide_id
                best_slide[("score", match.question)] = match.score
    best_slide = {k: v for k, v in best_slide.items() if not isinstance(k, tuple)}
    questions = list(topic_of) + [u.question for u in gap_input.unmatched_questions]
    topic_slides = {t.topic_id: list(t.slide_ids) for t in gap_input.topics}

    model = common_emb.RetrievalEmbeddingModel()
    groups = grouped.build_groups(questions, model.embed, deck, topic_of, threshold=args.threshold)
    batches = grouped.make_batches(groups, deck)
    print(f"{len(questions)} questions -> {len(groups)} groups -> {len(batches)} batches "
          f"(sizes: {[sum(len(g.questions) for g in b) for b in batches]})")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "groups.json").open("w", encoding="utf-8") as f:
        json.dump([{"group_id": g.group_id, "questions": g.questions, "evidence_slides": [s + 1 for s in g.evidence],
                    "stage3_topics": g.topics} for g in groups], f, indent=2, ensure_ascii=False)
    if args.dry_run:
        print(f"dry run: wrote {args.output_dir / 'groups.json'}; no LLM calls made")
        return

    gap_model = os.getenv("GROQ_GAP_MODEL_NAME", DEFAULT_MODEL)
    started = time.time()
    result = grouped.run(groups, deck, make_generator(gap_model), topic_slides, topic_of, best_slide)

    for old in args.output_dir.glob("topic_*_report.json"):
        old.unlink()  # a rerun replaces the whole set
    entries = []
    for topic_id, report in result["reports"].items():
        name = "topic_unmatched_report.json" if topic_id == -1 else f"topic_{topic_id:02d}_report.json"
        with (args.output_dir / name).open("w", encoding="utf-8") as f:
            json.dump(report.model_dump(), f, indent=2, ensure_ascii=False)
        dumped = report.model_dump()
        entries.append({"topic_id": topic_id, "filename": name, "gap_type": report.gap_type, "confidence": report.confidence,
                        "backed_by_questions": sum(1 for t in topic_of.values() if t == topic_id),
                        "outcome": "completed", "gaps": severity_module.gap_entries(dumped, report.confidence)})
    severity_module.save_index_json(severity_module.build_index(entries), args.output_dir / "index.json")

    summary = {
        "model": gap_model, "questions": len(questions), "groups": len(groups), "batches": len(result["batches"]),
        "llm_calls": result["calls"], "failed_batches": result["failed_batches"],
        "gaps": len(result["gaps"]), "questions_in_gaps": sum(len(g["questions"]) for g in result["gaps"]),
        "groups_answered": len(result["answered"]), "questions_unjudged": len(result["unjudged"]),
        "rechecked_gaps": sum(1 for g in result["gaps"] if g.get("rechecked")),
        "seconds": round(time.time() - started),
    }
    with (args.output_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nrun summary:", json.dumps(summary))


if __name__ == "__main__":
    main()
