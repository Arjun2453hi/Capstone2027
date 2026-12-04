"""run_gap_reporting.py — CLI driver for 04_gap_reporting_agent.

Run directly (NOT `python -m ...` -- 04_gap_reporting_agent starts with
a digit, same reason every other stage's runner does this):

    python "04_gap_reporting_agent/run_gap_reporting.py"

from the Confusion_Detectionv2 directory, or with any absolute/relative
path to this file from elsewhere.
"""
from __future__ import annotations

import argparse
import os
import importlib
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(_PROJECT_ROOT / ".env")

orchestrator_module = importlib.import_module("04_gap_reporting_agent.src.orchestrator")
severity_module = importlib.import_module("04_gap_reporting_agent.src.severity")
mapping_export = importlib.import_module("03_question_mapping.src.export")
deck_storage = importlib.import_module("01_deck_parsing.src.storage")
common_emb = importlib.import_module("common.embeddings")
common_llm = importlib.import_module("common.llm_client")

DEFAULT_DECK_PATH = _PROJECT_ROOT / "01_deck_parsing" / "parsed_deck.json"
DEFAULT_GAP_INPUT_PATH = _PROJECT_ROOT / "03_question_mapping" / "gap_verification_input.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"
DEFAULT_INDEX_PATH = None  # resolved from output_dir if not given


def _previous_outcomes(index_path: Path) -> dict:
    """topic_id -> outcome from an earlier run's index.json, so reports
    this run didn't touch keep the outcome they were written with."""
    if not index_path.exists():
        return {}
    with index_path.open("r", encoding="utf-8") as f:
        return {e["topic_id"]: e.get("outcome", "unknown") for e in json.load(f)}


def run(
    deck_path: Path,
    gap_input_path: Path,
    output_dir: Path,
    index_path: Path = None,
    limit: int = None,
    topic_ids: list = None,
):
    index_path = index_path or (output_dir / "index.json")

    deck = deck_storage.load_deck_json(deck_path)
    gap_input = mapping_export.load_gap_verification_input_json(gap_input_path)
    print(f"Deck: {deck_path} ({len(deck.slides)} slides)")
    print(
        f"Gap verification input: {gap_input_path} "
        f"({gap_input.total_topics} topics, {len(gap_input.unmatched_questions)} unmatched)"
    )

    if topic_ids is not None:
        wanted = set(topic_ids)
        topics_to_run = [t for t in gap_input.topics if t.topic_id in wanted]
        found_ids = {t.topic_id for t in topics_to_run}
        missing = wanted - found_ids - {-1}
        if missing:
            print(f"[warn] --topic-ids requested {sorted(missing)} but no such topic(s) exist in gap_verification_input.json")
        unmatched_to_run = gap_input.unmatched_questions if -1 in wanted else []
        print(
            f"Scoped run: only topic_id(s) {sorted(found_ids)} (--topic-ids); unmatched-questions topic "
            f"{'included' if -1 in wanted else 'skipped'} this run."
        )
    elif limit is not None:
        topics_to_run = gap_input.topics[:limit]
        unmatched_to_run = []
        print(f"Scoped run: only the first {limit} topic(s) (--limit); unmatched-questions topic skipped this run.")
    else:
        topics_to_run = gap_input.topics
        unmatched_to_run = gap_input.unmatched_questions

    embedding_model = common_emb.RetrievalEmbeddingModel()
    print(f"Embedding model: {embedding_model.name}")

    ctx = orchestrator_module.build_investigation_context(
        deck, gap_input.topics, gap_input.unmatched_questions, embedding_model
    )
    print(f"found_threshold={ctx.found_threshold:.4f} switch_threshold={ctx.switch_threshold:.4f}")

    chat_model = common_llm.get_validated_chat_groq()
    print(f"Groq model: {common_llm.resolve_model_name()}")

    results = orchestrator_module.run_all_topics(chat_model, ctx, topics_to_run, unmatched_to_run, output_dir)

    summary = orchestrator_module.summarize_outcomes(results)
    print(f"\nrun summary: {summary}")

    # Index every report on disk, not just this run's -- a scoped run
    # (--topic-ids/--limit) used to overwrite index.json with only its
    # own topics, dropping every earlier report from the ranking.
    outcomes = _previous_outcomes(index_path)
    outcomes.update({r["topic_id"]: r["outcome"] for r in results})
    backed_by = {d.topic_id: d.cluster_size for d in gap_input.topics}
    backed_by[-1] = len(gap_input.unmatched_questions)
    index_entries = []
    for topic_id, backed_by_questions in backed_by.items():
        report_path = output_dir / orchestrator_module.report_filename(topic_id)
        if not backed_by_questions or not report_path.exists():
            continue
        with report_path.open("r", encoding="utf-8") as f:
            report = json.load(f)
        index_entries.append(
            {
                "topic_id": topic_id,
                "filename": report_path.name,
                "gap_type": report["gap_type"],
                "confidence": report["confidence"],
                "backed_by_questions": backed_by_questions,
                "outcome": outcomes.get(topic_id, "unknown"),
            }
        )
    index = severity_module.build_index(index_entries)
    severity_module.save_index_json(index, index_path)
    print(f"\nWrote: {index_path}")
    print("\ntop 5 by severity:")
    for entry in index[:5]:
        print(
            f"  topic {entry['topic_id']}: {entry['gap_type']} severity={entry['severity']:.3f} "
            f"confidence={entry['confidence']:.2f} backed_by={entry['backed_by_questions']}"
        )

    return results, index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deck", type=Path, default=DEFAULT_DECK_PATH)
    parser.add_argument("--gap-input", type=Path, default=DEFAULT_GAP_INPUT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--index-out", type=Path, default=None)
    parser.add_argument(
        "--limit", type=int, default=None, help="Only run the first N topics (skips the unmatched-questions topic)."
    )
    parser.add_argument(
        "--topic-ids",
        type=int,
        nargs="+",
        default=None,
        help="Only run these exact topic_id(s), e.g. --topic-ids 0 2 3 4. Include -1 to also run the unmatched-questions topic. Takes precedence over --limit.",
    )
    parser.add_argument(
        "--runs", type=int, default=None,
        help="Independent investigations per topic; the majority verdict is kept (default: $GAP_AGENT_RUNS or 1).",
    )
    args = parser.parse_args()
    if args.runs:
        os.environ["GAP_AGENT_RUNS"] = str(args.runs)

    run(args.deck, args.gap_input, args.output_dir, args.index_out, limit=args.limit, topic_ids=args.topic_ids)


if __name__ == "__main__":
    main()
