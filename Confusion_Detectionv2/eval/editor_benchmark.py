"""editor_benchmark.py -- score the agentic editor's slides against golden slides.

Reproduces the 3 Dec 2026 gap-evaluation report so a change to the editor
can be measured instead of guessed at:

  generate  run the current editor (plan -> check -> fact-check -> revise)
            on the 25 Unit 3 gaps and save the slides it delivers
  judge     score a set of slides per gap against the golden slide, with
            the report's formulas:
              Output = 20 * (.40 C + .35 K + .10 L + .15 U), each 0-5
              Gold   = 100 * (supported + .5 * partial) / golden points

What the editor sees per gap (never the golden slide): the gap's title, the
original deck's slides around the golden insertion point, and the four real
Unit 3 student questions closest to the title. That is less than the
original run's gap reports gave it, so the comparison does not favour the
new code.

The judge is a different model family from both the writer and the
fact-checker, so the editor is not graded by its own checker. Scores are
one model's judgment, not human ground truth: compare runs scored by the
same judge, and read the per-gap notes.

    python eval/editor_benchmark.py generate --out eval/reports/editor-<name>
    python eval/editor_benchmark.py judge --slides eval/reports/editor-<name>/slides.json
    python eval/editor_benchmark.py judge --slides eval/datasets/cc-unit3/baseline_added_slides.json --out eval/reports/editor-baseline
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

GOLDEN = ROOT / "eval/datasets/gold/cc-unit3.gap25.golden.json"
DATA = ROOT / "eval/datasets/cc-unit3"
DEFAULT_JUDGE = "google/gemini-4-neon"
WINDOW_BEFORE, WINDOW_AFTER, N_QUESTIONS = 3, 2, 4


def _golden():
    return json.loads(GOLDEN.read_text(encoding="utf-8"))["gaps"]


# --- generate -----------------------------------------------------------------

def _inputs(deck, questions, embed):
    """Per gap: (report, dossier) built only from the title, the deck and the questions."""
    import numpy as np

    upstream = importlib.import_module("05_agentic_editor.src._upstream")
    q_vecs = embed.embed(questions)
    q_vecs = q_vecs / np.linalg.norm(q_vecs, axis=1, keepdims=True)
    out = []
    for i, gap in enumerate(_golden()):
        anchor = gap["insert_after_original_slide"] - 1  # slide_id of the original slide
        ids = [s for s in range(anchor - WINDOW_BEFORE, anchor + WINDOW_AFTER + 1) if deck.get(s) is not None]
        t = embed.embed_query([gap["title"]])[0]
        t = t / np.linalg.norm(t)
        best = np.argsort(-(q_vecs @ t))[:N_QUESTIONS]
        matches = [upstream.QuestionMatch(question=questions[j], score=float(q_vecs[j] @ t), method="semantic",
                                          best_slide_id=anchor) for j in best]
        dossier = upstream.TopicDossier(
            topic_id=i, slide_ids=ids, slide_range=f"Slides {ids[0] + 1}-{ids[-1] + 1}", boundary_confidence=0.0,
            window_text="\n\n".join(deck.get(s).raw_text for s in ids), cluster_size=len(matches), matched_questions=matches)
        report = upstream.GapReport(
            topic_id=i, assigned_slide_ids=ids, gap_type="shallow_coverage", confidence=0.85,
            report_text=(f"Gap: {gap['title']}. The students' questions below show that the slides around slide "
                         f"{anchor + 1} do not explain this well enough for them to answer the questions. "
                         f"Add a slide after slide {anchor + 1} that does."))
        out.append((gap, report, dossier))
    return out


def generate(out_dir: Path, workers: int, references_dir=None, only=None) -> None:
    editor = importlib.import_module("05_agentic_editor.src")
    planner_mod = importlib.import_module("05_agentic_editor.src.planner")
    revise = importlib.import_module("05_agentic_editor.src.revise")
    verifier_mod = importlib.import_module("05_agentic_editor.src.verifier")
    upstream = importlib.import_module("05_agentic_editor.src._upstream")
    from common.embeddings.retrieval import RetrievalEmbeddingModel

    deck = upstream.load_deck_json(str(DATA / "parsed_deck.original.json"))
    questions = [l.strip() for l in (DATA / "questions.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    inputs = _inputs(deck, questions, RetrievalEmbeddingModel())
    if only:
        inputs = [item for item in inputs if item[0]["gap_id"] in only]
    refs = importlib.import_module("05_agentic_editor.src.references").load(references_dir) if references_dir else None
    writer_model = planner_mod.editor_model_name()
    checker_model = planner_mod.verifier_model_name() or writer_model
    print(f"writer: {writer_model} | fact-check: {checker_model} | references: "
          f"{f'{len(refs.passages)} passages' if refs else 'none'} | {len(inputs)} gaps", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    partial = out_dir / "slides.partial.jsonl"  # one line per finished gap: a rerun resumes from here
    done = {}
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["gap_id"]] = row
    if done:
        print(f"resuming: {len(done)} gap(s) already done", flush=True)
    import threading
    write_lock = threading.Lock()

    def one(item):
        gap, report, dossier = item
        if gap["gap_id"] in done:
            return done[gap["gap_id"]]
        writer = editor.GroqEditGenerator()
        planner = editor.EditPlanner(writer, insert_only=False, references=refs)
        verifier = verifier_mod.EditVerifier(planner_mod.verifier_generator(writer, 1500), references=refs)
        # A managed runtime is kept by suggest_for_topic, so every provider failure is recorded here.
        failures = []
        harness = importlib.import_module("05_agentic_editor.src.harness")
        runtime = harness.RequestRuntime(emit=lambda event, **f: failures.append(f.get("error")) if event == "model_failure" else None,
                                         managed=True)
        writer.runtime = runtime
        if hasattr(verifier.generator, "runtime"):
            verifier.generator.runtime = runtime
        try:
            checked = revise.suggest_for_topic(report, dossier, deck, {dossier.topic_id: dossier}, planner, verifier)
        except Exception as exc:  # one gap's failure must not lose the others
            print(f"[error] {gap['gap_id']}: {type(exc).__name__}: {exc}", flush=True)
            checked = []
        rows = [{"accepted": c.accepted, "title": c.edit.title, "bullets": c.edit.bullets,
                 "after_slide": c.edit.after_slide_id + 1, "essential_points": c.edit.essential_points,
                 "addresses_questions": c.edit.addresses_questions, "problems": c.problems, "revisions": c.revisions}
                for c in checked]
        errors = {k: v for k, v in (("writer", writer.last_error), ("fact_check", getattr(verifier.generator, "last_error", None))) if v}
        if failures:
            errors["provider_failures"] = failures[:6]
        print(f"[done] {gap['gap_id']}: {sum(r['accepted'] for r in rows)} of {len(rows)} accepted"
              + (f" | errors: {errors}" if errors else ""), flush=True)
        result = {"errors": errors, "gap_id": gap["gap_id"], "questions": [m.question for m in dossier.matched_questions],
                  "slides": [r for r in rows if r["accepted"]], "rejected": [r for r in rows if not r["accepted"]]}
        with write_lock:
            with partial.open("a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, inputs))
    (out_dir / "slides.json").write_text(json.dumps(
        {"writer_model": writer_model, "fact_check_model": checker_model, "gaps": results}, indent=1, ensure_ascii=False),
        encoding="utf-8")
    delivered = sum(1 for r in results if r["slides"])
    print(f"Wrote {out_dir / 'slides.json'}: {delivered} of {len(results)} gaps got a slide", flush=True)


# --- judge --------------------------------------------------------------------

JUDGE_SYSTEM = """You grade new lecture slides written to close a gap in a Cloud Computing course deck.

You are given the gap, a golden reference slide written by the course team,
and the candidate slide(s) for that gap. Grade the candidate as a strict
expert examiner.

1. For every golden point, decide whether the candidate states it:
   "supported" (states it, possibly in other words), "partial" (states part of
   it, or only vaguely), "missing", or "contradicted" (states something
   incompatible with it).
2. Rate the candidate 0-5 in steps of 0.5 on:
   C correctness: technical accuracy of everything it says, judged on the
     facts (not only against the golden slide); any wrong mechanism or claim
     costs heavily;
   K completeness: how much of what the gap needs (the golden points) it covers;
   L clarity: how clearly it is written for a student;
   U usefulness: how much it would help a student answer questions on the gap.
3. List each statement in the candidate that is wrong or misleading.

Respond with strict JSON only:
{"points": [{"n": <golden point number>, "verdict": "supported" | "partial" | "missing" | "contradicted"}],
 "C": <0-5>, "K": <0-5>, "L": <0-5>, "U": <0-5>,
 "errors": ["<wrong statement and why>", ...], "summary": "<one sentence>"}"""

CREDIT = {"supported": 1.0, "partial": 0.5, "missing": 0.0, "contradicted": 0.0}


def _candidate_slides(path: Path) -> dict:
    """gap_id -> list of {title, bullets}; accepts generate's output or the baseline file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if "gaps" in data:
        return {g["gap_id"]: [{"title": s["title"], "bullets": s["bullets"]} for s in g["slides"]] for g in data["gaps"]}
    by_page = {s["pdf_page"]: s for s in data["slides"]}
    return {g["gap_id"]: [{"title": by_page[g["baseline_pdf_page"]]["title"], "bullets": by_page[g["baseline_pdf_page"]]["bullets"]}]
            for g in _golden()}


def judge(slides_path: Path, out_dir: Path, model: str, workers: int) -> None:
    planner_mod = importlib.import_module("05_agentic_editor.src.planner")
    editor = importlib.import_module("05_agentic_editor.src")
    candidates = _candidate_slides(slides_path)

    def one(gap):
        slides = candidates.get(gap["gap_id"]) or []
        if not slides:
            return {"gap_id": gap["gap_id"], "title": gap["title"], "delivered": False}
        user = [f"Gap: {gap['title']}", "", "Golden reference points:"]
        user += [f"{i}. {p}" for i, p in enumerate(gap["golden_points"], start=1)]
        for k, s in enumerate(slides, start=1):
            user += ["", f"Candidate slide {k}: {s['title']}"] + [f"- {b}" for b in s["bullets"]]
        judge_gen = editor.GroqEditGenerator(model_name=model)
        judge_gen.max_tokens = 3000
        v, why = None, ""
        for attempt in range(5):
            judge_gen.runtime = type(judge_gen.runtime)()  # fresh per-call budget: retries must not exhaust it
            raw = judge_gen.generate(JUDGE_SYSTEM, "\n".join(user))
            try:
                v = json.loads(planner_mod.json_only(raw) or "")
                c, k_, l_, u = (float(v[x]) for x in ("C", "K", "L", "U"))
                verdicts = {int(p["n"]): p["verdict"] for p in v["points"]}
                break
            except Exception as exc:
                v, why = None, f"{type(exc).__name__}: {judge_gen.last_error or str(raw)[:200]}"
        if v is None:
            return {"gap_id": gap["gap_id"], "title": gap["title"], "delivered": True, "judge_failed": True, "why": why}
        n = len(gap["golden_points"])
        gold = 100 * sum(CREDIT.get(verdicts.get(i, "missing"), 0) for i in range(1, n + 1)) / n
        return {"gap_id": gap["gap_id"], "title": gap["title"], "delivered": True,
                "C": c, "K": k_, "L": l_, "U": u, "output": round(20 * (.40 * c + .35 * k_ + .10 * l_ + .15 * u), 1),
                "gold": round(gold, 1), "contradictions": sum(1 for x in verdicts.values() if x == "contradicted"),
                "point_verdicts": [verdicts.get(i, "missing") for i in range(1, n + 1)],
                "errors": v.get("errors", []), "summary": v.get("summary", ""),
                "baseline_report_output": gap["baseline_report_output"], "baseline_report_gold": gap["baseline_report_gold"]}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, _golden()))
    scored = [r for r in rows if r.get("delivered") and not r.get("judge_failed")]
    summary = {
        "slides": str(slides_path), "judge_model": model, "gaps": len(rows),
        "delivered": sum(1 for r in rows if r.get("delivered")),
        "judge_failed": sum(1 for r in rows if r.get("judge_failed")),
        "mean_output": round(sum(r["output"] for r in scored) / len(scored), 1) if scored else None,
        "mean_gold": round(sum(r["gold"] for r in scored) / len(scored), 1) if scored else None,
        "needs_correction": sum(1 for r in scored if r["C"] <= 2.5 or r["contradictions"]),
        "contradictions": sum(r["contradictions"] for r in scored),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scores.json").write_text(json.dumps({"summary": summary, "gaps": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--workers", type=int, default=2)
    g.add_argument("--references", type=Path, default=None, help="reference folder to ground writer and fact-check in")
    g.add_argument("--only", nargs="+", default=None, help="just these gap ids (a quick pilot)")
    j = sub.add_parser("judge")
    j.add_argument("--slides", type=Path, required=True)
    j.add_argument("--out", type=Path)
    j.add_argument("--judge-model", default=DEFAULT_JUDGE)
    j.add_argument("--workers", type=int, default=5)
    args = ap.parse_args(argv)
    if args.cmd == "generate":
        generate(args.out, args.workers, args.references, args.only)
    else:
        judge(args.slides, args.out or args.slides.parent, args.judge_model, args.workers)


if __name__ == "__main__":
    main()
