"""deck_evaluation.py — did the inserted slides close the gaps?

Compares one deck before and after the editor's slides were inserted,
both run through stages 1-4 with the same questions (for Unit 3:
datasets/cc-unit3 and datasets/cc-unit3-edited). Everything is read from
saved files; no model is called.

Measures:
1. Gap reduction: gaps, main gaps, questions in gaps and total severity,
   before vs after.
2. Questions answered: each question's move (closed / still open / newly
   flagged / never in a gap), split by how close an inserted slide is to
   it -- cited by one, matched best by one, or untouched. The untouched
   group is the control: its rate should not move if the judge is stable.
3. Retrieval evidence (model-free): each question's best slide-match
   score before vs after, and how many questions now match an inserted
   slide best.
4. Content changes: slides and words added, bullets per slide, how much
   of each new slide is new wording (not on the slide it follows), where
   the slides went, and the editor's own check results.
5. Traceability: whether every inserted slide answers questions that
   were in a gap before.
6. Per topic of the original deck: questions in gaps before vs after.
7. Gap types before vs after.
8. Seeded gaps (only with an answer key on disk, never in git): per
   seeded gap, family questions in gaps before vs after, and the
   gap-reporting scores (04_gap_reporting_agent/src/scoring.py) on both decks.
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import statistics
from collections import Counter, defaultdict
from typing import Dict, Optional

GAP_WEIGHT = {"complete_omission": 3.0, "fragmented_context": 2.0, "shallow_coverage": 1.0, "covered": 0.0}
STOP = set("a an the and or of to in on for with by is are be as at from it this that these those its into than then can "
           "will each which when what how why who their there they them also not no but if so such more most".split())


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _reports(folder):
    return [_load(p) for p in sorted(glob.glob(os.path.join(folder, "reports", "topic_*_report.json")))]


def _gaps(reports):
    return [dict(g, topic_id=r["topic_id"], report_confidence=r["confidence"]) for r in reports for g in r.get("gaps", [])]


def _severity(gap):
    return GAP_WEIGHT.get(gap["gap_type"], 0.0) * math.log1p(len(gap["questions"])) * gap["report_confidence"]


def _best(folder):
    """question -> (best slide id, best score) from stage 3."""
    best = {}
    for topic in _load(os.path.join(folder, "gap_verification_input.json"))["topics"]:
        for m in topic["matched_questions"]:
            if m["question"] not in best or m["score"] > best[m["question"]][1]:
                best[m["question"]] = (m.get("best_slide_id"), m["score"])
    return best


def _words(text):
    return [w for w in re.findall(r"[a-z][a-z0-9\-]+", (text or "").lower()) if w not in STOP]


def _pct(a, b):
    return round(a / b, 3) if b else None


def before_after(original_dir: str, edited_dir: str, key_path: Optional[str] = None) -> dict:
    questions = [q.strip() for q in open(glob.glob(os.path.join(original_dir, "data", "*questions*.txt"))[0], encoding="utf-8-sig") if q.strip()]
    questions = list(dict.fromkeys(questions))
    before_reports, after_reports = _reports(original_dir), _reports(edited_dir)
    before_gaps, after_gaps = _gaps(before_reports), _gaps(after_reports)
    in_before = {q: g for g in before_gaps for q in g["questions"]}
    in_after = {q: g for g in after_gaps for q in g["questions"]}
    change_log = _load(os.path.join(original_dir, "editor", "change_log.json"))
    plan = _load(os.path.join(original_dir, "editor", "edit_plan.json"))
    edits = change_log["edits"]
    inserted = {n - 1 for e in edits for n in e["new_slide_numbers"]}  # edited-deck slide ids
    cited = {q for e in edits for q in e["addresses_questions"]}
    best_before, best_after = _best(original_dir), _best(edited_dir)
    orig_deck = {s["slide_id"]: s for s in _load(os.path.join(original_dir, "parsed_deck.json"))["slides"]}
    edit_deck = {s["slide_id"]: s for s in _load(os.path.join(edited_dir, "parsed_deck.json"))["slides"]}
    summary_after = _load(os.path.join(edited_dir, "reports", "run_summary.json")) if os.path.exists(os.path.join(edited_dir, "reports", "run_summary.json")) else {}
    summary_before = _load(os.path.join(original_dir, "reports", "run_summary.json")) if os.path.exists(os.path.join(original_dir, "reports", "run_summary.json")) else {}

    # 1. Gap reduction
    def gap_counts(gaps, n_in, summary):
        main = [g for g in gaps if g.get("priority", "normal") != "low"]
        return {"gaps": len(gaps), "main_gaps": len(main), "low_priority_gaps": len(gaps) - len(main),
                "questions_in_gaps": n_in, "total_severity": round(sum(_severity(g) for g in gaps), 2),
                "largest_gap": max((len(g["questions"]) for g in gaps), default=0),
                "questions_without_verdict": summary.get("questions_unjudged")}
    gap_reduction = {"before": gap_counts(before_gaps, len(in_before), summary_before),
                     "after": gap_counts(after_gaps, len(in_after), summary_after)}

    # 2. Questions answered
    def outcome(q):
        b, a = q in in_before, q in in_after
        return "closed" if b and not a else "still_open" if b and a else "newly_flagged" if a else "never"

    best_inserted = {q for q in questions if best_after.get(q, (None,))[0] in inserted}
    groups = {
        "cited_by_inserted_slide": [q for q in questions if q in cited],
        "matched_best_by_inserted_slide": [q for q in questions if q not in cited and q in best_inserted],
        "untouched_by_new_slides": [q for q in questions if q not in cited and q not in best_inserted],
    }
    answered = {"overall": dict(Counter(outcome(q) for q in questions)), "by_group": {}}
    for name, qs in groups.items():
        b = sum(1 for q in qs if q in in_before)
        a = sum(1 for q in qs if q in in_after)
        answered["by_group"][name] = {"questions": len(qs), "in_gaps_before": b, "in_gaps_after": a,
                                      "rate_before": _pct(b, len(qs)), "rate_after": _pct(a, len(qs))}
    closed_in_gaps = sum(1 for q in questions if outcome(q) == "closed")
    answered["closure_rate"] = _pct(closed_in_gaps, len(in_before))
    answered["newly_flagged_cited_by_inserted"] = sum(1 for q in questions if outcome(q) == "newly_flagged" and q in cited)

    # 3. Retrieval evidence
    pairs = [(best_before[q][1], best_after[q][1]) for q in questions if q in best_before and q in best_after]
    improved = sum(1 for b, a in pairs if a > b + 1e-6)
    retrieval = {
        "mean_best_score_before": round(statistics.mean(b for b, _ in pairs), 3) if pairs else None,
        "mean_best_score_after": round(statistics.mean(a for _, a in pairs), 3) if pairs else None,
        "questions_better_matched": improved, "questions": len(pairs),
        "questions_best_matched_by_inserted_slide": len(best_inserted),
        "cited_questions_mean_gain": round(statistics.mean(best_after[q][1] - best_before[q][1] for q in cited if q in best_before and q in best_after), 3) if cited else None,
    }

    # 4. Content changes
    new_slides = [edit_deck[n - 1] for e in edits for n in e["new_slide_numbers"] if n - 1 in edit_deck]
    novelty = []
    for e in edits:
        anchor = set(_words(orig_deck.get(e["after_slide_id"], {}).get("raw_text")))
        words = set(_words(" ".join([e["title"]] + e.get("bullets", []))))
        if words:
            novelty.append(len(words - anchor) / len(words))
    plan_edits = plan["edits"]
    blocked = [e for e in plan_edits if not e["accepted"]]
    reasons = Counter("fact-check" if any("fact-check" in p for p in e["problems"]) else
                      "anchor outside the topic" if any("is not a slide of topic" in p for p in e["problems"]) else
                      "length" if any("chars" in p or "words" in p for p in e["problems"]) else "other" for e in blocked)
    per_topic_slides = Counter(e["topic_id"] for e in edits)
    content = {
        "slides_before": len(orig_deck), "slides_after": len(edit_deck), "slides_added": len(new_slides),
        "words_added": sum(len((s.get("raw_text") or "").split()) for s in new_slides),
        "mean_bullets_per_new_slide": round(statistics.mean(len(e.get("bullets", [])) for e in edits), 1) if edits else None,
        "mean_words_per_new_slide": round(statistics.mean(len((s.get("raw_text") or "").split()) for s in new_slides), 1) if new_slides else None,
        "mean_new_wording_share": round(statistics.mean(novelty), 3) if novelty else None,
        "questions_cited": len(cited), "mean_questions_cited_per_slide": round(statistics.mean(len(e["addresses_questions"]) for e in edits), 1) if edits else None,
        "editor_proposed": len(plan_edits), "editor_passed_checks": sum(e["accepted"] for e in plan_edits),
        "editor_passed_after_correction": sum(1 for e in plan_edits if e["accepted"] and e.get("revisions", 0) > 0),
        "editor_blocked_reasons": dict(reasons),
        "slides_added_per_topic": {str(k): v for k, v in sorted(per_topic_slides.items())},
    }

    # 5. Traceability
    gap_questions_before = set(in_before)
    trace = [all(q in gap_questions_before for q in e["addresses_questions"]) for e in edits]
    traceability = {"slides_whose_questions_were_all_in_a_gap": sum(trace), "slides": len(trace),
                    "slides_tied_to_a_gap": sum(1 for e in edits if e.get("gap_id"))}

    # 6. Per topic of the original deck (by each question's original best slide)
    topic_of = {}
    for topic in _load(os.path.join(original_dir, "gap_verification_input.json"))["topics"]:
        for s in topic["slide_ids"]:
            topic_of[s] = topic["topic_id"]
    titles = {}
    for topic in _load(os.path.join(original_dir, "topics.json")):
        titles[topic["topic_id"]] = next((orig_deck[s]["title"] for s in topic["slide_ids"]
                                          if orig_deck.get(s, {}).get("title") and "THANK" not in orig_deck[s]["title"].upper()), "")
    per_topic = defaultdict(lambda: {"questions": 0, "in_gaps_before": 0, "in_gaps_after": 0})
    for q in questions:
        t = topic_of.get(best_before.get(q, (None,))[0])
        if t is None:
            continue
        row = per_topic[t]
        row["questions"] += 1
        row["in_gaps_before"] += q in in_before
        row["in_gaps_after"] += q in in_after
    by_topic = [{"topic_id": t, "title": titles.get(t, ""), "slides_added": per_topic_slides.get(t, 0), **row}
                for t, row in sorted(per_topic.items())]

    # 7. Gap types
    gap_types = {"before": dict(Counter(g["gap_type"] for g in before_gaps)), "after": dict(Counter(g["gap_type"] for g in after_gaps))}

    out = {"deck": os.path.basename(os.path.normpath(original_dir)), "edited_deck": os.path.basename(os.path.normpath(edited_dir)),
           "questions": len(questions), "gap_reduction": gap_reduction, "questions_answered": answered,
           "retrieval": retrieval, "content": content, "traceability": traceability,
           "by_topic": by_topic, "gap_types": gap_types, "seeded": None,
           "caveats": [
               "Both decks were judged by the same model (gpt-oss-120b) that wrote the inserted slides, so part of the drop may be the model approving its own wording.",
               "One gap-reporting run per deck; the untouched-question group is the noise check.",
               "Topic boundaries differ between the decks (the edited deck has more slides), so per-topic rows follow each question's original topic.",
           ]}
    if key_path and os.path.exists(key_path):
        out["seeded"] = _seeded(key_path, questions, original_dir, edited_dir, in_before, in_after)
    return out


def _seeded(key_path, questions, original_dir, edited_dir, in_before, in_after):
    from ._upstream import scoring

    key = scoring.load_key(key_path, questions)
    slide_map_path = os.path.join(edited_dir, "slide_map_original_to_edited.json")
    rows = []
    for seed in key.seeds:
        fam = seed.questions
        rows.append({"id": seed.id, "name": seed.name, "family": len(fam),
                     "in_gaps_before": sum(1 for q in fam if q in in_before), "in_gaps_after": sum(1 for q in fam if q in in_after),
                     "seed_question_in_gap_before": bool(seed.seed_question and seed.seed_question in in_before),
                     "seed_question_in_gap_after": bool(seed.seed_question and seed.seed_question in in_after)})
    background = set(key.background)
    scores = {"before": scoring.score_run(scoring.load_gaps(os.path.join(original_dir, "reports")), key)}
    if os.path.exists(slide_map_path):
        shift = {int(k): v for k, v in _load(slide_map_path).items()}
        for seed in key.seeds:
            seed.slides = [shift.get(s, s) for s in seed.slides]
        scores["after"] = scoring.score_run(scoring.load_gaps(os.path.join(edited_dir, "reports")), key)
    keep = ["gap_recall_majority", "question_recall", "background_false_positive_rate", "gaps_per_family_mean", "main_gaps"]
    return {"approximate_key": key.approximate, "families": rows,
            "background": {"questions": len(background), "in_gaps_before": sum(1 for q in background if q in in_before),
                           "in_gaps_after": sum(1 for q in background if q in in_after)},
            "scores": {side: {k: run[k] for k in keep} for side, run in scores.items()}}
