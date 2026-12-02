"""scoring.py — how accurately gap reports find known gaps.

Evaluation only: the pipeline never reads an answer key. It compares
finished reports (one folder of topic_*_report.json per run) with a key
describing the gaps a deck is known to have.

Answer key (JSON), slide numbers counted from 1 as people read them:

    {"deck": "cc-unit3",
     "seeded_gaps": [
        {"id": "S1", "name": "RAID levels", "slides": [10],
         "seed_question": "What is the difference between RAID 0, RAID 1 and RAID 5?",
         "questions": ["...", "..."],           # exact family: preferred
         "keywords": "\\braid\\b|parity"}         # approximate family, used when "questions" is absent
     ],
     "background": ["..."]}                     # optional; default: every question in no family

A family given by keywords is approximate (first matching family wins,
in key order), and every result says so.

Metrics (Section V of the paper, and the README):
- gap recall: seeded gaps found / seeded gaps, under two criteria --
  "majority": the gap holding most of the family holds at least
  `majority` of it and is anchored within `tolerance` slides of a seeded
  slide; "seed question": the seed question sits in a gap anchored within
  `tolerance` slides.
- placement: slide distance from that gap's anchor to the nearest seeded slide.
- question recall: family questions placed in any gap / family questions.
- background false-positive rate: background questions in gaps / background.
- fragmentation: gaps touching each family, and the family's share in its biggest gap.
- gap precision: main (normal-priority) gaps whose questions are mostly one
  family / all main gaps. Unmatched gaps are listed for a person to label
  "real" (a genuine gap the key does not seed) or "false_alarm"; with those
  labels, an adjusted precision counts "real" ones as correct.
"""
from __future__ import annotations

import glob
import json
import os
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence


@dataclass
class Seed:
    id: str
    name: str
    slides: List[int]  # 1-indexed
    seed_question: Optional[str]
    questions: List[str] = field(default_factory=list)


@dataclass
class Key:
    seeds: List[Seed]
    background: List[str]
    approximate: bool  # some family came from keywords
    missing: List[str]  # key questions not found among the deck's questions

    def family_of(self) -> Dict[str, str]:
        return {q: s.id for s in self.seeds for q in s.questions}


def load_key(path: str, all_questions: Sequence[str]) -> Key:
    raw = json.load(open(path, encoding="utf-8"))
    known = set(all_questions)
    taken: Dict[str, str] = {}
    seeds, approximate, missing = [], False, []
    for item in raw["seeded_gaps"]:
        seed = Seed(id=str(item["id"]), name=item.get("name", item["id"]), slides=[int(s) for s in item["slides"]],
                    seed_question=item.get("seed_question"))
        exact = item.get("questions")
        if exact:
            for q in exact:
                if q in known:
                    taken.setdefault(q, seed.id)
                else:
                    missing.append(q)
        if seed.seed_question:
            if seed.seed_question in known:
                taken.setdefault(seed.seed_question, seed.id)
            else:
                missing.append(seed.seed_question)
        seeds.append((seed, None if exact else item.get("keywords")))
    for seed, pattern in seeds:  # keyword families, in key order, over questions not yet labelled
        if pattern:
            approximate = True
            for q in all_questions:
                if q not in taken and re.search(pattern, q, flags=re.IGNORECASE):
                    taken[q] = seed.id
    out = []
    for seed, _ in seeds:
        seed.questions = [q for q in all_questions if taken.get(q) == seed.id]
        out.append(seed)
    background = [q for q in raw.get("background", []) if q in known] or [q for q in all_questions if q not in taken]
    return Key(seeds=out, background=background, approximate=approximate, missing=missing)


# ---- reports --------------------------------------------------------------------


def load_gaps(reports_dir: str) -> List[dict]:
    """Every gap of every report in a run folder, with its anchor slide
    (0-indexed): recorded on the gap, else read from the report text
    ("Gap t03-g1 (..., after slide 29"), else None."""
    gaps = []
    for path in sorted(glob.glob(os.path.join(reports_dir, "topic_*_report.json"))):
        report = json.load(open(path, encoding="utf-8"))
        text = report.get("report_text", "")
        for gap in report.get("gaps", []):
            anchor = gap.get("anchor_slide_id")
            if anchor is None:
                m = re.search(rf"Gap {re.escape(gap['gap_id'])} \([^)]*?after slide (\d+)", text)
                anchor = int(m.group(1)) - 1 if m else None
            gaps.append({**gap, "topic_id": report["topic_id"], "anchor": anchor})
    return gaps


def _distance(gap: dict, seed: Seed) -> Optional[int]:
    """Slides between a gap's anchor (or, without one, its nearest related
    slide) and the nearest seeded slide."""
    seeded = [s - 1 for s in seed.slides]
    places = [gap["anchor"]] if gap.get("anchor") is not None else list(gap.get("related_slide_ids") or [])
    if not places or not seeded:
        return None
    return min(abs(p - s) for p in places for s in seeded)


# ---- scoring ----------------------------------------------------------------------


def score_run(gaps: List[dict], key: Key, tolerance: int = 2, majority: float = 0.5,
              triage: Optional[Dict[str, str]] = None) -> dict:
    family = key.family_of()
    background = set(key.background)
    in_gap = {q: g for g in gaps for q in g["questions"]}

    seeds = []
    for seed in key.seeds:
        n = len(seed.questions)
        members = set(seed.questions)
        counts = Counter(in_gap[q]["gap_id"] for q in seed.questions if q in in_gap)
        biggest = next((g for g in gaps if g["gap_id"] == counts.most_common(1)[0][0]), None) if counts else None
        share = counts.most_common(1)[0][1] / n if counts and n else 0.0
        distance = _distance(biggest, seed) if biggest else None
        seed_gap = in_gap.get(seed.seed_question) if seed.seed_question else None
        seed_distance = _distance(seed_gap, seed) if seed_gap else None
        seeds.append({
            "id": seed.id, "name": seed.name, "slides": seed.slides, "family_size": n,
            "in_gaps": sum(1 for q in members if q in in_gap),
            "question_recall": (sum(1 for q in members if q in in_gap) / n) if n else None,
            "gaps_touching": len(counts),
            "biggest_gap": biggest["gap_id"] if biggest else None,
            "biggest_gap_title": biggest["title"] if biggest else None,
            "biggest_share": round(share, 3),
            "placement_distance": distance,
            "found_majority": bool(biggest and share >= majority and distance is not None and distance <= tolerance),
            "seed_question_gap": seed_gap["gap_id"] if seed_gap else None,
            "found_seed_question": bool(seed_gap and seed_distance is not None and seed_distance <= tolerance),
        })

    main = [g for g in gaps if g.get("priority", "normal") != "low"]

    def label(gap):
        votes = Counter(family.get(q, "background") for q in gap["questions"])
        top, count = votes.most_common(1)[0]
        return top if top != "background" and count / len(gap["questions"]) > 0.5 else None

    matched = [g for g in main if label(g)]
    unmatched = [g for g in main if not label(g)]
    triage = triage or {}
    labelled = [g for g in unmatched if triage.get(g["gap_id"]) in ("real", "false_alarm")]
    real = [g for g in labelled if triage[g["gap_id"]] == "real"]

    distances = [s["placement_distance"] for s in seeds if s["placement_distance"] is not None]
    family_total = sum(s["family_size"] for s in seeds)

    def pct(a, b):
        return round(a / b, 3) if b else None

    return {
        "approximate_key": key.approximate,
        "tolerance_slides": tolerance,
        "majority_share": majority,
        "seeds": seeds,
        "gap_recall_majority": pct(sum(s["found_majority"] for s in seeds), len(seeds)),
        "gap_recall_seed_question": pct(sum(s["found_seed_question"] for s in seeds), len(seeds)),
        "placement_mean_distance": round(statistics.mean(distances), 2) if distances else None,
        "placement_median_distance": statistics.median(distances) if distances else None,
        "placement_within_tolerance": pct(sum(d <= tolerance for d in distances), len(distances)),
        "question_recall": pct(sum(s["in_gaps"] for s in seeds), family_total),
        "background_false_positive_rate": pct(sum(1 for q in background if q in in_gap), len(background)),
        "gaps_per_family_mean": round(statistics.mean([s["gaps_touching"] for s in seeds]), 2) if seeds else None,
        "biggest_share_mean": round(statistics.mean([s["biggest_share"] for s in seeds]), 3) if seeds else None,
        "gaps_total": len(gaps),
        "main_gaps": len(main),
        "gap_precision": pct(len(matched), len(main)),
        "gap_precision_with_triage": pct(len(matched) + len(real), len(matched) + len(labelled)) if labelled else None,
        "triaged": len(labelled),
        "unmatched_main_gaps": [
            {"gap_id": g["gap_id"], "topic_id": g["topic_id"], "title": g["title"], "questions": len(g["questions"]),
             "background_share": round(sum(1 for q in g["questions"] if q in background) / len(g["questions"]), 2),
             "label": triage.get(g["gap_id"])}
            for g in unmatched
        ],
    }


HEADLINE = ["gap_recall_majority", "gap_recall_seed_question", "placement_mean_distance", "placement_within_tolerance",
            "question_recall", "background_false_positive_rate", "gaps_per_family_mean", "biggest_share_mean",
            "gap_precision", "gap_precision_with_triage", "main_gaps"]


def aggregate(runs: List[dict]) -> dict:
    """Mean and standard deviation of each headline metric across runs
    (the model's output varies between runs)."""
    out = {}
    for name in HEADLINE:
        values = [r[name] for r in runs if r.get(name) is not None]
        if values:
            out[name] = {"mean": round(statistics.mean(values), 3),
                         "sd": round(statistics.stdev(values), 3) if len(values) > 1 else None, "runs": len(values)}
    return out


LABELS = {
    "gap_recall_majority": "Gap recall (majority of family, within tolerance)",
    "gap_recall_seed_question": "Gap recall (seed question in a gap, within tolerance)",
    "placement_mean_distance": "Placement: mean distance to seeded slide (slides)",
    "placement_within_tolerance": "Placement: share within tolerance",
    "question_recall": "Question recall (family questions in gaps)",
    "background_false_positive_rate": "Background false-positive rate",
    "gaps_per_family_mean": "Fragmentation: gaps per family (ideal 1)",
    "biggest_share_mean": "Fragmentation: share of family in its biggest gap (ideal 1)",
    "gap_precision": "Gap precision (main gaps matching a seeded gap)",
    "gap_precision_with_triage": "Gap precision counting gaps labelled real",
    "main_gaps": "Main gaps reported",
}


def render_markdown(runs: List[dict], names: List[str], summary: dict, key: Key) -> str:
    percent = {"gap_recall_majority", "gap_recall_seed_question", "placement_within_tolerance", "question_recall",
               "background_false_positive_rate", "biggest_share_mean", "gap_precision", "gap_precision_with_triage"}

    def fmt(v, name=""):
        if v is None:
            return "—"
        return f"{v:.1%}" if name in percent else str(v)

    lines = ["# Gap reporting accuracy", ""]
    if key.approximate:
        lines += ["> **Approximate key:** at least one family is defined by keywords, not an exact question list. "
                  "Treat family-level numbers as estimates.", ""]
    if key.missing:
        lines += [f"> {len(key.missing)} key question(s) are not in the deck's question file and were ignored.", ""]
    lines += ["| Metric | " + " | ".join(names) + (" | Mean ± sd |" if len(runs) > 1 else " |"),
              "|---|" + "---|" * len(runs) + ("---|" if len(runs) > 1 else "")]
    for name in HEADLINE:
        row = f"| {LABELS[name]} | " + " | ".join(fmt(r.get(name), name) for r in runs) + " |"
        if len(runs) > 1:
            s = summary.get(name)
            row += (f" {s['mean']:.3f} ± {s['sd']:.3f} |" if s and s["sd"] is not None else " — |")
        lines.append(row)
    for name, run in zip(names, runs):
        lines += ["", f"## Seeded gaps — {name}", "",
                  "| Seed | Family | In gaps | Gaps | Biggest gap (share) | Distance | Found (majority) | Found (seed q.) |",
                  "|---|---|---|---|---|---|---|---|"]
        for s in run["seeds"]:
            lines.append(f"| {s['id']} {s['name']} (slide {', '.join(map(str, s['slides']))}) | {s['family_size']} | "
                         f"{s['in_gaps']} | {s['gaps_touching']} | {s['biggest_gap'] or '—'} ({s['biggest_share']:.0%}) | "
                         f"{'—' if s['placement_distance'] is None else s['placement_distance']} | "
                         f"{'yes' if s['found_majority'] else 'no'} | {'yes' if s['found_seed_question'] else 'no'} |")
        if run["unmatched_main_gaps"]:
            lines += ["", f"Main gaps matching no seeded gap ({len(run['unmatched_main_gaps'])}): label each in the triage "
                          "file as `real` or `false_alarm`.", "",
                      "| Gap | Questions | Background share | Label | Title |", "|---|---|---|---|---|"]
            for g in run["unmatched_main_gaps"]:
                lines.append(f"| {g['gap_id']} | {g['questions']} | {g['background_share']:.0%} | {g['label'] or '—'} | {g['title']} |")
    return "\n".join(lines) + "\n"
