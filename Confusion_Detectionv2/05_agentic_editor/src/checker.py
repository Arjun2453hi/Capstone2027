"""checker.py — the quality gate between the planner and the deck.

Plain code, no LLM: every proposed edit is either accepted or rejected
with the reasons listed. The old build's core failure was ungated
generator output reaching the final report (root CLAUDE.md); nothing the
planner writes is applied without passing this.
"""
from __future__ import annotations

import re
from typing import List

from .schema import APPEND_BULLETS, INSERT_SLIDE_AFTER, REPAIR_SLIDE, CheckedEdit, SlideEdit

MAX_TITLE_CHARS = 90
MIN_BULLETS, MAX_BULLETS = 2, 6
MAX_BULLET_WORDS = 40
# A slide body in this deck's template holds roughly this much 22pt text
# before it runs off the bottom.
MAX_BODY_CHARS = 900
# Share of a new slide's words already on its anchor slide above which
# it is a restatement, not an addition.
MAX_OVERLAP_WITH_ANCHOR = 0.8
# Two edits for the same place in the deck (the same anchor, or anchors
# that are verbatim copies of each other) sharing this much of their
# content words say the same thing: the later one is a repeat. Measured:
# topics 14 and 18 cover the two copies of the duplicated lecture and
# both proposed a "Docker namespaces" slide.
MAX_OVERLAP_WITH_SAME_PLACE_EDIT = 0.5
_MIN_CONTENT_WORD = 4  # shorter words ("the", "and", "pid") don't tell two slides apart
# "The same place" includes the slides around it: topics 14 and 18 put a
# namespaces slide after slides 184 and 185 (as copies of each other) --
# two near-identical slides in a row.
SAME_PLACE_RADIUS = 2

# Adding bullets to an existing slide: a little, and only while the slide
# stays within what this deck's slides typically hold (raw text: median
# 604 chars, 75th percentile 794).
MAX_APPENDED_BULLETS = 3
MAX_APPEND_TOTAL_CHARS = 850

# Rebuilding a broken slide from its own text. The rebuild may reword a
# little (merging repeated sentences, unscrambling a word) but not add
# content, and must keep most of what the slide said. Words of 4+
# letters, so "the", "a", "and" do not count either way.
MAX_REPAIR_BULLETS = 10
MAX_REPAIR_BULLET_WORDS = 45
MAX_REPAIR_BODY_CHARS = 1600  # the applier shrinks the font to fit; past this it would be unreadable
MAX_REPAIR_NEW_WORDS = 0.15
MIN_REPAIR_KEPT_WORDS = 0.5

# Text addressed to the instructor instead of the student: a suggestion
# about what to add is not the addition.
_META_PATTERNS = [
    r"\badd (a|an|another|one|two|more) (new |short |brief |dedicated )?(slide|section|diagram|subsection|example|table)\b",
    r"\b(the )?(instructor|lecturer|presenter|deck|slides?) (should|could|needs? to|must)\b",
    r"\b(should|could) be added\b",
    r"\b(include|insert|provide) (a|an) (diagram|figure|image|picture|table)\b",
    r"\bsee slides? \d+",
    r"\b(todo|tbd|placeholder|lorem ipsum)\b",
]


# LLM output often uses typographic look-alikes (U+202F narrow no-break
# space, U+2011 non-breaking hyphen) that a pattern's plain " " or "-"
# does not match -- "see slide\u202f130" got past the rule below.
_HYPHENS = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2212"})


def _plain(text: str) -> str:
    return " ".join(text.translate(_HYPHENS).split())


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _normalize(text: str) -> str:
    return " ".join(_words(text))


def duplicate_anchor_ids(deck, slide_id: int) -> List[int]:
    """Other slides that are verbatim repeats of this one IN CONTEXT:
    same text, and the slide before it has the same text too. A deck
    that repeats a whole lecture gets the new slide in every copy; a
    boilerplate slide that merely recurs (e.g. a closing slide) does
    not match, because what precedes it differs."""
    slides = deck.slides
    row = next((i for i, s in enumerate(slides) if s.slide_id == slide_id), None)
    if row is None or row == 0 or not slides[row].raw_text.strip():
        return []
    text, previous = slides[row].raw_text, slides[row - 1].raw_text
    return [
        slides[i].slide_id
        for i in range(1, len(slides))
        if i != row and slides[i].raw_text == text and slides[i - 1].raw_text == previous
    ]


def _check_bullets(edit: SlideEdit, low: int, high: int, max_words: int, problems: List[str]) -> None:
    if not low <= len(edit.bullets) <= high:
        problems.append(f"{len(edit.bullets)} bullets (need {low}-{high})")
    for i, bullet in enumerate(edit.bullets, start=1):
        n_words = len(bullet.split())
        if n_words < 3:
            problems.append(f"bullet {i} is too short to say anything")
        elif n_words > max_words:
            problems.append(f"bullet {i} is {n_words} words (max {max_words})")


def _check_title(edit: SlideEdit, problems: List[str]) -> None:
    if not edit.title:
        problems.append("title is empty")
    elif len(edit.title) > MAX_TITLE_CHARS:
        problems.append(f"title is {len(edit.title)} chars (max {MAX_TITLE_CHARS})")


# Absolute claims are where generated slides were most often wrong in a
# golden-set evaluation (Dec 2026): "eliminates over-provisioning",
# "deleted files return blocks", "consensus prevents split brain". A bullet
# using one with nothing in it saying when it holds goes back for a fix.
_ABSOLUTES = re.compile(r"\b(always|never|guarantee[sd]?|eliminat(?:e|es|ed|ing)|automatically|impossible|"
                        r"completely|entirely|instantly)\b", re.IGNORECASE)
_QUALIFIERS = re.compile(r"\b(if|unless|when|whenever|while|provided|assuming|usually|typically|often|can|may|"
                         r"might|only|except|depends?|until|as long as|by default|in most)\b", re.IGNORECASE)


ADVISORY = "advisory: "


def _check_absolutes(labels: List[str], texts: List[str], problems: List[str]) -> None:
    """Advisory only: blocking on the word alone rejected correct slides
    whose revision kept it (2 of 25 in the golden-set benchmark); the
    fact-check decides whether the claim is actually wrong."""
    for label, text in zip(labels, texts):
        if label == "title":
            continue
        found = _ABSOLUTES.search(text)
        if found and not _QUALIFIERS.search(text):
            problems.append(f"{ADVISORY}{label} says {found.group(0)!r} with no condition: say when it holds, or soften it")


def _check_content_for_students(edit: SlideEdit, dossier, deck, texts: List[str], labels: List[str], problems: List[str]) -> None:
    """Rules shared by every edit that adds new content for a gap."""
    _check_absolutes(labels, texts, problems)
    if dossier is None:
        problems.append(f"topic {edit.topic_id} has no matched questions or slides")
        return
    if edit.after_slide_id not in dossier.slide_ids:
        problems.append(f"after_slide_id {edit.after_slide_id} is not a slide of topic {edit.topic_id}")

    for label, text in zip(labels, texts):
        for pattern in _META_PATTERNS:
            if re.search(pattern, _plain(text), flags=re.IGNORECASE):
                problems.append(f"{label} is advice about the deck, not slide content")
                break

    known_questions = {_normalize(m.question) for m in dossier.matched_questions}
    if not edit.addresses_questions:
        problems.append("does not name a student question it answers")
    for question in edit.addresses_questions:
        if _normalize(question) not in known_questions:
            problems.append(f"cites a question not matched to this topic: {question[:60]!r}")

    anchor = deck.get(edit.after_slide_id)
    new_words = set(_words(" ".join(texts)))
    if anchor is not None and new_words:
        overlap = len(new_words & set(_words(anchor.raw_text))) / len(new_words)
        if overlap > MAX_OVERLAP_WITH_ANCHOR:
            problems.append(f"{overlap:.0%} of its words are already on slide {edit.after_slide_id}: restates it")


def _check_insert(edit: SlideEdit, dossier, deck, problems: List[str]) -> None:
    _check_title(edit, problems)
    _check_bullets(edit, MIN_BULLETS, MAX_BULLETS, MAX_BULLET_WORDS, problems)
    body_chars = sum(len(b) for b in edit.bullets)
    if body_chars > MAX_BODY_CHARS:
        problems.append(f"body is {body_chars} chars and would overflow the slide (max {MAX_BODY_CHARS})")
    labels = ["title"] + [f"bullet {i}" for i in range(1, len(edit.bullets) + 1)]
    _check_content_for_students(edit, dossier, deck, [edit.title] + edit.bullets, labels, problems)


def _check_append(edit: SlideEdit, dossier, deck, problems: List[str]) -> None:
    _check_bullets(edit, 1, MAX_APPENDED_BULLETS, MAX_BULLET_WORDS, problems)
    anchor = deck.get(edit.after_slide_id)
    if anchor is not None and not anchor.raw_text.strip():
        problems.append(f"slide {edit.after_slide_id} has no text to add to (image only)")
    elif anchor is not None:
        total = len(anchor.raw_text) + sum(len(b) for b in edit.bullets)
        if total > MAX_APPEND_TOTAL_CHARS:
            problems.append(
                f"slide {edit.after_slide_id} would hold {total} chars and overflow (max {MAX_APPEND_TOTAL_CHARS}); insert a new slide instead"
            )
    labels = [f"bullet {i}" for i in range(1, len(edit.bullets) + 1)]
    _check_content_for_students(edit, dossier, deck, edit.bullets, labels, problems)


def _check_repair(edit: SlideEdit, problems: List[str]) -> None:
    _check_title(edit, problems)
    _check_bullets(edit, MIN_BULLETS, MAX_REPAIR_BULLETS, MAX_REPAIR_BULLET_WORDS, problems)
    body_chars = sum(len(b) for b in edit.bullets)
    if body_chars > MAX_REPAIR_BODY_CHARS:
        problems.append(f"body is {body_chars} chars, too much for one slide (max {MAX_REPAIR_BODY_CHARS})")
    if not edit.source_text:
        problems.append("has no source text to check the rebuild against")
        return
    source = _repair_words(edit.source_text)
    rebuilt = _repair_words(" ".join([edit.title] + edit.bullets))
    if rebuilt:
        novel = rebuilt - source
        share = len(novel) / len(rebuilt)
        if share > MAX_REPAIR_NEW_WORDS:
            problems.append(
                f"{share:.0%} of its words are not on the original slide (max {MAX_REPAIR_NEW_WORDS:.0%}): "
                + ", ".join(sorted(novel)[:8])
            )
    if source:
        kept = len(source & rebuilt) / len(source)
        if kept < MIN_REPAIR_KEPT_WORDS:
            problems.append(f"keeps only {kept:.0%} of the original slide's words (min {MIN_REPAIR_KEPT_WORDS:.0%})")


def _repair_words(text: str) -> set:
    return {w for w in _words(_plain(text)) if len(w) >= _MIN_CONTENT_WORD and not w.isdigit()}


def check_edit(edit: SlideEdit, dossier, deck, room=None) -> CheckedEdit:
    """`dossier` is the edit's topic (None for a repair, which has none).
    `room`, when given, measures added bullets against the real slide
    (applier.RoomChecker): returns a problem string, or None if they fit."""
    problems: List[str] = []
    for text in [edit.title, *edit.bullets]:
        if re.search(r"gsk_[A-Za-z0-9_-]{16,}", text):
            problems.append("content contains a possible API credential")
        if re.search(r"[\u202a-\u202e\u2066-\u2069]", text):
            problems.append("content contains hidden bidirectional control characters")
    if room is not None and edit.operation == APPEND_BULLETS:
        problem = room(edit)
        if problem:
            problems.append(problem)
    if edit.operation == INSERT_SLIDE_AFTER:
        _check_insert(edit, dossier, deck, problems)
    elif edit.operation == APPEND_BULLETS:
        _check_append(edit, dossier, deck, problems)
    elif edit.operation == REPAIR_SLIDE:
        _check_repair(edit, problems)
    else:
        problems.append(f"unknown operation {edit.operation!r}")
    notes = [p[len(ADVISORY):] for p in problems if p.startswith(ADVISORY)]
    return CheckedEdit(edit=edit, problems=[p for p in problems if not p.startswith(ADVISORY)], notes=notes)


def split_overlong(edit: SlideEdit) -> List[SlideEdit]:
    """A new slide with too many bullets or too much text becomes two
    slides after the same anchor ("Title", "Title (continued)") instead of
    being rejected -- covering every essential point often takes 7 bullets,
    and a rejection lost that gap's slide entirely."""
    import copy

    too_many = len(edit.bullets) > MAX_BULLETS
    too_long = sum(len(b) for b in edit.bullets) > MAX_BODY_CHARS
    if edit.operation != INSERT_SLIDE_AFTER or not (too_many or too_long) or len(edit.bullets) < 2 * MIN_BULLETS:
        return [edit]
    half = (len(edit.bullets) + 1) // 2
    first, second = copy.deepcopy(edit), copy.deepcopy(edit)
    first.bullets, second.bullets = edit.bullets[:half], edit.bullets[half:]
    second.title = f"{edit.title} (continued)"[:MAX_TITLE_CHARS]
    # The plan's points now span two slides; checking each half against all of them would flag the other half's.
    first.essential_points = second.essential_points = []
    return [first, second]


def _content_words(edit: SlideEdit) -> set:
    return {w for w in _words(" ".join([edit.title] + edit.bullets)) if len(w) >= _MIN_CONTENT_WORD}


def check_edits(edits: List[SlideEdit], dossiers_by_id: dict, deck, room=None) -> List[CheckedEdit]:
    """Checks each edit, then rejects an edit that repeats an earlier
    accepted one at the same place. Plan order decides which is kept."""
    checked = [check_edit(e, dossiers_by_id.get(e.topic_id), deck, room) for e in edits]
    kept = []  # (places, content words, edit) of edits accepted so far
    for c in checked:
        if not c.accepted or c.edit.operation == REPAIR_SLIDE:
            continue
        anchors = {c.edit.after_slide_id, *duplicate_anchor_ids(deck, c.edit.after_slide_id)}
        places = {a + d for a in anchors for d in range(-SAME_PLACE_RADIUS, SAME_PLACE_RADIUS + 1)}
        words = _content_words(c.edit)
        for other_places, other_words, other in kept:
            shared = len(words & other_words) / (min(len(words), len(other_words)) or 1)
            if places & other_places and shared > MAX_OVERLAP_WITH_SAME_PLACE_EDIT:
                c.problems.append(
                    f"repeats {other.title!r} (topic {other.topic_id}), planned for the same place in the deck ({shared:.0%} shared content words)"
                )
                break
            # Another topic's slide at the same place (counting the duplicated lecture's other copy)
            # answering the same student question is a repeat even when worded differently: the two
            # copies of the duplicated lecture are separate topics with the same questions, and every
            # slide is inserted into both copies, so each copy would show two near-identical slides.
            # "Same place" here is this topic's whole section: the other slide (or its mirror) already
            # appears in it -- one system test placed the second copy's veth slide 9 slides away.
            same_question = set(c.edit.addresses_questions) & set(other.addresses_questions)
            dossier = dossiers_by_id.get(c.edit.topic_id)
            section = set(dossier.slide_ids) if dossier is not None else set()
            if (places & other_places or other_places & section) and c.edit.topic_id != other.topic_id and same_question:
                c.problems.append(
                    f"repeats {other.title!r} (topic {other.topic_id}): it already appears in this section (counting the "
                    f"duplicated lecture's other copy) and answers the same student question ({next(iter(same_question))[:60]!r})"
                )
                break
        else:
            kept.append((places, words, c.edit))
    return checked
