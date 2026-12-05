"""checker.py tests: one deliberately broken edit per rule, and a
clean edit that passes all of them."""
from __future__ import annotations

import pytest

from ..src.checker import MAX_BODY_CHARS, check_edit, check_edits
from .fixtures.sample_inputs import make_deck, make_dossier, make_edit

DECK = make_deck(["Cgroups\nlimits and accounting", "Hierarchy\ncgroups are hierarchically structured", "Limits\nmemory, cpu"])
DOSSIER = make_dossier()


def test_a_well_formed_edit_is_accepted():
    checked = check_edit(make_edit(), DOSSIER, DECK)
    assert checked.accepted, checked.problems


@pytest.mark.parametrize(
    "overrides, expected_problem",
    [
        ({"after_slide_id": 9}, "not a slide of topic"),
        ({"title": ""}, "title is empty"),
        ({"title": "x" * 120}, "title is 120 chars"),
        ({"bullets": ["only one bullet here"]}, "1 bullets"),
        ({"bullets": ["fine first bullet here", "ok"]}, "bullet 2 is too short"),
        ({"bullets": ["word " * 45, "a normal second bullet"]}, "bullet 1 is 45 words"),
        ({"bullets": ["y" * 200 + " a b"] * 5}, "would overflow the slide"),
        ({"bullets": ["Add a new slide that walks through the hierarchy.", "a normal second bullet"]}, "advice about the deck"),
        ({"bullets": ["The instructor should explain parent limits.", "a normal second bullet"]}, "advice about the deck"),
        ({"addresses_questions": []}, "does not name a student question"),
        ({"addresses_questions": ["What is quicksort?"]}, "cites a question not matched"),
        ({"title": "Hierarchy", "bullets": ["cgroups are hierarchically structured", "hierarchy cgroups structured are"]}, "restates it"),
    ],
)
def test_each_rule_rejects_the_edit_that_breaks_it(overrides, expected_problem):
    checked = check_edit(make_edit(**overrides), DOSSIER, DECK)
    assert not checked.accepted
    assert any(expected_problem in p for p in checked.problems), checked.problems


def test_body_limit_is_on_total_text_not_bullet_count():
    bullets = ["z" * (MAX_BODY_CHARS // 4 - 10) + " a b"] * 4
    assert check_edit(make_edit(bullets=bullets), DOSSIER, DECK).accepted


def test_a_repeat_of_an_earlier_edit_at_the_same_place_is_rejected_but_a_different_one_is_not():
    # Slides 1-2 are repeated verbatim as 4-5: anchors 2 and 5 are the same place.
    deck = make_deck(["Intro", "Namespaces\nisolation", "PID\nprocess ids", "Intro", "Namespaces\nisolation", "PID\nprocess ids"])
    net_q = "How do network namespaces work?"
    dossiers = {0: make_dossier(0, slide_ids=(0, 1, 2)),
                1: make_dossier(1, slide_ids=(3, 4, 5), questions=["Can you show a cgroup hierarchy example?", net_q])}
    first = make_edit(topic_id=0, after_slide_id=2)
    repeat = make_edit(topic_id=1, after_slide_id=5, title="Cgroup hierarchy example")  # same bullets, other copy
    different = make_edit(
        topic_id=1,
        after_slide_id=5,
        title="Network namespaces in practice",
        bullets=[
            "Each container receives its own virtual ethernet pair and routing table.",
            "Port mappings forward traffic from the host interface into that namespace.",
        ],
        addresses_questions=[net_q],  # a different question: not a repeat, though at the same place
    )
    checked = check_edits([first, repeat, different], dossiers, deck)

    assert checked[0].accepted and checked[2].accepted
    assert len(checked[1].problems) == 1 and checked[1].problems[0].startswith("repeats 'A cgroup hierarchy, step by step' (topic 0)")


def test_meta_patterns_see_through_typographic_spaces_and_hyphens():
    bullet = "For deeper OS fundamentals see slide 130 on user‑space vs kernel‑space."
    edit = make_edit(bullets=make_edit().bullets[:2] + [bullet])
    assert "bullet 3 is advice about the deck, not slide content" in check_edit(edit, DOSSIER, DECK).problems


def test_an_unqualified_absolute_claim_is_a_note_not_a_rejection():
    bullets = ["Deleted files always return their blocks to the thin pool immediately.",
               "Creating /myapp under it gives a child group with its own limit files.",
               "Writing 50000 to cpu.max of /myapp caps the whole subtree at half a core."]
    checked = check_edit(make_edit(bullets=bullets), DOSSIER, DECK)
    assert checked.accepted and any("'always' with no condition" in n for n in checked.notes)


def test_an_overlong_new_slide_is_split_in_two_instead_of_rejected():
    from ..src.checker import MAX_BULLETS, split_overlong

    bullets = [f"Point number {i} explains one more part of the cgroup hierarchy." for i in range(MAX_BULLETS + 1)]
    first, second = split_overlong(make_edit(bullets=bullets, essential_points=["x"]))
    assert first.bullets + second.bullets == bullets
    assert second.title.endswith("(continued)") and first.after_slide_id == second.after_slide_id
    assert all(check_edit(e, DOSSIER, DECK).accepted for e in (first, second))
    assert split_overlong(make_edit()) == [make_edit()]  # a slide that fits is left alone


def test_an_absolute_with_its_condition_stated_is_fine():
    bullets = ["Freed blocks return to the pool only if the file system sends discard (TRIM/UNMAP).",
               "Creating /myapp under it gives a child group with its own limit files.",
               "A snapshot can keep blocks allocated, so space is never reclaimed while it exists."]
    checked = check_edit(make_edit(bullets=bullets), DOSSIER, DECK)
    assert checked.accepted, checked.problems


def test_a_mirrored_topic_answering_the_same_question_at_the_same_place_is_a_repeat():
    # Slides 0-2 and 3-5 are the same lecture twice: topic 0 is the first copy, topic 1 the second.
    deck = make_deck(["Intro", "Namespaces\nisolation", "PID\nprocess ids", "Intro", "Namespaces\nisolation", "PID\nprocess ids"])
    q = "How do you configure a veth pair step by step?"
    first = make_edit(topic_id=0, after_slide_id=1, title="Creating veth pairs", addresses_questions=[q])
    second = make_edit(topic_id=1, after_slide_id=4, title="Veth setup example", addresses_questions=[q],
                       bullets=["Run ip link add to create both ends of the pair at once.",
                                "Move one end into the other namespace with ip link set.",
                                "Assign addresses and bring both interfaces up."])
    dossiers = {0: make_dossier(0, [0, 1, 2], [q]), 1: make_dossier(1, [3, 4, 5], [q])}
    kept, repeat = check_edits([first, second], dossiers, deck)
    assert kept.accepted and not repeat.accepted and "same student question" in repeat.problems[0]


def test_a_mirrored_slide_elsewhere_in_the_section_answering_the_same_question_is_a_repeat():
    # Two copies of a 5-slide lecture: topic 0 = slides 0-4, topic 1 = slides 5-9 (the copy).
    texts = ["Intro", "Namespaces\nisolation", "PID\nprocess ids", "NET\nveth pairs", "Summary\nwrap up"]
    deck = make_deck(texts + texts)
    q = "How do you configure a veth pair step by step?"
    first = make_edit(topic_id=0, after_slide_id=3, title="Creating veth pairs", addresses_questions=[q])
    later = make_edit(topic_id=1, after_slide_id=6, title="Namespace and veth walk-through", addresses_questions=[q],
                      bullets=["Use unshare to start a shell in new network and mount namespaces.",
                               "Create the veth pair from the host side with ip link add.",
                               "Move one end into the namespace and assign both addresses."])
    dossiers = {0: make_dossier(0, list(range(5)), [q]), 1: make_dossier(1, list(range(5, 10)), [q])}
    kept, repeat = check_edits([first, later], dossiers, deck)
    assert kept.accepted and not repeat.accepted and "already appears in this section" in repeat.problems[0]
