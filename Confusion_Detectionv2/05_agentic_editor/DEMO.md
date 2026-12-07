# Demo script — Lecture Workspace (about 8 minutes)

The story: a real 288-slide Cloud Computing deck and 140 real student
questions go in; the system finds what the deck explains badly, writes new
slides that fix it, fact-checks them against trusted references, and a
teacher approves what goes into the deck. The original deck is never
modified.

## Before the demo (5 minutes)

    cd Confusion_Detectionv2
    # first time on this machine: the README's "Setup on a new machine" steps
    .venv/bin/python 05_agentic_editor/serve.py --port 8765
    # second terminal: checks every step below against the live data
    cd 05_agentic_editor/frontend
    EDITOR_BROWSER=chrome node demo.mjs     # must end "Demo flow passed: 13 steps"

Open http://127.0.0.1:8765 in Chrome, full screen, light theme. Close other
tabs. `demo.mjs` leaves screenshots of every step in `demo-shots/` — a
fallback if the laptop or network fails.

## The flow

**1. Open the workspace** (30 s)
Point at the top bar: *Cloud Computing – Unit 2 · 288 slides · 140 student
questions*. The status pill: the **writer** model drafts slides, a
**fact-check** model from another family checks them, and **Grounded** means
every bullet is checked against 66 trusted reference documents (Linux man
pages, Docker, Kubernetes and storage-system docs, Wikipedia).

**2. The overview tiles** (30 s)
11 of 23 topics have a gap; all 11 are addressed by approved slides; 15
approved slides; 19 student questions answered.
Say: *"Stages 1 to 3 parse the deck, split it into topics by where the
content shifts, and match every question to a topic. Stage 4 is an agent
that investigates each topic with tools before writing its report."*

**3. Topics with gaps** (15 s)
Click **With gaps · 11**. Each topic has a gap type: *Too thin*
(mentioned, not explained), *Scattered* (explained in pieces across the
deck), *Missing*.

**4. Open "I/O virtualization"** (30 s)
Slides 81–107, 15 questions, report confidence 85%. Scroll to the bottom,
**Gap report** tab: the agent's own write-up. It names the two thin areas
(the trap-and-emulate syscall flow, the PUSHF worked example) and cites
slides 35 and 37 — it searched the whole deck, not just this topic.

**5. A question and its new slide** (1 min)
In *All topic questions*, the question *"What exactly happens on the ring
diagram when a guest app makes a syscall…"* → **Change needed: Yes** → the
new slide after original slide 99, *A guest system call under
trap-and-emulate*. Read one bullet. Show **Checked against** (the reference
documents its bullets were checked against) and the review note.

**6. The fact-check catching a mistake** (1 min) — the key moment
Open **Other proposed changes / versions** on the same question. An earlier
draft, *Trap-and-Emulate Syscall Flow (Ring Diagram)*, is **Set aside**.
Open its **Review notes**: the fact-check found it mixed in the VMCS (an
Intel VT-x structure) with software trap-and-emulate, and an incomplete
register list. Say: *"Wrong slides are blocked, sent back to the model with
the findings, and only a corrected version reaches the teacher."*

**7. Questions that need nothing** (15 s)
The one-line rows with a tick: the deck already covers them. Click **Why**
for the reason.

**8. Original vs new** (45 s)
**View in topic slide order** → original slide 99 beside the new slide.
Original slide 99 has a broken layout in the source deck itself (text drawn
over text) — the system also detects and rebuilds such slides. The bar
reads **Approved · Included in the next export.**

**9. Download the deck** (45 s)
**Download approved deck** (top right) → **Download PowerPoint**. Open it:
312 slides (288 + 24: the containers lecture appears twice in the source,
so its new slides go into both copies). Go to slide 100. Speaker notes name
the student questions each new slide answers.

**10. Evaluation** (45 s)
Automatic results, plus the human-review form (correct / fulfils its
purpose / readable / useful) and teacher labels exported as CSV.
Say what is measured and what is not: *usefulness to students needs a human
review; gap-detection accuracy needs the teacher labels.*

**11. Activity, dark mode** (15 s)
Every run and decision is logged. Bottom-left: **Dark**.

## Optional: a live run (2–3 minutes, needs API credit)

Pick a topic, a question marked *Change needed: Yes*, **Generate
suggestion**. The banner shows each stage (writing, checking,
fact-checking, revising). Do this only with time and a working network;
steps 1–11 need no model calls.

## Likely questions

- **Is anything hardcoded?** No. Every number on screen comes from the
  pipeline's saved outputs through the API; `demo.mjs` checks each against
  the API. No code names this deck.
- **Can the model put a wrong fact in the deck?** Not without a person: every
  change needs an explicit approval, and every bullet is fact-checked
  against references first. All 15 approved slides were re-checked with
  their final wording: no blocking finding.
- **What if the teacher rewrites a slide's wording?** **Edit text** →
  **Save and fact-check**: the code checks and the fact-check model run on
  the new wording (about 10 seconds). If it finds an error, the change is no
  longer approved until it is fixed.
- **Why two models?** A checker from another model family does not share
  the writer's blind spots.
- **What is not done?** Rewriting an existing slide's own text (slide 245
  wrongly says Docker developed its own namespace technology; namespaces
  are a Linux kernel feature). Gap-detection accuracy is not yet measured
  against teacher labels.
