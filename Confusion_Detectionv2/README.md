# Confusion Detection v2

Finds what a lecture deck explains badly, using the questions students
actually asked, groups those questions into gaps, and fixes the deck: an
LLM writes one slide per gap, it is checked and fact-checked, and the
slides a teacher approves are inserted into a copy of the PowerPoint file.

Test data:
- `data/`: a 288-slide Cloud Computing (Unit 2) deck and 140 real student
  questions (the development deck; its stage outputs live in the stage folders).
- `datasets/cc-unit3/`: a 163-slide Unit 3 deck and 410 questions, run through
  every stage into its own folder; `datasets/cc-unit3-edited/` is the same
  deck with the editor's slides inserted, rerun to check the gaps closed.
  See [datasets/README.md](datasets/README.md) for running another deck.

---

## Setup

You need **Python 3.9 or newer**, **git**, and **Node 20.19+ or 22.12+**
(only to build the web interface).

**macOS / Linux**

```bash
git clone -b new-fixes https://github.com/Arjun2453hi/Capstone2027.git
cd Capstone2027/Confusion_Detectionv2
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
(cd 05_agentic_editor/frontend && npm install && npm run build)
.venv/bin/python 05_agentic_editor/serve.py                                  # Unit 2
.venv/bin/python 05_agentic_editor/serve.py --dataset datasets/cc-unit3      # or Unit 3
```

**Windows (PowerShell)**

```powershell
git clone -b new-fixes https://github.com/Arjun2453hi/Capstone2027.git
cd Capstone2027\Confusion_Detectionv2
py -m venv .venv
.venv\Scripts\pip install --upgrade pip
.venv\Scripts\pip install -r requirements.txt
cd 05_agentic_editor\frontend; npm install; npm run build; cd ..\..
.venv\Scripts\python 05_agentic_editor\serve.py
```

Open **http://127.0.0.1:8000**. The install takes a few minutes
(`sentence-transformers` is large). Without an API key you can browse the
gaps, the saved suggestions and the slides; generating new suggestions
needs a Groq key (next section). See the [editor README](05_agentic_editor/README.md)
for development and tests, and [HARNESS.md](05_agentic_editor/HARNESS.md) for
execution limits, cancellation and guardrails.

---

## API keys

Get a free Groq key at https://console.groq.com/keys, then:

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

and edit `.env`:

| Variable | Needed for | Value |
|---|---|---|
| `GROQ_API_KEY` | anything that calls an LLM (stages 3–5) | your Groq key |
| `GROQ_MODEL_NAME` | stages 3 and 4 (agent) | `openai/gpt-oss-20b` (default) or `openai/gpt-oss-120b` |
| `GROQ_GAP_MODEL_NAME` | optional, stage 4 grouped reporter | defaults to `openai/gpt-oss-120b` |
| `GROQ_EDITOR_MODEL_NAME` | optional, stage 5 | defaults to `openai/gpt-oss-120b` |
| `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT` | optional: LangSmith traces of the stage 4 agent | set `LANGCHAIN_TRACING_V2=false` if you have no LangSmith key |

For long runs, put more keys in `.env.groq-rotation` as `GROQ_API_KEY_1=...`,
`GROQ_API_KEY_2=...`, and so on (include your own key too). Stages 4 and 5
rotate across them when one hits its rate limit, and skip keys Groq rejects.
Keys from the same Groq account share one quota, so only keys from different
accounts help.

`.env` and `.env.groq-rotation` are git-ignored. **Never commit a key.**

---

## Using the editor

- **Teacher review** (default page): every suggested slide with a preview,
  the gap it closes and the student questions it answers. **Approve** or
  **Disapprove** each one; slides that failed the checks cannot be approved.
  **Export deck** writes a copy of the PowerPoint with only the approved
  slides, and a change log.
- **Presentation**: one gap at a time — the gap, the student questions that
  raised it, the added slide and the gap report.
- **Topics workspace** (left rail): per topic, its gaps, the original slide
  beside each suggestion, and **Suggest for this gap** to generate a new one
  live (needs a Groq key).
- **Layout repairs**: lists slides whose text overlaps or is covered by
  pictures; a confirmed slide is rebuilt from its own text and pictures and
  inserted after the original, which is hidden (nothing is deleted).

Suggestions are a **new slide** after an existing one, or a few **bullets
added to an existing slide** that has room. The workspace starts with saved
suggestions (`05_agentic_editor/output/reviewed_suggestions.json` for Unit 2,
`datasets/cc-unit3/editor/edit_plan.json` for Unit 3), so it works without
an API key. Nothing changes in the original deck.

---

## The pipeline

Every stage reads the previous stage's output file, and every output is
committed, so **you never need to rerun earlier stages** to use the editor
or a later stage.

| # | Folder | What it does | Output |
|---|---|---|---|
| 1 | `01_deck_parsing` | PDF → one record per slide (title, bullets, text) | `parsed_deck.json` |
| 2 | `02_topic_segmentation` | Splits the deck into topics where the content shifts (23 for Unit 2) | `topics.json` |
| 3 | `03_question_mapping` | Assigns each question to the topic holding its best-matching slide | `question_mapping.json`, `gap_verification_input.json` |
| 4 | `04_gap_reporting_agent` | Groups similar questions and judges them in batches against deck-wide evidence (`run_grouped_reporting.py`, a few dozen calls per deck), or runs a tool-using agent per topic (`run_gap_reporting.py`); writes a gap report per topic, each gap with its questions | `output/topic_XX_report.json`, `output/index.json` |
| 5 | `05_agentic_editor` | Plans one new slide per gap, checks, fact-checks and inserts it; each change names the gap and questions it answers | `output/edit_plan.json`, `output/change_log.json`, the edited `.pptx` |

Each folder's `CLAUDE.md` explains its design in detail.

### Running stages yourself

Run from the `Confusion_Detectionv2` folder. Use `.venv/bin/python`
(Windows: `.venv\Scripts\python`). Run the scripts by path, not with
`python -m`: the folder names start with a digit.

```bash
# 1. Parse the deck (output is already committed)
.venv/bin/python -c "import importlib; p = importlib.import_module('01_deck_parsing.src'); p.save_deck_json(p.extract_deck('data/cc-unit2-slides.pdf'), '01_deck_parsing/parsed_deck.json')"

# 2. Topics
.venv/bin/python 02_topic_segmentation/run_segmentation.py

# 3. Question mapping (uses the LLM for a few ambiguous questions)
.venv/bin/python 03_question_mapping/run_mapping.py

# 4. Gap reports: all topics, or only some (-1 = the unmatched questions)
.venv/bin/python 04_gap_reporting_agent/run_gap_reporting.py
.venv/bin/python 04_gap_reporting_agent/run_gap_reporting.py --topic-ids 6 12

# 5. Editor: plan and review, then apply
.venv/bin/python 05_agentic_editor/run_editor.py --plan-only
.venv/bin/python 05_agentic_editor/run_editor.py --apply-plan 05_agentic_editor/output/edit_plan.json
.venv/bin/python 05_agentic_editor/run_editor.py --topic-ids 6 12 20    # plan + apply for some topics
.venv/bin/python 05_agentic_editor/run_editor.py --find-broken          # list slides with a broken layout
.venv/bin/python 05_agentic_editor/run_editor.py --repair-slides 5 282  # rebuild slides you confirmed are broken
```

A full stage 4 run makes hundreds of LLM calls. On Groq's free tier
(8,000 tokens per minute, 200,000 per day per model) that means rate-limit
waits, and possibly running out of the daily quota.

---

## Tests

```bash
.venv/bin/python -m pytest -q -m "not slow"   # ~160 fast tests, no network, a few seconds
.venv/bin/python -m pytest -q -m slow         # 6 tests that call the real Groq API (~10 minutes)
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Tests fail with `attempted relative import beyond top-level package` | pytest is 8.1 or newer. Run `pip install "pytest<8.1"` (`requirements.txt` already pins this). |
| `GROQ_API_KEY not set` | Create `.env` from `.env.example`. |
| `Invalid API Key` (401) | The key is wrong, or has a space or quote around it in `.env`. |
| `rate_limit_exceeded` (429), or a run in Activity says the LLM call failed | Free-tier limit. Wait a minute and retry, or switch `GROQ_EDITOR_MODEL_NAME` to the other model (each model has its own quota). |
| `address already in use` on port 8000 | Another editor server is running. Close it, or add `--port 8001`. |
| The first run of stage 3 or 4 is slow | It downloads the embedding model once (~130 MB). |
| `NotOpenSSLWarning` printed on macOS | Harmless: macOS's built-in Python uses LibreSSL. |

---

## What is not done yet

- Unit 2's gap finding has not been scored against its withheld answer key;
  Unit 3 is scored with `04_gap_reporting_agent/evaluate_gaps.py` (see
  [datasets/README.md](datasets/README.md)), so far with an approximate key.
- The editor adds slides, adds bullets to existing slides, and rebuilds
  broken slides. It does not rewrite an existing slide's own text.
- The fact-check and the layout repairs are LLM output: the checks
  catch a lot but not everything, so read every change before approving.
