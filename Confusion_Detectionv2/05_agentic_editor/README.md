# 05_agentic_editor

The main editor is the **Lecture Workspace**, a React app backed by a local
FastAPI server. It includes topic search, real source/proposed slide
previews, explicit approvals, PowerPoint exports, layout repairs,
evaluations and durable run history. Models are called through OpenRouter
(or Groq): a writer model drafts slides and a fact-check model from another
family checks them against the deck and 66 reference documents.

## Setup on a new machine (after cloning)

Needs Python 3.9+ and Node 20.19+ (or 22.12+). From `Confusion_Detectionv2`
(macOS/Linux; on Windows use `.venv\Scripts\python`):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cd 05_agentic_editor/frontend && npm install && npm run build && cd ../..   # the UI build is not in git
.venv/bin/python 05_agentic_editor/workspace_snapshot.py load --deck cc-unit2  # the reviewed suggestions and approvals
.venv/bin/python 05_agentic_editor/serve.py --port 8765
```

Open http://127.0.0.1:8765. Browsing, approving and downloading the deck
need no API key. Live generation and fact-checking need a `.env` in
`Confusion_Detectionv2` (copy `.env.example`) with `OPENROUTER_API_KEY` and
`OPENROUTER_VERIFIER_MODEL_NAME`, or `GROQ_API_KEY`. The first start is slower:
the reference documents' search index is built and an embedding model may be
downloaded.

The workspace database (`decks/<deck>/editor/workspace/`) is local and not
in git; `decks/<deck>/editor/reviewed_workspace.json` is the shared copy of
it. After reviewing, `workspace_snapshot.py save` updates that file to
commit; `load --replace` overwrites local work with it (stop the server
first). To check a setup: `cd 05_agentic_editor/frontend && npx playwright
install chromium && npm run demo-check` must end "Demo flow passed".

## Start the React workspace

From `Confusion_Detectionv2` (Windows PowerShell):

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
cd 05_agentic_editor/frontend
npm install
npm run build
cd ../..
.venv\Scripts\python 05_agentic_editor/serve.py
```

Open **http://127.0.0.1:8000** (`--port 8765` picks another port; the demo
uses 8765). Saved suggestions work without an API key. For live generation
and fact-checking, set `OPENROUTER_API_KEY` (or `GROQ_API_KEY`) in the
project's server `.env`;
the key never enters the React client. Generation runs in a one-worker
queue, with progress and cancellation in Activity. Nothing is applied
until you approve changes and click **Download approved deck**. Export links include
the edited PowerPoint and a change log. The original deck is preserved.

Node 20.19+ or 22.12+ is required for the Vite build; Node is not needed
at runtime after building. On macOS/Linux use `.venv/bin/python`.
Development: start the Python server, then run `npm run dev` in
`frontend/` and open http://127.0.0.1:5173. Vite proxies `/api` locally.

Use `--state-dir path/to/workspace` to open a separate local workspace.
Local proposals, approvals, run checkpoints and exports live under
`decks/<deck>/editor/workspace/` and survive restarts. A changed source deck
requires a fresh workspace directory to avoid carrying approvals over
to a different presentation. A failed or interrupted job does not
automatically repeat model calls. Pending tasks and run history are visible
in Activity. The server binds only to loopback and is for one local
workspace; the request token is not multi-user authentication.

The harness components, memory strategy, limits and guardrail boundaries
are documented in [HARNESS.md](HARNESS.md).

## Validation

```powershell
.venv\Scripts\python -m pytest 05_agentic_editor/tests -q
cd 05_agentic_editor/frontend
npm run build
# With serve.py running; uses installed Microsoft Edge in headless mode:
npm run test:e2e
```

Set `EDITOR_BROWSER=chrome` or another Playwright channel to use a
different installed browser. `EDITOR_URL` overrides the test server URL.
The browser test checks previews, approval/reset, tabs, evaluation form
download/upload, Activity and desktop/mobile overflow. It makes no model
calls. Screenshots are saved under `.cache/editor-ui/`.

```
npm run demo-check   # the DEMO.md flow, every number checked against the API
npm run a11y         # axe-core WCAG A/AA audit, light and dark, plus keyboard checks
```

## Reviewer edits

**Edit text** on a suggestion lets the reviewer correct its wording. Saving
re-runs the plain-code checks, then the fact-check model on the new wording
(about 10 seconds). A blocking finding returns an approved change to
pending, so wording that failed the fact-check is not exported without a new
decision. Without model access the text is saved and marked "not re-checked
by the model".

## Legacy Streamlit demo

Setup, API keys and how to run the live demo are in the project README:
[`Confusion_Detectionv2/README.md`](../README.md).

Short version, from `Confusion_Detectionv2`:

```bash
.venv/bin/streamlit run 05_agentic_editor/app.py
```

How the editor works (planner, checks, fact-check, applier) and what it
has achieved so far: [CLAUDE.md](CLAUDE.md).

## Measurable editor evaluations

The React **Evaluation** page and Streamlit **Editor evaluation** section evaluate current suggestions or
saved gap/repair plans, exports a human-review form, and accepts the
completed form. All evaluation runs offline and uses no Groq tokens.

From `Confusion_Detectionv2`, create a report and blank review form:

```powershell
python 05_agentic_editor/evaluate_editor.py --questions data/u2_v2_questions.txt --export-review 05_agentic_editor/output/evaluation/human_review.json
```

This writes `metrics.json` and `report.md` under
`05_agentic_editor/output/evaluation/`. Review export refuses to overwrite
an existing form. Use `--input` to select another plan, including
`output/repair_plan.json` or `output/reviewed_suggestions.json`.

Automatic measurements include the recorded pass rate (accepted / all
saved proposals), blocked count, proportion with revisions, accepted
among revised proposals, and counts by operation. These describe the
saved final proposals; they cannot measure discarded drafts, failed
generation calls, or first-attempt success. Older demo files mix manual
review with the gate results, so their pass rate is not an independent
correctness metric. Mirrored slides count as one proposal.

For independent human evaluation, name the reviewer in the form and set
each edit's four criteria to `true` or `false`:

- **Factual correctness:** statements verified against trusted references.
- **Purpose fulfilled:** the explanation resolves the cited confusion;
  a layout repair preserves the original meaning.
- **Readability:** the rendered slide is clear and readable.
- **Useful change:** adds useful explanation without unnecessary
  duplication, or fixes a broken layout.

All four passing means usable without substantive correction. Leave
unreviewed criteria `null`. Include blocked proposals in the review.
The report shows usable / fully reviewed, review completion, and
confirmed usable / all proposals. It also reports usefulness among
reviewed accepted edits and individual criterion pass rates. Partial
reviews always retain their explicit denominators; no labels means
correctness and usefulness remain unmeasured.

For before/after coverage, identify `original_deck` and `edited_deck` in
the form and assess each question against those actual decks. Set
`before`/`after` to whether the deck adequately answers it. Do not use
the model's `addresses_questions` claims as human labels. Only paired
reviews enter the comparison: coverage change is `100 * (after_count -
before_count) / paired_count` percentage points. Newly answered
questions, regressions, and paired-review completion are also reported.
If only selected proposals were applied, evaluate that actual edited
deck. Proposal usability and applied-deck coverage are distinct measures.

Then recompute:

```powershell
python 05_agentic_editor/evaluate_editor.py --reviews 05_agentic_editor/output/evaluation/human_review.json
```

Reviews are bound to the exact input snapshot by SHA-256. Changing the
plan requires a fresh review form. Keep withheld evaluation answers
outside model prompts and tuning; this evaluator never sends reviews
to the pipeline. For stronger evidence, use independent blinded
reviewers and evaluate beyond the single demonstration deck.
