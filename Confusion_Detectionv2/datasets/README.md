# Other decks

Each folder here is one deck and its question list, run through the
pipeline with every output kept inside the folder (the committed unit 2
results in the stage folders are not touched). The editor opens a folder
with `serve.py --dataset datasets/<name>`.

Layout, using `D=datasets/<name>` (run from `Confusion_Detectionv2`):

    $D/data/<deck>.pdf            the deck as PDF (stage 1 reads this)
    $D/data/<deck>.pptx           the same deck as PowerPoint (the editor edits a copy)
    $D/data/<x>questions.txt      one student question per line
    $D/dataset.json               optional: {"title": "...", "subtitle": "..."}

Steps:

    # 1. Parse
    .venv/bin/python -c "import importlib; p = importlib.import_module('01_deck_parsing.src'); p.save_deck_json(p.extract_deck('$D/data/<deck>.pdf'), '$D/parsed_deck.json')"
    # 2. Topics
    .venv/bin/python 02_topic_segmentation/run_segmentation.py --deck $D/parsed_deck.json --topics-out $D/topics.json --plot-out $D/segmentation_plot.png
    # 3. Question mapping
    .venv/bin/python 03_question_mapping/run_mapping.py --deck $D/parsed_deck.json --topics $D/topics.json --questions $D/data/<x>questions.txt --out $D/question_mapping.json --gap-input-out $D/gap_verification_input.json
    # 4. Gap reports (all topics, or --topic-ids 0 3 ...)
    .venv/bin/python 04_gap_reporting_agent/run_gap_reporting.py --deck $D/parsed_deck.json --gap-input $D/gap_verification_input.json --output-dir $D/reports
    # 5. Editor
    .venv/bin/python 05_agentic_editor/serve.py --dataset $D

Stage 4 is the expensive step: a deck with a few hundred questions needs
hundreds of Groq calls, more than one free key's daily quota. Run it in
batches of topics with `--topic-ids`; reports already written are kept,
and `index.json` always covers every report in the folder.

## Scoring gap reports against an answer key

If a deck has known (seeded) gaps, put an answer key in
`$D/evaluation/answer_key.json` (git-ignored; the pipeline never reads it;
format in `04_gap_reporting_agent/src/scoring.py`) and run:

    .venv/bin/python 04_gap_reporting_agent/evaluate_gaps.py --key $D/evaluation/answer_key.json \
        --questions $D/data/<x>questions.txt --reports $D/reports --out $D/evaluation

It writes `scores.md`/`scores.json` (gap recall, placement, question recall,
background false-positive rate, fragmentation, gap precision) and
`triage.json`: main gaps that match no seeded gap, to be labelled `real` or
`false_alarm` and passed back with `--triage` for an adjusted precision.
Pass `--reports` once per run of the same pipeline version to get the mean
and standard deviation across runs; comparing different versions, read the
per-run columns only.
