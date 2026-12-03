"""Local React workspace API. Model output is data, never executable tools.

The API accepts proposal IDs, not arbitrary SlideEdit objects or file paths.
All durable state lives locally; only explicit generation sends text to Groq.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from common.llm_monitoring import sanitize_text
from . import _upstream, applier, checker, deck_evaluation, evaluation, layout_check, preview, repair, revise, storage
from .harness import HarnessPolicy, HarnessStopped, RequestRuntime
from .planner import EditPlanner, GroqEditGenerator, find_gap, skip_reason, with_gap_questions, with_max_tokens
from .schema import CheckedEdit, SlideEdit
from .verifier import EditVerifier
from .workspace_store import EvidenceCache, WorkspaceStore

PROJECT = Path(__file__).resolve().parents[2]
EDITOR = PROJECT / "05_agentic_editor"
SOURCE = PROJECT / "data" / "cc-unit2-slides.pptx"
PDF = PROJECT / "data" / "cc-unit2-slides.pdf"


@dataclass(frozen=True)
class Dataset:
    """One deck and its pipeline outputs: everything the workspace reads."""
    name: str
    title: str
    subtitle: str
    pptx: Path
    pdf: Path
    deck_json: Path
    gap_input: Path
    reports_dir: Path
    questions: Path
    reviewed: Path  # pre-checked suggestions; optional
    state_dir: Path  # default workspace state, one per dataset
    folder: Optional[Path] = None  # the dataset folder (None for the Unit 2 layout)
    edited_folder: Optional[Path] = None  # the same deck with the editor's slides inserted, rerun through stages 1-4


def default_dataset() -> Dataset:
    """The unit 2 deck, laid out across the stage folders as committed."""
    return Dataset(
        name="cc-unit2", title="Cloud Computing", subtitle="Unit 02", pptx=SOURCE, pdf=PDF,
        deck_json=PROJECT / "01_deck_parsing" / "parsed_deck.json",
        gap_input=PROJECT / "03_question_mapping" / "gap_verification_input.json",
        reports_dir=PROJECT / "04_gap_reporting_agent" / "output",
        questions=PROJECT / "data" / "u2_v2_questions.txt",
        reviewed=EDITOR / "output" / "reviewed_suggestions.json",
        state_dir=PROJECT / ".cache" / "editor-workspace",
    )


def load_dataset(folder) -> Dataset:
    """A deck run through the pipeline into its own folder (see
    datasets/README.md): data/<deck>.pptx, data/<deck>.pdf, data/*questions*.txt,
    parsed_deck.json, gap_verification_input.json, reports/, and optionally
    reviewed_suggestions.json and dataset.json ({"title", "subtitle"})."""
    folder = Path(folder).resolve()

    def one(pattern, what):
        found = sorted((folder / "data").glob(pattern))
        if len(found) != 1:
            raise RuntimeError(f"{folder / 'data'} needs exactly one {what} ({pattern}); found {len(found)}")
        return found[0]

    meta_path = folder / "dataset.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    for required in ("parsed_deck.json", "gap_verification_input.json", "reports"):
        if not (folder / required).exists():
            raise RuntimeError(f"{folder} has no {required}; run stages 1-4 into this folder first")
    return Dataset(
        name=folder.name, title=meta.get("title", folder.name), subtitle=meta.get("subtitle", ""),
        pptx=one("*.pptx", "PowerPoint deck"), pdf=one("*.pdf", "PDF of the same deck"),
        deck_json=folder / "parsed_deck.json", gap_input=folder / "gap_verification_input.json",
        reports_dir=folder / "reports", questions=one("*questions*.txt", "questions file"),
        # Suggestions read by a person, else the last run_editor.py plan for this deck.
        reviewed=next((p for p in (folder / "reviewed_suggestions.json", folder / "editor" / "edit_plan.json") if p.exists()),
                      folder / "reviewed_suggestions.json"),
        state_dir=PROJECT / ".cache" / f"editor-workspace-{folder.name}",
        folder=folder,
        edited_folder=(folder / meta["edited_dataset"]).resolve() if meta.get("edited_dataset") else None,
    )


class StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Decision(StrictBody):
    decision: Literal["approved", "rejected", "pending"]


class StartRun(StrictBody):
    kind: Literal["gap", "repair"] = "gap"
    target_id: int = Field(ge=0, le=10000)
    # Plan only this gap of the topic's report (kind "gap" only).
    gap_id: Optional[str] = Field(default=None, pattern=r"^[a-z0-9-]{1,32}$")


class ApplyRequest(StrictBody):
    proposal_ids: list[str] = Field(min_length=1, max_length=64)


def _checked_payload(c):
    return {**asdict(c.edit), "accepted": c.accepted, "problems": c.problems, "revisions": c.revisions}


def _edit(row):
    fields = SlideEdit.__dataclass_fields__
    return SlideEdit(**{k: v for k, v in row.items() if k in fields})


def create_app(state_dir=None, generator_factory=None, dataset: Optional[Dataset] = None):
    ds = dataset or default_dataset()
    SOURCE, PDF = ds.pptx, ds.pdf  # this workspace's deck, shadowing the unit 2 defaults
    load_dotenv(PROJECT / ".env")
    policy = HarnessPolicy.from_env()
    store = WorkspaceStore(state_dir or ds.state_dir)
    source_digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    room = applier.RoomChecker(SOURCE)
    identity_path = store.directory / "source.sha256"
    if identity_path.exists() and identity_path.read_text().strip() != source_digest:
        raise RuntimeError("Source deck changed. Use a fresh workspace state directory before reviewing new edits.")
    identity_path.write_text(source_digest, encoding="utf-8")
    deck = _upstream.load_deck_json(ds.deck_json)
    inputs = _upstream.load_gap_verification_input_json(ds.gap_input)
    dossiers = {d.topic_id: d for d in inputs.topics}
    reports = {r.topic_id: r for r in (_upstream.GapReport(**json.loads(p.read_text(encoding="utf-8")))
               for p in sorted(ds.reports_dir.glob("topic_*_report.json")))}
    dossiers = with_gap_questions(dossiers, reports)
    reviewed = ds.reviewed
    if reviewed.exists():
        raw = json.loads(reviewed.read_text(encoding="utf-8"))
        for group in ("topics", "repairs"):
            for items in raw.get(group, {}).values():
                store.add_proposals(items, "saved")
        if raw.get("edits"):  # an edit_plan.json written by run_editor.py --plan-only
            store.add_proposals(raw["edits"], "saved")
    cache = EvidenceCache()
    render_lock = threading.Lock()
    mutation_lock = threading.Lock()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="editor-run")
    cancellations = {}
    token = secrets.token_urlsafe(32)
    factory = generator_factory or GroqEditGenerator
    questions = list(dict.fromkeys(ds.questions.read_text(encoding="utf-8-sig").splitlines()))
    questions = [q.strip() for q in questions if q.strip()]

    @asynccontextmanager
    async def lifespan(app):
        yield
        for cancel in list(cancellations.values()):
            cancel.set()
        executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="Margin · Lecture workspace", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.store = store
    app.state.csrf_token = token
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @app.middleware("http")
    async def local_boundary(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            # Production is same-origin. Vite development is explicitly allowed.
            allowed = {f"http://{request.headers.get('host')}", "http://127.0.0.1:5173", "http://localhost:5173"}
            if origin and origin not in allowed:
                return JSONResponse({"detail": "Origin is not allowed"}, status_code=403)
            if not secrets.compare_digest(request.headers.get("x-workspace-token", ""), token):
                return JSONResponse({"detail": "Refresh the workspace before making changes"}, status_code=403)
            chunks, size = [], 0
            async for chunk in request.stream():
                size += len(chunk)
                if size > 1_000_000:
                    return JSONResponse({"detail": "Request exceeds 1 MB"}, status_code=413)
                chunks.append(chunk)
            request._body = b"".join(chunks)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        if request.url.path.startswith("/api"):
            response.headers["Cache-Control"] = "no-store"
        else:
            if not request.url.path.startswith("/assets/"):
                response.headers["Cache-Control"] = "no-cache"  # index.html: always pick up a new build
            response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
        return response

    def find_proposal(key):
        row = next((r for r in store.proposals() if r["id"] == key), None)
        if row is None:
            raise HTTPException(404, "Proposal not found")
        return row

    def current_snapshot():
        return {"edits": [{k: v for k, v in row.items() if k not in ("id", "source", "decision", "review_note")}
                          for row in sorted(store.proposals(), key=lambda r: r["id"])]}

    def safe_run_error(exc):
        return sanitize_text(str(exc), secrets=(os.getenv("GROQ_API_KEY", ""),))[:350]

    def execute(run, cancel):
        key, kind, target = run["id"], run["kind"], run["target_id"]
        runtime = RequestRuntime(policy=policy, cancel=cancel, managed=True, emit=lambda event, **fields: store.event(key, event, **fields))
        def progress(message):
            store.update_run(key, message=message)
            store.event(key, "stage", message=message)
        try:
            runtime.check()
            store.update_run(key, status="running", message="Preparing source evidence")
            generator = factory()
            generator.runtime = runtime
            runtime.check()
            if kind == "gap":
                earlier = [_edit(row) for row in store.proposals() if row["decision"] == "approved"]
                checked = revise.suggest_for_topic(reports[target], dossiers[target], deck, dossiers,
                    EditPlanner(generator), EditVerifier(with_max_tokens(generator, 2500)), earlier=earlier,
                    progress=progress, room=room, trace=lambda event, **fields: store.event(key, event, **fields),
                    gap_ids=[run["gap_id"]] if run.get("gap_id") else None)
            else:
                edits = repair.plan_repairs(repair.RepairPlanner(generator), SOURCE, [target], deck)
                checked = checker.check_edits(edits, dossiers, deck)
            if cancel.is_set():
                raise HarnessStopped("Run cancelled; no new proposals committed")
            if not checked:
                raise RuntimeError(runtime.last_error or "No usable proposals returned; no edit was applied")
            ids = store.add_proposals([_checked_payload(c) for c in checked], key)
            store.update_run(key, status="completed", proposal_ids=ids, telemetry=runtime.summary(),
                             message=f"{sum(c.accepted for c in checked)} of {len(checked)} proposals passed review")
            store.event(key, "checkpoint_saved", proposal_count=len(ids))
        except Exception as exc:
            store.update_run(key, status="cancelled" if cancel.is_set() else "failed",
                             message=safe_run_error(exc), telemetry=runtime.summary())
        finally:
            with mutation_lock:
                cancellations.pop(key, None)

    @app.get("/api/workspace")
    def workspace():
        topics = []
        for topic_id, report in sorted(reports.items()):
            dossier = dossiers.get(topic_id)
            slides = dossier.slide_ids if dossier else []
            title = next((deck.get(s).title for s in slides if deck.get(s) and deck.get(s).title), "Unmatched questions")
            topics.append({"id": topic_id, "title": title, "gap_type": report.gap_type,
                           "confidence": report.confidence, "slide_ids": slides,
                           "gap_count": len(report.gaps),
                           "question_count": len(dossier.matched_questions) if dossier else len(inputs.unmatched_questions),
                           "eligible": skip_reason(report, dossier) is None})
        summary_path = ds.reports_dir / "run_summary.json"  # written by run_grouped_reporting.py
        run_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
        return {"token": token, "title": ds.title, "subtitle": ds.subtitle, "filename": SOURCE.name,
                "run_summary": run_summary,
                "slide_count": len(deck.slides), "question_count": len(questions), "topics": topics,
                "live_available": bool(os.getenv("GROQ_API_KEY")) or generator_factory is not None,
                "model": os.getenv("GROQ_EDITOR_MODEL_NAME", "openai/gpt-oss-120b"),
                "policy": asdict(policy)}

    @app.get("/api/topics/{topic_id}")
    def topic(topic_id: int):
        if topic_id not in reports:
            raise HTTPException(404, "Topic not found")
        dossier = dossiers.get(topic_id)
        questions = [m.question for m in dossier.matched_questions] if dossier else [q.question for q in inputs.unmatched_questions]
        in_gap = {q for g in reports[topic_id].gaps for q in g.questions}
        return {"report": reports[topic_id].model_dump(),
                "gaps": [g.model_dump() for g in reports[topic_id].gaps],
                # Matched questions no gap holds: the report found the deck answers them.
                "questions_outside_gaps": [q for q in questions if q not in in_gap],
                "questions": questions,
                "slides": [{"id": s, "title": deck.get(s).title, "text": deck.get(s).raw_text}
                           for s in (dossier.slide_ids if dossier else []) if deck.get(s)]}

    @app.get("/api/gaps")
    def all_gaps():
        """Every gap of every report, with its topic and questions: what the
        Teacher review and Presentation views show next to each slide."""
        out = []
        for topic_id, report in sorted(reports.items()):
            dossier = dossiers.get(topic_id)
            slides = dossier.slide_ids if dossier else []
            title = next((deck.get(s).title for s in slides if deck.get(s) and deck.get(s).title), "Unmatched questions")
            for gap in report.gaps:
                out.append({**gap.model_dump(), "topic_id": topic_id, "topic_title": title})
        return out

    @app.get("/api/proposals")
    def proposals():
        return store.proposals()

    @app.post("/api/proposals/{key}/decision")
    def decision(key: str, body: Decision):
        with mutation_lock:
            row = find_proposal(key)
            if body.decision == "approved":
                if not row["accepted"] or row.get("problems"):
                    raise HTTPException(409, "Blocked proposals must be corrected and checked before approval")
                fresh = checker.check_edit(_edit(row), dossiers.get(row["topic_id"]), deck, room=room)
                if not fresh.accepted:
                    raise HTTPException(409, "This proposal no longer passes validation: " + "; ".join(fresh.problems))
            store.decide(key, body.decision)
            store.event("workspace", "proposal_decision", proposal_id=key, decision=body.decision)
        return {"id": key, "decision": body.decision}

    @app.get("/api/runs")
    def runs():
        return store.runs()

    @app.get("/api/runs/{key}")
    def run_details(key: str):
        run = next((r for r in store.runs() if r["id"] == key), None)
        if not run:
            raise HTTPException(404, "Run not found")
        return {**run, "events": store.events(key)}

    @app.post("/api/runs", status_code=202)
    def start_run(body: StartRun):
        if generator_factory is None and not os.getenv("GROQ_API_KEY"):
            raise HTTPException(503, "Set GROQ_API_KEY in the server .env to generate live suggestions")
        if body.kind == "gap":
            if body.target_id not in reports or skip_reason(reports[body.target_id], dossiers.get(body.target_id)):
                raise HTTPException(422, "This topic is not eligible for gap editing")
            if body.gap_id is not None and find_gap(reports[body.target_id], body.gap_id) is None:
                raise HTTPException(422, "This gap is not part of the topic's report")
        elif body.gap_id is not None:
            raise HTTPException(422, "gap_id applies only to gap runs")
        elif deck.get(body.target_id) is None:
            raise HTTPException(422, "Slide does not exist")
        with mutation_lock:
            if len(cancellations) >= 4:
                raise HTTPException(429, "The local run queue is full")
            if any(r["status"] in ("queued", "running") and r.get("kind") == body.kind and r.get("target_id") == body.target_id
                   and r.get("gap_id") in (None, body.gap_id) for r in store.runs()):
                raise HTTPException(409, "This task is already queued or running")
            run = store.create_run(body.kind, target_id=body.target_id, gap_id=body.gap_id, message="Queued")
            cancel = threading.Event()
            cancellations[run["id"]] = cancel
            executor.submit(execute, run, cancel)
        return run

    @app.post("/api/runs/{key}/cancel")
    def cancel_run(key: str):
        with mutation_lock:
            cancel = cancellations.get(key)
            if cancel is None:
                raise HTTPException(409, "This run is no longer active")
            cancel.set()
            store.event(key, "cancel_requested")
        return {"message": "Cancellation requested; an in-flight model request may finish before stopping"}

    @app.post("/api/apply")
    def apply(body: ApplyRequest):
        with mutation_lock:
            if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != source_digest:
                raise HTTPException(409, "The source deck changed after this workspace was opened")
            if len(set(body.proposal_ids)) != len(body.proposal_ids):
                raise HTTPException(422, "Duplicate proposal IDs")
            rows = [find_proposal(key) for key in body.proposal_ids]
            if any(r["decision"] != "approved" or not r["accepted"] or r.get("problems") for r in rows):
                raise HTTPException(409, "Every selected proposal must pass checks and be explicitly approved")
            checked = checker.check_edits([_edit(r) for r in rows], dossiers, deck, room=room)
            if any(not c.accepted for c in checked):
                raise HTTPException(409, "Selected edits conflict or fail validation; review the selection")
            run = store.create_run("export", status="running", message="Writing approved edits")
            folder = store.directory / "exports" / run["id"]
            folder.mkdir(parents=True, exist_ok=True)
            output = folder / "lecture.edited.pptx"
            try:
                # Applier writes a new file; publish only after a full successful save.
                applied = applier.apply_edits(SOURCE, output, [c.edit for c in checked], deck)
                storage.save_change_log_json(applied, SOURCE.name, output.name, folder / "changes.json")
                store.event(run["id"], "export_saved", proposal_ids=body.proposal_ids, source_sha256=source_digest)
                store.update_run(run["id"], status="completed", message=f"Exported {len(applied)} approved edits", proposal_ids=body.proposal_ids)
            except Exception as exc:
                store.update_run(run["id"], status="failed", message=safe_run_error(exc))
                raise HTTPException(500, "Deck export failed; inspect the run history") from exc
        return {"id": run["id"], "download_url": f"/api/exports/{run['id']}/deck", "changes_url": f"/api/exports/{run['id']}/changes"}

    @app.get("/api/exports/{key}/{kind}")
    def download(key: str, kind: Literal["deck", "changes"]):
        if len(key) != 32 or any(c not in "0123456789abcdef" for c in key):
            raise HTTPException(404, "Export not found")
        run = next((r for r in store.runs() if r["id"] == key and r["kind"] == "export" and r["status"] == "completed"), None)
        if not run:
            raise HTTPException(404, "Export not found")
        path = store.directory / "exports" / key / ("lecture.edited.pptx" if kind == "deck" else "changes.json")
        return FileResponse(path, filename=path.name)

    @app.get("/api/slides/{slide_id}/image")
    def slide_image(slide_id: int):
        if deck.get(slide_id) is None:
            raise HTTPException(404, "Slide not found")
        key = f"source-{slide_id}"
        content = cache.get(key)
        if content is None:
            import pypdfium2
            with render_lock:
                with pypdfium2.PdfDocument(str(PDF)) as pdf:
                    page = pdf[slide_id]
                    bitmap = page.render(scale=.9)
                    image = bitmap.to_pil()
                    buffer = io.BytesIO()
                    image.save(buffer, format="PNG")
                    content = buffer.getvalue()
                    image.close()
                    bitmap.close()
                    page.close()
                cache.put(key, content)
        return Response(content, media_type="image/png")

    @app.get("/api/proposals/{key}/image")
    def proposal_image(key: str):
        row = find_proposal(key)
        edit = _edit(row)
        if deck.get(edit.after_slide_id) is None:
            raise HTTPException(422, "Invalid anchor slide")
        content = cache.get(key)
        if content is None:
            from pptx import Presentation
            with render_lock, tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "preview.pptx"
                applied = applier.apply_edits(SOURCE, path, [edit], deck)
                prs = Presentation(str(path))
                image = preview.render_slide(prs.slides[applied[0].new_slide_positions[0]], prs.slide_width, prs.slide_height, width_px=960)
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                content = buffer.getvalue()
                image.close()
                del prs
                cache.put(key, content)
        return Response(content, media_type="image/png")

    @app.get("/api/layout-issues")
    def layout_issues():
        # Resource-heavy scan is explicit, never run on each page refresh.
        with render_lock:
            return [asdict(issue) for issue in layout_check.find_layout_issues(SOURCE, PDF, max_results=15)]

    @app.get("/api/evaluation")
    def metrics():
        return evaluation.evaluate(current_snapshot())

    before_after_cache = {}

    @app.get("/api/evaluation/before-after")
    def before_after():
        """The deck before vs after inserting the editor's slides (both run
        through stages 1-4). Seeded-gap scores only when the git-ignored
        answer key is on this machine."""
        if not (ds.folder and ds.edited_folder and (ds.edited_folder / "reports").exists()):
            return {"available": False, "reason": "No edited version of this deck has been run through gap reporting."}
        if "result" not in before_after_cache:
            key = ds.folder / "evaluation" / "answer_key.json"
            before_after_cache["result"] = {"available": True, **deck_evaluation.before_after(
                str(ds.folder), str(ds.edited_folder), str(key) if key.exists() else None)}
        return before_after_cache["result"]

    @app.get("/api/evaluation/template")
    def template():
        return evaluation.review_template(current_snapshot(), questions)

    @app.post("/api/evaluation")
    def review_metrics(body: dict):
        try:
            return evaluation.evaluate(current_snapshot(), body)
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from exc

    dist = EDITOR / "frontend" / "dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    else:
        @app.get("/")
        def missing_frontend():
            return JSONResponse({"detail": "Build the React frontend: cd 05_agentic_editor/frontend && npm install && npm run build"}, status_code=503)
    return app
