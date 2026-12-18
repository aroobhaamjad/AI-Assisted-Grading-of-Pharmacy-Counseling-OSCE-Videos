"""
api.py -- FastAPI backend for the instructor review application.

Start (from the project root, with your virtual environment active):
    uvicorn api:app --host 127.0.0.1 --port 8000
Interactive API docs: http://127.0.0.1:8000/docs

Endpoints (architecture document, section 7.1, plus what the review UI needs):
    GET  /api/health                        is the API up? is Ollama reachable?
    GET  /api/rubric                        the rubric
    GET  /api/videos                        all recordings, status, stage outputs, review state
    POST /api/videos                        upload + register a recording (multipart "file")
    GET  /api/videos/{id}                   one recording
    PUT  /api/videos/{id}/name              set/clear the student name shown for a recording
    PUT  /api/videos/{id}/medications       set the station medication(s); looked up in RxNorm
    POST /api/videos/{id}/process           queue the pipeline (missing stages, or from a stage)
    GET  /api/videos/{id}/transcript        diarized transcript with student/patient roles
    GET  /api/videos/{id}/audio             the working WAV (supports seeking)
    GET  /api/videos/{id}/grade             AI score suggestions + evidence + feedback
    GET  /api/videos/{id}/review            latest saved instructor review (or null)
    POST /api/videos/{id}/review            save a draft or FINAL instructor review
    GET  /api/videos/{id}/review/history    every saved version of the review (audit log)
    GET  /api/evaluation/results            every evaluation file in data/evaluations
    POST /api/evaluation/grading            recompute AI-vs-instructor agreement
    GET  /api/export/scores?format=xlsx|pdf download all student scores (instructor-sheet layout)

PRIVACY / SECURITY: this is a LOCAL prototype. It listens on 127.0.0.1 only and has no login.
Before it is put on a network or the internet it needs authentication, HTTPS and
institutional approval for where the recordings are stored (see README).
"""
from __future__ import annotations

import json
import os
import queue
import re
import sqlite3
import threading
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import common
from common import EXCLUDED_CRITERIA, assign_roles, load_diarized, load_rubric, read_json, write_json
from ingestion import (
    ALLOWED_EXTENSIONS, MAX_SIZE_BYTES, REVIEWED, STORAGE, ValidationError, display_name, get_db,
    get_recording, ingest, list_recordings, set_student_name, update_status,
)
from pipeline import STAGES, Options, output_path, run_pipeline, stage_state
from station_meds import load_station, set_station_medications

AUDIO_DIR = STORAGE / "audio"
RESULTS_DIR = STORAGE / "results"
REVIEWS_DIR = STORAGE / "reviews"
UPLOAD_TMP = STORAGE / "uploads_tmp"
EXPORT_DIR = STORAGE / "exports"
FRONTEND_ORIGINS = os.environ.get("OSCE_FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")

app = FastAPI(title="OSCE AI-Assisted Grading API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=FRONTEND_ORIGINS, allow_methods=["*"], allow_headers=["*"])


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ===========================================================================
# Review storage (SQLite, same database as the recordings table)
# ===========================================================================
def _review_tables(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            anon_id     TEXT NOT NULL,
            version     INTEGER NOT NULL,
            reviewer    TEXT,
            status      TEXT NOT NULL,          -- 'draft' or 'final'
            total       INTEGER,
            payload     TEXT NOT NULL,          -- full review as JSON
            created_at  TEXT NOT NULL
        )""")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS review_changes (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            review_id     INTEGER NOT NULL,
            anon_id       TEXT NOT NULL,
            criterion_id  TEXT NOT NULL,
            ai_points     INTEGER,
            final_points  INTEGER,
            reviewer      TEXT,
            created_at    TEXT NOT NULL
        )""")


class CriterionDecision(BaseModel):
    criterion_id: str
    final_points: int = Field(ge=0)
    comment: str = ""


class ReviewIn(BaseModel):
    reviewer: str = Field(min_length=1, max_length=100)
    status: Literal["draft", "final"] = "draft"
    criteria: list[CriterionDecision]
    penalty_points: int = Field(default=0, ge=0, description="points deducted by the instructor, e.g. for harmful information")
    overall_comment: str = ""


class ProcessIn(BaseModel):
    from_stage: Literal["transcribe", "diarize", "extract", "match", "grade"] | None = None
    whisper_model: str = "small"
    num_speakers: int | None = 2
    student: str | None = None
    llm_model: str | None = None
    whisper_vocab: Literal["prompt", "hotwords"] | None = None


class MedicationsIn(BaseModel):
    medications: str = Field(default="", max_length=300, description='e.g. "Viberzi" or "Trulance, plecanatide"')


class StudentNameIn(BaseModel):
    student_name: str = Field(default="", max_length=120, description="student name shown for this recording; blank to clear")


# ===========================================================================
# Background jobs: ONE worker, so two CPU-heavy pipelines never run at the same time
# ===========================================================================
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
_queue: "queue.Queue[tuple[str, ProcessIn]]" = queue.Queue()


def _set_job(anon_id: str, **kw) -> None:
    with _jobs_lock:
        _jobs.setdefault(anon_id, {}).update(kw)


def _worker() -> None:
    while True:
        anon_id, req = _queue.get()
        _set_job(anon_id, state="running", stage=None, started_at=now(), error=None)
        try:
            opt = Options(req.whisper_model, req.num_speakers, req.student, req.llm_model,
                          whisper_vocab=req.whisper_vocab)
            ran = run_pipeline(anon_id, req.from_stage, opt,
                               on_stage=lambda s: _set_job(anon_id, stage=s))
            _set_job(anon_id, state="done", stage=None, finished_at=now(), ran=ran)
        except Exception as exc:          # the stage already wrote FAILED + error to the database
            traceback.print_exc()
            _set_job(anon_id, state="failed", finished_at=now(), error=str(exc)[:500])
        finally:
            _queue.task_done()


threading.Thread(target=_worker, daemon=True, name="pipeline-worker").start()


# ===========================================================================
# Helpers
# ===========================================================================
def _require(anon_id: str) -> dict:
    try:
        return get_recording(anon_id)
    except KeyError:
        raise HTTPException(404, f"No recording {anon_id}")


def _latest_review(anon_id: str) -> dict | None:
    with get_db() as conn:
        _review_tables(conn)
        row = conn.execute("SELECT * FROM reviews WHERE anon_id=? ORDER BY version DESC LIMIT 1",
                           (anon_id,)).fetchone()
    if row is None:
        return None
    return {**json.loads(row["payload"]), "version": row["version"], "saved_at": row["created_at"]}


def _station_summary(anon_id: str) -> dict | None:
    st = load_station(anon_id)
    if not st:
        return None
    return {"entered": st.get("entered", []), "looked_up": st.get("looked_up", False), "note": st.get("note"),
            "medications": [{k: m.get(k) for k in ("entered", "brand", "generic", "needs_review", "note")}
                            for m in st.get("medications", [])]}


def _summary(rec: dict) -> dict:
    anon_id = rec["anon_id"]
    review = _latest_review(anon_id)
    totals = None
    res_path = RESULTS_DIR / f"{anon_id}.json"
    if res_path.exists():
        totals = read_json(res_path).get("totals")
    with _jobs_lock:
        job = dict(_jobs.get(anon_id, {}))
    return {
        **rec,
        "name": display_name(rec),
        "stages": stage_state(anon_id),
        "ai_totals": totals,
        "station": _station_summary(anon_id),
        "review": None if review is None else {
            "status": review["status"], "final_total": review["final_total"],
            "reviewer": review["reviewer"], "saved_at": review["saved_at"]},
        "job": job or None,
    }


# ===========================================================================
# Endpoints
# ===========================================================================
@app.get("/api/health")
def health():
    import requests
    from extraction import DEFAULT_BASE_URL
    try:
        ok = requests.get(f"{DEFAULT_BASE_URL}/api/tags", timeout=3).ok
    except requests.RequestException:
        ok = False
    return {"api": "ok", "ollama": ok, "data_dir": str(STORAGE.resolve()), "queue_length": _queue.qsize()}


@app.get("/api/rubric")
def rubric():
    from partial_credit import load_partial_credit
    r = load_rubric()
    return {**r, "partial_credit": load_partial_credit(r), "instructor_only": sorted(EXCLUDED_CRITERIA)}


@app.get("/api/videos")
def videos():
    return [_summary(r) for r in list_recordings()]


@app.post("/api/videos", status_code=201)
async def upload(file: UploadFile = File(...), medications: str = Form(""), student_name: str = Form("")):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{suffix}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")
    UPLOAD_TMP.mkdir(parents=True, exist_ok=True)
    tmp = UPLOAD_TMP / f"{uuid.uuid4().hex}{suffix}"
    size = 0
    try:
        with tmp.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_SIZE_BYTES:
                    raise HTTPException(413, "File too large")
                out.write(chunk)
        try:
            rec = ingest(str(tmp), original_name=file.filename, student_name=student_name)
        except ValidationError as exc:
            raise HTTPException(400, f"Rejected: {exc}")
        except RuntimeError as exc:                          # e.g. ffprobe not installed
            raise HTTPException(500, str(exc))
        if medications.strip():
            set_station_medications(rec["anon_id"], medications)
        return _summary(rec)
    finally:
        tmp.unlink(missing_ok=True)


@app.get("/api/videos/{anon_id}")
def video(anon_id: str):
    return _summary(_require(anon_id))


@app.put("/api/videos/{anon_id}/name")
def set_name(anon_id: str, body: StudentNameIn):
    """Set (or clear) the student name shown for a recording."""
    try:
        rec = set_student_name(anon_id, body.student_name)
    except KeyError:
        raise HTTPException(404, f"No recording {anon_id}")
    return {"anon_id": anon_id, "student_name": rec.get("student_name"), "name": display_name(rec)}


@app.put("/api/videos/{anon_id}/medications")
def set_medications(anon_id: str, body: MedicationsIn):
    """Set (or clear) the station medication(s). Re-run transcription (with a vocabulary option)
    and grading for the change to affect results."""
    _require(anon_id)
    set_station_medications(anon_id, body.medications)
    return _station_summary(anon_id)


@app.post("/api/videos/{anon_id}/process", status_code=202)
def process(anon_id: str, req: ProcessIn | None = None):
    _require(anon_id)
    req = req or ProcessIn()
    with _jobs_lock:
        if _jobs.get(anon_id, {}).get("state") in ("queued", "running"):
            raise HTTPException(409, f"{anon_id} is already queued or running")
    _set_job(anon_id, state="queued", stage=None, queued_at=now(), error=None, request=req.model_dump())
    _queue.put((anon_id, req))
    return {"anon_id": anon_id, "state": "queued", "position": _queue.qsize()}


@app.get("/api/videos/{anon_id}/transcript")
def transcript(anon_id: str):
    rec = _require(anon_id)
    name = display_name(rec)
    if output_path("diarize", anon_id).exists():
        turns = load_diarized(anon_id)["turns"]
        roles, source, confident = None, None, None
        for stage in ("match", "extract"):              # use the roles the AI stages used
            p = output_path(stage, anon_id)
            if p.exists():
                d = read_json(p)
                roles, source, confident = d.get("roles"), d.get("role_source"), d.get("role_confident")
                break
        if roles is None:
            try:
                roles, source, confident = assign_roles(turns)
            except ValueError as exc:
                roles, source, confident = {}, f"unassigned: {exc}", False
        return {"id": anon_id, "name": name, "kind": "diarized", "roles": roles, "role_source": source,
                "role_confident": confident,
                "turns": [{"turn": i, **t, "role": roles.get(t["speaker"])} for i, t in enumerate(turns)]}
    if output_path("transcribe", anon_id).exists():
        data = read_json(output_path("transcribe", anon_id))
        return {"id": anon_id, "name": name, "kind": "transcript", "roles": {}, "role_source": None, "role_confident": None,
                "turns": [{"turn": i, "speaker": None, "role": None, "start": s["start"], "end": s["end"],
                           "text": s["text"]} for i, s in enumerate(data.get("segments", []))]}
    raise HTTPException(404, "No transcript yet. Process the recording first.")


@app.get("/api/videos/{anon_id}/audio")
def audio(anon_id: str):
    rec = _require(anon_id)
    path = AUDIO_DIR / f"{anon_id}.wav"
    if not path.exists():
        raise HTTPException(404, "No audio yet (created by the transcription stage).")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", display_name(rec)).strip("_") or anon_id
    return FileResponse(path, media_type="audio/wav", filename=f"{safe}.wav")


@app.get("/api/videos/{anon_id}/grade")
def grade(anon_id: str):
    _require(anon_id)
    path = RESULTS_DIR / f"{anon_id}.json"
    if not path.exists():
        raise HTTPException(404, "No AI grade yet. Process the recording first.")
    return read_json(path)


@app.get("/api/videos/{anon_id}/review")
def get_review(anon_id: str):
    _require(anon_id)
    return _latest_review(anon_id)


@app.get("/api/videos/{anon_id}/review/history")
def review_history(anon_id: str):
    _require(anon_id)
    with get_db() as conn:
        _review_tables(conn)
        revs = conn.execute("SELECT id, version, reviewer, status, total, created_at FROM reviews "
                            "WHERE anon_id=? ORDER BY version", (anon_id,)).fetchall()
        changes = conn.execute("SELECT review_id, criterion_id, ai_points, final_points, reviewer, created_at "
                               "FROM review_changes WHERE anon_id=? ORDER BY id", (anon_id,)).fetchall()
    return {"versions": [dict(r) for r in revs], "changed_criteria": [dict(c) for c in changes]}


@app.post("/api/videos/{anon_id}/review")
def save_review(anon_id: str, body: ReviewIn):
    _require(anon_id)
    rub = {c["criterion_id"]: c for c in load_rubric()["criteria"]}
    ai = {}
    res_path = RESULTS_DIR / f"{anon_id}.json"
    if res_path.exists():
        ai = {c["criterion_id"]: c.get("suggested_points") for c in read_json(res_path)["criteria"]}

    decisions, seen, errors = [], set(), []
    for d in body.criteria:
        if d.criterion_id not in rub:
            errors.append(f"{d.criterion_id} is not in the rubric"); continue
        if d.criterion_id in seen:
            errors.append(f"{d.criterion_id} appears twice"); continue
        seen.add(d.criterion_id)
        mx = rub[d.criterion_id]["max_score"]
        if d.final_points > mx:
            errors.append(f"{d.criterion_id}: {d.final_points} is more than the maximum {mx}"); continue
        ai_pts = ai.get(d.criterion_id)
        decisions.append({"criterion_id": d.criterion_id, "max_points": mx, "ai_points": ai_pts,
                          "final_points": d.final_points,
                          "decision": ("instructor_only" if ai_pts is None
                                       else "accepted" if ai_pts == d.final_points else "changed"),
                          "comment": d.comment})
    if body.status == "final" and set(rub) - seen:
        errors.append("A final review must score every criterion. Missing: " + ", ".join(sorted(set(rub) - seen)))
    if errors:
        raise HTTPException(422, errors)

    checklist = sum(d["final_points"] for d in decisions)
    review = {"id": anon_id, "reviewer": body.reviewer, "status": body.status,
              "criteria": sorted(decisions, key=lambda d: d["criterion_id"]),
              "checklist_total": checklist, "penalty_points": body.penalty_points,
              "final_total": checklist - body.penalty_points,
              "max_total": sum(c["max_score"] for c in rub.values()),
              "overall_comment": body.overall_comment,
              "ai_results_graded_at": read_json(res_path).get("graded_at") if res_path.exists() else None}

    with get_db() as conn:
        _review_tables(conn)
        prev = conn.execute("SELECT COALESCE(MAX(version), 0) FROM reviews WHERE anon_id=?", (anon_id,)).fetchone()[0]
        if prev:
            last = json.loads(conn.execute("SELECT payload FROM reviews WHERE anon_id=? AND version=?",
                                           (anon_id, prev)).fetchone()[0])
            if last["status"] == "final" and body.status == "draft":
                raise HTTPException(409, "This review is already final. Save a new final version to change it.")
        cur = conn.execute("INSERT INTO reviews (anon_id, version, reviewer, status, total, payload, created_at) "
                           "VALUES (?,?,?,?,?,?,?)",
                           (anon_id, prev + 1, body.reviewer, body.status, review["final_total"],
                            json.dumps(review), now()))
        for d in decisions:
            if d["decision"] == "changed":
                conn.execute("INSERT INTO review_changes (review_id, anon_id, criterion_id, ai_points, final_points, "
                             "reviewer, created_at) VALUES (?,?,?,?,?,?,?)",
                             (cur.lastrowid, anon_id, d["criterion_id"], d["ai_points"], d["final_points"],
                              body.reviewer, now()))
    if body.status == "final":
        write_json(REVIEWS_DIR / f"{anon_id}.json", review)
        update_status(anon_id, REVIEWED)
    return _latest_review(anon_id)


@app.get("/api/evaluation/results")
def evaluation_results():
    out = {}
    if common.EVAL_DIR.exists():
        for p in sorted(common.EVAL_DIR.glob("*.json")):
            try:
                out[p.stem] = read_json(p)
            except (ValueError, OSError) as exc:
                out[p.stem] = {"error": f"could not read: {exc}"}
    return out


@app.post("/api/evaluation/grading")
def evaluation_grading(split: Literal["all", "dev", "test"] = "all"):
    from evaluate_grading import run
    try:
        return run(split, quiet=True)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/export/scores")
def export_all_scores(format: Literal["xlsx", "pdf"] = "xlsx"):
    """Export every recording's student scores as one spreadsheet (.xlsx) or report (.pdf),
    laid out like the instructor's scoring sheet (one row per recording, one column per
    criterion, plus totals). Reviewed grades are used where a review exists, otherwise the
    AI suggestion; the Status column says which."""
    import export_scores

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        if format == "pdf":
            path = EXPORT_DIR / f"student_scores_{stamp}.pdf"
            export_scores.build_pdf(path)
            media = "application/pdf"
        else:
            path = EXPORT_DIR / f"student_scores_{stamp}.xlsx"
            export_scores.build_xlsx(path)
            media = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    except ImportError as exc:                     # e.g. reportlab not installed for PDF
        raise HTTPException(501, f"{format.upper()} export is unavailable: {exc}. "
                                 f"Install the reporting dependencies (pip install -r requirements.txt).")
    return FileResponse(path, media_type=media, filename=path.name)


# ===========================================================================
# Serve the built React app (frontend/dist) so the demo runs from ONE address:
#   cd frontend && npm run build      then      uvicorn api:app  ->  http://127.0.0.1:8000
# (During development use `npm run dev` on :5173 instead.)
# ===========================================================================
FRONTEND_DIST = Path(__file__).resolve().parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    from fastapi.staticfiles import StaticFiles

    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "Not found")
        file = (FRONTEND_DIST / path).resolve()
        if path and file.is_file() and FRONTEND_DIST in file.parents:
            return FileResponse(file)
        return FileResponse(FRONTEND_DIST / "index.html")      # React Router handles the URL
