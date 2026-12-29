"""
ingestion.py  --  Step 1: get a recording safely into the system.
 
Pipeline:  upload -> validate -> probe metadata -> assign internal id -> record status

The original filename and an optional student name are stored for display; an internal id
(OSCE_0001 ...) is still used as the stable key for files and pipeline outputs.
 
Usage:
    python ingestion.py path/to/video.mp4
"""
import os
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone
import subprocess, json , hashlib, shutil, sys

# All pipeline data lives here. Default "data" (relative to the folder you run
# from, as before). Set the OSCE_DATA_DIR environment variable to use another place.
STORAGE = Path(os.environ.get("OSCE_DATA_DIR", "data"))
RAW_DIR = STORAGE / "raw" 
DB_PATH = STORAGE / "database" / "pipeline.db"

ALLOWED_EXTENSIONS = {".mp4", ".mov",   # video
                      ".mp3", ".wav", ".m4a"}  # audio

MAX_SIZE_BYTES = 6 * 1024**3  # 6 GB
ID_PREFIX = "OSCE"
 
# Status values a recording moves through. 
RECEIVED, VALIDATED, FAILED = "received", "validated", "failed"
TRANSCRIBING, TRANSCRIBED = "transcribing", "transcribed"
DIARIZING, DIARIZED = "diarizing", "diarized"
EXTRACTING, EXTRACTED = "extracting", "extracted"
MATCHING, MATCHED = "matching", "matched"          # Stage 7: semantic matching
GRADING, GRADED = "grading", "graded"              # Stage 8: LLM grading
REVIEWED = "reviewed"                              # instructor saved a final grade

# Database
@contextmanager
def get_db():
    """Open the database, commit on success (roll back on error) and ALWAYS close it.
    (A plain `with sqlite3.connect(...)` commits but never closes the connection.)"""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        _create_tables(conn)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _create_tables(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS recordings (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            anon_id           TEXT UNIQUE,   -- stable internal key, e.g. OSCE_0001
            sha256            TEXT UNIQUE,   -- fingerprint of the file content
            format            TEXT,
            duration_sec      REAL,
            has_video         INTEGER,
            size_bytes        INTEGER,
            original_filename TEXT,          -- the uploaded file's name (may hold the student's name)
            student_name      TEXT,          -- student name entered/edited by the instructor
            status            TEXT,
            error             TEXT,
            created_at        TEXT,
            updated_at        TEXT
        )""")
    # Migrate databases created by an earlier (fully anonymised) version.
    cols = {r[1] for r in conn.execute("PRAGMA table_info(recordings)")}
    if "original_filename" not in cols:
        conn.execute("ALTER TABLE recordings ADD COLUMN original_filename TEXT")
    if "student_name" not in cols:
        conn.execute("ALTER TABLE recordings ADD COLUMN student_name TEXT")
 
 
def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
 
 
def update_status(anon_id: str, status: str, error: str | None = None) -> None:
    """Used by every pipeline stage to record where a recording is."""
    with get_db() as conn:
        conn.execute(
            "UPDATE recordings SET status=?, error=?, updated_at=? WHERE anon_id=?",
            (status, error, now(), anon_id))
 
 
def list_recordings() -> list[dict]:
    """All registered recordings, oldest first (used by the API)."""
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM recordings ORDER BY id").fetchall()
    return [dict(r) for r in rows]


def set_student_name(anon_id: str, name: str | None) -> dict:
    """Set or clear the student name shown for a recording. Returns the updated row."""
    name = (name or "").strip() or None
    with get_db() as conn:
        cur = conn.execute("UPDATE recordings SET student_name=?, updated_at=? WHERE anon_id=?",
                           (name, now(), anon_id))
        if cur.rowcount == 0:
            raise KeyError(f"No recording {anon_id}")
    return get_recording(anon_id)


def display_name(rec: dict) -> str:
    """The human label for a recording: student name, else the original filename (without
    extension), else the internal id (OSCE_xxxx)."""
    name = (rec.get("student_name") or "").strip()
    if name:
        return name
    original = (rec.get("original_filename") or "").strip()
    if original:
        return Path(original).stem
    return rec["anon_id"]


def get_recording(anon_id: str) -> dict:
    with get_db() as conn:
        row = conn.execute("SELECT * FROM recordings WHERE anon_id=?", (anon_id,)).fetchone()
    if row is None:
        raise KeyError(f"No recording {anon_id}")
    return dict(row)


# ---------------------------------------------------------------------------
# Session administration: delete a recording, clear a session, save (archive) a session
# ---------------------------------------------------------------------------
# Folders that hold the data of ONE grading session. They are emptied when a session
# is cleared, and (except the two transient ones) copied when a session is saved.
# Reference/config folders - rubric, glossary, evaluations, gold - are NEVER touched,
# and neither is the "sessions" folder that holds saved sessions.
SESSION_DIRS = (
    "raw", "audio", "transcripts", "diarized", "entities",
    "semantic_matches", "results", "results_rule_based", "reviews",
    "station_meds", "exports", "uploads_tmp", "cache",
)
# What is worth keeping in a saved session (everything but the transient scratch folders).
ARCHIVE_DIRS = tuple(d for d in SESSION_DIRS if d not in ("uploads_tmp", "cache"))
SESSIONS_DIR = STORAGE / "sessions"          # saved (archived) grading sessions live here
CURRENT_FILE = STORAGE / "current_session.json"   # which saved session the live data came from


def current_session() -> str | None:
    """Name of the saved session the live data is a copy of (set when one is opened or saved),
    or None for a brand-new session that has never been saved."""
    if not CURRENT_FILE.exists():
        return None
    try:
        name = json.loads(CURRENT_FILE.read_text(encoding="utf-8")).get("name")
    except (ValueError, OSError):
        return None
    if name and (SESSIONS_DIR / name).is_dir():
        return name
    return None


def set_current_session(name: str | None) -> None:
    """Remember (or forget) which saved session the live data belongs to."""
    if name:
        CURRENT_FILE.parent.mkdir(parents=True, exist_ok=True)
        with CURRENT_FILE.open("w", encoding="utf-8") as f:
            json.dump({"name": name}, f)
    else:
        try:
            CURRENT_FILE.unlink()
        except OSError:
            pass


def _recording_files(anon_id: str) -> list[Path]:
    """Every on-disk file produced for one recording (all keyed by its OSCE_xxxx id)."""
    paths = list(RAW_DIR.glob(f"{anon_id}.*"))        # raw upload keeps its own extension
    for sub, name in (
        ("audio", f"{anon_id}.wav"),
        ("transcripts", f"{anon_id}.json"),
        ("diarized", f"{anon_id}.json"),
        ("entities", f"{anon_id}.json"),
        ("semantic_matches", f"{anon_id}.json"),
        ("results", f"{anon_id}.json"),
        ("results_rule_based", f"{anon_id}.json"),
        ("reviews", f"{anon_id}.json"),
        ("station_meds", f"{anon_id}.json"),
    ):
        paths.append(STORAGE / sub / name)
    return paths


def _delete_review_rows(conn: sqlite3.Connection, anon_id: str | None = None) -> None:
    """Delete review rows for one recording (anon_id) or all of them (None). The review
    tables are created by the API on demand, so they may not exist yet - that is fine."""
    for table in ("review_changes", "reviews"):
        try:
            if anon_id is None:
                conn.execute(f"DELETE FROM {table}")
            else:
                conn.execute(f"DELETE FROM {table} WHERE anon_id=?", (anon_id,))
        except sqlite3.OperationalError:
            pass   # table not created yet -> nothing to delete


def delete_recording(anon_id: str) -> dict:
    """Remove one recording completely: its database rows (recording + any reviews) and
    every file it produced. Returns a short summary. Raises KeyError if it does not exist."""
    rec = get_recording(anon_id)                      # raises KeyError if unknown
    label = display_name(rec)
    with get_db() as conn:
        _delete_review_rows(conn, anon_id)
        conn.execute("DELETE FROM recordings WHERE anon_id=?", (anon_id,))
    removed = 0
    for p in _recording_files(anon_id):
        try:
            if p.exists():
                p.unlink()
                removed += 1
        except OSError:
            pass
    return {"anon_id": anon_id, "name": label, "files_removed": removed}


def clear_all_recordings() -> dict:
    """Delete every recording and all per-session files, leaving reference data (rubric,
    glossary, evaluations, gold) and saved sessions untouched. The internal id counter
    restarts, so the next upload is OSCE_0001 again. Returns a small summary."""
    ids = [r["anon_id"] for r in list_recordings()]
    with get_db() as conn:
        _delete_review_rows(conn, None)
        conn.execute("DELETE FROM recordings")
    for sub in SESSION_DIRS:
        d = STORAGE / sub
        if not d.exists():
            continue
        for child in d.iterdir():
            try:
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink()
            except OSError:
                pass
    set_current_session(None)          # a cleared screen is a fresh, unsaved session
    return {"cleared": len(ids), "recordings": ids}


def _safe_session_name(name: str | None) -> str:
    """A folder-safe version of a user-supplied session name (letters, digits, space, _ . -)."""
    cleaned = re.sub(r"[^A-Za-z0-9 _.-]+", "_", (name or "").strip()).strip(" .")
    return cleaned[:80]


def archive_session(name: str | None = None, overwrite: bool = False) -> dict:
    """Save a copy of the current grading session - the database plus all per-session
    files - into data/sessions/<name>/, so it can be kept while a new session starts.
    Does NOT clear anything. With overwrite=True an existing save of the same name is
    replaced in place (used to update a session you reopened, instead of making a new copy).
    Returns the saved session's metadata."""
    recs = list_recordings()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = _safe_session_name(name) or f"session_{stamp}"
    dest = SESSIONS_DIR / folder
    if dest.exists():
        if overwrite:                                 # update the existing save in place
            shutil.rmtree(dest)
        else:                                         # otherwise never clobber an existing save
            dest = SESSIONS_DIR / f"{folder}_{stamp}"
    dest.mkdir(parents=True, exist_ok=True)

    if DB_PATH.exists():                              # the recordings + reviews database
        (dest / "database").mkdir(exist_ok=True)
        shutil.copy2(DB_PATH, dest / "database" / DB_PATH.name)
    for sub in ARCHIVE_DIRS:                          # the recordings and pipeline outputs
        src = STORAGE / sub
        if src.exists() and any(src.iterdir()):
            shutil.copytree(src, dest / sub, dirs_exist_ok=True)

    meta = {
        "name": dest.name,
        "saved_at": now(),
        "count": len(recs),
        "recordings": [{"anon_id": r["anon_id"], "name": display_name(r), "status": r["status"]}
                       for r in recs],
    }
    with (dest / "session_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    set_current_session(dest.name)        # the live data is now linked to this saved session
    return {**meta, "path": str(dest)}


def list_sessions() -> list[dict]:
    """Saved (archived) sessions, newest first."""
    if not SESSIONS_DIR.exists():
        return []
    out = []
    for d in sorted(SESSIONS_DIR.iterdir()):
        if not d.is_dir():
            continue
        meta = {"name": d.name, "saved_at": None, "count": None}
        meta_path = d / "session_meta.json"
        if meta_path.exists():
            try:
                with meta_path.open(encoding="utf-8") as f:
                    saved = json.load(f)
                meta.update({"name": saved.get("name", d.name),
                             "saved_at": saved.get("saved_at"),
                             "count": saved.get("count")})
            except (ValueError, OSError):
                pass
        out.append({**meta, "path": str(d)})
    out.sort(key=lambda m: m.get("saved_at") or "", reverse=True)
    return out


def _session_dir(name: str) -> Path:
    """The folder of a saved session, guarded so a name cannot escape the sessions folder."""
    d = (SESSIONS_DIR / name).resolve()
    if SESSIONS_DIR.resolve() not in d.parents or not d.is_dir():
        raise KeyError(f"No saved session {name}")
    return d


def session_detail(name: str) -> dict:
    """Read one saved session (read-only): its recordings with their AI and final scores.
    Nothing in the live session is touched."""
    d = _session_dir(name)
    recs: list[dict] = []
    db = d / "database" / "pipeline.db"
    reviews: dict[str, sqlite3.Row] = {}
    rows: list[sqlite3.Row] = []
    if db.exists():
        conn = sqlite3.connect(db)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute("SELECT * FROM recordings ORDER BY id").fetchall()
            try:
                for rv in conn.execute(
                        "SELECT anon_id, status, total, MAX(version) AS v FROM reviews GROUP BY anon_id"):
                    reviews[rv["anon_id"]] = rv
            except sqlite3.OperationalError:
                pass   # no reviews table in this saved session
        finally:
            conn.close()
    for r in rows:
        rid = r["anon_id"]
        ai_totals = None
        res = d / "results" / f"{rid}.json"
        if res.exists():
            try:
                ai_totals = json.loads(res.read_text(encoding="utf-8")).get("totals")
            except (ValueError, OSError):
                pass
        rev = reviews.get(rid)
        recs.append({
            "anon_id": rid,
            "name": display_name(dict(r)),
            "status": r["status"],
            "ai_totals": ai_totals,
            "final_total": rev["total"] if rev else None,
            "review_status": rev["status"] if rev else None,
        })
    meta = {}
    mp = d / "session_meta.json"
    if mp.exists():
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            pass
    return {"name": meta.get("name", d.name), "saved_at": meta.get("saved_at"),
            "count": len(recs), "recordings": recs}


def rename_session(name: str, new_name: str) -> dict:
    """Give a saved session a new name (e.g. 'Fall 2023')."""
    d = _session_dir(name)
    safe = _safe_session_name(new_name)
    if not safe:
        raise ValueError("Please enter a name.")
    dest = SESSIONS_DIR / safe
    if dest.resolve() != d.resolve() and dest.exists():
        raise ValueError(f"A saved session called '{safe}' already exists.")
    was_current = current_session() == d.name
    d.rename(dest)
    if was_current:
        set_current_session(safe)         # keep the live session linked after a rename
    mp = dest / "session_meta.json"
    meta = {}
    if mp.exists():
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            meta = {}
    meta["name"] = safe
    with mp.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return {"name": safe, "path": str(dest)}


def delete_session(name: str) -> dict:
    """Delete one saved session permanently."""
    d = _session_dir(name)
    was_current = current_session() == d.name
    shutil.rmtree(d)
    if was_current:
        set_current_session(None)         # the live session is no longer linked to a save
    return {"deleted": name}


def restore_session(name: str) -> dict:
    """Load a saved session back as the current (live) session so it can be viewed and
    reviewed in the normal screens. The current session is auto-saved first (if it has any
    recordings) so nothing is lost."""
    src = _session_dir(name)
    auto = archive_session("auto-save before restore") if list_recordings() else None
    clear_all_recordings()
    sdb = src / "database" / "pipeline.db"
    if sdb.exists():
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sdb, DB_PATH)
    for sub in ARCHIVE_DIRS:
        s = src / sub
        if s.exists():
            shutil.copytree(s, STORAGE / sub, dirs_exist_ok=True)
    set_current_session(src.name)         # remember it so it can be updated, not re-saved
    return {"restored": src.name, "auto_saved": (auto["name"] if auto else None),
            "count": len(list_recordings())}


# Validation
class ValidationError(Exception):
    pass
 
 
def sha256_of(path: Path) -> str:
    """Hash the file in chunks so a 6 GB video doesn't need 6 GB of RAM."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
 
 
def validate_file(path: Path) -> None:
    """Cheap checks first (exists, extension, size). Content check comes in probe()."""
    if not path.is_file():
        raise ValidationError(f"File not found: {path}")
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValidationError(f"Unsupported extension '{path.suffix}'")
    size = path.stat().st_size
    if size == 0:
        raise ValidationError("File is empty")
    if size > MAX_SIZE_BYTES:
        raise ValidationError(f"File too large ({size / 1024**3:.2f} GB)")


# Metadata extraction with ffprobe (ships with ffmpeg)
def probe(path: Path) -> dict:
    """
    Ask ffprobe what the file really contains. If it can't parse the
    file, or finds no audio stream, we reject it.
    """
    cmd = ["ffprobe", "-v", "error", "-print_format", "json",
           "-show_format", "-show_streams", str(path)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    except FileNotFoundError:
        raise RuntimeError("ffprobe not found. Install ffmpeg first.")
    except subprocess.CalledProcessError as e:
        raise ValidationError(f"Not a readable media file: {e.stderr.strip()[:200]}")
 
    info = json.loads(out)
    streams = info.get("streams", [])
    if not any(s["codec_type"] == "audio" for s in streams):
        raise ValidationError("No audio stream found - nothing to transcribe")
 
    duration = float(info["format"].get("duration", 0))
    if duration <= 0:
        raise ValidationError("Could not determine duration")
 
    return {
        "format": path.suffix.lower().lstrip("."),
        "container": info["format"].get("format_name"),
        "duration_sec": duration,
        "has_video": int(any(s["codec_type"] == "video" for s in streams)),
        "size_bytes": int(info["format"].get("size", path.stat().st_size)),
    }
 
 
def fmt_duration(seconds: float) -> str:
    """turns second duration into mm:ss - 536 -> '8:56' """
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
 
 
# Internal id (stable key; not an anonymisation step any more)
def next_anon_id(conn: sqlite3.Connection) -> str:
    """OSCE_0001, OSCE_0002... based on the database's own auto-increment counter."""
    row = conn.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM recordings").fetchone()
    return f"{ID_PREFIX}_{row[0]:04d}"
 
 
# Main entry point
def ingest(path_str: str, original_name: str | None = None, student_name: str | None = None) -> dict:
    """Register one recording. Returns its database row.

    original_name: the uploaded file's own name, kept for reference (may hold the student's name).
    student_name:  a student name supplied by the instructor at upload time (editable later).
    """
    path = Path(path_str)
    validate_file(path)
    meta = probe(path)
    digest = sha256_of(path)
    original_name = Path(original_name).name if original_name else None   # name only, never a path
    student_name = (student_name or "").strip() or None

    with get_db() as conn:
        # Duplicate protection: same content = same recording, whatever it's named.
        dup = conn.execute("SELECT anon_id FROM recordings WHERE sha256=?", (digest,)).fetchone()
        if dup:
            raise ValidationError(f"Duplicate of {dup['anon_id']}")

        anon_id = next_anon_id(conn)
        conn.execute(
            """INSERT INTO recordings
               (anon_id, sha256, format, duration_sec, has_video, size_bytes,
                original_filename, student_name, status, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (anon_id, digest, meta["format"], meta["duration_sec"], meta["has_video"],
             meta["size_bytes"], original_name, student_name, RECEIVED, now(), now()))

    # The file is stored under the internal id (OSCE_xxxx) so the pipeline keys are stable;
    # the original filename and student name are kept in the database for display.
    dest = RAW_DIR / f"{anon_id}{path.suffix.lower()}"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(path, dest)
    except Exception as e:
        update_status(anon_id, FAILED, error=f"copy failed: {e}"[:500])
        raise
    update_status(anon_id, VALIDATED)
 
    record = get_recording(anon_id)
    print(f"{anon_id}, status={record['status']}, format={record['format']}, "
          f"duration={fmt_duration(record['duration_sec'])}")
    return record
 
 
if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python ingestion.py <media-file>")
    try:
        ingest(sys.argv[1])
    except ValidationError as e:
        sys.exit(f"REJECTED: {e}")