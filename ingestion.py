"""
ingestion.py  --  Step 1: get a recording safely into the system.
 
Pipeline:  upload -> validate -> probe metadata -> assign internal id -> record status

The original filename and an optional student name are stored for display; an internal id
(OSCE_0001 ...) is still used as the stable key for files and pipeline outputs.
 
Usage:
    python ingestion.py path/to/video.mp4
"""
import os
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