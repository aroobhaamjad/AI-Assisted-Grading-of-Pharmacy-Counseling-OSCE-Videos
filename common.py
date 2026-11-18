"""
common.py -- shared definitions for Steps 4-6 (extraction, annotation, evaluation).

Everything that more than one of those steps must agree on lives here:
folder locations, the list of entity types, how text is normalized before it
is compared, how a diarized transcript is loaded and fingerprinted, and how
speakers are mapped to the roles "student" and "patient".

Keeping these in ONE place matters: if the annotation tool and the evaluator
normalized text differently, your precision/recall numbers would be wrong
and nothing would crash to tell you.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from ingestion import STORAGE

# ---------------------------------------------------------------------------
# Folders (same convention as the earlier steps: everything under data/)
# ---------------------------------------------------------------------------
DIARIZED_DIR = STORAGE / "diarized"                  # input  (Step 3 output)
ENTITIES_DIR = STORAGE / "entities"                  # AI extraction output
GOLD_DIR = STORAGE / "gold"                          # human annotations (+ split.json)
WORKBOOK_DIR = GOLD_DIR / "workbooks"                # the Excel files you annotate in
EVAL_DIR = STORAGE / "evaluations"                   # metrics + error lists
CACHE_DIR = STORAGE / "cache"                        # RxNorm lookups
RUBRIC_PATH = STORAGE / "rubric" / "rubric.json"     # <- change if yours lives elsewhere
GLOSSARY_PATH = STORAGE / "glossary" / "medications.json"  # optional, curated by you

SCHEMA_VERSION = "1.0"

# ---------------------------------------------------------------------------
# The label sets. These are the "ontology" of the project: change them here
# and extraction, annotation and evaluation all follow.
# ---------------------------------------------------------------------------
ENTITY_TYPES = (
    "MEDICATION",    # drug mention: brand, generic, class or informal name
    "DOSE",          # amount / strength: "20 mg", "two tablets"
    "DOSE_FORM",     # physical form: "tablet", "capsule", "inhaler"
    "FREQUENCY",     # how often: "once a day", "as needed"
    "ROUTE",         # how it enters the body: "by mouth", "in each nostril"
    "DURATION",      # how long therapy lasts: "for 7 days"
    "INDICATION",    # the condition THIS medication is prescribed for
    "CONDITION",     # any other medical condition (history, screening)
    "SIDE_EFFECT",   # adverse effect warned about / reported
    "ALLERGY",       # substance the patient is allergic to
)
MED_ROLES = ("target", "current", "past", "other")  # only used on MEDICATION
GROUNDED_TYPES = ("MEDICATION", "ALLERGY")          # types we try to map to RxNorm

# C28 ("all information was correct") is a judgement about correctness, not a
# behaviour you can point to in the transcript, so it belongs to the grading
# stage, not to extraction/annotation.
EXCLUDED_CRITERIA = {"C28"}


# ---------------------------------------------------------------------------
# Small file helpers (always UTF-8: Windows defaults to cp1252 otherwise)
# ---------------------------------------------------------------------------
def read_json(path: Path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def fmt_ts(seconds: float) -> str:
    """73.4 -> '01:13' (same style as transcription.mmss)."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# Text normalization -- the single definition of "same text"
# ---------------------------------------------------------------------------
_PUNCT = re.compile(r"[^\w\s]")


def normalize_text(text: str) -> str:
    """Lower-case, drop punctuation, collapse whitespace.
    "True Lance." and "true  lance" become the same string."""
    text = str(text).lower().replace("\u2019", "'")
    text = _PUNCT.sub(" ", text)
    return " ".join(text.split())


def text_in_turn(text: str, turn_text: str) -> bool:
    """True if `text` occurs in `turn_text` as whole words, ignoring case/punctuation."""
    needle = normalize_text(text)
    if not needle:
        return False
    return f" {needle} " in f" {normalize_text(turn_text)} "


# ---------------------------------------------------------------------------
# Loading the diarized transcript
# ---------------------------------------------------------------------------
def load_diarized(anon_id: str, diarized_dir: Path | None = None) -> dict:
    """Load data/diarized/<id>.json and check it has the shape Step 3 writes."""
    path = Path(diarized_dir or DIARIZED_DIR) / f"{anon_id}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing diarized transcript: {path}. Run diarization.py {anon_id} first."
        )
    data = read_json(path)
    turns = data.get("turns")
    if not turns:
        raise ValueError(f"{path} has no turns.")
    for i, turn in enumerate(turns):
        for key in ("speaker", "start", "end", "text"):
            if key not in turn:
                raise ValueError(f"{path}: turn {i} is missing '{key}'.")
    return data


def transcript_sha256(turns: list[dict]) -> str:
    """Fingerprint of the turn list. Turn numbers are positions in that list, so
    if diarization is re-run and the list changes, the fingerprint changes and
    old annotations are detected as stale instead of silently pointing at the
    wrong sentences."""
    payload = json.dumps(
        [[t["speaker"], t["start"], t["end"], t["text"]] for t in turns],
        ensure_ascii=False, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Rubric
# ---------------------------------------------------------------------------
def load_rubric(path: Path | None = None) -> dict:
    path = Path(path or RUBRIC_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"Rubric not found: {path}. Copy rubric.json there "
            "(or change RUBRIC_PATH in common.py)."
        )
    rubric = read_json(path)
    ids = [c["criterion_id"] for c in rubric.get("criteria", [])]
    if not ids:
        raise ValueError(f"{path} contains no criteria.")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path} has duplicate criterion_id values.")
    return rubric


def extractable_criteria(rubric: dict) -> list[dict]:
    return [c for c in rubric["criteria"] if c["criterion_id"] not in EXCLUDED_CRITERIA]


# ---------------------------------------------------------------------------
# Who is the student? (diarization only says SPEAKER_00 / SPEAKER_01)
# ---------------------------------------------------------------------------
_INTRO = re.compile(
    r"\b(student pharmacist|pharmacy student|pharmacy intern|intern pharmacist|your pharmacist)\b",
    re.IGNORECASE,
)


def assign_roles(turns: list[dict], override: str | None = None) -> tuple[dict, str, bool]:
    """
    Map each speaker label to 'student' or 'patient'.

    Returns (roles, source, confident).
      1. override given on the command line      -> source 'cli'
      2. exactly one speaker says "student pharmacist"/"intern"/... -> 'self-introduction'
      3. otherwise the speaker who talks most    -> 'word-count' (confident=False)
    Anything other than 2 speakers needs an explicit override: guessing there
    would silently mislabel evidence.
    """
    speakers = sorted({t["speaker"] for t in turns})

    if override:
        if override not in speakers:
            raise ValueError(f"--student {override} is not one of the speakers {speakers}.")
        return {s: ("student" if s == override else "patient") for s in speakers}, "cli", True

    if len(speakers) != 2:
        raise ValueError(
            f"Expected exactly 2 speakers, found {speakers}. Re-run diarization with "
            "--num-speakers 2, or pass --student SPEAKER_XX."
        )

    intro = Counter(t["speaker"] for t in turns if _INTRO.search(t["text"]))
    if len(intro) == 1:
        student, source, confident = next(iter(intro)), "self-introduction", True
    else:
        words = Counter()
        for t in turns:
            words[t["speaker"]] += len(t["text"].split())
        student, source, confident = words.most_common(1)[0][0], "word-count", False

    return {s: ("student" if s == student else "patient") for s in speakers}, source, confident