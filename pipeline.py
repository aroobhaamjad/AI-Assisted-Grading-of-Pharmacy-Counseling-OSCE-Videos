"""
pipeline.py -- run the whole pipeline (or the remaining part of it) for one recording.

    python pipeline.py --ingest path/to/video.mp4         # register, then run every stage
    python pipeline.py OSCE_0001                          # run every stage whose output is missing
    python pipeline.py OSCE_0001 --from diarize           # re-run diarization and everything after it
    python pipeline.py OSCE_0001 --whisper-model small --num-speakers 2

Stages and the file each one writes (a stage is skipped when its file already exists,
unless --from forces it and every later stage to run again):

    transcribe  data/transcripts/<id>.json       transcription.py   (also data/audio/<id>.wav)
    diarize     data/diarized/<id>.json          diarization.py
    extract     data/entities/<id>.json          extraction.py      (needs Ollama running)
    match       data/semantic_matches/<id>.json  semantic_matching.py
    grade       data/results/<id>.json           grading.py         (needs Ollama running)

The API (api.py) calls run_pipeline() in a background thread.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import common
from ingestion import STORAGE, get_recording, ingest

STAGES = ("transcribe", "diarize", "extract", "match", "grade")


@dataclass
class Options:
    whisper_model: str = "small"
    num_speakers: int | None = 2          # an OSCE is one student + one patient
    student: str | None = None            # e.g. "SPEAKER_01" if role detection is wrong
    llm_model: str | None = None          # Ollama model tag; None = the default in extraction.py
    extra: dict = field(default_factory=dict)
    whisper_vocab: str | None = None      # "prompt" or "hotwords" (see transcription.py)


def output_path(stage: str, anon_id: str) -> Path:
    return {
        "transcribe": STORAGE / "transcripts" / f"{anon_id}.json",
        "diarize": common.DIARIZED_DIR / f"{anon_id}.json",
        "extract": common.ENTITIES_DIR / f"{anon_id}.json",
        "match": STORAGE / "semantic_matches" / f"{anon_id}.json",
        "grade": STORAGE / "results" / f"{anon_id}.json",
    }[stage]


def stage_state(anon_id: str) -> dict[str, bool]:
    """Which stage outputs exist for this recording."""
    return {s: output_path(s, anon_id).exists() for s in STAGES}


def _run_stage(stage: str, anon_id: str, opt: Options) -> None:
    # Imports are inside so that, e.g., the API starts even if whisperx is slow to import.
    if stage == "transcribe":
        from transcription import transcribe
        transcribe(anon_id, opt.whisper_model, opt.whisper_vocab)
    elif stage == "diarize":
        from diarization import diarize
        diarize(anon_id, device="cpu", num_speakers=opt.num_speakers)
    elif stage == "extract":
        from extraction import DEFAULT_MODEL, extract
        extract(anon_id, model=opt.llm_model or DEFAULT_MODEL, student=opt.student)
    elif stage == "match":
        from semantic_matching import run_matching
        run_matching(anon_id, student=opt.student)
    elif stage == "grade":
        from grading import DEFAULT_MODEL, grade
        grade(anon_id, model=opt.llm_model or DEFAULT_MODEL)


def run_pipeline(anon_id: str, from_stage: str | None = None, opt: Options | None = None,
                 on_stage: Callable[[str], None] | None = None) -> list[str]:
    """Run the missing stages (or `from_stage` and everything after it). Returns stages run.
    Stops at the first failure (the failing stage records the error in the database)."""
    opt = opt or Options()
    get_recording(anon_id)                                   # raises if unknown
    if from_stage is not None and from_stage not in STAGES:
        raise ValueError(f"from_stage must be one of {STAGES}")
    start = STAGES.index(from_stage) if from_stage else None
    ran = []
    for i, stage in enumerate(STAGES):
        forced = start is not None and i >= start
        if not forced and output_path(stage, anon_id).exists():
            continue
        if on_stage:
            on_stage(stage)
        _run_stage(stage, anon_id, opt)
        ran.append(stage)
        if start is None:
            start = i               # once something re-runs, everything after it must too
    return ran


def main() -> None:
    p = argparse.ArgumentParser(description="Run the OSCE pipeline for one recording.")
    p.add_argument("anon_id", nargs="?")
    p.add_argument("--ingest", help="path to a new recording to register first")
    p.add_argument("--from", dest="from_stage", choices=STAGES)
    p.add_argument("--whisper-model", default="small")
    p.add_argument("--whisper-vocab", choices=["prompt", "hotwords"], default=None)
    p.add_argument("--num-speakers", type=int, default=2)
    p.add_argument("--student", default=None)
    p.add_argument("--llm-model", default=None)
    args = p.parse_args()
    if bool(args.ingest) == bool(args.anon_id):
        p.error("give a recording id, or --ingest <file>")
    anon_id = ingest(args.ingest)["anon_id"] if args.ingest else args.anon_id
    opt = Options(args.whisper_model, args.num_speakers, args.student, args.llm_model,
                  whisper_vocab=args.whisper_vocab)
    ran = run_pipeline(anon_id, args.from_stage, opt, on_stage=lambda s: print(f"--- {anon_id}: {s}"))
    print(f"{anon_id}: done ({', '.join(ran) if ran else 'nothing to do, all outputs exist'})")


if __name__ == "__main__":
    main()
