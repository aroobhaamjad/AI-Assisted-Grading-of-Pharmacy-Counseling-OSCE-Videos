
"""
diarization.py -- Step 3: Assign speakers to an OSCE transcript using WhisperX diarization.

Pipeline: audio + transcripts -> WhisperX Diarization Pipeline -> Assign speakers -> Group conversation 

Usage:
    python diarization.py OSCE_0001
    python diarization.py OSCE_0001 --num-speakers 2
    python diarization.py OSCE_0001 --min-speakers 2 --max-speakers 3
"""

import argparse
import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

from ingestion import (
    STORAGE,
    DIARIZING,
    DIARIZED,
    FAILED,
    get_recording,
    update_status,
)

# Configuration
AUDIO_DIR = STORAGE / "audio"
TRANSCRIPT_DIR = STORAGE / "transcripts"
DIARIZED_DIR = STORAGE / "diarized"

MAX_PAUSE_SEC = 2.0

def run_diarization(
    audio_path: Path,
    device: str = "cpu",
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
) -> list[dict]:
    """
    Detect speaker time intervals in an audio file.

    """
    load_dotenv()  # Load environment variables from .env file if present
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN is missing. Set your Hugging Face token "
            "as an environment variable before running diarization."
        )

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}. "
            "Run transcription.py first."
        )

    import whisperx
    from whisperx.diarize import DiarizationPipeline

    audio = whisperx.load_audio(str(audio_path))

    diarize_model = DiarizationPipeline(
        token=token,
        device=device,
    )

    options = {}
    if num_speakers is not None:
        options["num_speakers"] = num_speakers
    else:
        if min_speakers is not None:
            options["min_speakers"] = min_speakers
        if max_speakers is not None:
            options["max_speakers"] = max_speakers

    result = diarize_model(audio, **options)

    # WhisperX commonly returns a DataFrame with:
    # start, end, speaker
    # Convert it to ordinary Python dictionaries.
    if hasattr(result, "to_dict"):
        rows = result.to_dict(orient="records")
    else:
        raise TypeError(
            "Unexpected diarization output. Check your installed "
            "WhisperX version and its returned data structure."
        )

    turns = []
    for row in rows:
        if (
            row.get("start") is None
            or row.get("end") is None
            or row.get("speaker") is None
        ):
            continue

        turns.append({
            "start": float(row["start"]),
            "end": float(row["end"]),
            "speaker": str(row["speaker"]),
        })

    if not turns:
        raise RuntimeError(
            "The diarization model did not return any speaker intervals."
        )

    return turns

def flatten_words(segments: list[dict]) -> list[dict]:
    """
    All words in order. Segments from older runs have no word list -> use the whole segment.
    """

    words = []

    for segment in segments:
        segment_words = segment.get("words")

        if segment_words:
            for word in segment_words:
                start = word.get("start")
                end = word.get("end")
                text = word.get("word", "")

                if start is None or end is None or not text.strip():
                    continue

                words.append({
                    "word": text,
                    "start": float(start),
                    "end": float(end),
                })
        else:
            text = segment.get("text", "").strip()
            start = segment.get("start")
            end = segment.get("end")

            if text and start is not None and end is not None:
                words.append({
                    "word": text,
                    "start": float(start),
                    "end": float(end),
                })

    return sorted(words, key=lambda item: item["start"])

def speaker_for_span(
    start: float,
    end: float,
    speaker_intervals: list[dict],
) -> str | None:
    """Return the speaker with the greatest time overlap."""

    best_speaker = None
    best_overlap = 0.0

    for interval in speaker_intervals:
        overlap = max(
            0.0,
            min(end, interval["end"])
            - max(start, interval["start"]),
        )

        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = interval["speaker"]

    # Do not force a speaker label when no interval overlaps.
    # This avoids assigning speech during silence to a nearby voice.
    return best_speaker


def assign_speakers(
    words: list[dict],
    speaker_intervals: list[dict],
) -> list[dict]:
    """Add a speaker field to each timed transcript unit."""

    assigned = []

    for word in words:
        item = word.copy()
        item["speaker"] = speaker_for_span(
            item["start"],
            item["end"],
            speaker_intervals,
        )
        assigned.append(item)

    return assigned


# ---------------------------------------------------------
# 5. Group consecutive words into conversation turns
# ---------------------------------------------------------

def group_into_turns(
    words: list[dict],
    max_pause: float = MAX_PAUSE_SEC,
) -> list[dict]:
    """
    Combine consecutive units when they have the same speaker
    and the gap between them does not exceed max_pause.
    """

    grouped = []
    current = None

    for word in words:
        speaker = word["speaker"]

        # Words with no overlapping diarization interval should
        # not be silently attributed to another speaker.
        if speaker is None:
            if current is not None:
                grouped.append(current)
                current = None
            continue

        if current is None:
            current = {
                "speaker": speaker,
                "start": word["start"],
                "end": word["end"],
                "text": word["word"].strip(),
            }
            continue

        gap = word["start"] - current["end"]

        if (
            speaker == current["speaker"]
            and 0 <= gap <= max_pause
        ):
            current["end"] = max(current["end"], word["end"])
            current["text"] += " " + word["word"].strip()
        else:
            grouped.append(current)
            current = {
                "speaker": speaker,
                "start": word["start"],
                "end": word["end"],
                "text": word["word"].strip(),
            }

    if current is not None:
        grouped.append(current)

    return grouped


# ---------------------------------------------------------
# 6. Prepare the final JSON structure
# ---------------------------------------------------------

def to_output(anon_id: str, turns: list[dict]) -> dict:
    speakers = sorted({
        turn["speaker"]
        for turn in turns
        if turn.get("speaker") is not None
    })

    return {
        "id": anon_id,
        "speakers": speakers,
        "turns": [
            {
                "speaker": turn["speaker"],
                "start": round(turn["start"], 2),
                "end": round(turn["end"], 2),
                "text": turn["text"],
            }
            for turn in turns
        ],
    }


# ---------------------------------------------------------
# 7. Run the complete diarization stage
# ---------------------------------------------------------

def diarize(
    anon_id: str,
    device: str = "cpu",
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
) -> Path:
    """Diarize one registered OSCE recording."""

    record = get_recording(anon_id)
    if not record:
        raise ValueError(
            f"{anon_id} is not registered in the ingestion database."
        )

    audio_path = AUDIO_DIR / f"{anon_id}.wav"
    transcript_path = TRANSCRIPT_DIR / f"{anon_id}.json"
    output_path = DIARIZED_DIR / f"{anon_id}.json"

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Missing audio: {audio_path}. Run transcription.py first."
        )

    if not transcript_path.exists():
        raise FileNotFoundError(
            f"Missing transcript: {transcript_path}. "
            "Run transcription.py first."
        )

    update_status(anon_id, DIARIZING)

    try:
        with transcript_path.open("r", encoding="utf-8") as file:
            transcript = json.load(file)

        segments = transcript.get("segments", [])
        if not segments:
            raise ValueError(
                f"No transcript segments found in {transcript_path}."
            )

        words = flatten_words(segments)
        if not words:
            raise ValueError(
                "No usable timed transcript words or segments were found."
            )

        # Step 1: detect speaker intervals from the audio.
        speaker_intervals = run_diarization(
            audio_path=audio_path,
            device=device,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )

        # Step 2: attach speaker labels to transcript units.
        assigned_words = assign_speakers(
            words,
            speaker_intervals,
        )

        # Step 3: combine words into readable conversation turns.
        turns = group_into_turns(assigned_words)

        if not turns:
            raise RuntimeError(
                "No conversation turns could be created from the "
                "transcript and speaker intervals."
            )

        output = to_output(anon_id, turns)

        DIARIZED_DIR.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(output, file, indent=2, ensure_ascii=False)

        update_status(anon_id, DIARIZED)

        print(
            f"{anon_id}: {len(turns)} turns, "
            f"speakers {output['speakers']} -> {output_path}"
        )

        return output_path

    except Exception as exc:
        try:
            update_status(anon_id, FAILED, error=str(exc)[:500])
        except Exception as status_error:
            print(
                f"Warning: could not update failure status: "
                f"{status_error}",
                file=sys.stderr,
            )
        raise


# ---------------------------------------------------------
# 8. Command-line interface
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Diarize a registered OSCE recording."
    )

    parser.add_argument(
        "anon_id",
        help="Recording ID, e.g. OSCE_0001",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Processing device (default: cpu)",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Exact number of speakers, if known",
    )
    parser.add_argument(
        "--min-speakers",
        type=int,
        default=None,
        help="Minimum expected number of speakers",
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="Maximum expected number of speakers",
    )

    args = parser.parse_args()

    if args.num_speakers is not None and (
        args.min_speakers is not None
        or args.max_speakers is not None
    ):
        parser.error(
            "Use --num-speakers OR --min-speakers/--max-speakers, "
            "not both."
        )

    if (
        args.min_speakers is not None
        and args.max_speakers is not None
        and args.min_speakers > args.max_speakers
    ):
        parser.error("--min-speakers cannot exceed --max-speakers.")

    diarize(
        anon_id=args.anon_id,
        device=args.device,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
    )


if __name__ == "__main__":
    main()
