"""
transcription.py  --  Step 2: audio -> WAV -> WhisperX -> transcript with timestamps.

Usage:
    python transcription.py OSCE_0001
    python transcription.py OSCE_0001 --model small
"""
import argparse
import json
import subprocess
from pathlib import Path

from ingestion import (RAW_DIR, STORAGE, TRANSCRIBED, TRANSCRIBING, FAILED, get_recording, update_status)

AUDIO_DIR = STORAGE / "audio"
TRANSCRIPT_DIR = STORAGE / "transcripts"


def find_raw_file(anon_id: str) -> Path:
    matches = list(RAW_DIR.glob(f"{anon_id}.*"))
    if not matches:
        raise FileNotFoundError(f"No raw file for {anon_id}")
    return matches[0]


# Convert to the format speech models expect: 16 kHz, mono, 16-bit WAV to normalize the input for Whisper-family models.
def extract_audio(src: Path, anon_id: str) -> Path:
    """
    Whisper-family models were trained on 16,000 samples/second mono audio.
    -vn          drop the video stream
    -ac 1        mix down to 1 channel (mono)
    -ar 16000    resample to 16 kHz
    -c:a pcm_s16le   uncompressed 16-bit WAV (no lossy compression artifacts)
    """
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    out = AUDIO_DIR / f"{anon_id}.wav"
    cmd = ["ffmpeg", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


# Transcribe + align with WhisperX
def pick_device() -> tuple[str, str]:
    """GPU is much faster. float16 needs a GPU; int8 is the efficient CPU choice."""
    import torch
    if torch.cuda.is_available():
        return "cuda", "float16"
    return "cpu", "int8"


def mmss(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def run_whisperx(wav: Path, model_size: str) -> dict:
    import whisperx  # imported here so ingestion.py works without it installed

    device, compute_type = pick_device()

    # Stage A - transcription. Gives text + rough segment boundaries.
    model = whisperx.load_model(model_size, device, compute_type=compute_type)
    audio = whisperx.load_audio(str(wav))
    result = model.transcribe(audio, batch_size=16 if device == "cuda" else 4)
    language = result["language"]

    # Stage B - forced alignment (wav2vec2 phoneme model).
    # Re-times every word against the actual audio -> much tighter timestamps than plain Whisper. This is WhisperX's main selling point.
    align_model, metadata = whisperx.load_align_model(language_code=language, device=device)
    aligned = whisperx.align(result["segments"], align_model, metadata, audio, device, return_char_alignments=False)
    aligned["language"] = language
    return aligned



def to_output(anon_id: str, aligned: dict, model_size: str) -> dict:
    segments = []

    for seg in aligned["segments"]:
        # Preserve the word-level alignment produced by WhisperX.
        words = []

        for word in seg.get("words", []):
            word_data = {
                "word": word.get("word", word.get("text", "")).strip()
            }

            # Some words may not have valid alignment timestamps.
            if word.get("start") is not None:
                word_data["start"] = round(word["start"], 2)

            if word.get("end") is not None:
                word_data["end"] = round(word["end"], 2)

            words.append(word_data)

        segment_data = {
            "start": round(seg["start"], 2),
            "end": round(seg["end"], 2),
            "start_ts": mmss(seg["start"]),
            "end_ts": mmss(seg["end"]),
            "text": seg["text"].strip(),
            "words": words,
        }

        segments.append(segment_data)

    return {
        "id": anon_id,
        "language": aligned["language"],
        "model": model_size,
        "segments": segments,
    }



def transcribe(anon_id: str, model_size: str = "small") -> Path:
    get_recording(anon_id)  # raises if the ID doesn't exist
    update_status(anon_id, TRANSCRIBING)
    try:
        wav = extract_audio(find_raw_file(anon_id), anon_id)
        aligned = run_whisperx(wav, model_size)
        output = to_output(anon_id, aligned, model_size)
        TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = TRANSCRIPT_DIR / f"{anon_id}.json"
        out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
        update_status(anon_id, TRANSCRIBED)
        print(f"{anon_id}: {len(output['segments'])} segments -> {out_path}")
        return out_path
    except Exception as e:
        update_status(anon_id, FAILED, error=str(e)[:500])
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("anon_id")
    p.add_argument("--model", default="small", help="tiny/base/small/medium/large-v3 (bigger = more accurate, slower)")
    args = p.parse_args()
    transcribe(args.anon_id, args.model)