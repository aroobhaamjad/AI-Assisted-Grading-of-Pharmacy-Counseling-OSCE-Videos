
"""
evaluate_diarization.py -- Step 3 evaluation: Diarization Error Rate (DER) against a gold file.

    python evaluate_diarization.py --predicted data/diarized/OSCE_0001.json --gold data/gold/diarized/OSCE_0001.json
    python evaluate_diarization.py ... --save      # also write data/evaluations/diarization_<id>.json
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate


def load_diarized_json(file_path: Path) -> Annotation:
    """Convert a diarized JSON file into a pyannote Annotation."""

    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    # Support either "turns" or "segments" as the list of speech units.
    turns = data.get("turns", data.get("segments"))

    if not isinstance(turns, list):
        raise ValueError(
            f"No 'turns' or 'segments' list found in {file_path}"
        )

    annotation = Annotation(uri=data.get("id", file_path.stem))

    for index, turn in enumerate(turns):
        start = turn.get("start")
        end = turn.get("end")
        speaker = turn.get("speaker", turn.get("speaker_id"))

        if start is None or end is None or speaker is None:
            raise ValueError(
                f"Missing start, end, or speaker in "
                f"{file_path}, item {index}"
            )

        start = float(start)
        end = float(end)

        if start < 0 or end <= start:
            raise ValueError(
                f"Invalid time interval in {file_path}, item {index}"
            )

        # Unique track IDs preserve overlapping speech turns.
        annotation[Segment(start, end), str(index)] = str(speaker)

    return annotation


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate speaker diarization using DER."
    )
    parser.add_argument(
        "--predicted",
        required=True,
        help="Path to the AI-generated diarized JSON"
    )
    parser.add_argument(
        "--gold",
        required=True,
        help="Path to the gold-standard diarized JSON"
    )
    parser.add_argument(
        "--collar",
        type=float,
        default=0.25,
        help="Boundary tolerance in seconds (default: 0.25)"
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Also save the result to data/evaluations/diarization_<id>.json"
    )
    args = parser.parse_args()

    predicted_path = Path(args.predicted)
    gold_path = Path(args.gold)

    if not predicted_path.is_file():
        raise FileNotFoundError(
            f"Predicted transcript not found: {predicted_path}"
        )

    if not gold_path.is_file():
        raise FileNotFoundError(
            f"Gold transcript not found: {gold_path}"
        )

    predicted = load_diarized_json(predicted_path)
    reference = load_diarized_json(gold_path)

    if len(reference.labels()) == 0:
        raise ValueError("Gold transcript contains no speaker labels.")

    metric = DiarizationErrorRate(
        collar=args.collar,
        skip_overlap=False
    )

    der = metric(reference, predicted)

    print("\n===== Diarization Evaluation =====")
    print(f"Gold transcript:      {gold_path}")
    print(f"Predicted transcript: {predicted_path}")
    print(f"Boundary collar:      {args.collar:.2f} seconds")
    print(f"DER:                  {der:.4f}")
    print(f"DER percentage:       {der * 100:.2f}%")
    print("==================================\n")

    if args.save:
        from common import EVAL_DIR, write_json
        out = EVAL_DIR / f"diarization_{predicted.uri}.json"
        write_json(out, {
            "id": predicted.uri,
            "der": round(float(der), 4),
            "collar": args.collar,
            "predicted_file": str(predicted_path),
            "gold_file": str(gold_path),
            "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()
