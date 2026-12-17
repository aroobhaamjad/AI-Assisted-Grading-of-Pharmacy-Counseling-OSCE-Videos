"""Test setup: a throw-away data folder with a SYNTHETIC transcript (invented text, not a
real recording), the real rubric, and fake stand-ins for the embedding model and the LLM.
Run from the project root:   python -m pytest tests -q
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(tempfile.mkdtemp(prefix="osce_test_"))
os.environ["OSCE_DATA_DIR"] = str(DATA)          # must be set before the project modules import
sys.path.insert(0, str(ROOT))

(DATA / "rubric").mkdir(parents=True)
shutil.copy(ROOT / "rubric.json" if (ROOT / "rubric.json").exists() else ROOT / "data/rubric/rubric.json",
            DATA / "rubric" / "rubric.json")
_pc = ROOT / "partial_credit.json" if (ROOT / "partial_credit.json").exists() else ROOT / "data/rubric/partial_credit.json"
shutil.copy(_pc, DATA / "rubric" / "partial_credit.json")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from common import write_json  # noqa: E402
import grading  # noqa: E402

# The grader's own tests check the grader alone; the combined decision is tested explicitly.
grading.COMBINE_WITH_EXTRACTION = False

SYNTHETIC_TURNS = [
    ("SPEAKER_00", 0.0, 4.0, "Hi, my name is Alex and I am the student pharmacist today."),
    ("SPEAKER_01", 4.5, 6.0, "Hello."),
    ("SPEAKER_00", 6.5, 10.0, "Can you confirm your name and date of birth for me?"),
    ("SPEAKER_01", 10.5, 13.0, "Sam Doe, January first."),
    ("SPEAKER_00", 13.5, 17.0, "Do you have any allergies to medications or foods?"),
    ("SPEAKER_01", 17.5, 19.0, "No allergies."),
    ("SPEAKER_00", 19.5, 26.0, "This medication is called Examplin, the generic name is exampletine."),
    ("SPEAKER_00", 26.5, 31.0, "Take one tablet by mouth once a day."),
    ("SPEAKER_01", 31.5, 33.0, "Okay, got it."),
    ("SPEAKER_00", 33.5, 38.0, "What questions do you have for me today?"),
]


def make_diarized(anon_id="OSCE_0001"):
    turns = [{"speaker": s, "start": a, "end": b, "text": t} for s, a, b, t in SYNTHETIC_TURNS]
    write_json(DATA / "diarized" / f"{anon_id}.json",
               {"id": anon_id, "speakers": ["SPEAKER_00", "SPEAKER_01"], "turns": turns})
    return turns


class FakeEncoder:
    """Bag-of-words hashing 'embedding': similar wording -> similar vectors. Test use only."""
    name = "fake-bow"

    def encode(self, texts):
        from common import normalize_text
        out = np.zeros((len(texts), 512))
        for i, t in enumerate(texts):
            for w in normalize_text(t).split():
                out[i, hash(w) % 512] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1
        return out / n


@pytest.fixture
def data_dir():
    return DATA
