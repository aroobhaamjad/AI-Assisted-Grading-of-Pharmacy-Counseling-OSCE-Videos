import json
import sys
import types

from conftest import DATA

import transcription


def _fake_whisperx(calls):
    m = types.ModuleType("whisperx")

    class Model:
        def transcribe(self, audio, batch_size):
            return {"language": "en", "segments": [{"start": 0.0, "end": 1.0, "text": "Trulance"}]}

    def load_model(size, device, **kw):
        calls.append({"size": size, **kw})
        return Model()

    m.load_model = load_model
    m.load_audio = lambda path: [0.0]
    m.load_align_model = lambda language_code, device: (None, None)
    m.align = lambda segs, a, b, audio, device, return_char_alignments=False: {"segments": segs}
    return m


def test_vocabulary_file_and_glossary_fallback(tmp_path, monkeypatch):
    vf = tmp_path / "asr_vocabulary.txt"
    vf.write_text("# drugs in this OSCE block\nTrulance\nplecanatide\nViberzi  # brand\ntrulance\n", encoding="utf-8")
    assert transcription.load_vocabulary(vf) == ["Trulance", "plecanatide", "Viberzi"]
    gl = tmp_path / "medications.json"
    gl.write_text(json.dumps({"aliases": {"true lance": "trulance", "synoprol": "lisinopril", "trulence": "trulance"}}))
    monkeypatch.setattr(transcription, "GLOSSARY_PATH", gl)
    assert transcription.load_vocabulary(tmp_path / "missing.txt") == ["trulance", "lisinopril"]


def test_run_whisperx_passes_vocabulary_and_threads(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "whisperx", _fake_whisperx(calls))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(transcription, "load_vocabulary", lambda path=None, anon_id=None: ["Trulance", "Viberzi"])

    out = transcription.run_whisperx(DATA / "x.wav", "medium", "prompt", threads=8)
    assert calls[-1]["size"] == "medium" and calls[-1]["threads"] == 8
    assert "Trulance, Viberzi" in calls[-1]["asr_options"]["initial_prompt"]
    assert out["vocabulary"] == {"mode": "prompt", "terms": ["Trulance", "Viberzi"]}

    transcription.run_whisperx(DATA / "x.wav", "medium", "hotwords")
    assert calls[-1]["asr_options"] == {"hotwords": "Trulance, Viberzi"}

    transcription.run_whisperx(DATA / "x.wav", "small")            # no vocabulary: unchanged behaviour
    assert "asr_options" not in calls[-1] and calls[-1]["threads"] == 4
