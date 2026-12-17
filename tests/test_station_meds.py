import pytest
from fastapi.testclient import TestClient

from conftest import DATA, make_diarized

import grading
import grounding
import ingestion
import station_meds
import transcription
from common import write_json


class FakeRxNorm:
    """Stands in for RxNav (no network in tests). Viberzi (brand) <-> eluxadoline (ingredient)."""
    network_calls = 0

    def find_exact(self, term):
        return {"viberzi": ["1"], "eluxadoline": ["2"]}.get(term.lower(), [])

    def approximate(self, term, max_entries=5):
        return []

    def properties(self, rxcui):
        return {"1": {"name": "Viberzi", "tty": "BN"}, "2": {"name": "eluxadoline", "tty": "IN"}}.get(rxcui)

    def ingredients(self, rxcui, tty):
        return [{"rxcui": "2", "name": "eluxadoline"}]

    def related(self, rxcui, tty):
        return [{"rxcui": "1", "name": "Viberzi"}] if (rxcui, tty) == ("2", "BN") else []


class DownRxNorm(FakeRxNorm):
    def find_exact(self, term):
        raise grounding.RxNormUnavailable("offline")


def _register(rid="OSCE_0001"):
    with ingestion.get_db() as conn:
        conn.execute("INSERT OR IGNORE INTO recordings (anon_id, sha256, format, duration_sec, has_video, size_bytes,"
                     " status, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
                     (rid, "sha-st-" + rid, "wav", 38, 0, 1, "validated", "t", "t"))


def test_brand_gives_generic_and_generic_gives_brand():
    _register()
    rec = station_meds.set_station_medications("OSCE_0001", "Viberzi; eluxadoline, Xyzzy", client=FakeRxNorm())
    by = {m["entered"]: m for m in rec["medications"]}
    assert rec["entered"] == ["Viberzi", "eluxadoline", "Xyzzy"] and rec["looked_up"]
    assert by["Viberzi"]["brand"] == ["Viberzi"] and by["Viberzi"]["generic"] == ["eluxadoline"]
    assert by["eluxadoline"]["brand"] == ["Viberzi"] and by["eluxadoline"]["generic"] == ["eluxadoline"]
    assert by["Xyzzy"]["rxcui"] is None and by["Xyzzy"]["brand"] == []          # unknown name kept, marked
    assert station_meds.station_terms("OSCE_0001") == ["Viberzi", "eluxadoline", "Xyzzy"]
    line = station_meds.describe("OSCE_0001")
    assert "Viberzi (brand name Viberzi; generic name eluxadoline)" in line


def test_rxnorm_down_still_stores_entered_names():
    _register()
    rec = station_meds.set_station_medications("OSCE_0001", "Viberzi", client=DownRxNorm())
    assert not rec["looked_up"] and "could not be reached" in rec["note"]
    assert station_meds.station_terms("OSCE_0001") == ["Viberzi"]


def test_unknown_recording_is_refused():
    with pytest.raises(KeyError):
        station_meds.set_station_medications("OSCE_9999", "Viberzi", client=FakeRxNorm())


def test_station_names_come_first_in_speech_vocabulary(tmp_path):
    _register()
    station_meds.set_station_medications("OSCE_0001", "Viberzi", client=FakeRxNorm())
    vf = tmp_path / "v.txt"
    vf.write_text("Trulance\nviberzi\n", encoding="utf-8")
    assert transcription.load_vocabulary(vf, anon_id="OSCE_0001") == ["Viberzi", "eluxadoline", "Trulance"]
    assert transcription.load_vocabulary(vf) == ["Trulance", "viberzi"]


def test_grader_is_told_the_station_medication():
    _register()
    station_meds.set_station_medications("OSCE_0001", "Viberzi", client=FakeRxNorm())
    ctx = grading.medication_context(None, "OSCE_0001")
    assert "generic name eluxadoline" in ctx
    msgs = grading.build_messages({"criterion_id": "C11", "name": "n", "description": "d", "max_score": 2},
                                  ["brand name", "generic name"], "*[0] STUDENT (00:00): x", ctx)
    assert "eluxadoline" in msgs[1]["content"] and "misspelled" in grading.GRADER_SYSTEM


def test_api_upload_with_medication_and_edit(monkeypatch, tmp_path):
    import subprocess
    import api
    monkeypatch.setattr(grounding, "RxNormClient", lambda *a, **k: FakeRxNorm())
    client = TestClient(api.app)
    media = tmp_path / "station.wav"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=523:duration=1.5", str(media)],
                   check=True, capture_output=True)
    with media.open("rb") as f:
        r = client.post("/api/videos", files={"file": ("x.wav", f, "audio/wav")}, data={"medications": "Viberzi"})
    assert r.status_code == 201, r.text
    rec = r.json()
    assert rec["station"]["medications"][0]["generic"] == ["eluxadoline"]
    r = client.put(f"/api/videos/{rec['anon_id']}/medications", json={"medications": "eluxadoline"})
    assert r.status_code == 200 and r.json()["entered"] == ["eluxadoline"]
    assert client.put("/api/videos/OSCE_9999/medications", json={"medications": "x"}).status_code == 404
