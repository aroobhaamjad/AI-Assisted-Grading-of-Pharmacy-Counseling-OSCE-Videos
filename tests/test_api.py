import subprocess
import time

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook

from conftest import DATA, FakeEncoder, make_diarized
from test_matching_grading import fake_llm

import api
import grading
import ingestion
import semantic_matching
from common import read_json


def _register(anon_sha="abc"):
    """Insert a recording row directly (ingest() needs ffprobe and a real media file)."""
    with ingestion.get_db() as conn:
        conn.execute("DELETE FROM recordings")
        conn.execute("INSERT INTO recordings (anon_id, sha256, format, duration_sec, has_video, size_bytes,"
                     " status, created_at, updated_at) VALUES ('OSCE_0001',?,'mp4',38,1,1,'validated','t','t')",
                     (anon_sha,))


@pytest.fixture(scope="module")
def client():
    _register()
    make_diarized()
    semantic_matching.run_matching("OSCE_0001", encoder=FakeEncoder(), min_similarity=0.1)
    answers = {"C05": {"justification": "x", "supporting_turns": [4], "quote": "any allergies", "points": 1,
                       "confidence": "high", "feedback": "Good.", "evidence_gaps": ""}}
    grading.grade("OSCE_0001", llm=fake_llm(answers))
    return TestClient(api.app)


def test_list_and_detail(client):
    v = client.get("/api/videos").json()
    assert v[0]["anon_id"] == "OSCE_0001" and v[0]["status"] == "graded"
    assert v[0]["stages"]["match"] and v[0]["stages"]["grade"] and not v[0]["stages"]["transcribe"]
    assert client.get("/api/videos/OSCE_9999").status_code == 404


def test_transcript_and_grade(client):
    t = client.get("/api/videos/OSCE_0001/transcript").json()
    assert t["kind"] == "diarized" and t["turns"][0]["role"] == "student"
    g = client.get("/api/videos/OSCE_0001/grade").json()
    c05 = next(c for c in g["criteria"] if c["criterion_id"] == "C05")
    assert c05["suggested_points"] == 1
    assert client.get("/api/videos/OSCE_0001/audio").status_code == 404


def test_review_flow(client):
    rub = client.get("/api/rubric").json()
    full = [{"criterion_id": c["criterion_id"], "final_points": 0} for c in rub["criteria"]]
    # final review must cover every criterion
    r = client.post("/api/videos/OSCE_0001/review", json={"reviewer": "Dr X", "status": "final", "criteria": full[:3]})
    assert r.status_code == 422
    # out of range
    bad = [{"criterion_id": "C01", "final_points": 5}]
    assert client.post("/api/videos/OSCE_0001/review", json={"reviewer": "Dr X", "criteria": bad}).status_code == 422
    # draft, then final (C05: AI said 1, instructor gives 0 -> logged as changed)
    assert client.post("/api/videos/OSCE_0001/review", json={"reviewer": "Dr X", "criteria": full[:5]}).status_code == 200
    r = client.post("/api/videos/OSCE_0001/review",
                    json={"reviewer": "Dr X", "status": "final", "criteria": full, "penalty_points": 2})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["version"] == 2 and body["final_total"] == -2 and body["status"] == "final"
    assert next(c for c in body["criteria"] if c["criterion_id"] == "C05")["decision"] == "changed"
    assert next(c for c in body["criteria"] if c["criterion_id"] == "C28")["decision"] == "instructor_only"
    # cannot go back to draft after final
    assert client.post("/api/videos/OSCE_0001/review", json={"reviewer": "Dr X", "criteria": full}).status_code == 409
    h = client.get("/api/videos/OSCE_0001/review/history").json()
    assert len(h["versions"]) == 2 and any(c["criterion_id"] == "C05" for c in h["changed_criteria"])
    assert client.get("/api/videos/OSCE_0001").json()["status"] == "reviewed"
    assert (DATA / "reviews" / "OSCE_0001.json").exists()


def test_grading_agreement(client):
    assert client.post("/api/evaluation/grading").status_code == 400      # no scores file yet
    wb = Workbook(); ws = wb.active
    rub = client.get("/api/rubric").json()["criteria"]
    ws.append(["id"] + [c["criterion_id"] for c in rub])
    ws.append(["OSCE_0001"] + [1 if c["criterion_id"] in ("C01", "C05") else 0 for c in rub])
    (DATA / "gold").mkdir(exist_ok=True)
    wb.save(DATA / "gold" / "instructor_scores.xlsx")
    r = client.post("/api/evaluation/grading").json()
    s = r["systems"]["llm_grader"]
    assert s["recordings"] == ["OSCE_0001"] and s["pooled"]["n_items"] == 27
    assert s["totals"]["per_recording"][0] == {"id": "OSCE_0001", "ai": 1, "instructor": 2}
    assert "grading_agreement_all" in client.get("/api/evaluation/results").json()


def test_process_queue_runs_pipeline(client, monkeypatch):
    calls = []
    monkeypatch.setattr(api, "run_pipeline", lambda a, f, o, on_stage: (on_stage("grade"), calls.append(f)) and ["grade"])
    r = client.post("/api/videos/OSCE_0001/process", json={"from_stage": "grade"})
    assert r.status_code == 202
    for _ in range(50):
        job = client.get("/api/videos/OSCE_0001").json()["job"]
        if job["state"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert job["state"] == "done" and calls == ["grade"]


def test_evaluate_matching_cli(client):
    from common import transcript_sha256, write_json
    turns = read_json(DATA / "diarized" / "OSCE_0001.json")["turns"]
    write_json(DATA / "gold" / "OSCE_0001.json", {
        "id": "OSCE_0001", "source": {"transcript_sha256": transcript_sha256(turns)},
        "entities": [], "behaviours": [{"criterion_id": "C05", "turn_ids": [4], "quote": "any allergies"},
                                       {"criterion_id": "C26", "turn_ids": [9], "quote": "questions"}]})
    import os, sys
    out = subprocess.run([sys.executable, "evaluate_matching.py"], capture_output=True, text=True,
                         env={**os.environ, "OSCE_DATA_DIR": str(DATA)})
    assert out.returncode == 0, out.stderr
    rep = read_json(DATA / "evaluations" / "matching_eval_all.json")
    assert rep["validated"]["micro"]["gold_rows_found"] == 1          # grader confirmed C05 only
    assert rep["retrieved"]["micro"]["gold_rows"] == 2


def test_upload_real_media_and_duplicate(client, tmp_path):
    media = tmp_path / "Jane Smith Recording.wav"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=2", str(media)],
                   check=True, capture_output=True)
    with media.open("rb") as f:
        r = client.post("/api/videos", data={"student_name": "Jane Smith"},
                        files={"file": (media.name, f, "audio/wav")})
    assert r.status_code == 201, r.text
    rec = r.json()
    assert rec["anon_id"].startswith("OSCE_") and rec["status"] == "validated" and rec["format"] == "wav"
    # anonymization removed: the original file name is stored and the student name is shown
    assert rec["original_filename"] == "Jane Smith Recording.wav"
    assert rec["student_name"] == "Jane Smith" and rec["name"] == "Jane Smith"
    assert (DATA / "raw" / f"{rec['anon_id']}.wav").exists()      # file still stored under the internal id
    assert not any((DATA / "uploads_tmp").iterdir())             # temp copy removed
    # editing the name, and the display-name fallback to the filename when the name is cleared
    assert client.put(f"/api/videos/{rec['anon_id']}/name", json={"student_name": ""}).json()["name"] \
        == "Jane Smith Recording"
    with media.open("rb") as f:
        dup = client.post("/api/videos", files={"file": (media.name, f, "audio/wav")})
    assert dup.status_code == 400 and "Duplicate" in dup.text
    bad = client.post("/api/videos", files={"file": ("x.txt", b"hello", "text/plain")})
    assert bad.status_code == 400


def test_audio_extraction_creates_folders(tmp_path):
    import transcription
    src = tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=duration=1", str(src)], check=True, capture_output=True)
    out = transcription.extract_audio(src, "OSCE_TEST")
    assert out.exists()


def test_export_gather_uses_review_then_ai(client):
    """gather() prefers the instructor's reviewed score; falls back to the AI suggestion."""
    import export_scores
    criteria, rows = export_scores.gather()
    # C28 (instructor-only) is excluded from the exported columns
    assert "C28" not in [c["criterion_id"] for c in criteria]
    row = next(r for r in rows if r["id"] == "OSCE_0001")
    # test_review_flow saved a FINAL review (all zeros, penalty 2) for OSCE_0001
    assert row["status"] == "Final" and row["reviewer"] == "Dr X"
    assert row["total"] == 0 and row["penalty"] == 2 and row["final_total"] == -2
    assert all(v == 0 for v in row["scores"].values())


def test_export_xlsx_endpoint(client, tmp_path):
    from openpyxl import load_workbook
    r = client.get("/api/export/scores?format=xlsx")
    assert r.status_code == 200
    assert "spreadsheetml" in r.headers["content-type"]
    f = tmp_path / "scores.xlsx"
    f.write_bytes(r.content)
    wb = load_workbook(f)
    assert wb.sheetnames == ["Student Scores", "Criteria"]
    ws = wb["Student Scores"]
    assert ws.cell(3, 1).value == "Student" and ws.cell(3, 2).value == "ID"   # header row
    assert any(ws.cell(row, 2).value == "OSCE_0001" for row in range(4, ws.max_row + 1))


def test_export_pdf_endpoint(client):
    r = client.get("/api/export/scores?format=pdf")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.content[:4] == b"%PDF"


# ---------------------------------------------------------------------------
# Session management: delete a recording, save a session, start a new session.
# (test_reset_session_clears_everything empties the data folder, so it runs last.)
# ---------------------------------------------------------------------------
def test_delete_recording(client):
    with ingestion.get_db() as conn:
        conn.execute("INSERT INTO recordings (anon_id, sha256, format, duration_sec, has_video,"
                     " size_bytes, status, created_at, updated_at)"
                     " VALUES ('OSCE_0002','sha-del','mp4',5,1,1,'validated','t','t')")
    (DATA / "raw").mkdir(parents=True, exist_ok=True)
    (DATA / "raw" / "OSCE_0002.mp4").write_text("x")
    (DATA / "results").mkdir(parents=True, exist_ok=True)
    (DATA / "results" / "OSCE_0002.json").write_text("{}")

    r = client.delete("/api/videos/OSCE_0002")
    assert r.status_code == 200 and r.json()["deleted"] == "OSCE_0002"
    ids = [v["anon_id"] for v in client.get("/api/videos").json()]
    assert "OSCE_0002" not in ids and "OSCE_0001" in ids      # the other recording is untouched
    assert not (DATA / "raw" / "OSCE_0002.mp4").exists()
    assert client.delete("/api/videos/OSCE_0002").status_code == 404   # already gone


def test_archive_session_endpoint(client):
    r = client.post("/api/sessions/archive", json={"name": "unit-test-save"})
    assert r.status_code == 200
    meta = r.json()
    assert meta["count"] >= 1 and meta["name"]
    assert meta["name"] in [s["name"] for s in client.get("/api/sessions").json()]
    assert any(v["anon_id"] == "OSCE_0001" for v in client.get("/api/videos").json())   # not cleared


def test_reset_session_clears_everything(client):
    before = len(client.get("/api/videos").json())
    assert before >= 1
    r = client.post("/api/session/reset", json={"archive": True, "name": "before-reset"})
    assert r.status_code == 200
    body = r.json()
    assert body["cleared"] == before and body["archived"]["name"]
    assert client.get("/api/videos").json() == []            # screen is now empty
    assert any(s["name"] == body["archived"]["name"] for s in client.get("/api/sessions").json())


def test_saved_session_endpoints(client):
    # runs after the reset test; at least one saved session exists by now
    names = [s["name"] for s in client.get("/api/sessions").json()]
    assert names
    target = names[0]

    detail = client.get(f"/api/sessions/{target}").json()      # read-only view
    assert detail["name"] == target and "recordings" in detail

    r = client.put(f"/api/sessions/{target}/rename", json={"name": "Fall2023"})
    assert r.status_code == 200 and r.json()["name"] == "Fall2023"
    assert "Fall2023" in [s["name"] for s in client.get("/api/sessions").json()]

    r = client.post("/api/sessions/Fall2023/restore")          # load it back as the live session
    assert r.status_code == 200

    r = client.delete("/api/sessions/Fall2023")                # remove the saved copy
    assert r.status_code == 200
    assert "Fall2023" not in [s["name"] for s in client.get("/api/sessions").json()]

    assert client.get("/api/sessions/does-not-exist").status_code == 404


def test_update_saved_session_flow(client):
    # live has recordings restored by the previous test; save them as a named session
    r = client.post("/api/sessions/archive", json={"name": "update-flow"})
    assert r.status_code == 200
    assert client.get("/api/session/current").json()["name"] == "update-flow"  # now linked

    before = sum(s["name"] == "update-flow" for s in client.get("/api/sessions").json())
    assert before == 1

    # start a new session, choosing to UPDATE the linked save rather than make a new copy
    r = client.post("/api/session/reset", json={"archive": True, "update_existing": True})
    assert r.status_code == 200 and r.json()["archived"]["name"] == "update-flow"

    after = sum(s["name"] == "update-flow" for s in client.get("/api/sessions").json())
    assert after == 1                                        # updated in place, not duplicated
    assert client.get("/api/videos").json() == []           # screen cleared
    assert client.get("/api/session/current").json()["name"] is None   # fresh session, unlinked
