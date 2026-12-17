import numpy as np
import pytest
from openpyxl import Workbook

from conftest import DATA, FakeEncoder, make_diarized
from test_matching_grading import fake_llm

import ingestion
import model_selection as ms
import semantic_matching
from common import read_json, transcript_sha256, write_json


class BadEncoder:
    """Random vectors: a deliberately useless 'model' that must rank last."""
    name = "bad"

    def encode(self, texts):
        rng = np.random.default_rng(len(texts))
        v = rng.normal(size=(len(texts), 64))
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def _setup():
    with ingestion.get_db() as conn:
        for rid in ("OSCE_0001", "OSCE_0002"):
            conn.execute("INSERT OR IGNORE INTO recordings (anon_id, sha256, format, duration_sec, has_video, "
                         "size_bytes, status, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
                         (rid, "sha-" + rid, "wav", 38, 0, 1, "diarized", "t", "t"))
    turns = make_diarized("OSCE_0001")
    write_json(DATA / "gold" / "OSCE_0001.json", {
        "id": "OSCE_0001", "source": {"transcript_sha256": transcript_sha256(turns)},
        "student_speaker": "SPEAKER_00", "entities": [],
        "behaviours": [{"criterion_id": "C05", "turn_ids": [4], "quote": "any allergies"},
                       {"criterion_id": "C26", "turn_ids": [9], "quote": "questions"},
                       {"criterion_id": "C04", "turn_ids": [2], "quote": "date of birth"}]})
    ms.make_split(["OSCE_0001"], ["OSCE_0002"], force=True)


def test_split_rules():
    _setup()
    with pytest.raises(FileExistsError):
        ms.make_split(["OSCE_0001"], ["OSCE_0002"])
    with pytest.raises(ValueError):
        ms.make_split(["OSCE_0001"], ["OSCE_0001"], force=True)
    with pytest.raises(ValueError):
        ms.make_split(["OSCE_0001"], ["OSCE_9999"], force=True)
    assert read_json(ms.SPLIT_PATH)["dev"] == ["OSCE_0001"]


def test_embedding_comparison_ranks_good_model_first():
    _setup()
    rep = ms.compare_embeddings(["good", "bad", "broken"],
                                encoder_factory=lambda n: {"good": FakeEncoder(), "bad": BadEncoder()}[n])
    by = {c["model"]: c for c in rep["candidates"]}
    assert by["good"]["ok"] and by["bad"]["ok"] and not by["broken"]["ok"]   # load failure is reported
    assert by["good"]["n_gold_rows"] == 3
    assert by["good"]["recall_at_k"]["10"] == 1.0
    assert by["good"]["mrr"] >= by["bad"]["mrr"]
    assert rep["suggested"] == "good"
    assert (DATA / "evaluations" / "model_selection_embedding_dev.json").exists()
    # only the dev split was used
    assert rep["ids"] == ["OSCE_0001"]


def test_llm_comparison_and_resume():
    _setup()
    semantic_matching.run_matching("OSCE_0001", encoder=FakeEncoder(), min_similarity=0.1, update_db=False)
    wb = Workbook(); ws = wb.active
    from common import load_rubric
    crits = [c["criterion_id"] for c in load_rubric()["criteria"]]
    ws.append(["id"] + crits)
    ws.append(["OSCE_0001"] + [1 if c == "C05" else 0 for c in crits])
    wb.save(DATA / "gold" / "instructor_scores.xlsx")
    right = {"C05": {"justification": "x", "supporting_turns": [4], "quote": "any allergies", "points": 1,
                     "confidence": "high", "feedback": "", "evidence_gaps": ""}}
    wrong = {"C01": {"justification": "x", "supporting_turns": [0], "quote": "my name is Alex", "points": 1,
                     "confidence": "high", "feedback": "", "evidence_gaps": ""}}
    factory = lambda m: fake_llm(right if m == "right-model" else wrong)
    rep = ms.compare_llms(["right-model", "wrong-model"], llm_factory=factory, force=True)
    by = {c["model"]: c for c in rep["candidates"]}
    assert by["right-model"]["exact_agreement"] == 1.0
    assert by["wrong-model"]["exact_agreement"] < 1.0
    assert rep["suggested"] == "right-model"
    assert not (DATA / "results" / "x").exists()
    # second run resumes: no LLM calls needed
    calls = []
    def counting(m):
        f = factory(m)
        return lambda msgs, schema: (calls.append(1), f(msgs, schema))[1]
    ms.compare_llms(["right-model"], llm_factory=counting)
    assert calls == []


def test_whisper_comparison_and_report(tmp_path):
    _setup()
    (DATA / "audio").mkdir(exist_ok=True)
    (DATA / "audio" / "OSCE_0001.wav").write_bytes(b"x")
    (DATA / "gold" / "transcripts").mkdir(parents=True, exist_ok=True)
    (DATA / "gold" / "transcripts" / "OSCE_0001.txt").write_text("take 20 mg of lisinopril once a day")
    hyps = {"good": "take 20 mg of lisinopril once a day", "bad": "take twenty of listen april once"}
    fake = lambda wav, rid, model: {"id": rid, "segments": [{"text": hyps[model]}]}
    rep = ms.compare_whisper(["good", "bad"], transcriber=fake, force=True)
    by = {c["model"]: c for c in rep["candidates"]}
    assert by["good"]["wer"] == 0.0 and by["bad"]["wer"] > 0
    assert by["good"]["medication_recall"] == 1.0
    assert rep["suggested"] == "good"
    md = ms.make_report("dev").read_text()
    assert "Embedding model" in md and "Grading LLM" in md and "Whisper" in md


def test_one_model_per_run_keeps_earlier_results():
    _setup()
    ms.compare_embeddings(["good"], encoder_factory=lambda n: FakeEncoder())
    rep = ms.compare_embeddings(["bad"], encoder_factory=lambda n: BadEncoder())
    assert {"good", "bad"} <= {c["model"] for c in rep["candidates"]}
    assert rep["suggested"] == "good"


def test_whisper_candidate_with_vocabulary_suffix(monkeypatch):
    _setup()
    (DATA / "audio").mkdir(exist_ok=True)
    (DATA / "audio" / "OSCE_0001.wav").write_bytes(b"x")
    (DATA / "gold" / "transcripts").mkdir(parents=True, exist_ok=True)
    (DATA / "gold" / "transcripts" / "OSCE_0001.txt").write_text("take trulance once a day")
    import transcription
    seen = []
    def fake_run(wav, size, vocab=None, threads=4, anon_id=None):
        seen.append((size, vocab))
        return {"language": "en", "segments": [{"start": 0.0, "end": 1.0, "text": "take trulance once a day"}]}
    monkeypatch.setattr(transcription, "run_whisperx", fake_run)
    rep = ms.compare_whisper(["medium+prompt"], force=True)
    assert seen == [("medium", "prompt")]
    assert next(c for c in rep["candidates"] if c["model"] == "medium+prompt")["wer"] == 0.0


def test_instructor_sheet_problems_are_reported(tmp_path):
    from common import load_rubric
    from evaluate_grading import load_instructor_scores
    rub = load_rubric()
    def sheet(rows):
        wb = Workbook(); ws = wb.active
        for r in rows:
            ws.append(r)
        p = tmp_path / f"s{len(rows)}_{rows[0][1]}.xlsx"; wb.save(p); return p
    # 'C1' style headings are understood
    ok = load_instructor_scores(rub, sheet([["id", "C1", "c02"], ["OSCE_0001", 1, 0]]))
    assert ok == {"OSCE_0001": {"C01": 1, "C02": 0}}
    with pytest.raises(ValueError, match="none of the column headings"):
        load_instructor_scores(rub, sheet([["id", "Name assessment"], ["OSCE_0001", 1]]))
    with pytest.raises(ValueError, match="no criterion scores"):
        load_instructor_scores(rub, sheet([["id", "C01", "C02"], ["OSCE_0001", None, None]]))


def test_report_shows_why_a_model_failed():
    _setup()
    write_json(DATA / "evaluations" / "model_selection_llm_dev.json", {
        "component": "llm", "split": "dev", "ids": ["OSCE_0001"], "selection_rule": "r", "suggested": None,
        "candidates": [{"model": "medgemma1.5:4b", "ok": False,
                        "failed_recordings": [{"id": "OSCE_0001", "error": "RuntimeError: Model output was cut off"}]}]})
    md = ms.make_report("dev").read_text()
    assert "failed: OSCE_0001: RuntimeError: Model output was cut off" in md


def test_instructor_export_format_is_read(tmp_path):
    """Same layout as the instructor's export: criterion text as headings (section prefix, '(Ex. ...)'),
    a Comments column after every score, the first heading on a second row. Scores are made up."""
    from common import load_rubric
    from evaluate_grading import load_instructor_scores
    crits = [c for c in load_rubric()["criteria"] if c["criterion_id"] != "C28"]
    def heading(c):
        core = c["description"].split("Ex.")[0].strip().rstrip(".")
        return f"Section {c['criterion_id'][1:]}: {core} (Ex. \"something\")"
    row1, row2 = ["ID", "Rubric export (252 / 1)"], [None, heading(crits[0])]
    for i, c in enumerate(crits):
        if i:
            row1 += [heading(c)]; row2 += [None]
        row1 += [heading(c) + " Comments"]; row2 += [None]
    scores = [c["max_score"] if i % 3 else 0 for i, c in enumerate(crits)]
    data = ["OSCE_0007"]
    for v in scores:
        data += [v, None]
    wb = Workbook(); ws = wb.active
    for r in (row1, row2, data):
        ws.append(r)
    p = tmp_path / "export.xlsx"; wb.save(p)
    got = load_instructor_scores(load_rubric(), p)["OSCE_0007"]
    assert got == {c["criterion_id"]: v for c, v in zip(crits, scores)}


def test_combine_candidate_raises_points_from_verified_extraction():
    _setup()
    turns = make_diarized()
    semantic_matching.run_matching("OSCE_0001", encoder=FakeEncoder(), min_similarity=0.1, update_db=False)
    # extraction found C05 (student, verbatim), C02 (but from a PATIENT line -> must not count), C13 components
    write_json(DATA / "entities" / "OSCE_0001.json", {
        "source": {"transcript_sha256": transcript_sha256(turns)},
        "roles": {"SPEAKER_00": "student", "SPEAKER_01": "patient"}, "role_confident": True, "entities": [],
        "behaviours": [
            {"criterion_id": "C05", "turn_ids": [4], "quote": "any allergies", "flags": []},
            {"criterion_id": "C02", "turn_ids": [5], "quote": "No allergies", "flags": ["evidence_not_from_student"]},
            {"criterion_id": "C13", "turn_ids": [7], "quote": "by mouth", "flags": [],
             "components": [{"name": "route of administration", "turn": 7, "quote": "by mouth"},
                            {"name": "dosage form", "turn": 7, "quote": "tablet"}]}]})
    wb = Workbook(); ws = wb.active
    from common import load_rubric
    crits = [c["criterion_id"] for c in load_rubric()["criteria"]]
    ws.append(["id"] + crits)
    ws.append(["OSCE_0001"] + [{"C05": 1, "C13": 2}.get(c, 0) for c in crits])
    wb.save(DATA / "gold" / "instructor_scores.xlsx")
    strict = {"C13": {"justification": "x", "supporting_turns": [7], "quote": "tablet", "points": 1,
                      "components": [{"name": "dosage form", "turn": 7, "quote": "tablet"}],
                      "confidence": "high", "feedback": "", "evidence_gaps": ""}}     # misses C05 and route
    ms.compare_llms(["strict-model"], llm_factory=lambda m: fake_llm(strict), force=True)
    rep = ms.compare_llms(["strict-model+combine"])
    by = {c["model"]: c for c in rep["candidates"]}
    assert by["strict-model+combine"]["exact_agreement"] > by["strict-model"]["exact_agreement"]
    res = read_json(DATA / "model_selection" / "llm" / "strict-model_combine" / "OSCE_0001.json")
    crit = {c["criterion_id"]: c for c in res["criteria"]}
    assert crit["C05"]["suggested_points"] == 1 and crit["C05"]["needs_review"]
    assert "points_from_extraction" in crit["C05"]["flags"]
    assert crit["C02"]["suggested_points"] == 0                    # patient evidence never counts
    assert crit["C13"]["suggested_points"] == 2                    # dosage form (grader) + route (extraction)
    assert res["run"]["combined_changes"] == 2


def test_comparison_grades_plain_models_even_when_combine_is_default(monkeypatch):
    import grading
    monkeypatch.setattr(grading, "COMBINE_WITH_EXTRACTION", True)
    _setup()
    make_diarized()
    semantic_matching.run_matching("OSCE_0001", encoder=FakeEncoder(), min_similarity=0.1, update_db=False)
    ms.compare_llms(["plain-check"], llm_factory=lambda m: fake_llm({}), force=True)
    res = read_json(DATA / "model_selection" / "llm" / "plain-check" / "OSCE_0001.json")
    assert not res["run"].get("combined_with_extraction")
