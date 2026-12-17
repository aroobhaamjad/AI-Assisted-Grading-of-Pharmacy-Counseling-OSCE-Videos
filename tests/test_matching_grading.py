import json

from conftest import DATA, FakeEncoder, make_diarized

import grading
import semantic_matching
from common import read_json, write_json


def run_matching():
    make_diarized()
    return read_json(semantic_matching.run_matching("OSCE_0001", encoder=FakeEncoder(),
                                                    min_similarity=0.1, update_db=False))


def test_split_units_merges_short_pieces():
    units = semantic_matching.split_units("Okay. So this medication is for your blood pressure. Yes.")
    assert all(len(u.split()) >= 2 for u in units)
    assert "".join(units).replace(" ", "") == "Okay.Sothismedicationisforyourbloodpressure.Yes.".replace(" ", "")


def test_matching_only_student_turns_and_finds_allergy():
    m = run_matching()
    by = {c["criterion_id"]: c for c in m["criteria"]}
    assert "C28" not in by                                   # instructor-only, not matched
    for c in m["criteria"]:
        for x in c["candidates"]:
            assert x["speaker_role"] == "student"
            assert len([y for y in c["candidates"] if "embedding" in y["sources"]]) <= 5
    assert 4 in {x["turn"] for x in by["C05"]["candidates"]}   # "any allergies" line
    assert m["roles"] == {"SPEAKER_00": "student", "SPEAKER_01": "patient"}


def test_extraction_turns_are_merged_as_candidates():
    turns = make_diarized()
    from common import transcript_sha256
    write_json(DATA / "entities" / "OSCE_0001.json", {
        "source": {"transcript_sha256": transcript_sha256(turns)},
        "roles": {"SPEAKER_00": "student", "SPEAKER_01": "patient"}, "role_confident": True,
        "entities": [], "behaviours": [{"criterion_id": "C21", "turn_ids": [9], "quote": "x"}]})
    try:
        m = read_json(semantic_matching.run_matching("OSCE_0001", encoder=FakeEncoder(),
                                                     min_similarity=0.99, update_db=False))
        c21 = next(c for c in m["criteria"] if c["criterion_id"] == "C21")
        assert [x["turn"] for x in c21["candidates"]] == [9]
        assert c21["candidates"][0]["sources"] == ["extraction"]
    finally:
        (DATA / "entities" / "OSCE_0001.json").unlink()


def fake_llm(answers):
    """answers: criterion_id -> model JSON. Anything else: 'not performed'."""
    def llm(messages, schema):
        cid = messages[1]["content"].split(":", 1)[0].replace("Criterion ", "").strip()
        default = {"justification": "not performed", "supporting_turns": [], "quote": "",
                   "points": 0, "confidence": "high", "feedback": "f", "evidence_gaps": ""}
        if "components" in schema["properties"]:
            default["components"] = []
        return answers.get(cid, default), {"prompt_tokens": 1, "output_tokens": 1}
    return llm


def test_grading_verifies_and_scores():
    run_matching()
    answers = {
        "C05": {"justification": "asked at [4]", "supporting_turns": [4], "quote": "any allergies",
                "points": 1, "confidence": "high", "feedback": "Good.", "evidence_gaps": ""},
        # claims a PATIENT line and a quote that is not there -> must be rejected
        "C02": {"justification": "x", "supporting_turns": [5], "quote": "student pharmacist",
                "points": 1, "confidence": "high", "feedback": "", "evidence_gaps": ""},
        # partial credit: model says 2 but only one component quote is verbatim
        "C11": {"justification": "x", "supporting_turns": [6], "quote": "called Examplin",
                "components": [{"name": "brand name", "turn": 6, "quote": "called Examplin"},
                               {"name": "generic name", "turn": 6, "quote": "generic is xyz"}],
                "points": 2, "confidence": "high", "feedback": "", "evidence_gaps": ""},
    }
    res = read_json(grading.grade("OSCE_0001", llm=fake_llm(answers), update_db=False))
    by = {c["criterion_id"]: c for c in res["criteria"]}

    assert by["C05"]["suggested_points"] == 1 and by["C05"]["confidence"] == "high"
    assert by["C05"]["evidence"][0]["turn"] == 4 and by["C05"]["evidence"][0]["quote"] == "any allergies"

    assert by["C02"]["suggested_points"] == 0                 # unsupported -> 0
    assert "unsupported_score" in by["C02"]["flags"] and by["C02"]["needs_review"]

    assert by["C11"]["suggested_points"] == 1                 # one verified component
    assert [c["met"] for c in by["C11"]["components"]] == [True, False]
    assert "points_adjusted" in by["C11"]["flags"]

    assert by["C28"]["instructor_only"] and by["C28"]["suggested_points"] is None
    for c in res["criteria"]:                                 # every non-zero score has evidence + time
        if c.get("suggested_points"):
            assert c["evidence"] and c["first_evidence_start"] is not None
    assert res["totals"]["suggested"] == sum(c["suggested_points"] or 0 for c in res["criteria"])
    assert res["totals"]["max_checklist"] == 34


def test_schema_points_enum():
    crit = {"criterion_id": "C17", "max_score": 2}
    assert grading.grader_schema(crit, None)["properties"]["points"]["enum"] == [0, 2]
    assert grading.grader_schema(crit, ["a", "b"])["properties"]["points"]["enum"] == [0, 1, 2]
    json.dumps(grading.grader_schema(crit, ["a", "b"]))


def test_component_with_wrong_turn_number_is_repaired():
    run_matching()
    answers = {"C13": {"justification": "x", "supporting_turns": [7], "quote": "by mouth",
                       "components": [{"name": "dosage form", "turn": 7, "quote": "tablet"},
                                      {"name": "route of administration", "turn": 6, "quote": "by mouth"},   # wrong line
                                      {"name": "dosage", "turn": 7, "quote": "twice a week"}],              # not said
                       "points": 3, "confidence": "high", "feedback": "", "evidence_gaps": ""}}
    res = read_json(grading.grade("OSCE_0001", llm=fake_llm(answers), update_db=False, only={"C13"}))
    c13 = next(c for c in res["criteria"] if c["criterion_id"] == "C13")
    met = {c["name"]: c["met"] for c in c13["components"]}
    assert met == {"dosage": False, "dosage form": True, "route of administration": True}
    assert c13["suggested_points"] == 2
    assert "component_turn_repaired" in c13["flags"]
    route = next(c for c in c13["components"] if c["name"] == "route of administration")
    assert route["turn"] == 7


def test_prompt_mentions_variation_and_examples():
    assert grading.GRADER_PROMPT_VERSION == "g3"
    assert "or variation" in grading.GRADER_SYSTEM and "EXAMPLE" in grading.GRADER_SYSTEM


def test_regrading_some_criteria_keeps_the_rest():
    run_matching()
    first = {"C05": {"justification": "x", "supporting_turns": [4], "quote": "any allergies", "points": 1,
                     "confidence": "high", "feedback": "", "evidence_gaps": ""}}
    grading.grade("OSCE_0001", llm=fake_llm(first), update_db=False)
    # now re-grade only C26 (which the first run scored 0) -> C05 must be kept
    second = {"C26": {"justification": "x", "supporting_turns": [9], "quote": "What questions do you have",
                      "points": 1, "confidence": "high", "feedback": "", "evidence_gaps": ""}}
    res = read_json(grading.grade("OSCE_0001", llm=fake_llm(second), update_db=False, only={"C26"}))
    by = {c["criterion_id"]: c for c in res["criteria"]}
    assert len(res["criteria"]) == 28
    assert by["C05"]["suggested_points"] == 1 and by["C26"]["suggested_points"] == 1
    assert res["totals"]["suggested"] == 2
    assert res["run"]["regraded_criteria"] == ["C26"] and res["run"]["llm_calls"] == 1
    assert "kept from the result" in res["warnings"][-1]


def test_rejected_claims_are_recorded():
    run_matching()
    answers = {"C13": {"justification": "x", "supporting_turns": [7, 5], "quote": "by mouth",
                       "components": [{"name": "route of administration", "turn": 7, "quote": "implied to be oral"}],
                       "points": 1, "confidence": "high", "feedback": "", "evidence_gaps": ""}}
    res = read_json(grading.grade("OSCE_0001", llm=fake_llm(answers), update_db=False, only={"C13"}))
    c13 = next(c for c in res["criteria"] if c["criterion_id"] == "C13")
    whats = [(r["what"], r["reason"]) for r in c13["rejected_claims"]]
    assert ("supporting_turns", "not a student line that was shown to the grader") in whats
    assert ("component", "quote not verbatim") in whats


LINE22 = ("Okay, so this medication comes as a tablet form and obviously you're going to take it by mouth. "
          "You need to take it once a day with or without food, it doesn't matter, okay? "
          "And you should also take it around the same time you take it every day.")


def test_near_verbatim_quote_goes_to_the_right_sentence_only():
    turns = [{"speaker": "S", "start": 0, "end": 1, "text": LINE22}]
    # the real OSCE_0001 C13 case: paraphrased "route" quote -> the "by mouth" sentence, not the "once a day" one
    assert grading.approx_locate("You need to take it by mouth.", turns, [0]) == (
        0, "Okay, so this medication comes as a tablet form and obviously you're going to take it by mouth.")
    assert grading.approx_locate("don't ever double dose", turns, [0]) is None        # not said here
    assert grading.approx_locate("you take it", turns, [0]) is None                    # fits several sentences


def test_paraphrased_component_is_credited_and_flagged():
    from conftest import SYNTHETIC_TURNS
    import conftest
    turns = make_diarized()
    original = list(SYNTHETIC_TURNS)
    try:
        conftest.SYNTHETIC_TURNS[7] = ("SPEAKER_00", 26.5, 31.0, LINE22)
        run_matching()
        answers = {"C13": {"justification": "x", "supporting_turns": [7], "quote": "take it by mouth",
                           "components": [{"name": "route of administration", "turn": 7,
                                           "quote": "You need to take it by mouth."}],
                           "points": 1, "confidence": "high", "feedback": "", "evidence_gaps": ""}}
        res = read_json(grading.grade("OSCE_0001", llm=fake_llm(answers), update_db=False, only={"C13"}))
        c13 = next(c for c in res["criteria"] if c["criterion_id"] == "C13")
        route = next(c for c in c13["components"] if c["name"] == "route of administration")
        assert route["met"] and route["quote"].endswith("take it by mouth.")
        assert "quote_matched_approximately" in c13["flags"] and c13["needs_review"]
        assert c13["confidence"] != "high"
    finally:
        conftest.SYNTHETIC_TURNS[:] = original
        make_diarized()


def test_one_bad_reply_does_not_lose_the_recording():
    run_matching()
    good = fake_llm({})
    def flaky(messages, schema):
        if messages[1]["content"].startswith("Criterion C05"):
            raise RuntimeError("Model output was cut off (hit the token limit); the JSON is incomplete.")
        return good(messages, schema)
    res = read_json(grading.grade("OSCE_0001", llm=flaky, update_db=False))
    c05 = next(c for c in res["criteria"] if c["criterion_id"] == "C05")
    assert c05["points_basis"] == "grader-failed" and c05["needs_review"] and "grader_failed" in c05["flags"]
    assert res["run"]["failed_calls"][0]["criterion_id"] == "C05"
    assert len(res["criteria"]) == 28 and "no usable answer" in res["warnings"][-1]
