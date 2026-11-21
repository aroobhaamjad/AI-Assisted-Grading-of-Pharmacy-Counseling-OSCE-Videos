"""
grading.py -- Step 8: evidence-grounded LLM grading of every rubric criterion.

Pipeline:  data/semantic_matches/<id>.json   (Step 7: candidate evidence per criterion)
         + data/diarized/<id>.json           (the transcript)
         + data/entities/<id>.json           (Step 4, optional: medications + RxNorm context)
         -> ONE local LLM call per criterion (Ollama, schema-constrained JSON)
         -> verify everything the model says
         -> data/results/<id>.json           (what the instructor reviews)

The grader is NOT given the whole transcript and asked to "grade the student". For each
criterion it sees: the criterion, its scoring rule, and only the candidate evidence lines
from Step 7 (each with one line of context before and after). That keeps the prompt small
(important on CPU) and makes every score auditable.

Verification rules (same philosophy as extraction.py -- verify, don't trust):
  * Evidence the model cites must be a STUDENT line that was shown to it.
  * A non-zero score without valid evidence is reset to 0 and flagged ("unsupported_score").
    -> every non-zero suggested score has evidence and a timestamp.
  * Partial-credit criteria (data/rubric/partial_credit.json): points = number of components
    with their own verified student quote. The model's own number is not trusted.
  * Other criteria are all-or-nothing (0 or the maximum), as before.
  * Criteria with no candidate evidence at all are not sent to the model: 0 points,
    "not observed". This also saves a lot of CPU time.
  * C28 (information accuracy) stays instructor-only.

Confidence ("high" / "medium" / "low") starts from the model's self-rating and is then
LOWERED by objective warning signs (quote not verbatim, invalid turns dropped, roles guessed,
the grader disagreeing with the extraction step, points adjusted by verification).
It is a heuristic for sorting the instructor's attention, NOT a calibrated probability.
needs_review = confidence is "low" or a verification problem occurred.

Usage:
    python grading.py OSCE_0001
    python grading.py OSCE_0001 --criteria C05,C16      # grade only some criteria (quick tests)
    python grading.py OSCE_0001 --dry-run               # print the prompts, call nothing
    python grading.py --all
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import common
from common import (
    EXCLUDED_CRITERIA, fmt_ts, load_diarized, load_rubric, read_json, text_in_turn,
    transcript_sha256, write_json,
)
from extraction import (
    DEFAULT_BASE_URL, DEFAULT_MODEL, DEFAULT_NUM_CTX, DEFAULT_SEED, call_ollama, check_ollama,
    validate_components,
)
from ingestion import FAILED, GRADED, GRADING, STORAGE, get_recording, update_status
from partial_credit import load_partial_credit

RESULTS_DIR = STORAGE / "results"
MATCHES_DIR = STORAGE / "semantic_matches"
RESULTS_VERSION = "2.0"
GRADER_PROMPT_VERSION = "g3"     # bump when you edit the prompt, so results stay traceable
CONFIDENCE_LEVELS = ("low", "medium", "high")
CONTEXT_TURNS = 1                # lines of context shown before/after each candidate
GRADER_MAX_OUTPUT_TOKENS = 1200  # a grading answer is ~100-300 tokens; a looping model fails fast


# ===========================================================================
# 1. Prompt
# ===========================================================================
GRADER_SYSTEM = """\
You are helping a pharmacy instructor grade ONE criterion of a counseling rubric. A STUDENT pharmacist counsels a PATIENT about a newly prescribed medication. You are shown excerpts of the transcript that may contain evidence for the criterion. Lines marked with * are the candidate evidence; unmarked lines are context.

Rules:
1. Decide ONLY from the excerpts shown. Never assume something was said if it is not in the excerpts.
2. Only the STUDENT's own words can earn points. The patient's words are never evidence, but they can show what the student was responding to.
3. Judge the INTENT of the criterion, not its exact words. When the criterion gives a sample question "or variation", ANY question or statement by the student with the same purpose counts, however it is worded (for example "Did your doctor specify what this medication is for?" counts for "What did the doctor tell you this is for?").
4. Text after "Ex." in a criterion is only an EXAMPLE, usually about a different medication. Do not require the student to say the example's content (its specific numbers, conditions or warnings). Award the point when the student covers the same KIND of information for the medication being counseled.
5. Do not ask for more than the criterion describes. If the student addresses what the criterion asks, even briefly, in one sentence, or in the middle of a long line, award the point. Do not deduct for extra detail that is missing, wording, or where in the conversation it happened.
6. "supporting_turns": the numbers (in square brackets) of the STUDENT lines that satisfy the criterion. Empty list if the criterion was not performed.
7. "quote": a short phrase copied EXACTLY from one of the supporting lines. Empty string if none.
8. The transcript comes from speech recognition and contains errors, especially in drug names and similar-sounding words: judge the intended meaning.
9. If the medication for this station is given with its official brand and generic names, use them to recognise the drug even when speech recognition misspelled it (for example "True Lance" for Trulance). A misspelling caused by speech recognition is not the student's mistake.
10. Do not try to verify medical facts from your own knowledge; if something the student said looks possibly incorrect or may be a transcription error, mention it in "evidence_gaps" so the instructor checks it.
11. "justification": one or two sentences explaining the score, referring to the turn numbers.
12. "feedback": one or two sentences addressed to the student: what was done well, or what was missing and how to improve.
13. "evidence_gaps": what is missing, unclear or uncertain (for example a component not covered, unclear wording, a possible transcription error). Empty string if nothing.
14. "confidence": "high" if the evidence is clear, "medium" if partly clear, "low" if you are unsure.

Respond with JSON only."""


def scoring_rule(crit: dict, components: list[str] | None) -> str:
    max_pts = crit["max_score"]
    if components:
        listed = "; ".join(components)
        return (f"This criterion is worth {max_pts} point(s), ONE point per component: {listed}. "
                "In \"components\" return one entry for each component the STUDENT actually covered, "
                "with the component name exactly as listed, the line number, and a quote copied exactly "
                "from that line. Leave out components that were not covered. "
                "\"points\" = number of components covered.")
    return (f"This criterion is all-or-nothing: \"points\" is {max_pts} if the student performed it, "
            "otherwise 0.")


def build_excerpt(turns: list[dict], roles: dict[str, str], candidate_turns: list[int]) -> tuple[str, list[int]]:
    """Candidate lines (marked *) plus CONTEXT_TURNS lines around each, in transcript order."""
    shown = set()
    for t in candidate_turns:
        for i in range(t - CONTEXT_TURNS, t + CONTEXT_TURNS + 1):
            if 0 <= i < len(turns):
                shown.add(i)
    lines, prev = [], None
    for i in sorted(shown):
        if prev is not None and i != prev + 1:
            lines.append("...")
        mark = "*" if i in candidate_turns else " "
        t = turns[i]
        lines.append(f"{mark}[{i}] {roles.get(t['speaker'], 'unknown').upper()} ({fmt_ts(t['start'])}): {t['text'].strip()}")
        prev = i
    return "\n".join(lines), sorted(shown)


def medication_context(extraction: dict | None, anon_id: str | None = None) -> str:
    """Station medication (entered by the instructor, with RxNorm brand/generic names) and the target
    medication names as heard by speech recognition. Context only, never evidence."""
    from station_meds import describe
    station = describe(anon_id)
    heard = _heard_medications(extraction)
    return "\n".join(x for x in (station, heard) if x)


def _heard_medications(extraction: dict | None) -> str:
    if not extraction:
        return ""
    seen, parts = set(), []
    for e in extraction.get("entities", []):
        if e.get("type") != "MEDICATION" or e.get("med_role") != "target":
            continue
        norm = e.get("normalized") or {}
        ingr = ", ".join(i.get("name") or "" for i in norm.get("ingredients") or [] if i.get("name"))
        key = (e["text"].lower(), ingr)
        if key in seen:
            continue
        seen.add(key)
        parts.append(f"\"{e['text']}\"" + (f" (RxNorm ingredient: {ingr})" if ingr else ""))
    if not parts:
        return ""
    return ("Medication being counseled, as heard by speech recognition: " + "; ".join(parts) + ".")


def build_messages(crit: dict, components: list[str] | None, excerpt: str, med_ctx: str) -> list[dict]:
    user = (
        f"Criterion {crit['criterion_id']}: {crit.get('name', '')}\n"
        f"Description: {crit.get('description', '')}\n"
        f"Scoring: {scoring_rule(crit, components)}\n"
        + (f"{med_ctx}\n" if med_ctx else "")
        + f"\nTranscript excerpts:\n{excerpt}\n\nGrade this criterion."
    )
    return [{"role": "system", "content": GRADER_SYSTEM}, {"role": "user", "content": user}]


def grader_schema(crit: dict, components: list[str] | None) -> dict:
    """Property ORDER matters: the model reasons (justification) before it commits to points."""
    max_pts = crit["max_score"]
    allowed = list(range(max_pts + 1)) if components else sorted({0, max_pts})
    props = {
        "justification": {"type": "string"},
        "supporting_turns": {"type": "array", "items": {"type": "integer"}},
        "quote": {"type": "string"},
    }
    required = ["justification", "supporting_turns", "quote"]
    if components:
        props["components"] = {"type": "array", "items": {
            "type": "object",
            "properties": {"name": {"type": "string", "enum": list(components)},
                           "turn": {"type": "integer"},
                           "quote": {"type": "string"}},
            "required": ["name", "turn", "quote"],
        }}
        required.append("components")
    props.update({
        "points": {"type": "integer", "enum": allowed},
        "confidence": {"type": "string", "enum": list(CONFIDENCE_LEVELS)},
        "feedback": {"type": "string"},
        "evidence_gaps": {"type": "string"},
    })
    required += ["points", "confidence", "feedback", "evidence_gaps"]
    return {"type": "object", "properties": props, "required": required}


# ===========================================================================
# 2. Verification + confidence
# ===========================================================================
def _lower(level: str, steps: int = 1) -> str:
    i = CONFIDENCE_LEVELS.index(level) if level in CONFIDENCE_LEVELS else 0
    return CONFIDENCE_LEVELS[max(0, i - steps)]


APPROX_MIN_SCORE = 85.0     # token-set similarity (0-100) needed for a near-verbatim quote
APPROX_MIN_MARGIN = 5.0     # ...and how far it must beat the next-best sentence (avoids the wrong sentence)
_SENTENCE = re.compile(r"(?<=[.?!])\s+")


def approx_locate(quote: str, turns: list[dict], lines: list[int]) -> tuple[int, str] | None:
    """The model sometimes paraphrases a little ("You need to take it by mouth" for "you're going to
    take it by mouth"). Find the ONE sentence in `lines` that clearly matches the quote and return
    (line, that exact sentence). Returns None when no sentence is close enough, or when two
    different sentences are about equally close (then we cannot tell which one the model meant)."""
    from rapidfuzz import fuzz, utils
    scored = []
    for i in lines:
        for sent in _SENTENCE.split(turns[i]["text"].strip()):
            if sent.strip():
                scored.append((fuzz.token_set_ratio(quote, sent, processor=utils.default_process), i, sent.strip()))
    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])
    best = scored[0]
    second = next((x[0] for x in scored[1:] if x[2].lower() != best[2].lower()), 0.0)
    if best[0] >= APPROX_MIN_SCORE and best[0] - second >= APPROX_MIN_MARGIN:
        return best[1], best[2]
    return None


def repair_component_turns(raw_comps, turns: list[dict], roles: dict[str, str],
                           shown: list[int]) -> tuple[list, int, int]:
    """Small models often quote the right words but give the wrong line number. If a component's
    quote is not in the line it cites but IS word-for-word in a student line the model was shown,
    point it at that line (the nearest one). The quote itself is still verified afterwards."""
    if not isinstance(raw_comps, list):
        return raw_comps, 0, 0
    student_shown = [i for i in shown if roles.get(turns[i]["speaker"]) == "student"]
    out, repaired = [], 0
    approx = 0
    for comp in raw_comps:
        if isinstance(comp, dict):
            quote, turn = str(comp.get("quote", "")).strip(), comp.get("turn")
            ok = isinstance(turn, int) and 0 <= turn < len(turns) and quote and text_in_turn(quote, turns[turn]["text"])
            if quote and not ok:
                hits = [i for i in student_shown if text_in_turn(quote, turns[i]["text"])]
                if hits:
                    ref = turn if isinstance(turn, int) else hits[0]
                    comp = {**comp, "turn": min(hits, key=lambda i: abs(i - ref))}
                    repaired += 1
                else:
                    found = approx_locate(quote, turns, student_shown)
                    if found:
                        comp = {**comp, "turn": found[0], "quote": found[1], "approximate_of": quote}
                        approx += 1
        out.append(comp)
    return out, repaired, approx


def verify(raw: dict, crit: dict, components: list[str] | None, turns: list[dict],
           roles: dict[str, str], shown: list[int], extraction_found: bool | None,
           role_confident: bool) -> dict:
    """Turn the model's answer into a checked criterion result."""
    max_pts = crit["max_score"]
    flags: list[str] = []
    reasons: list[str] = []

    # evidence turns: must be shown to the model and spoken by the student
    cited = raw.get("supporting_turns") if isinstance(raw.get("supporting_turns"), list) else []
    valid = sorted({i for i in cited if isinstance(i, int) and not isinstance(i, bool)
                    and i in shown and roles.get(turns[i]["speaker"]) == "student"})
    rejected: list[dict] = []
    invalid = [i for i in cited if not (isinstance(i, int) and not isinstance(i, bool)
                                       and i in shown and roles.get(turns[i]["speaker"]) == "student")]
    if invalid:
        rejected.append({"what": "supporting_turns", "value": invalid,
                         "reason": "not a student line that was shown to the grader"})
    if len(valid) != len({repr(i) for i in cited}):
        flags.append("invalid_turns_dropped")
        reasons.append("the grader cited lines that were not student lines it was shown")

    quote = str(raw.get("quote", "")).strip()
    quote_ok = bool(quote) and any(text_in_turn(quote, turns[i]["text"]) for i in valid)
    if valid and quote and not quote_ok:
        found = approx_locate(quote, turns, valid)
        if found:
            quote, quote_ok = found[1], True
            flags.append("quote_matched_approximately")
            reasons.append("the quote was not word-for-word; it was matched to the closest student sentence")
    if valid and not quote_ok:
        flags.append("quote_not_verbatim")
        reasons.append("the quote is not word-for-word in the cited lines")

    model_points = raw.get("points")
    if not isinstance(model_points, int) or isinstance(model_points, bool):
        model_points = 0
        flags.append("points_missing")

    comps_out = None
    if components:
        dropped: list = []
        raw_comps, repaired, approx = repair_component_turns(raw.get("components"), turns, roles, shown)
        if repaired:
            flags.append("component_turn_repaired")
        if approx:
            flags.append("quote_matched_approximately")
            reasons.append("a quote was not word-for-word; it was matched to the closest student sentence")
        kept = validate_components({"components": raw_comps}, crit["criterion_id"],
                                   turns, roles, components, dropped)
        for c in kept:
            if c["turn"] not in shown:
                rejected.append({"what": "component", "value": c, "reason": "line was not shown to the grader"})
        kept = [c for c in kept if c["turn"] in shown]
        for d in dropped:
            rejected.append({"what": "component", "value": d.get("item"),
                             "reason": d.get("reason", "").replace("component_", "").replace("_", " ")})
        if dropped:
            flags.append("components_dropped")
            reasons.append(f"{len(dropped)} component claim(s) failed verification")
        met = {c["name"]: c for c in kept}
        comps_out = [{"name": n, "met": n in met,
                      "turn": met[n]["turn"] if n in met else None,
                      "start": turns[met[n]["turn"]]["start"] if n in met else None,
                      "quote": met[n]["quote"] if n in met else None} for n in components]
        points = min(len(met), max_pts)
        for c in kept:                                  # component lines are evidence too
            if c["turn"] not in valid:
                valid.append(c["turn"])
        valid.sort()
        basis = "components"
    else:
        points = max_pts if model_points > 0 else 0
        basis = "all-or-nothing"

    if points > 0 and not valid:
        flags.append("unsupported_score")
        reasons.append("a score was suggested without verifiable student evidence, so it was set to 0")
        points = 0
    if points != min(max(model_points, 0), max_pts):
        flags.append("points_adjusted")
        reasons.append(f"the grader said {model_points} point(s); verification gives {points}")

    model_conf = raw.get("confidence") if raw.get("confidence") in CONFIDENCE_LEVELS else "low"
    conf = model_conf
    for f in ("invalid_turns_dropped", "quote_not_verbatim", "components_dropped", "points_adjusted",
              "quote_matched_approximately"):
        if f in flags:
            conf = _lower(conf)
    if "unsupported_score" in flags or "points_missing" in flags:
        conf = "low"
    if not role_confident:
        conf = _lower(conf)
        reasons.append("student/patient roles were guessed from word counts")
    if extraction_found is not None and extraction_found != (points > 0):
        conf = "low"
        flags.append("disagrees_with_extraction")
        reasons.append("the extraction step (Step 4) " + ("found" if extraction_found else "did not find")
                       + " this criterion, the grader " + ("did not" if extraction_found else "did"))
    if conf != model_conf and not reasons:
        reasons.append("lowered by verification")

    evidence = [{
        "turn": i, "start": turns[i]["start"], "start_ts": fmt_ts(turns[i]["start"]),
        "speaker_role": roles.get(turns[i]["speaker"]), "text": turns[i]["text"],
        "quote": quote if quote_ok and text_in_turn(quote, turns[i]["text"]) else None,
    } for i in valid] if points > 0 else []

    return {
        "suggested_points": points, "points_basis": basis, "components": comps_out,
        "evidence": evidence,
        "first_evidence_start": evidence[0]["start"] if evidence else None,
        "model_points": model_points, "model_confidence": model_conf,
        "confidence": conf, "confidence_reasons": reasons,
        "needs_review": conf == "low" or bool(set(flags) - {"points_adjusted", "component_turn_repaired"}),
        "flags": flags,
        "rejected_claims": rejected,
        "justification": str(raw.get("justification", "")).strip(),
        "feedback": str(raw.get("feedback", "")).strip(),
        "evidence_gaps": str(raw.get("evidence_gaps", "")).strip(),
    }


def grader_failed(crit: dict, components: list[str] | None, error: str) -> dict:
    """The model gave no usable answer (cut off / invalid JSON). Score 0 and send to review."""
    return {
        "suggested_points": 0, "points_basis": "grader-failed",
        "components": [{"name": n, "met": False, "turn": None, "start": None, "quote": None}
                       for n in components] if components else None,
        "evidence": [], "first_evidence_start": None, "model_points": None, "model_confidence": None,
        "confidence": "low", "confidence_reasons": [f"the grader gave no usable answer ({error[:80]})"],
        "needs_review": True, "flags": ["grader_failed"], "rejected_claims": [],
        "justification": "The grader did not return a usable answer for this criterion.",
        "feedback": "", "evidence_gaps": "Not graded automatically; please score this criterion.",
    }


def not_observed(crit: dict, components: list[str] | None, extraction_found: bool | None) -> dict:
    """No candidate evidence at all: no LLM call needed."""
    flags, reasons, conf = [], [], "medium"
    if extraction_found:                 # cannot normally happen (extraction turns are candidates)
        flags.append("disagrees_with_extraction")
        conf = "low"
        reasons.append("the extraction step found this criterion but no candidate evidence survived")
    return {
        "suggested_points": 0, "points_basis": "not-observed",
        "components": [{"name": n, "met": False, "turn": None, "start": None, "quote": None}
                       for n in components] if components else None,
        "evidence": [], "first_evidence_start": None, "model_points": None, "model_confidence": None,
        "confidence": conf,
        "confidence_reasons": reasons or ["no student statement was similar enough to this criterion"],
        "needs_review": conf == "low", "flags": flags,
        "justification": "No candidate evidence was found in the student's statements.",
        "feedback": f"Not observed in this recording: {crit.get('description', '').split(' Ex.')[0].strip()}",
        "evidence_gaps": "No matching student statement was found.",
    }


# ===========================================================================
# 3. The stage itself
# ===========================================================================
# ===========================================================================
# 2b. Combined decision: grader + extraction step
# ===========================================================================
COMBINE_WITH_EXTRACTION = True    # default for pipeline/API: chosen by model selection (agreement 64.2% -> 76.5%)
_BAD_EXTRACTION_FLAGS = {"evidence_not_from_student", "quote_not_verbatim"}


def combine_with_extraction(result: dict, extraction: dict | None, turns: list[dict]) -> dict:
    """Where the grader gave 0 but the extraction step (Step 4) found the criterion with a verified
    STUDENT quote, give the points from that evidence and flag the criterion for review.
    Partial-credit criteria: a component counts when the grader OR the extraction step verified it.
    Criteria the grader already scored are kept. Returns a new result; nothing is called."""
    import copy
    out = copy.deepcopy(result)
    if not extraction or (extraction.get("source") or {}).get("transcript_sha256") != \
            (result.get("source") or {}).get("transcript_sha256"):
        out.setdefault("warnings", []).append("combine: no matching extraction file, scores unchanged")
        out.setdefault("run", {})["combined_with_extraction"] = False
        return out
    roles = result.get("roles") or extraction.get("roles") or {}
    by_cid: dict[str, list[dict]] = {}
    for b in extraction.get("behaviours", []):
        if not set(b.get("flags", [])) & _BAD_EXTRACTION_FLAGS:
            by_cid.setdefault(b["criterion_id"], []).append(b)

    def evidence_from(b: dict) -> list[dict]:
        ev = []
        for i in b.get("turn_ids", []):
            if 0 <= i < len(turns) and roles.get(turns[i]["speaker"]) == "student":
                q = b.get("quote") if text_in_turn(b.get("quote", ""), turns[i]["text"]) else None
                ev.append({"turn": i, "start": turns[i]["start"], "start_ts": fmt_ts(turns[i]["start"]),
                           "speaker_role": "student", "text": turns[i]["text"], "quote": q,
                           "source": "extraction"})
        return ev

    changed = 0
    for c in out.get("criteria", []):
        if c.get("instructor_only") or c.get("suggested_points") is None:
            continue
        behs = by_cid.get(c["criterion_id"], [])
        if not behs:
            continue
        before = c["suggested_points"]
        if c.get("components"):                                   # partial credit: union of components
            ext_met = {}
            for b in behs:
                for comp in b.get("components") or []:
                    ext_met.setdefault(comp["name"], comp)
            for comp in c["components"]:
                if not comp["met"] and comp["name"] in ext_met:
                    e = ext_met[comp["name"]]
                    comp.update(met=True, turn=e["turn"], start=turns[e["turn"]]["start"],
                                quote=e["quote"], source="extraction")
            new = min(sum(1 for comp in c["components"] if comp["met"]), c["max_points"])
        elif before == 0:
            new = c["max_points"]
        else:
            new = before
        if new > before:
            ev = [e for b in behs for e in evidence_from(b)]
            if not ev:
                continue
            seen = {e["turn"] for e in c.get("evidence", [])}
            c["evidence"] = c.get("evidence", []) + [e for e in ev if e["turn"] not in seen]
            c["evidence"].sort(key=lambda e: e["start"])
            c["first_evidence_start"] = c["evidence"][0]["start"]
            c["suggested_points"] = new
            c["points_basis"] = "combined"
            c.setdefault("flags", []).append("points_from_extraction")
            c["needs_review"] = True
            c["confidence"] = "low"
            c.setdefault("confidence_reasons", []).append(
                f"the grader gave {before}; the extraction step found verified student evidence, so "
                f"{new} point(s) were given. Please check")
            changed += 1
    t = out.setdefault("totals", {})
    scored = [c for c in out.get("criteria", []) if not c.get("instructor_only")]
    t["suggested"] = sum(c.get("suggested_points") or 0 for c in scored)
    t["criteria_with_evidence"] = sum(1 for c in scored if c.get("evidence"))
    t["criteria_needing_review"] = sum(1 for c in out.get("criteria", []) if c.get("needs_review"))
    out.setdefault("run", {})["combined_with_extraction"] = True
    out["run"]["combined_changes"] = changed
    return out


def grade(anon_id: str, model: str = DEFAULT_MODEL, base_url: str = DEFAULT_BASE_URL,
          num_ctx: int = DEFAULT_NUM_CTX, seed: int = DEFAULT_SEED,
          only: set[str] | None = None, update_db: bool = True, llm=None,
          out_dir: Path | None = None, combine: bool | None = None) -> Path:
    """`llm(messages, schema) -> (json, usage)` can be injected for tests.
    `out_dir` writes the result somewhere other than data/results (used by model_selection.py)."""
    if update_db:
        get_recording(anon_id)
        update_status(anon_id, GRADING)
    started = time.perf_counter()
    try:
        turns = load_diarized(anon_id)["turns"]
        sha = transcript_sha256(turns)
        m_path = MATCHES_DIR / f"{anon_id}.json"
        if not m_path.exists():
            raise FileNotFoundError(f"Missing {m_path}. Run semantic_matching.py {anon_id} first.")
        matches = read_json(m_path)
        if matches["source"]["transcript_sha256"] != sha:
            raise ValueError(f"{m_path} was made from a different transcript. Re-run semantic_matching.py {anon_id}.")
        roles, role_confident = matches["roles"], bool(matches.get("role_confident", True))

        extraction, warnings = None, []
        e_path = common.ENTITIES_DIR / f"{anon_id}.json"
        if e_path.exists():
            ext = read_json(e_path)
            if (ext.get("source") or {}).get("transcript_sha256") == sha:
                extraction = ext
            else:
                warnings.append("extraction file ignored: it was made from a different transcript")
        else:
            warnings.append("no extraction file: graded without medication context or extraction cross-check")
        found_by_extraction = ({b["criterion_id"] for b in extraction.get("behaviours", [])}
                               if extraction else None)

        rubric = load_rubric()
        partial = load_partial_credit(rubric)
        med_ctx = medication_context(extraction, anon_id)
        cands = {c["criterion_id"]: c["candidates"] for c in matches["criteria"]}

        if llm is None:
            check_ollama(base_url, model)

            def llm(messages, schema):
                return call_ollama(messages, schema, model=model, base_url=base_url,
                                   num_ctx=num_ctx, seed=seed, max_output_tokens=GRADER_MAX_OUTPUT_TOKENS)

        # Re-grading only some criteria (--criteria) keeps the other criteria from the previous
        # result for the SAME transcript, so a quick fix does not cost a 50-minute full run.
        out_path = Path(out_dir or RESULTS_DIR) / f"{anon_id}.json"
        previous, prev_by_id = None, {}
        if only and out_path.exists():
            prev = read_json(out_path)
            if (prev.get("source") or {}).get("transcript_sha256") == sha and prev.get("run"):
                previous = prev
                prev_by_id = {c["criterion_id"]: c for c in prev.get("criteria", [])}

        criteria_out, usage, calls, graded_now = [], [], 0, 0
        failed_calls: list[dict] = []
        suggested_total = max_scorable = max_total = 0
        to_grade = [c for c in rubric["criteria"] if c["criterion_id"] not in EXCLUDED_CRITERIA
                    and (not only or c["criterion_id"] in only)]
        for crit in rubric["criteria"]:
            cid, max_pts = crit["criterion_id"], crit["max_score"]
            max_total += max_pts
            base = {"criterion_id": cid, "name": crit.get("name", ""),
                    "description": crit.get("description", ""), "max_points": max_pts}
            if cid in EXCLUDED_CRITERIA:
                criteria_out.append({**base, "instructor_only": True, "suggested_points": None,
                                     "evidence": [], "first_evidence_start": None,
                                     "confidence": None, "needs_review": False,
                                     "feedback": "", "justification": "Judged by the instructor only."})
                continue
            max_scorable += max_pts
            if only and cid not in only:
                if cid in prev_by_id:
                    kept = {**prev_by_id[cid]}
                    kept.setdefault("prompt_version", previous["run"].get("prompt_version"))
                    kept.setdefault("model", previous["run"].get("model"))
                    criteria_out.append(kept)
                    suggested_total += kept.get("suggested_points") or 0
                continue
            comps = partial.get(cid)
            ext_found = None if found_by_extraction is None else cid in found_by_extraction
            cand_turns = sorted({c["turn"] for c in cands.get(cid, [])})
            t0 = time.perf_counter()
            if not cand_turns:
                res = not_observed(crit, comps, ext_found)
            else:
                excerpt, shown = build_excerpt(turns, roles, cand_turns)
                calls += 1
                try:
                    raw, use = llm(build_messages(crit, comps, excerpt, med_ctx), grader_schema(crit, comps))
                except RuntimeError as exc:          # cut-off or invalid JSON: lose this criterion, not the recording
                    failed_calls.append({"criterion_id": cid, "error": str(exc)[:200]})
                    res = grader_failed(crit, comps, str(exc))
                else:
                    usage.append({"criterion_id": cid, **(use or {})})
                    res = verify(raw, crit, comps, turns, roles, shown, ext_found, role_confident)
            res["candidates_considered"] = len(cand_turns)
            res["seconds"] = round(time.perf_counter() - t0, 1)
            res["prompt_version"], res["model"] = GRADER_PROMPT_VERSION, model
            suggested_total += res["suggested_points"]
            criteria_out.append({**base, "instructor_only": False, **res})
            graded_now += 1
            done = graded_now
            print(f"  [{done}/{len(to_grade)}] {cid}: {res['suggested_points']}/{max_pts} "
                  f"({res['confidence']}{', review' if res['needs_review'] else ''}) {res['seconds']}s",
                  flush=True)

        declared = rubric.get("total_points")
        if declared is not None and declared != max_total:
            warnings.append(f"rubric.json says total_points={declared} but its criteria add up to {max_total}.")
        if not role_confident:
            warnings.append(f"Student speaker was guessed ({matches.get('role_source')}). Check the roles.")
        if only and previous:
            warnings.append(f"Re-graded only {', '.join(sorted(only))} (prompt {GRADER_PROMPT_VERSION}); the other "
                            f"criteria are kept from the result of {previous.get('graded_at')} "
                            f"(prompt {previous['run'].get('prompt_version')}).")
        elif only:
            warnings.append(f"Only some criteria were graded: {', '.join(sorted(only))}. Totals are incomplete.")

        entities = (extraction or {}).get("entities", [])
        result = {
            "id": anon_id,
            "results_version": RESULTS_VERSION,
            "graded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rubric_id": rubric.get("rubric_id"),
            "source": {"transcript_sha256": sha, "matches_file": m_path.name,
                       "embedding_model": matches["run"].get("embedding_model"),
                       "extraction_file": e_path.name if extraction else None},
            "run": {"backend": "ollama", "model": model, "temperature": 0, "seed": seed,
                    "num_ctx": num_ctx, "prompt_version": GRADER_PROMPT_VERSION, "llm_calls": calls,
                    "usage": usage, "seconds": round(time.perf_counter() - started, 1)},
            "roles": roles, "role_confident": role_confident,
            "totals": {
                "suggested": suggested_total,
                "max_ai_scorable": max_scorable,
                "max_checklist": max_total,
                "criteria_with_evidence": sum(1 for c in criteria_out if c.get("evidence")),
                "criteria_needing_review": sum(1 for c in criteria_out if c.get("needs_review")),
                "instructor_only": [c["criterion_id"] for c in criteria_out if c["instructor_only"]],
            },
            "partial_credit_criteria": sorted(partial),
            "criteria": criteria_out,
            "entities_for_review": [e["id"] for e in entities
                                    if e.get("flags") or (e.get("normalized") or {}).get("needs_review")],
            "warnings": warnings,
        }
        if failed_calls:
            result["run"]["failed_calls"] = failed_calls
            warnings.append(f"The grader gave no usable answer for {len(failed_calls)} criteria "
                            f"({', '.join(f['criterion_id'] for f in failed_calls)}); they are scored 0 and flagged.")
        if only:
            result["run"]["regraded_criteria"] = sorted(only)
        if COMBINE_WITH_EXTRACTION if combine is None else combine:
            result = combine_with_extraction(result, extraction, turns)
        write_json(out_path, result)
        if update_db:
            update_status(anon_id, GRADED)
        t = result["totals"]
        print(f"{anon_id}: suggested {t['suggested']}/{t['max_ai_scorable']} AI-scorable points, "
              f"{t['criteria_needing_review']} to review, {calls} LLM calls, "
              f"{result['run']['seconds']}s -> {out_path}")
        return out_path
    except Exception as exc:
        if update_db:
            try:
                update_status(anon_id, FAILED, error=f"grading: {exc}"[:500])
            except Exception as status_error:
                print(f"Warning: could not update failure status: {status_error}", file=sys.stderr)
        raise


def combine_existing(anon_id: str, in_dir: Path | None = None, out_dir: Path | None = None) -> Path:
    """Apply the combined decision to an already graded result (no LLM calls)."""
    src = Path(in_dir or RESULTS_DIR) / f"{anon_id}.json"
    if not src.exists():
        raise FileNotFoundError(f"Missing {src}. Grade {anon_id} first.")
    res = read_json(src)
    if (res.get("run") or {}).get("combined_with_extraction"):
        print(f"{anon_id}: already combined")
    e_path = common.ENTITIES_DIR / f"{anon_id}.json"
    ext = read_json(e_path) if e_path.exists() else None
    out = combine_with_extraction(res, ext, load_diarized(anon_id)["turns"])
    dst = Path(out_dir or in_dir or RESULTS_DIR) / f"{anon_id}.json"
    write_json(dst, out)
    print(f"{anon_id}: combined: {out['run'].get('combined_changes', 0)} criteria raised, "
          f"suggested {out['totals']['suggested']}/{out['totals'].get('max_ai_scorable')} -> {dst}")
    return dst


def dry_run(anon_id: str, only: set[str] | None) -> None:
    turns = load_diarized(anon_id)["turns"]
    matches = read_json(MATCHES_DIR / f"{anon_id}.json")
    rubric = load_rubric()
    partial = load_partial_credit(rubric)
    e_path = common.ENTITIES_DIR / f"{anon_id}.json"
    med_ctx = medication_context(read_json(e_path) if e_path.exists() else None, anon_id)
    by_id = {c["criterion_id"]: c for c in rubric["criteria"]}
    for c in matches["criteria"]:
        cid = c["criterion_id"]
        if only and cid not in only:
            continue
        turns_ = sorted({x["turn"] for x in c["candidates"]})
        if not turns_:
            print(f"\n=== {cid}: no candidates -> 0 points, no LLM call")
            continue
        excerpt, _ = build_excerpt(turns, matches["roles"], turns_)
        msgs = build_messages(by_id[cid], partial.get(cid), excerpt, med_ctx)
        print(f"\n{'=' * 20} {cid} {'=' * 20}\n{msgs[1]['content']}")
        print("schema:", json.dumps(grader_schema(by_id[cid], partial.get(cid))))


def main() -> None:
    p = argparse.ArgumentParser(description="Step 8: evidence-grounded LLM grading.")
    p.add_argument("anon_id", nargs="?", help="e.g. OSCE_0001")
    p.add_argument("--all", action="store_true", help="every recording that has semantic matches")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--criteria", default=None, help="comma-separated subset, e.g. C05,C16")
    p.add_argument("--dry-run", action="store_true", help="print the prompts and exit")
    p.add_argument("--combine", action="store_true",
                   help="also give points the extraction step found with verified student evidence (flagged)")
    p.add_argument("--combine-existing", action="store_true",
                   help="apply --combine to the EXISTING data/results file (no grading, takes seconds)")
    args = p.parse_args()
    if args.all == bool(args.anon_id):
        p.error("give one recording id, or --all")
    only = {c.strip().upper() for c in args.criteria.split(",")} if args.criteria else None
    ids = sorted(f.stem for f in MATCHES_DIR.glob("*.json")) if args.all else [args.anon_id]
    for rid in ids:
        if args.dry_run:
            dry_run(rid, only)
        else:
            if args.combine_existing:
                combine_existing(rid)
            else:
                grade(rid, args.model, args.base_url, args.num_ctx, args.seed, only,
                      combine=True if args.combine else None)


if __name__ == "__main__":
    main()
