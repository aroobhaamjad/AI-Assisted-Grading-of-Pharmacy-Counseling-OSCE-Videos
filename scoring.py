"""
scoring.py -- RULE-BASED BASELINE scorer: extraction file -> suggested rubric scores.

The main grader is now grading.py (Stage 8, evidence-grounded LLM grading). This file is
kept as a simple, predictable baseline so the two can be compared during evaluation.

    python scoring.py OSCE_0001            # one recording
    python scoring.py --all                # every file in data/entities
    python scoring.py OSCE_0001 --force    # score even if the transcript changed since extraction

Reads   data/entities/<id>.json   (extraction.py output)
        data/diarized/<id>.json   (to find the start time of each piece of evidence)
        data/rubric/rubric.json
        data/rubric/partial_credit.json (optional)
Writes  data/results_rule_based/<id>.json

Rules (kept deliberately simple so an instructor can predict them):
  * A criterion the AI found evidence for  -> suggested points = the criterion's maximum.
  * A criterion with no evidence           -> suggested points = 0.
  * Exception: criteria listed in data/rubric/partial_credit.json are worth one point per
    component (for example C11: brand name, generic name). Each component the AI reports must
    have its own verified quote from the student. Points = components covered.
    If the AI found the criterion but no component could be verified, points = 0 and the
    criterion is marked needs_review. Extraction files made before prompt v3 have no component
    data: those criteria fall back to full points, with a warning.
  * Criteria that are NOT in partial_credit.json are all-or-nothing (0 or the maximum).
  * Criteria in EXCLUDED_CRITERIA (C28, information accuracy) are instructor-only: no suggestion.
  * Evidence the extraction step flagged (quote not verbatim, said by the patient, repaired turn
    number) still counts, but the criterion is marked needs_review so the instructor looks at it.
  * The instructor can always change any suggested score.
  * The -19 point penalty for harmful information is never applied here: it is the instructor's call.
The maximum total is computed from the criteria, not read from rubric.json's "total_points".
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone

from partial_credit import load_partial_credit
from common import (
    ENTITIES_DIR, EXCLUDED_CRITERIA, STORAGE,
    load_diarized, load_rubric, read_json, transcript_sha256, write_json,
)

RESULTS_DIR = STORAGE / "results_rule_based"   # grading.py (the LLM grader) writes data/results
RESULTS_VERSION = "1.0"


def score_recording(anon_id: str, force: bool = False,
                    entities_dir=None, diarized_dir=None, rubric_path=None) -> dict:
    ent_path = (entities_dir or ENTITIES_DIR) / f"{anon_id}.json"
    if not ent_path.exists():
        raise FileNotFoundError(f"Missing extraction file: {ent_path}. Run extraction.py {anon_id} first.")
    extraction = read_json(ent_path)
    diarized = load_diarized(anon_id, diarized_dir)
    rubric = load_rubric(rubric_path)
    turns = diarized["turns"]
    partial = load_partial_credit(rubric)

    # The extraction file refers to turns by position, so it must belong to this exact transcript.
    warnings: list[str] = []
    stored_sha = (extraction.get("source") or {}).get("transcript_sha256")
    current_sha = transcript_sha256(turns)
    if stored_sha and stored_sha != current_sha:
        msg = (f"{anon_id}: the diarized transcript changed after extraction ran, so turn numbers may point "
               "at the wrong sentences. Re-run extraction.py")
        if not force:
            raise ValueError(msg + " (or use --force to score anyway).")
        warnings.append(msg + ". Scored anyway because of --force.")

    by_criterion: dict[str, list[dict]] = {}
    for b in extraction.get("behaviours", []):
        by_criterion.setdefault(b["criterion_id"], []).append(b)

    criteria_out = []
    suggested_total = 0
    max_scorable = 0
    max_total = 0
    for crit in rubric["criteria"]:
        cid, max_pts = crit["criterion_id"], crit["max_score"]
        max_total += max_pts
        item = {"criterion_id": cid, "name": crit.get("name", ""), "description": crit.get("description", ""),
                "max_points": max_pts}
        if cid in EXCLUDED_CRITERIA:
            item.update(instructor_only=True, suggested_points=None, evidence=[],
                        first_evidence_start=None, needs_review=False)
            criteria_out.append(item)
            continue

        max_scorable += max_pts
        evidence = []
        for b in by_criterion.get(cid, []):
            ids = [i for i in b.get("turn_ids", []) if 0 <= i < len(turns)]
            evidence.append({
                "behaviour_id": b.get("id"),
                "quote": b.get("quote", ""),
                "turn_ids": ids,
                "start": min((turns[i]["start"] for i in ids), default=None),
                "flags": list(b.get("flags", [])),
            })
        evidence.sort(key=lambda e: (e["start"] is None, e["start"] or 0.0))
        found = bool(evidence)
        needs_review = any(e["flags"] for e in evidence)
        basis, components = "evidence", None
        suggested = max_pts if found else 0
        if cid in partial and found:
            behs = by_criterion[cid]
            if any("components" not in b for b in behs):
                basis = "evidence (no component data: extraction file is older than prompt v3)"
                warnings.append(f"{anon_id} {cid}: no component data in the extraction file, so full points were "
                                "suggested. Re-run extraction.py to get partial credit.")
            else:
                met = {}
                for b in behs:
                    for comp in b["components"]:
                        if comp["name"] in partial[cid] and comp["name"] not in met:
                            met[comp["name"]] = comp
                components = [
                    {"name": n, "met": n in met, "turn": met[n]["turn"] if n in met else None,
                     "start": turns[met[n]["turn"]]["start"] if n in met else None,
                     "quote": met[n]["quote"] if n in met else None}
                    for n in partial[cid]
                ]
                suggested = min(len(met), max_pts)
                basis = "components"
                if suggested == 0:          # found, but nothing could be verified: do not guess
                    needs_review = True
        suggested_total += suggested
        item.update(
            instructor_only=False,
            suggested_points=suggested,
            points_basis=basis,
            components=components,
            evidence=evidence,
            first_evidence_start=evidence[0]["start"] if found else None,
            needs_review=needs_review,
        )
        criteria_out.append(item)

    entities = extraction.get("entities", [])
    review_entities = [e["id"] for e in entities
                       if e.get("flags") or (e.get("normalized") or {}).get("needs_review")]

    declared = rubric.get("total_points")
    if declared is not None and declared != max_total:
        warnings.append(f"rubric.json says total_points={declared} but its criteria add up to {max_total}. "
                        f"Using {max_total}.")

    run = extraction.get("run", {})
    result = {
        "id": anon_id,
        "results_version": RESULTS_VERSION,
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rubric_id": rubric.get("rubric_id"),
        "source": {
            "entities_file": ent_path.name,
            "transcript_sha256": current_sha,
            "extraction_model": run.get("model"),
            "prompt_version": run.get("prompt_version"),
        },
        "totals": {
            "suggested": suggested_total,
            "max_ai_scorable": max_scorable,
            "max_checklist": max_total,
            "criteria_with_evidence": sum(1 for c in criteria_out if c["evidence"]),
            "criteria_needing_review": sum(1 for c in criteria_out if c["needs_review"]),
            "instructor_only": [c["criterion_id"] for c in criteria_out if c["instructor_only"]],
        },
        "partial_credit_criteria": sorted(partial),
        "criteria": criteria_out,
        "entities_for_review": review_entities,
        "warnings": warnings,
    }
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Suggest rubric scores from extraction output")
    p.add_argument("anon_id", nargs="?", help="e.g. OSCE_0001")
    p.add_argument("--all", action="store_true", help="score every file in data/entities")
    p.add_argument("--force", action="store_true", help="score even if the transcript changed")
    args = p.parse_args()
    if args.all == bool(args.anon_id):
        p.error("give one recording id, or --all")

    ids = sorted(f.stem for f in ENTITIES_DIR.glob("*.json")) if args.all else [args.anon_id]
    if not ids:
        sys.exit(f"No extraction files in {ENTITIES_DIR}.")
    failed = 0
    for rid in ids:
        try:
            res = score_recording(rid, force=args.force)
        except (FileNotFoundError, ValueError) as exc:
            print(f"FAILED {rid}: {exc}")
            failed += 1
            continue
        write_json(RESULTS_DIR / f"{rid}.json", res)
        t = res["totals"]
        print(f"{rid}: suggested {t['suggested']} of {t['max_ai_scorable']} AI-scorable points "
              f"({t['max_checklist']} on the checklist incl. instructor-only {', '.join(t['instructor_only'])}); "
              f"{t['criteria_with_evidence']} criteria with evidence, {t['criteria_needing_review']} to review "
              f"-> {RESULTS_DIR / (rid + '.json')}")
        for w in res["warnings"]:
            print("  warning:", w)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()