"""
evaluate_matching.py -- Step 7 evaluation: criterion -> evidence links vs. the human gold standard.

    python evaluate_matching.py --split dev      # use this to tune --top-k / --min-similarity
    python evaluate_matching.py --split test     # only when you are DONE tuning

Gold = data/gold/<id>.json (annotation.py load): rows of (criterion_id, evidence turn_ids).

Two layers are scored, both at the level of "evidence rows":

  1. RETRIEVED  (data/semantic_matches/<id>.json, Step 7 output)
       recall     = gold rows with at least one evidence turn among the criterion's candidates
       precision  = candidate turns that are an evidence turn of a gold row of that criterion
       recall@k   = recall using only the k most similar embedding candidates (k = 1, 3, 5, 10),
                    i.e. how big top_k has to be. High recall matters most here: the grader
                    can reject a wrong candidate, but it can never see a missed one.
  2. VALIDATED  (data/results/<id>.json, Step 8 output: the turns the grader cited as evidence)
       the same precision / recall / F1, after the grader's semantic validation.

C28 is excluded (not annotated, instructor-only).
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import common
from common import read_json, write_json
from ingestion import ID_PREFIX, STORAGE

MATCHES_DIR = STORAGE / "semantic_matches"
RESULTS_DIR = STORAGE / "results"
KS = (1, 3, 5, 10)


def prf(tp_gold: int, n_gold: int, tp_pred: int, n_pred: int) -> dict:
    """recall counted over gold rows, precision over predicted turns (they are different units)."""
    recall = tp_gold / n_gold if n_gold else 0.0
    precision = tp_pred / n_pred if n_pred else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"gold_rows": n_gold, "gold_rows_found": tp_gold, "predicted_turns": n_pred,
            "predicted_turns_correct": tp_pred, "precision": round(precision, 4),
            "recall": round(recall, 4), "f1": round(f1, 4)}


def score(gold_rows: dict[str, list[set[int]]], predicted: dict[str, set[int]], counters: dict) -> list[dict]:
    """Update counters[cid] = [tp_gold, n_gold, tp_pred, n_pred]; return missed rows."""
    missed = []
    for cid in set(gold_rows) | set(predicted):
        rows, pred = gold_rows.get(cid, []), predicted.get(cid, set())
        gold_turns = set().union(*rows) if rows else set()
        c = counters[cid]
        found = [r for r in rows if r & pred]
        c[0] += len(found)
        c[1] += len(rows)
        c[2] += len(pred & gold_turns)
        c[3] += len(pred)
        missed += [{"criterion_id": cid, "gold_turns": sorted(r)} for r in rows if not r & pred]
    return missed


def summarize(counters: dict) -> dict:
    tot = [sum(v[i] for v in counters.values()) for i in range(4)]
    return {"micro": prf(*tot), "per_criterion": {k: prf(*v) for k, v in sorted(counters.items())}}


def _load(directory: Path) -> dict[str, dict]:
    pat = re.compile(rf"^{re.escape(ID_PREFIX)}_\d+$")
    return {p.stem: read_json(p) for p in sorted(Path(directory).glob("*.json")) if pat.match(p.stem)}


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate semantic matching (Step 7) and validated evidence (Step 8).")
    p.add_argument("--gold-dir", default=str(common.GOLD_DIR))
    p.add_argument("--split", choices=["dev", "test", "all"], default="all")
    p.add_argument("--out-dir", default=str(common.EVAL_DIR))
    args = p.parse_args()

    gold = _load(args.gold_dir)
    matches, results = _load(MATCHES_DIR), _load(RESULTS_DIR)
    if args.split != "all":
        split_path = Path(args.gold_dir) / "split.json"
        if not split_path.exists():
            sys.exit(f"{split_path} not found. Run: python annotation.py sample --n <N>")
        keep = set(read_json(split_path)[args.split])
        gold = {k: v for k, v in gold.items() if k in keep}
    if args.split == "test":
        print("REMINDER: this is the held-out TEST set. Do not change thresholds based on these numbers.")

    retrieved = defaultdict(lambda: [0, 0, 0, 0])
    at_k = {k: defaultdict(lambda: [0, 0, 0, 0]) for k in KS}
    validated = defaultdict(lambda: [0, 0, 0, 0])
    errors, scored, scored_validated = [], [], []

    for tid, g in sorted(gold.items()):
        sha = g["source"]["transcript_sha256"]
        rows: dict[str, list[set[int]]] = defaultdict(list)
        for b in g["behaviours"]:
            if b["criterion_id"] not in common.EXCLUDED_CRITERIA:
                rows[b["criterion_id"]].append(set(b["turn_ids"]))

        m = matches.get(tid)
        if m is None:
            print(f"warning: {tid}: no semantic_matches file - skipped (run semantic_matching.py {tid})", file=sys.stderr)
        elif m["source"]["transcript_sha256"] != sha:
            print(f"warning: {tid}: matches made from a DIFFERENT transcript than the gold - skipped", file=sys.stderr)
        else:
            scored.append(tid)
            pred = {c["criterion_id"]: {x["turn"] for x in c["candidates"]} for c in m["criteria"]}
            for miss in score(rows, pred, retrieved):
                errors.append({"id": tid, "layer": "retrieved", **miss})
            for k in KS:
                pk = {c["criterion_id"]: {x["turn"] for x in c["candidates"]
                                          if x.get("embedding_rank") and x["embedding_rank"] <= k}
                      for c in m["criteria"]}
                score(rows, pk, at_k[k])

        r = results.get(tid)
        if r is not None and (r.get("source") or {}).get("transcript_sha256") == sha:
            scored_validated.append(tid)
            pred = {c["criterion_id"]: {e["turn"] for e in c.get("evidence", [])}
                    for c in r["criteria"] if not c.get("instructor_only")}
            for miss in score(rows, pred, validated):
                errors.append({"id": tid, "layer": "validated", **miss})

    if not scored and not scored_validated:
        sys.exit("Nothing to evaluate: no transcript has both a gold file and a matches/results file.")

    report = {
        "split": args.split,
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "retrieved": {"ids": scored, **summarize(retrieved),
                      "recall_at_k": {str(k): summarize(at_k[k])["micro"]["recall"] for k in KS}},
        "validated": {"ids": scored_validated, **summarize(validated)},
        "missed_gold_rows": errors,
    }
    if scored:
        runs = {matches[i]["run"]["embedding_model"] for i in scored}
        report["retrieved"]["config"] = {"embedding_models": sorted(runs),
                                         "top_k": sorted({matches[i]["run"]["top_k"] for i in scored}),
                                         "min_similarity": sorted({matches[i]["run"]["min_similarity"] for i in scored})}

    def show(name, block):
        mm = block["micro"]
        print(f"{name:<11} P={mm['precision']:.3f}  R={mm['recall']:.3f}  F1={mm['f1']:.3f}  "
              f"({mm['gold_rows_found']}/{mm['gold_rows']} gold rows found, "
              f"{mm['predicted_turns_correct']}/{mm['predicted_turns']} predicted turns correct)")

    print(f"\nRetrieved: {len(scored)} transcripts   Validated: {len(scored_validated)} transcripts")
    if scored:
        show("RETRIEVED", report["retrieved"])
        print("  recall@k (embedding only): " + "  ".join(f"@{k}={v:.3f}" for k, v in report["retrieved"]["recall_at_k"].items()))
    if scored_validated:
        show("VALIDATED", report["validated"])
    out = Path(args.out_dir) / f"matching_eval_{args.split}.json"
    write_json(out, report)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
