"""
evaluate_extraction.py -- Step 6: compare AI extraction with the human gold standard.

    python evaluate_extraction.py --split dev
    python evaluate_extraction.py --split test        # only when you are DONE tuning
    python evaluate_extraction.py --gold-dir data/gold --pred-dir data/entities

Three layers are scored, each with precision / recall / F1:

  1. ENTITIES    - a predicted mention is correct (TP) if a gold mention has the same
                   type, is in the same turn, and the text matches.
                     strict : identical after lower-casing/punctuation/leading-article removal
                     relaxed: strict, OR more than half of the shorter span's words are shared
  2. BEHAVIOURS  - a predicted (criterion, evidence turns) is correct if a gold row has the
                   same criterion and at least one evidence turn in common.
  3. CRITERIA    - per transcript, "was criterion Cxx performed at all?" (yes/no).

plus two diagnostics: medication-normalization agreement (same RxNorm ingredient)
and med_role accuracy on correctly found medications.

Matching is ONE-TO-ONE: each gold item can be claimed by at most one prediction.
Without that, predicting the same drug 5 times would earn 5 true positives.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import common
from common import ENTITY_TYPES, normalize_text, read_json, write_json
from ingestion import ID_PREFIX

RELAXED_OVERLAP = 0.5
_ARTICLES = {"the", "a", "an", "your", "my", "this", "that"}


# ===========================================================================
# metrics
# ===========================================================================
def prf(tp: int, fp: int, fn: int) -> dict:
    """precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = harmonic mean. 0/0 is reported as 0.0."""
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4),
            "recall": round(recall, 4), "f1": round(f1, 4)}


# ===========================================================================
# entity matching
# ===========================================================================
def _tokens(text: str) -> list[str]:
    toks = normalize_text(text).split()
    kept = [t for t in toks if t not in _ARTICLES]
    return kept or toks


def _strict_text(text: str) -> str:
    toks = normalize_text(text).split()
    while toks and toks[0] in {"the", "a", "an", "your", "my"}:
        toks = toks[1:]
    return " ".join(toks)


def _overlap(a: str, b: str) -> float:
    sa, sb = set(_tokens(a)), set(_tokens(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / min(len(sa), len(sb))


def match_entities(gold: list[dict], pred: list[dict], mode: str) -> tuple[list, list, list]:
    """Return (pairs, unmatched_gold_indices, unmatched_pred_indices).
    pairs = [(gold_idx, pred_idx, 'strict'|'relaxed'), ...]"""
    if mode not in ("strict", "relaxed"):
        raise ValueError("mode must be 'strict' or 'relaxed'")
    used_g, used_p, pairs = set(), set(), []

    # pass 1: exact agreement
    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):
            if pi in used_p:
                continue
            if (g["type"], g["turn"], _strict_text(g["text"])) == (p["type"], p["turn"], _strict_text(p["text"])):
                pairs.append((gi, pi, "strict")); used_g.add(gi); used_p.add(pi)
                break

    # pass 2: overlapping spans, best overlap first
    if mode == "relaxed":
        cands = []
        for gi, g in enumerate(gold):
            if gi in used_g:
                continue
            for pi, p in enumerate(pred):
                if pi in used_p or g["type"] != p["type"] or g["turn"] != p["turn"]:
                    continue
                ov = _overlap(g["text"], p["text"])
                if ov > RELAXED_OVERLAP:
                    cands.append((-ov, gi, pi))
        for _, gi, pi in sorted(cands):
            if gi not in used_g and pi not in used_p:
                pairs.append((gi, pi, "relaxed")); used_g.add(gi); used_p.add(pi)

    return (pairs,
            [i for i in range(len(gold)) if i not in used_g],
            [i for i in range(len(pred)) if i not in used_p])


def match_behaviours(gold: list[dict], pred: list[dict]) -> tuple[list, list, list]:
    """Same criterion + shared evidence turn; best Jaccard overlap first; one-to-one."""
    cands = []
    for gi, g in enumerate(gold):
        gs = set(g["turn_ids"])
        for pi, p in enumerate(pred):
            if g["criterion_id"] != p["criterion_id"]:
                continue
            ps = set(p["turn_ids"])
            if gs & ps:
                cands.append((-len(gs & ps) / len(gs | ps), gi, pi))
    used_g, used_p, pairs = set(), set(), []
    for _, gi, pi in sorted(cands):
        if gi not in used_g and pi not in used_p:
            pairs.append((gi, pi)); used_g.add(gi); used_p.add(pi)
    return (pairs,
            [i for i in range(len(gold)) if i not in used_g],
            [i for i in range(len(pred)) if i not in used_p])


# ===========================================================================
# the evaluation
# ===========================================================================
def _add(counter: dict, key, tp=0, fp=0, fn=0) -> None:
    c = counter[key]
    c[0] += tp; c[1] += fp; c[2] += fn


def _summarize(counter: dict) -> dict:
    return {k: prf(*v) for k, v in sorted(counter.items())}


def _macro_f1(per_key: dict) -> float:
    scored = [m["f1"] for m in per_key.values() if (m["tp"] + m["fn"]) > 0]   # only keys that have gold
    return round(sum(scored) / len(scored), 4) if scored else 0.0


def evaluate(gold_by_id: dict, pred_by_id: dict, normalizer=None) -> tuple[dict, list[dict]]:
    """Core scoring. `normalizer(gold_canonical) -> set of ingredient rxcuis` is optional."""
    ent = {m: defaultdict(lambda: [0, 0, 0]) for m in ("strict", "relaxed")}
    beh = defaultdict(lambda: [0, 0, 0])
    crit = defaultdict(lambda: [0, 0, 0])
    errors: list[dict] = []
    role_total = role_correct = 0
    norm = {"scored": 0, "agree": 0, "pred_unresolved": 0, "gold_unresolved": 0, "no_canonical": 0}

    for tid in sorted(gold_by_id):
        g, p = gold_by_id[tid], pred_by_id[tid]
        g_ent, p_ent = g["entities"], p["entities"]

        for mode in ("strict", "relaxed"):
            pairs, miss_g, extra_p = match_entities(g_ent, p_ent, mode)
            for gi, pi, _ in pairs:
                _add(ent[mode], g_ent[gi]["type"], tp=1)
            for gi in miss_g:
                _add(ent[mode], g_ent[gi]["type"], fn=1)
            for pi in extra_p:
                _add(ent[mode], p_ent[pi]["type"], fp=1)

            if mode == "relaxed":
                for gi, pi, kind in pairs:
                    if kind == "relaxed":
                        errors.append({"id": tid, "layer": "entity", "error": "BOUNDARY", "type": g_ent[gi]["type"],
                                       "turn": g_ent[gi]["turn"], "gold": g_ent[gi]["text"], "pred": p_ent[pi]["text"]})
                for gi in miss_g:
                    errors.append({"id": tid, "layer": "entity", "error": "FN", "type": g_ent[gi]["type"],
                                   "turn": g_ent[gi]["turn"], "gold": g_ent[gi]["text"], "pred": ""})
                for pi in extra_p:
                    errors.append({"id": tid, "layer": "entity", "error": "FP", "type": p_ent[pi]["type"],
                                   "turn": p_ent[pi]["turn"], "gold": "", "pred": p_ent[pi]["text"]})
                # diagnostics on correctly found medications
                for gi, pi, _ in pairs:
                    if g_ent[gi]["type"] != "MEDICATION":
                        continue
                    role_total += 1
                    role_correct += int(g_ent[gi].get("med_role") == p_ent[pi].get("med_role"))
                    if normalizer is not None:
                        canon = g_ent[gi].get("canonical")
                        if not canon:
                            norm["no_canonical"] += 1; continue
                        gold_ids = normalizer(canon)
                        pred_ids = {i["rxcui"] for i in ((p_ent[pi].get("normalized") or {}).get("ingredients") or [])}
                        if not gold_ids:
                            norm["gold_unresolved"] += 1; continue
                        norm["scored"] += 1
                        if not pred_ids:
                            norm["pred_unresolved"] += 1
                        norm["agree"] += int(gold_ids == pred_ids)

        # behaviours (evidence-level)
        g_b, p_b = g["behaviours"], p["behaviours"]
        pairs, miss_g, extra_p = match_behaviours(g_b, p_b)
        for gi, pi in pairs:
            _add(beh, g_b[gi]["criterion_id"], tp=1)
        for gi in miss_g:
            _add(beh, g_b[gi]["criterion_id"], fn=1)
            errors.append({"id": tid, "layer": "behaviour", "error": "FN", "type": g_b[gi]["criterion_id"],
                           "turn": ",".join(map(str, g_b[gi]["turn_ids"])), "gold": g_b[gi]["quote"], "pred": ""})
        for pi in extra_p:
            _add(beh, p_b[pi]["criterion_id"], fp=1)
            errors.append({"id": tid, "layer": "behaviour", "error": "FP", "type": p_b[pi]["criterion_id"],
                           "turn": ",".join(map(str, p_b[pi]["turn_ids"])), "gold": "", "pred": p_b[pi]["quote"]})

        # criterion presence (transcript-level yes/no)
        g_set, p_set = {b["criterion_id"] for b in g_b}, {b["criterion_id"] for b in p_b}
        for cid in g_set | p_set:
            _add(crit, cid, tp=int(cid in g_set and cid in p_set),
                 fp=int(cid in p_set and cid not in g_set), fn=int(cid in g_set and cid not in p_set))

    def overall(counter):
        tot = [sum(v[i] for v in counter.values()) for i in range(3)]
        return prf(*tot)

    report = {
        "n_transcripts": len(gold_by_id),
        "entities": {m: {"micro": overall(ent[m]), "macro_f1": _macro_f1(_summarize(ent[m])),
                         "per_type": _summarize(ent[m])} for m in ("strict", "relaxed")},
        "behaviours": {"micro": overall(beh), "macro_f1": _macro_f1(_summarize(beh)), "per_criterion": _summarize(beh)},
        "criteria_presence": {"micro": overall(crit), "macro_f1": _macro_f1(_summarize(crit)), "per_criterion": _summarize(crit)},
        "med_role_accuracy": {"n": role_total, "correct": role_correct,
                              "accuracy": round(role_correct / role_total, 4) if role_total else None},
        "medication_normalization": None if normalizer is None else {
            **norm, "accuracy": round(norm["agree"] / norm["scored"], 4) if norm["scored"] else None},
    }
    return report, errors


# ===========================================================================
# loading + reporting
# ===========================================================================
def _load_dir(directory: Path) -> dict[str, dict]:
    pattern = re.compile(rf"^{re.escape(ID_PREFIX)}_\d+$")
    return {p.stem: read_json(p) for p in sorted(Path(directory).glob("*.json")) if pattern.match(p.stem)}


def select_pairs(gold: dict, pred: dict, ids_filter: set[str] | None) -> tuple[list[str], list[str]]:
    """IDs present in both, with matching transcript fingerprints. Returns (ids, warnings)."""
    warnings, ids = [], []
    for tid in sorted(gold):
        if ids_filter is not None and tid not in ids_filter:
            continue
        if tid not in pred:
            warnings.append(f"{tid}: gold exists but no AI extraction - skipped (run extraction.py {tid})")
        elif gold[tid]["source"]["transcript_sha256"] != pred[tid]["source"]["transcript_sha256"]:
            warnings.append(f"{tid}: gold and AI output were made from DIFFERENT transcripts - skipped")
        else:
            ids.append(tid)
    for tid in sorted(pred):
        if tid not in gold and (ids_filter is None or tid in ids_filter):
            warnings.append(f"{tid}: AI extraction exists but not annotated - not scored")
    return ids, warnings


def print_report(report: dict) -> None:
    def line(name, m):
        print(f"  {name:<18}{m['tp']:>4}{m['fp']:>5}{m['fn']:>5}   P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}")

    print(f"\nTranscripts scored: {report['n_transcripts']}")
    for mode in ("strict", "relaxed"):
        e = report["entities"][mode]
        print(f"\nENTITIES ({mode})            TP   FP   FN")
        for t in ENTITY_TYPES:
            if t in e["per_type"]:
                line(t, e["per_type"][t])
        line("MICRO (all)", e["micro"])
        print(f"  macro-F1 over types with gold: {e['macro_f1']:.3f}")
    b = report["behaviours"]
    print("\nBEHAVIOURS (criterion + evidence turn)   TP   FP   FN")
    line("MICRO (all)", b["micro"])
    print(f"  macro-F1 over criteria with gold: {b['macro_f1']:.3f}")
    c = report["criteria_presence"]
    print("\nCRITERION PRESENCE (yes/no per transcript)")
    line("MICRO (all)", c["micro"])
    r = report["med_role_accuracy"]
    print(f"\nmed_role accuracy on correctly found medications: {r['correct']}/{r['n']}")
    n = report["medication_normalization"]
    if n is not None:
        print(f"RxNorm ingredient agreement: {n['agree']}/{n['scored']} scored "
              f"({n['no_canonical']} without gold canonical, {n['gold_unresolved']} gold unresolved, "
              f"{n['pred_unresolved']} AI unresolved)")


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate AI extraction against human gold annotations.")
    p.add_argument("--gold-dir", default=str(common.GOLD_DIR))
    p.add_argument("--pred-dir", default=str(common.ENTITIES_DIR))
    p.add_argument("--split", choices=["dev", "test", "all"], default="all")
    p.add_argument("--out-dir", default=str(common.EVAL_DIR))
    p.add_argument("--no-normalization", action="store_true", help="skip RxNorm lookups for gold canonical names")
    args = p.parse_args()

    gold, pred = _load_dir(args.gold_dir), _load_dir(args.pred_dir)
    ids_filter = None
    if args.split != "all":
        split_path = Path(args.gold_dir) / "split.json"
        if not split_path.exists():
            sys.exit(f"{split_path} not found. Run: python annotation.py sample --n <N>")
        ids_filter = set(read_json(split_path)[args.split])
    if args.split == "test":
        print("REMINDER: this is the held-out TEST set. Do not change prompts/thresholds based on these numbers.")

    ids, warnings = select_pairs(gold, pred, ids_filter)
    for w in warnings:
        print("warning:", w, file=sys.stderr)
    if not ids:
        sys.exit("Nothing to evaluate: no transcript has both a gold file and an AI extraction.")

    normalizer = None
    if not args.no_normalization:
        try:
            from grounding import RxNormClient, RxNormUnavailable, ground_term, load_glossary
            client, glossary = RxNormClient(), load_glossary()

            def normalizer(canonical: str) -> set[str]:
                res = ground_term(canonical, client, glossary)
                return {i["rxcui"] for i in res["ingredients"] if i.get("rxcui")}
            normalizer("test")           # fail now (not mid-report) if RxNav is unreachable
        except Exception as exc:         # noqa: BLE001 - report and continue without normalization
            print(f"warning: skipping medication-normalization metric ({exc})", file=sys.stderr)
            normalizer = None

    report, errors = evaluate({i: gold[i] for i in ids}, {i: pred[i] for i in ids}, normalizer)
    report["config"] = {
        "ids": ids, "split": args.split, "relaxed_overlap": RELAXED_OVERLAP,
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "models": sorted({pred[i].get("run", {}).get("model", "human annotation") for i in ids}),
        "prompt_versions": sorted({pred[i].get("run", {}).get("prompt_version", "n/a") for i in ids}),
    }
    print_report(report)

    out_dir = Path(args.out_dir)
    stamp = f"{args.split}"
    write_json(out_dir / f"extraction_eval_{stamp}.json", report)
    err_path = out_dir / f"extraction_errors_{stamp}.csv"
    err_path.parent.mkdir(parents=True, exist_ok=True)
    with err_path.open("w", newline="", encoding="utf-8-sig") as f:      # utf-8-sig: opens cleanly in Excel
        w = csv.DictWriter(f, fieldnames=["id", "layer", "error", "type", "turn", "gold", "pred"])
        w.writeheader()
        w.writerows(errors)
    print(f"\nSaved: {out_dir / f'extraction_eval_{stamp}.json'}\n       {err_path}  ({len(errors)} rows to study)")


if __name__ == "__main__":
    main()