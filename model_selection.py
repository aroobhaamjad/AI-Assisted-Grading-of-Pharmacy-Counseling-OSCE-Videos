"""
model_selection.py -- compare candidate models on the DEV recordings and record the evidence
for choosing one.

    python model_selection.py split --dev OSCE_0001,OSCE_0002,... --test OSCE_0007,...
    python model_selection.py embeddings                 # Stage 7 embedding models   (fast)
    python model_selection.py llm                        # Stage 8 grading LLMs       (slow: run overnight)
    python model_selection.py llm --models llama3.1:8b+combine   # same results + the combined rule (seconds)
    python model_selection.py whisper --models small,medium    # Step 2 ASR size     (optional, slow)
    python model_selection.py whisper --models medium,medium+prompt,medium+hotwords   # with the drug-name list
    python model_selection.py report                     # markdown tables for the document

Rules this tool enforces / follows
  * Candidates are compared on the DEV split only (data/gold/split.json). Use `--split test`
    exactly once at the end, with ONLY the model you chose (`--models <chosen>`).
  * Every candidate gets the same recordings, the same rubric and the same prompts.
  * Each run writes data/evaluations/model_selection_<component>_<split>.json, which the
    Evaluation page of the app shows. "suggested" applies the stated selection rule to the
    numbers; the decision (and its justification) is yours.
  * With a handful of recordings the numbers are noisy: report n with every number.

What each comparison needs
  embeddings : data/diarized/<id>.json + data/gold/<id>.json (annotation.py; Criterion_Evidence sheet)
               metric: recall@k of gold evidence rows (did the right student sentence come out on top?)
  llm        : data/semantic_matches/<id>.json + data/gold/instructor_scores.xlsx (blind instructor grades)
               metric: Cohen's kappa / exact agreement with the instructor, ICC of totals, time
               Each model's results go to data/model_selection/llm/<model>/ (data/results is not touched).
               Already-finished recordings are skipped, so you can stop and resume.
  whisper    : data/audio/<id>.wav + data/gold/transcripts/<id>.txt
               metric: WER, medication recall/F1, processing time
"""
from __future__ import annotations

import argparse
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import common
from common import EXCLUDED_CRITERIA, extractable_criteria, load_diarized, load_rubric, read_json, write_json
from ingestion import ID_PREFIX, STORAGE, get_recording

SELECTION_DIR = STORAGE / "model_selection"
SPLIT_PATH = common.GOLD_DIR / "split.json"
KS = (1, 3, 5, 10)

EMBEDDING_CANDIDATES = [
    "sentence-transformers/all-MiniLM-L6-v2",            # general, small (current default)
    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",   # general, trained for question->passage search
    "NeuML/pubmedbert-base-embeddings",                  # biomedical literature (Apache-2.0)
    "abhinand/MedEmbed-small-v0.1",                      # medical retrieval (Apache-2.0)
    "abhinand/MedEmbed-base-v0.1",                       # medical retrieval (Apache-2.0)
]
LLM_CANDIDATES = ["llama3.1:8b", "qwen2.5:7b", "mistral:7b"]
WHISPER_CANDIDATES = ["small", "medium"]
VERIFICATION_FLAGS = {"unsupported_score", "quote_not_verbatim", "invalid_turns_dropped",
                      "points_missing", "components_dropped", "grader_failed"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def _out(component: str, split: str) -> Path:
    return common.EVAL_DIR / f"model_selection_{component}_{split}.json"


def _merge(component: str, split: str, ids: list[str], new: list[dict]) -> list[dict]:
    """Keep earlier results for models NOT re-run now, but only if they were measured on exactly the
    same recordings (otherwise the comparison would not be fair). Lets you run one model per night."""
    path = _out(component, split)
    if not path.exists():
        return new
    old = read_json(path)
    rerun = {c["model"] for c in new}
    kept = []
    for c in old.get("candidates", []):
        if c["model"] in rerun:
            continue
        if sorted(old.get("ids", [])) == sorted(ids):
            kept.append(c)
        else:
            print(f"note: earlier result for {c['model']} dropped (measured on different recordings)", file=sys.stderr)
    return kept + new


# ===========================================================================
# split
# ===========================================================================
def _parse_ids(text: str) -> list[str]:
    ids = [i.strip().upper() for i in (text or "").split(",") if i.strip()]
    bad = [i for i in ids if not re.fullmatch(rf"{ID_PREFIX}_\d+", i)]
    if bad:
        raise ValueError(f"not recording IDs: {bad}")
    return ids


def make_split(dev: list[str], test: list[str], force: bool = False) -> dict:
    if SPLIT_PATH.exists() and not force:
        raise FileExistsError(f"{SPLIT_PATH} already exists. Changing the split after looking at results "
                              "contaminates the test set; use --force only if you have not evaluated on test yet.")
    overlap = sorted(set(dev) & set(test))
    if overlap:
        raise ValueError(f"in both dev and test: {overlap}")
    if not dev or not test:
        raise ValueError("both --dev and --test need at least one recording")
    for rid in dev + test:
        try:
            get_recording(rid)
        except KeyError:
            raise ValueError(f"{rid} is not registered. Ingest it first (python ingestion.py <file>).")
    split = {"method": "manual", "created_at": now(), "dev": sorted(dev), "test": sorted(test),
             "note": "Recordings already inspected during development were put in dev."}
    write_json(SPLIT_PATH, split)
    return split


def split_ids(split: str) -> list[str] | None:
    """IDs of a split, or None for 'all'."""
    if split == "all":
        return None
    if not SPLIT_PATH.exists():
        raise FileNotFoundError(f"{SPLIT_PATH} not found. Run: python model_selection.py split --dev ... --test ...")
    return sorted(read_json(SPLIT_PATH)[split])


def _choose_ids(split: str, available: set[str], ids_arg: str | None) -> list[str]:
    allowed = split_ids(split)
    ids = sorted(available if allowed is None else available & set(allowed))
    if ids_arg:
        wanted = set(_parse_ids(ids_arg))
        ids = [i for i in ids if i in wanted]
    return ids


# ===========================================================================
# 1. Embedding models (Stage 7)
# ===========================================================================
def _gold_rows(gold: dict) -> dict[str, list[set[int]]]:
    rows: dict[str, list[set[int]]] = {}
    for b in gold["behaviours"]:
        if b["criterion_id"] not in EXCLUDED_CRITERIA:
            rows.setdefault(b["criterion_id"], []).append(set(b["turn_ids"]))
    return rows


def compare_embeddings(models: list[str], split: str = "dev", ids_arg: str | None = None,
                       encoder_factory=None) -> dict:
    from semantic_matching import Encoder, match
    from partial_credit import load_partial_credit

    rubric = load_rubric()
    criteria = extractable_criteria(rubric)
    partial = load_partial_credit(rubric)
    gold_files = {p.stem: p for p in common.GOLD_DIR.glob(f"{ID_PREFIX}_*.json")}
    ids = _choose_ids(split, set(gold_files), ids_arg)
    if not ids:
        raise RuntimeError(f"No {split} recording has a gold annotation file (data/gold/<id>.json). "
                           "Annotate with annotation.py first.")

    data = []
    for rid in ids:
        gold = read_json(gold_files[rid])
        turns = load_diarized(rid)["turns"]
        if gold["source"]["transcript_sha256"] != common.transcript_sha256(turns):
            print(f"warning: {rid}: gold was made from a different transcript - skipped", file=sys.stderr)
            continue
        student = gold["student_speaker"]
        roles = {t["speaker"]: ("student" if t["speaker"] == student else "patient") for t in turns}
        data.append((rid, turns, roles, _gold_rows(gold)))
    if not data:
        raise RuntimeError("No usable gold files (all made from a different transcript?).")

    factory = encoder_factory or (lambda name: Encoder(name))
    results = []
    for model in models:
        print(f"--- {model}", flush=True)
        entry = {"model": model, "ok": False}
        try:
            t0 = time.perf_counter()
            enc = factory(model)
            entry["seconds_load"] = round(time.perf_counter() - t0, 1)
            hits = {k: 0 for k in KS}
            n_rows = n_patient_only = 0
            rr, gold_sims, per_crit, enc_secs = [], [], {}, []
            for rid, turns, roles, rows in data:
                t1 = time.perf_counter()
                res = match(turns, roles, criteria, enc, partial, None, top_k=10**6, min_similarity=-1.0)
                enc_secs.append(time.perf_counter() - t1)
                ranks = {c["criterion_id"]: {x["turn"]: (x["embedding_rank"], x["similarity"]) for x in c["candidates"]}
                         for c in res}
                for cid, gold_rows in rows.items():
                    pc = per_crit.setdefault(cid, [0, 0])
                    for row in gold_rows:
                        n_rows += 1
                        pc[1] += 1
                        found = [ranks.get(cid, {}).get(t) for t in row if t in ranks.get(cid, {})]
                        if not found:                    # evidence only in patient turns: not retrievable
                            n_patient_only += 1
                            rr.append(0.0)
                            continue
                        best_rank, best_sim = min(found)
                        rr.append(1.0 / best_rank)
                        gold_sims.append(best_sim)
                        for k in KS:
                            hits[k] += int(best_rank <= k)
                        pc[0] += int(best_rank <= 5)
            sims = sorted(gold_sims)
            entry.update({
                "ok": True, "n_recordings": len(data), "n_gold_rows": n_rows,
                "gold_rows_not_on_student_turns": n_patient_only,
                "recall_at_k": {str(k): round(hits[k] / n_rows, 4) if n_rows else None for k in KS},
                "mrr": round(sum(rr) / len(rr), 4) if rr else None,
                "gold_similarity": {
                    "p05": round(sims[max(0, int(0.05 * len(sims)) - 1)], 4) if sims else None,
                    "median": round(statistics.median(sims), 4) if sims else None},
                "seconds_per_recording": round(sum(enc_secs) / len(enc_secs), 2),
                "per_criterion_recall_at_5": {c: round(v[0] / v[1], 4) for c, v in sorted(per_crit.items())},
            })
        except Exception as exc:                     # a model that fails to load is reported, not fatal
            entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
        results.append(entry)
        if entry["ok"]:
            r = entry["recall_at_k"]
            print(f"    recall@1 {r['1']}  @3 {r['3']}  @5 {r['5']}  @10 {r['10']}  MRR {entry['mrr']}  "
                  f"{entry['seconds_per_recording']}s/recording", flush=True)
        else:
            print(f"    FAILED: {entry['error']}", flush=True)

    results = _merge("embedding", split, [d[0] for d in data], results)
    ok = [e for e in results if e["ok"]]
    suggested = max(ok, key=lambda e: (e["recall_at_k"]["5"] or 0, e["mrr"] or 0, -e["seconds_per_recording"]),
                    default=None)
    report = {
        "component": "embedding", "split": split, "evaluated_at": now(), "ids": [d[0] for d in data],
        "metric_note": "recall@k = share of gold evidence rows whose evidence turn is among the k most similar "
                       "student turns for that criterion. gold_similarity.p05 is a data-based starting point "
                       "for --min-similarity (keeps about 95% of gold evidence).",
        "selection_rule": "highest recall@5 (the configured top-k), then MRR, then speed",
        "candidates": results,
        "suggested": suggested["model"] if suggested else None,
    }
    write_json(_out("embedding", split), report)
    return report


# ===========================================================================
# 2. Grading LLMs (Stage 8)
# ===========================================================================
def _agreement(instructor: dict, ai: dict, rubric: dict) -> dict:
    from evaluate_grading import evaluate
    r = evaluate(instructor, ai, rubric)
    return {"n_recordings": len(r["recordings"]), "n_items": r["pooled"]["n_items"],
            "exact_agreement": r["pooled"]["exact_agreement"], "kappa": r["pooled"]["kappa"],
            "icc_2_1": r["totals"]["icc_2_1"], "mean_abs_difference": r["totals"]["mean_abs_difference"],
            "mean_signed_difference": r["totals"]["mean_signed_difference_ai_minus_instructor"]}


def compare_llms(models: list[str], split: str = "dev", ids_arg: str | None = None, force: bool = False,
                 llm_factory=None) -> dict:
    from evaluate_grading import load_ai, load_instructor_scores
    from extraction import check_ollama, DEFAULT_BASE_URL
    from grading import MATCHES_DIR, grade

    rubric = load_rubric()
    instructor = load_instructor_scores(rubric)
    have_matches = {p.stem for p in MATCHES_DIR.glob(f"{ID_PREFIX}_*.json")}
    ids = _choose_ids(split, have_matches & set(instructor), ids_arg)
    if not ids:
        raise RuntimeError(f"No {split} recording has both semantic matches and instructor scores.")
    print(f"Recordings ({len(ids)}): {', '.join(ids)}")

    results = []
    for model in models:
        out_dir = SELECTION_DIR / "llm" / _safe(model)
        print(f"--- {model} -> {out_dir}", flush=True)
        entry = {"model": model, "ok": False, "output_dir": str(out_dir)}
        try:
            combined = model.endswith("+combine")
            base_dir = SELECTION_DIR / "llm" / _safe(model[: -len("+combine")]) if combined else None
            if llm_factory is None and not combined:
                check_ollama(DEFAULT_BASE_URL, model)       # clear error if the model is not pulled
            timings, failed = [], []
            for rid in ids:
                target = out_dir / f"{rid}.json"
                if combined:                                # no grading: apply the rule to the base model's result
                    from grading import combine_existing
                    if not (base_dir / f"{rid}.json").exists():
                        failed.append({"id": rid, "error": f"grade it with {model[:-8]} first"})
                        continue
                    combine_existing(rid, in_dir=base_dir, out_dir=out_dir)
                    timings.append(read_json(target)["run"]["seconds"])
                    continue
                if target.exists() and not force:
                    prev = read_json(target)
                    if (prev.get("source") or {}).get("transcript_sha256") == \
                            common.transcript_sha256(load_diarized(rid)["turns"]):
                        timings.append(prev["run"]["seconds"])
                        print(f"  {rid}: already done ({prev['run']['seconds']}s), skipped", flush=True)
                        continue
                print(f"  {rid}: grading...", flush=True)
                try:
                    grade(rid, model=model, update_db=False, out_dir=out_dir, combine=False,
                          llm=llm_factory(model) if llm_factory else None)   # plain model; "+combine" is separate
                    timings.append(read_json(target)["run"]["seconds"])
                except Exception as exc:
                    failed.append({"id": rid, "error": f"{type(exc).__name__}: {exc}"[:300]})
                    print(f"  {rid}: FAILED {exc}", flush=True)
            graded = [i for i in ids if (out_dir / f"{i}.json").exists()]
            ai = {k: v for k, v in load_ai(out_dir).items() if k in graded}
            flags = needs = total = 0
            for rid in graded:
                for c in read_json(out_dir / f"{rid}.json")["criteria"]:
                    if c.get("instructor_only"):
                        continue
                    total += 1
                    flags += int(bool(set(c.get("flags", [])) & VERIFICATION_FLAGS))
                    needs += int(bool(c.get("needs_review")))
            entry.update({
                "ok": bool(graded), "failed_recordings": failed,
                **_agreement(instructor, ai, rubric),
                "seconds_per_recording": round(sum(timings) / len(timings), 1) if timings else None,
                "verification_issue_rate": round(flags / total, 4) if total else None,
                "needs_review_rate": round(needs / total, 4) if total else None,
            })
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
        results.append(entry)
        if entry["ok"] and not entry.get("n_items"):
            print("    WARNING: no criterion scores to compare. Check data/gold/instructor_scores.xlsx: "
                  "headings C01..C28 and scores filled in for these recordings.", flush=True)
        if entry["ok"]:
            print(f"    kappa {entry['kappa']}  agreement {entry['exact_agreement']}  ICC {entry['icc_2_1']}  "
                  f"{entry['seconds_per_recording']}s/recording  verification issues {entry['verification_issue_rate']}",
                  flush=True)
        else:
            print(f"    FAILED: {entry.get('error') or entry.get('failed_recordings')}", flush=True)

    baseline = None
    rb = load_ai(STORAGE / "results_rule_based")
    rb = {k: v for k, v in rb.items() if k in ids}
    if rb:
        baseline = {"model": "rule-based baseline (scoring.py)", **_agreement(instructor, rb, rubric)}

    results = _merge("llm", split, ids, results)
    ok = [e for e in results if e["ok"]]
    suggested = max(ok, key=lambda e: (e["kappa"] if e["kappa"] is not None else -2,
                                       e["exact_agreement"] or 0, -(e["seconds_per_recording"] or 0)),
                    default=None)
    report = {
        "component": "llm", "split": split, "evaluated_at": now(), "ids": ids,
        "metric_note": "Agreement of each model's suggested criterion scores with blind instructor scores "
                       "(C28 excluded). verification_issue_rate = share of criteria where the model's answer "
                       "failed a check (unsupported score, quote not verbatim, invalid turns).",
        "selection_rule": "highest Cohen's kappa, then exact agreement, then speed",
        "candidates": results, "baseline": baseline,
        "suggested": suggested["model"] if suggested else None,
    }
    write_json(_out("llm", split), report)
    return report


# ===========================================================================
# 3. Whisper model size (Step 2, optional)
# ===========================================================================
def compare_whisper(models: list[str], split: str = "dev", ids_arg: str | None = None, force: bool = False,
                    transcriber=None) -> dict:
    from evaluation_transcription import GOLD_DIR as GOLD_TX, LEXICON_PATH, evaluate, load_lexicon, load_text
    from transcription import AUDIO_DIR

    have = {p.stem for p in GOLD_TX.glob(f"{ID_PREFIX}_*.txt") if (AUDIO_DIR / f"{p.stem}.wav").exists()}
    ids = _choose_ids(split, have, ids_arg)
    if not ids:
        raise RuntimeError(f"No {split} recording has both data/audio/<id>.wav and data/gold/transcripts/<id>.txt.")
    lexicon = load_lexicon(LEXICON_PATH)

    def default_transcriber(wav: Path, rid: str, model: str) -> dict:
        # "medium+prompt" / "medium+hotwords" = that model with the vocabulary list
        from transcription import run_whisperx, to_output
        size, _, vocab = model.partition("+")
        return to_output(rid, run_whisperx(wav, size, vocab or None, anon_id=rid), model)

    transcribe = transcriber or default_transcriber
    results = []
    for model in models:
        out_dir = SELECTION_DIR / "whisper" / _safe(model)
        print(f"--- whisper {model}", flush=True)
        entry = {"model": model, "ok": False}
        try:
            per, secs, rtf = {}, [], []
            for rid in ids:
                target = out_dir / f"{rid}.json"
                if target.exists() and not force:
                    out = read_json(target)
                else:
                    t0 = time.perf_counter()
                    out = transcribe(AUDIO_DIR / f"{rid}.wav", rid, model)
                    out["seconds"] = round(time.perf_counter() - t0, 1)
                    write_json(target, out)
                secs.append(out["seconds"])
                try:
                    dur = get_recording(rid)["duration_sec"]
                    if dur:
                        rtf.append(out["seconds"] / dur)
                except KeyError:
                    pass
                hyp = " ".join(s["text"] for s in out["segments"])
                per[rid] = evaluate(load_text(GOLD_TX / f"{rid}.txt"), hyp, lexicon)
                print(f"  {rid}: WER {per[rid]['wer']['wer']:.3f}  ({out['seconds']}s)", flush=True)
            from evaluation_transcription import summarize
            s = summarize(per)
            entry.update({
                "ok": True, "n_recordings": len(per),
                "wer": round(s["wer"]["wer"], 4), "wer_strict": round(s["wer_strict"]["wer"], 4),
                "medication_recall": s["entities"]["medications"]["recall"],
                "medication_f1": s["entities"]["medications"]["f1"],
                "dosage_f1": s["entities"]["dosages"]["f1"],
                "seconds_per_recording": round(sum(secs) / len(secs), 1),
                "real_time_factor": round(sum(rtf) / len(rtf), 2) if rtf else None,
            })
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
            print(f"    FAILED: {entry['error']}", flush=True)
        results.append(entry)

    results = _merge("whisper", split, ids, results)
    ok = [e for e in results if e["ok"]]
    suggested = min(ok, key=lambda e: (e["wer"], -(e["medication_recall"] or 0), e["seconds_per_recording"]),
                    default=None)
    report = {
        "component": "whisper", "split": split, "evaluated_at": now(), "ids": ids,
        "metric_note": "Corpus WER after normalization (lower is better); real_time_factor = processing "
                       "seconds per second of audio on this computer.",
        "selection_rule": "lowest WER, then highest medication recall, then speed",
        "candidates": results, "suggested": suggested["model"] if suggested else None,
    }
    write_json(_out("whisper", split), report)
    return report


# ===========================================================================
# 4. Report (markdown for the architecture document)
# ===========================================================================
def _fmt(v, pct=False):
    if v is None:
        return "–"
    return f"{v * 100:.1f}%" if pct else (f"{v:.3f}" if isinstance(v, float) else str(v))


def _why(c: dict) -> str:
    """The reason a candidate failed: its own error, else the first failed recording's error."""
    if c.get("error"):
        return str(c["error"])[:160]
    fr = c.get("failed_recordings") or []
    if fr:
        return f"{fr[0]['id']}: {fr[0]['error']}"[:160] + (f" (+{len(fr) - 1} more)" if len(fr) > 1 else "")
    return "no recording finished"


def make_report(split: str = "dev") -> Path:
    lines = [f"# Model selection results ({split} split)", ""]
    emb, llm, wh = (_out(c, split) for c in ("embedding", "llm", "whisper"))
    if emb.exists():
        r = read_json(emb)
        lines += ["## Embedding model (Stage 7)", "",
                  f"Recordings: {len(r['ids'])}; gold evidence rows: {next((c['n_gold_rows'] for c in r['candidates'] if c['ok']), 0)}. Rule: {r['selection_rule']}.", "",
                  "| Model | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Gold sim. p05 | s/recording |",
                  "|---|---|---|---|---|---|---|---|"]
        for c in r["candidates"]:
            if c["ok"]:
                k = c["recall_at_k"]
                lines.append(f"| {c['model']} | {_fmt(k['1'])} | {_fmt(k['3'])} | {_fmt(k['5'])} | {_fmt(k['10'])} | "
                             f"{_fmt(c['mrr'])} | {_fmt(c['gold_similarity']['p05'])} | {c['seconds_per_recording']} |")
            else:
                lines.append(f"| {c['model']} | failed: {_why(c)} | | | | | | |")
        lines += ["", f"Suggested by the rule: **{r['suggested']}**", ""]
    if llm.exists():
        r = read_json(llm)
        lines += ["## Grading LLM (Stage 8)", "",
                  f"Recordings with blind instructor scores: {len(r['ids'])}. Rule: {r['selection_rule']}.", "",
                  "| Model | Kappa | Exact agreement | ICC(2,1) totals | Mean abs. diff. | s/recording | Verification issues |",
                  "|---|---|---|---|---|---|---|"]
        rows = list(r["candidates"]) + ([r["baseline"]] if r.get("baseline") else [])
        for c in rows:
            if c.get("ok", True) and "kappa" in c:
                lines.append(f"| {c['model']} | {_fmt(c['kappa'])} | {_fmt(c['exact_agreement'], True)} | "
                             f"{_fmt(c['icc_2_1'])} | {_fmt(c['mean_abs_difference'])} | "
                             f"{_fmt(c.get('seconds_per_recording'))} | {_fmt(c.get('verification_issue_rate'), True)} |")
            else:
                lines.append(f"| {c['model']} | failed: {_why(c)} | | | | | |")
        lines += ["", f"Suggested by the rule: **{r['suggested']}**", ""]
    if wh.exists():
        r = read_json(wh)
        lines += ["## Whisper model size (Step 2)", "", f"Recordings: {len(r['ids'])}. Rule: {r['selection_rule']}.", "",
                  "| Model | WER | Strict WER | Medication recall | Dosage F1 | s/recording | Real-time factor |",
                  "|---|---|---|---|---|---|---|"]
        for c in r["candidates"]:
            if c["ok"]:
                lines.append(f"| {c['model']} | {_fmt(c['wer'], True)} | {_fmt(c['wer_strict'], True)} | "
                             f"{_fmt(c['medication_recall'], True)} | {_fmt(c['dosage_f1'], True)} | "
                             f"{c['seconds_per_recording']} | {_fmt(c['real_time_factor'])} |")
            else:
                lines.append(f"| {c['model']} | failed: {_why(c)} | | | | | |")
        lines += ["", f"Suggested by the rule: **{r['suggested']}**", ""]
    if len(lines) == 2:
        lines.append("No model-selection results yet.")
    lines += ["_Small number of recordings: treat differences as indicative, not statistically conclusive._", ""]
    out = common.EVAL_DIR / f"model_selection_report_{split}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


# ===========================================================================
# CLI
# ===========================================================================
def main() -> None:
    p = argparse.ArgumentParser(description="Compare candidate models on the dev split.")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split", help="write data/gold/split.json by hand")
    s.add_argument("--dev", required=True, help="comma-separated IDs")
    s.add_argument("--test", required=True, help="comma-separated IDs")
    s.add_argument("--force", action="store_true")
    for name, default in (("embeddings", EMBEDDING_CANDIDATES), ("llm", LLM_CANDIDATES), ("whisper", WHISPER_CANDIDATES)):
        c = sub.add_parser(name)
        c.add_argument("--models", default=",".join(default), help=f"comma-separated (default: {','.join(default)})")
        c.add_argument("--split", choices=["dev", "test", "all"], default="dev")
        c.add_argument("--ids", default=None, help="limit to these recordings (comma-separated)")
        if name != "embeddings":
            c.add_argument("--force", action="store_true", help="redo recordings that already have results")
    r = sub.add_parser("report", help="markdown tables for the document")
    r.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    args = p.parse_args()

    try:
        if args.cmd == "split":
            sp = make_split(_parse_ids(args.dev), _parse_ids(args.test), args.force)
            print(f"dev ({len(sp['dev'])}): {sp['dev']}\ntest ({len(sp['test'])}): {sp['test']}\n-> {SPLIT_PATH}")
            return
        if args.cmd == "report":
            print(f"-> {make_report(args.split)}")
            return
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        if args.split == "test":
            print("REMINDER: TEST split. Run this once, with only the model you already chose on dev.")
            if len(models) > 1:
                sys.exit("On the test split give exactly one model with --models (the one chosen on dev).")
        if args.cmd == "embeddings":
            rep = compare_embeddings(models, args.split, args.ids)
        elif args.cmd == "llm":
            rep = compare_llms(models, args.split, args.ids, args.force)
        else:
            rep = compare_whisper(models, args.split, args.ids, args.force)
        print(f"\nSuggested by the rule ({rep['selection_rule']}): {rep['suggested']}")
        print(f"-> {_out(rep['component'], args.split)}   (python model_selection.py report  for tables)")
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
