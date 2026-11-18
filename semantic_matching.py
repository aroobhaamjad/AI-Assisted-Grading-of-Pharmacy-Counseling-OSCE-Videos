"""
semantic_matching.py -- Step 7: find candidate transcript evidence for every rubric criterion.

Pipeline:  data/diarized/<id>.json (+ data/entities/<id>.json if present)
           -> split STUDENT turns into sentences -> embed (Sentence-Transformers, local, CPU)
           -> embed each rubric criterion (description, its "Ex." example, partial-credit components)
           -> cosine similarity -> top-k candidate turns per criterion
           -> add the turns the extraction step (Step 4) already linked to that criterion
           -> data/semantic_matches/<id>.json

Why a separate stage: a student does not have to use the rubric's words. "Have you noticed
any dizziness?" satisfies "discuss side effects" without the words "side effect". Embeddings
compare meaning, not spelling.

This stage only RETRIEVES candidates (high recall). Deciding whether a candidate really
satisfies the criterion -- the "semantic validation" step of the architecture -- happens in
grading.py (Step 8), which must cite which candidate turns it used.

Everything runs locally: the embedding model is downloaded once from Hugging Face and then
loaded from the local cache. No transcript text is sent anywhere.

The defaults below (TOP_K, MIN_SIMILARITY, the model) are STARTING VALUES, not tuned values.
Tune them on the dev split with evaluate_matching.py -- never on the test split.

Usage:
    python semantic_matching.py OSCE_0001
    python semantic_matching.py OSCE_0001 --top-k 8 --min-similarity 0.2
    python semantic_matching.py OSCE_0001 --model sentence-transformers/multi-qa-MiniLM-L6-cos-v1
    python semantic_matching.py --all
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import common
from common import (
    assign_roles, extractable_criteria, fmt_ts, load_diarized, load_rubric,
    read_json, transcript_sha256, write_json,
)
from ingestion import FAILED, MATCHED, MATCHING, STORAGE, get_recording, update_status
from partial_credit import load_partial_credit

MATCHES_DIR = STORAGE / "semantic_matches"
MATCHING_VERSION = "1.0"

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # small, CPU-friendly
TOP_K = 5                 # candidate turns kept per criterion (from embeddings)
MIN_SIMILARITY = 0.25     # cosine similarity below this is never a candidate (provisional)
MIN_UNIT_WORDS = 4        # sentences shorter than this are merged with their neighbour

_SENT_SPLIT = re.compile(r"(?<=[.?!])\s+")
_EXAMPLE = re.compile(r"\bEx\.\s*", re.IGNORECASE)


# ---------------------------------------------------------------------------
# 1. What we embed
# ---------------------------------------------------------------------------
def split_units(text: str) -> list[str]:
    """Split one turn into sentence-sized units; very short pieces are merged into the
    previous one so "Okay." does not become its own (meaningless) unit."""
    parts = [p.strip() for p in _SENT_SPLIT.split(text.strip()) if p.strip()]
    units: list[str] = []
    for part in parts:
        if units and (len(part.split()) < MIN_UNIT_WORDS or len(units[-1].split()) < MIN_UNIT_WORDS):
            units[-1] = f"{units[-1]} {part}"
        else:
            units.append(part)
    return units or ([text.strip()] if text.strip() else [])


def build_units(turns: list[dict], roles: dict[str, str]) -> list[dict]:
    """Sentence units from STUDENT turns only: rubric criteria are things the student does."""
    units = []
    for i, t in enumerate(turns):
        if roles.get(t["speaker"]) != "student":
            continue
        for text in split_units(t["text"]):
            units.append({"turn": i, "text": text})
    return units


def criterion_queries(crit: dict, components: list[str] | None) -> list[str]:
    """Several texts per criterion; a unit's score is its best similarity to any of them.
    The rubric description and its 'Ex.' example are embedded separately because they are
    phrased very differently (an instruction vs. something a student would actually say)."""
    desc = crit.get("description", "")
    parts = _EXAMPLE.split(desc, maxsplit=1)
    queries = [f"{crit.get('name', '')}: {parts[0].strip()}"]
    if len(parts) > 1 and parts[1].strip():
        queries.append(parts[1].strip())
    for comp in components or []:
        queries.append(f"{crit.get('name', '')}: {comp}")
    return [q for q in queries if q.strip()]


# ---------------------------------------------------------------------------
# 2. The embedding model (loaded lazily so the module imports without it)
# ---------------------------------------------------------------------------
class Encoder:
    """Thin wrapper so tests can swap in a fake encoder. encode() returns L2-normalised rows,
    so a dot product is the cosine similarity."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer
        self.name = model_name
        self.model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: list[str]):
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False, batch_size=32)


# ---------------------------------------------------------------------------
# 3. Matching
# ---------------------------------------------------------------------------
def match(turns: list[dict], roles: dict[str, str], criteria: list[dict], encoder,
          partial: dict[str, list[str]] | None = None, extraction: dict | None = None,
          top_k: int = TOP_K, min_similarity: float = MIN_SIMILARITY) -> list[dict]:
    """Return one entry per criterion with its ranked candidate turns."""
    import numpy as np

    partial = partial or {}
    units = build_units(turns, roles)

    # Turns the extraction LLM linked to each criterion (kept even if the embedding misses them).
    from_extraction: dict[str, set[int]] = {}
    for b in (extraction or {}).get("behaviours", []):
        ids = {i for i in b.get("turn_ids", []) if isinstance(i, int) and 0 <= i < len(turns)}
        from_extraction.setdefault(b["criterion_id"], set()).update(ids)

    unit_vecs = encoder.encode([u["text"] for u in units]) if units else None
    out = []
    for crit in criteria:
        cid = crit["criterion_id"]
        queries = criterion_queries(crit, partial.get(cid))
        best: dict[int, dict] = {}                           # turn -> best unit for this criterion
        if units:
            q_vecs = encoder.encode(queries)
            sims = np.asarray(unit_vecs) @ np.asarray(q_vecs).T   # units x queries
            unit_best = sims.max(axis=1)
            for u, sim in zip(units, unit_best):
                sim = float(sim)
                if u["turn"] not in best or sim > best[u["turn"]]["similarity"]:
                    best[u["turn"]] = {"similarity": sim, "matched_text": u["text"]}

        ranked = sorted(best.items(), key=lambda kv: -kv[1]["similarity"])
        chosen: dict[int, dict] = {}
        for rank, (turn, info) in enumerate(ranked, 1):
            if rank > top_k or info["similarity"] < min_similarity:
                break
            chosen[turn] = {**info, "embedding_rank": rank, "sources": ["embedding"]}
        for turn in sorted(from_extraction.get(cid, set())):
            if turn in chosen:
                chosen[turn]["sources"].append("extraction")
            else:
                info = best.get(turn, {"similarity": None, "matched_text": turns[turn]["text"]})
                rank = next((r for r, (t, _) in enumerate(ranked, 1) if t == turn), None)
                chosen[turn] = {**info, "embedding_rank": rank, "sources": ["extraction"]}

        candidates = []
        for turn, info in chosen.items():
            sim = info["similarity"]
            candidates.append({
                "turn": turn,
                "speaker_role": roles.get(turns[turn]["speaker"]),
                "start": turns[turn]["start"],
                "start_ts": fmt_ts(turns[turn]["start"]),
                "similarity": None if sim is None else round(sim, 4),
                "embedding_rank": info["embedding_rank"],
                "sources": info["sources"],
                "matched_text": info["matched_text"],
                "turn_text": turns[turn]["text"],
            })
        candidates.sort(key=lambda c: (-(c["similarity"] if c["similarity"] is not None else -1), c["turn"]))
        out.append({
            "criterion_id": cid,
            "name": crit.get("name", ""),
            "queries": queries,
            "best_similarity": candidates[0]["similarity"] if candidates else None,
            "candidates": candidates,
        })
    return out


# ---------------------------------------------------------------------------
# 4. The stage itself
# ---------------------------------------------------------------------------
def run_matching(anon_id: str, model: str = DEFAULT_MODEL, top_k: int = TOP_K,
                 min_similarity: float = MIN_SIMILARITY, student: str | None = None,
                 encoder=None, update_db: bool = True) -> Path:
    if update_db:
        get_recording(anon_id)
        update_status(anon_id, MATCHING)
    started = time.perf_counter()
    try:
        turns = load_diarized(anon_id)["turns"]
        sha = transcript_sha256(turns)

        extraction, extraction_note = None, "no extraction file: embedding candidates only"
        ent_path = common.ENTITIES_DIR / f"{anon_id}.json"
        if ent_path.exists():
            ext = read_json(ent_path)
            if (ext.get("source") or {}).get("transcript_sha256") == sha:
                extraction, extraction_note = ext, "extraction evidence merged"
            else:
                extraction_note = "extraction file ignored: made from a different transcript"

        # Use the SAME student/patient roles as extraction so all stages agree.
        if student:
            roles, role_source, role_confident = assign_roles(turns, override=student)
        elif extraction and extraction.get("roles"):
            roles = extraction["roles"]
            role_source = extraction.get("role_source", "extraction")
            role_confident = extraction.get("role_confident", True)
        else:
            roles, role_source, role_confident = assign_roles(turns)

        rubric = load_rubric()
        criteria = extractable_criteria(rubric)
        partial = load_partial_credit(rubric)
        encoder = encoder or Encoder(model)

        results = match(turns, roles, criteria, encoder, partial, extraction, top_k, min_similarity)

        output = {
            "id": anon_id,
            "matching_version": MATCHING_VERSION,
            "source": {"diarized_file": f"{anon_id}.json", "n_turns": len(turns),
                       "transcript_sha256": sha, "extraction": extraction_note},
            "roles": roles, "role_source": role_source, "role_confident": role_confident,
            "run": {
                "embedding_model": getattr(encoder, "name", model),
                "top_k": top_k, "min_similarity": min_similarity,
                "rubric_id": rubric.get("rubric_id"),
                "excluded_criteria": sorted(common.EXCLUDED_CRITERIA),
                "seconds": round(time.perf_counter() - started, 1),
                "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
            "criteria": results,
        }
        out_path = MATCHES_DIR / f"{anon_id}.json"
        write_json(out_path, output)
        if update_db:
            update_status(anon_id, MATCHED)
        n = sum(len(c["candidates"]) for c in results)
        print(f"{anon_id}: {n} candidate links for {len(results)} criteria -> {out_path}")
        return out_path
    except Exception as exc:
        if update_db:
            try:
                update_status(anon_id, FAILED, error=f"matching: {exc}"[:500])
            except Exception as status_error:
                print(f"Warning: could not update failure status: {status_error}", file=sys.stderr)
        raise


def main() -> None:
    p = argparse.ArgumentParser(description="Step 7: semantic matching of transcript evidence to rubric criteria.")
    p.add_argument("anon_id", nargs="?", help="e.g. OSCE_0001")
    p.add_argument("--all", action="store_true", help="every diarized transcript")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--top-k", type=int, default=TOP_K)
    p.add_argument("--min-similarity", type=float, default=MIN_SIMILARITY)
    p.add_argument("--student", default=None, help="Speaker label of the student, e.g. SPEAKER_01")
    args = p.parse_args()
    if args.all == bool(args.anon_id):
        p.error("give one recording id, or --all")
    ids = sorted(f.stem for f in common.DIARIZED_DIR.glob("*.json")) if args.all else [args.anon_id]
    encoder = Encoder(args.model)          # load the model once for all recordings
    for rid in ids:
        run_matching(rid, args.model, args.top_k, args.min_similarity, args.student, encoder=encoder)


if __name__ == "__main__":
    main()
