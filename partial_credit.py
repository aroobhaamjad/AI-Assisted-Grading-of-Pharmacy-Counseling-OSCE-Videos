"""
partial_credit.py -- which multi-point rubric lines can earn partial credit, and for what.

Reads data/rubric/partial_credit.json, a file you and the instructor own:

    {"C11": ["brand name", "generic name"],
     "C13": ["dosage", "dosage form", "route of administration"]}

Rules:
  * One point per component, so the number of components must equal the criterion's max points.
  * A criterion that is not listed stays all-or-nothing (full points when found, otherwise 0).
  * Keys starting with "_" are ignored (use them for notes).
  * If the file does not exist, partial credit is off.
To give another line partial credit, add it here with components the instructor agrees on, then
re-run extraction.py (the model only reports components for lines listed here).
"""
from __future__ import annotations

from pathlib import Path

from common import STORAGE, read_json

PARTIAL_PATH = STORAGE / "rubric" / "partial_credit.json"


def load_partial_credit(rubric: dict, path: Path | None = None) -> dict[str, list[str]]:
    path = Path(path or PARTIAL_PATH)
    if not path.exists():
        return {}
    raw = read_json(path)
    crit = {c["criterion_id"]: c for c in rubric["criteria"]}
    out: dict[str, list[str]] = {}
    for cid, comps in raw.items():
        if cid.startswith("_"):
            continue
        if cid not in crit:
            raise ValueError(f"{path}: {cid} is not a criterion in the rubric.")
        if not isinstance(comps, list) or not comps or not all(isinstance(c, str) and c.strip() for c in comps):
            raise ValueError(f"{path}: {cid} needs a non-empty list of component names.")
        if len(set(comps)) != len(comps):
            raise ValueError(f"{path}: {cid} has a repeated component name.")
        if len(comps) != crit[cid]["max_score"]:
            raise ValueError(f"{path}: {cid} has {len(comps)} components but is worth "
                             f"{crit[cid]['max_score']} points (one point per component).")
        out[cid] = [c.strip() for c in comps]
    return out