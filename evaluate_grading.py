"""
evaluate_grading.py -- final evaluation: AI suggested scores vs. INSTRUCTOR scores.

    python evaluate_grading.py template                 # create data/gold/instructor_scores.xlsx
    python evaluate_grading.py run --split all          # compare (default)
    python evaluate_grading.py run --split test         # held-out test set, only when DONE tuning

Instructor scores file: data/gold/instructor_scores.xlsx (or .csv), ONE ROW PER RECORDING:

    id         | C01 | C02 | ... | C28
    OSCE_0001  |  1  |  0  | ... |  1

  * "id" is the anonymised ID (OSCE_0001 ...), NOT the student's name.
  * Each Cxx cell is the points the instructor gave (0 .. that criterion's maximum).
  * Leave a cell empty if the instructor did not score that criterion; it is skipped.
  * Extra columns (e.g. "total", "notes") are ignored.

Use grades the instructor gave WITHOUT seeing the AI output. Reviews made in the app
(data/reviews) are not used here: the instructor saw the AI suggestion first, which biases them.

Metrics (C28 is skipped: it is instructor-only, the AI makes no suggestion):
  * per criterion: exact agreement, Cohen's kappa (and quadratic-weighted kappa for
    criteria worth more than 1 point)
  * pooled over all (recording, criterion) items: exact agreement, Cohen's kappa
  * AI-scorable total per recording: ICC(2,1) (two-way random, absolute agreement, single
    rater), mean absolute difference, mean signed difference (AI minus instructor)
  * the same for the rule-based baseline (data/results_rule_based), if it exists
Kappa/ICC are unstable with few recordings: report n next to every number.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import common
from common import EXCLUDED_CRITERIA, load_rubric, read_json, write_json
from ingestion import ID_PREFIX, STORAGE

SCORES_XLSX = common.GOLD_DIR / "instructor_scores.xlsx"
SCORES_CSV = common.GOLD_DIR / "instructor_scores.csv"
SYSTEMS = {"llm_grader": STORAGE / "results", "rule_based": STORAGE / "results_rule_based"}


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def cohen_kappa(a: list[int], b: list[int], weights: str | None = None) -> float | None:
    """Cohen's kappa for two raters. weights=None (unweighted) or 'quadratic'.
    Returns None when undefined (e.g. both raters always gave the same single value)."""
    if not a or len(a) != len(b):
        return None
    cats = sorted(set(a) | set(b))
    if len(cats) < 2:
        return None
    idx = {c: i for i, c in enumerate(cats)}
    k, n = len(cats), len(a)
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1 / n
    pa, pb = Counter(a), Counter(b)
    if weights == "quadratic":
        w = [[((i - j) / (k - 1)) ** 2 for j in range(k)] for i in range(k)]
    else:
        w = [[0.0 if i == j else 1.0 for j in range(k)] for i in range(k)]
    observed = sum(w[i][j] * obs[i][j] for i in range(k) for j in range(k))
    expected = sum(w[i][j] * (pa[cats[i]] / n) * (pb[cats[j]] / n) for i in range(k) for j in range(k))
    if expected == 0:
        return None
    return round(1 - observed / expected, 4)


def icc_2_1(x: list[float], y: list[float]) -> float | None:
    """Shrout & Fleiss ICC(2,1): two-way random effects, absolute agreement, single rater."""
    n, k = len(x), 2
    if n < 2:
        return None
    rows = list(zip(x, y))
    grand = sum(x + y) / (n * k)
    row_means = [(a + b) / 2 for a, b in rows]
    col_means = [sum(x) / n, sum(y) / n]
    ss_r = k * sum((m - grand) ** 2 for m in row_means)
    ss_c = n * sum((m - grand) ** 2 for m in col_means)
    ss_t = sum((v - grand) ** 2 for r in rows for v in r)
    ss_e = ss_t - ss_r - ss_c
    ms_r, ms_c = ss_r / (n - 1), ss_c / (k - 1)
    ms_e = ss_e / ((n - 1) * (k - 1))
    denom = ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n
    return None if denom == 0 else round((ms_r - ms_e) / denom, 4)


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def _int_or_none(v, where: str, max_pts: int, errors: list[str]):
    if v is None or str(v).strip() == "":
        return None
    try:
        f = float(v)
    except ValueError:
        errors.append(f"{where}: '{v}' is not a number"); return None
    if not f.is_integer() or not 0 <= f <= max_pts:
        errors.append(f"{where}: {v} is not a whole number between 0 and {max_pts}"); return None
    return int(f)


def _criterion_heading(h: str, known: dict) -> str:
    """'C1', 'c01', 'C 1' -> 'C01' when that is a rubric criterion; anything else unchanged."""
    m = re.fullmatch(r"[cC]\s*0*(\d{1,3})", h.strip())
    if m:
        cid = f"C{int(m.group(1)):02d}"
        if cid in known:
            return cid
    return h


def _cell(row, col) -> str:
    return str(row[col]).strip() if col < len(row) and row[col] is not None else ""


def _description_core(text: str) -> str:
    """The criterion statement without section prefix, example and punctuation:
    'Talk with the patient (OBRA 90 ...): Student engages ... medication (Ex. "...")' ->
    'student engages ... medication'"""
    text = re.split(r"\(?\b[Ee]x\.", text, maxsplit=1)[0]
    starts = list(re.finditer(r":\s+(?=student\b)", text, flags=re.IGNORECASE))
    if starts:                                  # drop a section name like "Closing and Follow Up: "
        text = text[starts[-1].end():]
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def _map_headings(header: list[str], rubric: dict) -> list[str]:
    """Turn each column heading into a criterion id where possible:
      'C01' / 'C1' / 'c 01'                       -> 'C01'
      the criterion's own text (instructor export) -> that criterion (best clear match)
      '... Comments' columns and anything else     -> left unchanged (ignored)"""
    from rapidfuzz import fuzz
    known = {c["criterion_id"]: c for c in rubric["criteria"]}
    cores = {cid: _description_core(c.get("description", "")) for cid, c in known.items()}
    out = []
    for h in header:
        coded = _criterion_heading(h.split(" | ")[0], known)
        if coded in known:
            out.append(coded); continue
        if not h or h.lower().endswith("comments") or h.lower() == "id":
            out.append(h); continue
        best = None
        for piece in reversed(h.split(" | ")):          # second heading row first
            core = _description_core(piece)
            if not core:
                continue
            scored = sorted(((fuzz.ratio(core, d), cid) for cid, d in cores.items()), reverse=True)
            if scored and scored[0][0] >= 85 and scored[0][0] - (scored[1][0] if len(scored) > 1 else 0) >= 5:
                best = scored[0][1]
                break
        out.append(best or h)
    dupes = {c for c in out if c in known and out.count(c) > 1}
    if dupes:
        raise ValueError(f"These criteria appear in more than one column: {sorted(dupes)}")
    return out


def load_instructor_scores(rubric: dict, path: Path | None = None) -> dict[str, dict[str, int]]:
    path = path or (SCORES_XLSX if SCORES_XLSX.exists() else SCORES_CSV)
    if not path.exists():
        raise FileNotFoundError(f"No instructor scores at {SCORES_XLSX} or {SCORES_CSV}. "
                                "Run: python evaluate_grading.py template")
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook
        ws = load_workbook(path, data_only=True).active
        rows = [[c for c in r] for r in ws.iter_rows(values_only=True)]
    else:
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
    if not rows:
        raise ValueError(f"{path} is empty")
    header = [str(h).strip() if h is not None else "" for h in rows[0]]
    if "id" not in [h.lower() for h in header]:
        raise ValueError(f"{path}: the first row must contain an 'id' column")
    id_col = [h.lower() for h in header].index("id")
    # The instructor's export can have a second heading row (no id) before the data rows.
    first_data = 1
    while first_data < len(rows) and not _cell(rows[first_data], id_col):
        extra = rows[first_data]
        for col in range(len(header)):
            more = str(extra[col]).strip() if col < len(extra) and extra[col] is not None else ""
            if more:
                header[col] = f"{header[col]} | {more}" if header[col] else more
        first_data += 1
    max_by = {c["criterion_id"]: c["max_score"] for c in rubric["criteria"]}
    header = _map_headings(header, rubric)
    if not any(h in max_by for h in header):
        raise ValueError(f"{path}: none of the column headings is a rubric criterion. Use headings "
                         f"{min(max_by)} ... {max(max_by)}, or the criterion text as in the instructor's export.")
    pat = re.compile(rf"^{re.escape(ID_PREFIX)}_\d+$")
    out, errors = {}, []
    for r_no, row in enumerate(rows[first_data:], start=first_data + 1):
        rid = str(row[id_col]).strip() if id_col < len(row) and row[id_col] is not None else ""
        if not rid:
            continue
        if not pat.match(rid):
            errors.append(f"row {r_no}: id '{rid}' is not like {ID_PREFIX}_0001"); continue
        if rid in out:
            errors.append(f"row {r_no}: {rid} appears twice"); continue
        scores = {}
        for col, h in enumerate(header):
            if h in max_by and col < len(row):
                v = _int_or_none(row[col], f"row {r_no} {h}", max_by[h], errors)
                if v is not None:
                    scores[h] = v
        if not scores:
            errors.append(f"row {r_no}: {rid} has no criterion scores filled in"); continue
        out[rid] = scores
    if errors:
        raise ValueError(f"{path} has problems:\n  - " + "\n  - ".join(errors))
    return out


def load_ai(directory: Path) -> dict[str, dict[str, int]]:
    out = {}
    for p in sorted(Path(directory).glob(f"{ID_PREFIX}_*.json")):
        res = read_json(p)
        out[p.stem] = {c["criterion_id"]: c["suggested_points"] for c in res.get("criteria", [])
                       if c.get("suggested_points") is not None}
    return out


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
def evaluate(instructor: dict, ai: dict, rubric: dict) -> dict:
    crits = [c for c in rubric["criteria"] if c["criterion_id"] not in EXCLUDED_CRITERIA]
    ids = sorted(set(instructor) & set(ai))
    per, pooled_a, pooled_b = {}, [], []
    tot_ai, tot_in, tot_ids = [], [], []
    for c in crits:
        cid = c["criterion_id"]
        pairs = [(ai[i][cid], instructor[i][cid]) for i in ids if cid in ai[i] and cid in instructor[i]]
        a, b = [p[0] for p in pairs], [p[1] for p in pairs]
        pooled_a += a
        pooled_b += b
        per[cid] = {
            "n": len(pairs), "max_points": c["max_score"],
            "exact_agreement": round(sum(x == y for x, y in pairs) / len(pairs), 4) if pairs else None,
            "kappa": cohen_kappa(a, b),
            "weighted_kappa_quadratic": cohen_kappa(a, b, "quadratic") if c["max_score"] > 1 else None,
            "ai_mean": round(sum(a) / len(a), 3) if a else None,
            "instructor_mean": round(sum(b) / len(b), 3) if b else None,
        }
    for i in ids:     # totals only over criteria BOTH scored, so a blank cell does not count as 0
        shared = [c["criterion_id"] for c in crits if c["criterion_id"] in ai[i] and c["criterion_id"] in instructor[i]]
        if shared:
            tot_ids.append(i)
            tot_ai.append(sum(ai[i][c] for c in shared))
            tot_in.append(sum(instructor[i][c] for c in shared))
    diffs = [x - y for x, y in zip(tot_ai, tot_in)]
    return {
        "recordings": ids,
        "pooled": {"n_items": len(pooled_a),
                   "exact_agreement": round(sum(x == y for x, y in zip(pooled_a, pooled_b)) / len(pooled_a), 4) if pooled_a else None,
                   "kappa": cohen_kappa(pooled_a, pooled_b)},
        "totals": {"n": len(tot_ids), "icc_2_1": icc_2_1(tot_ai, tot_in),
                   "mean_abs_difference": round(sum(abs(d) for d in diffs) / len(diffs), 3) if diffs else None,
                   "mean_signed_difference_ai_minus_instructor": round(sum(diffs) / len(diffs), 3) if diffs else None,
                   "per_recording": [{"id": i, "ai": a, "instructor": b} for i, a, b in zip(tot_ids, tot_ai, tot_in)]},
        "per_criterion": per,
    }


def make_template(rubric: dict) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Font
    if SCORES_XLSX.exists():
        sys.exit(f"{SCORES_XLSX} already exists - not overwriting it.")
    wb = Workbook()
    ws = wb.active
    ws.title = "scores"
    ws.append(["id"] + [c["criterion_id"] for c in rubric["criteria"]] + ["notes"])
    for cell in ws[1]:
        cell.font = Font(bold=True)
    info = wb.create_sheet("criteria")
    info.append(["criterion_id", "name", "max_score"])
    for c in rubric["criteria"]:
        info.append([c["criterion_id"], c["name"], c["max_score"]])
    SCORES_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb.save(SCORES_XLSX)
    print(f"Created {SCORES_XLSX}: one row per recording, id = OSCE_xxxx, one column per criterion.")
    return SCORES_XLSX


def run(split: str = "all", out_dir: Path | None = None, quiet: bool = False) -> dict:
    rubric = load_rubric()
    instructor = load_instructor_scores(rubric)
    if split != "all":
        sp = common.GOLD_DIR / "split.json"
        if not sp.exists():
            raise FileNotFoundError(f"{sp} not found. Run: python annotation.py sample --n <N>")
        keep = set(read_json(sp)[split])
        instructor = {k: v for k, v in instructor.items() if k in keep}
    report = {"split": split, "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "instructor_recordings": sorted(instructor), "systems": {}}
    for name, d in SYSTEMS.items():
        ai = load_ai(d)
        if set(ai) & set(instructor):
            report["systems"][name] = evaluate(instructor, ai, rubric)
    out = Path(out_dir or common.EVAL_DIR) / f"grading_agreement_{split}.json"
    write_json(out, report)
    if not quiet:
        for name, r in report["systems"].items():
            p, t = r["pooled"], r["totals"]
            print(f"\n{name}: {len(r['recordings'])} recordings, {p['n_items']} criterion scores")
            print(f"  exact agreement {p['exact_agreement']}   kappa {p['kappa']}")
            print(f"  totals: ICC(2,1) {t['icc_2_1']}   mean |AI - instructor| {t['mean_abs_difference']}")
        if not report["systems"]:
            print("No recording has both instructor scores and AI results yet.")
        print(f"\nSaved: {out}")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Agreement between AI scores and instructor scores.")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("template", help="create an empty instructor_scores.xlsx")
    r = sub.add_parser("run", help="compute agreement (default)")
    r.add_argument("--split", choices=["dev", "test", "all"], default="all")
    args = p.parse_args()
    if args.cmd == "template":
        make_template(load_rubric())
    else:
        split = getattr(args, "split", "all")
        if split == "test":
            print("REMINDER: held-out TEST set. Do not change prompts/thresholds based on these numbers.")
        try:
            run(split)
        except (FileNotFoundError, ValueError) as exc:
            sys.exit(str(exc))


if __name__ == "__main__":
    main()
