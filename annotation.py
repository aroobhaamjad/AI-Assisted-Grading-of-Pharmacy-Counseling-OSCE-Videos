"""
annotation.py -- Step 5: build the human "gold standard" for a subset of transcripts.

You annotate in an Excel workbook (one per transcript) created from the
diarized transcript ONLY -- never from AI output, so the model cannot bias you.
Then `load` validates the workbook and writes data/gold/<id>.json, which the
evaluator compares against data/entities/<id>.json.

Commands:
    python annotation.py sample --n 10 --seed 42     # choose which transcripts, split dev/test
    python annotation.py create OSCE_0001            # make data/gold/workbooks/OSCE_0001.xlsx
    python annotation.py load   OSCE_0001            # validate it -> data/gold/OSCE_0001.json

Workbook sheets:
    README, Meta, Transcript (read-only reference), Criteria (reference),
    Entities (you fill), Criterion_Evidence (you fill)
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

import common
from common import (
    ENTITY_TYPES, MED_ROLES, SCHEMA_VERSION, assign_roles, extractable_criteria,
    fmt_ts, load_diarized, load_rubric, read_json, text_in_turn, transcript_sha256,
    write_json,
)
from ingestion import ID_PREFIX

MAX_ANNOTATION_ROWS = 500
ENTITY_HEADERS = ["turn", "type", "text", "canonical", "med_role", "notes"]
EVIDENCE_HEADERS = ["criterion_id", "evidence_turns", "quote", "notes"]
HEADER_FILL = PatternFill("solid", fgColor="DDEBF7")
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")

README_LINES = [
    "HOW TO ANNOTATE THIS TRANSCRIPT",
    "",
    "1. Read the 'Transcript' sheet. Each row is one TURN; the 'turn' number is what you cite everywhere.",
    "   Listen to the audio when the text looks wrong (speech recognition mishears drug names).",
    "2. Sheet 'Entities': one row per mention. Columns:",
    "   turn      - the turn number where the words occur",
    "   type      - pick from the dropdown (definitions and edge cases: section 6 of the build guide)",
    "   text      - the words EXACTLY as they appear in that turn (even if misspelled). Copy-paste.",
    "   canonical - MEDICATION/ALLERGY only: what you know it REALLY is, generic name preferred",
    "               (e.g. text 'True Lance' -> canonical 'plecanatide'). Leave blank if unsure.",
    "   med_role  - MEDICATION only: target / current / past / other",
    "   notes     - anything unusual (ASR error, diarization error, doubt)",
    "3. Sheet 'Criterion_Evidence': one row per time the STUDENT performs a rubric criterion.",
    "   criterion_id    - from the dropdown (descriptions are in the 'Criteria' sheet)",
    "   evidence_turns  - the student's turn number(s), e.g. 8   or   20,21   or   20-22",
    "   quote           - words copied from the evidence turn(s)",
    "   If a criterion is never performed, simply add no row for it.",
    "4. Annotate BEFORE looking at any AI output. Do not edit the 'Transcript' or 'Meta' sheets.",
    "5. Save, then run:  python annotation.py load <ID>",
    "",
    "C28 (information accuracy) is not annotated here: it is judged at the grading stage.",
]


# ===========================================================================
# sample: choose the annotation subset and split it into dev / test
# ===========================================================================
def available_ids() -> list[str]:
    pattern = re.compile(rf"^{re.escape(ID_PREFIX)}_\d+$")
    return sorted(p.stem for p in common.DIARIZED_DIR.glob("*.json") if pattern.match(p.stem))


def sample(n: int, seed: int, dev_fraction: float, force: bool) -> None:
    path = common.GOLD_DIR / "split.json"
    if path.exists() and not force:
        sys.exit(f"{path} already exists. Changing the split after seeing results contaminates "
                 "your test set. Use --force only if you have not evaluated anything yet.")
    ids = available_ids()
    if n > len(ids):
        sys.exit(f"Asked for {n} transcripts but only {len(ids)} are diarized: {ids}")
    chosen = random.Random(seed).sample(ids, n)
    n_dev = max(1, round(n * dev_fraction)) if n > 1 else n
    split = {"seed": seed, "n": n, "dev_fraction": dev_fraction,
             "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "dev": sorted(chosen[:n_dev]), "test": sorted(chosen[n_dev:])}
    write_json(path, split)
    print(f"dev  ({len(split['dev'])}): {split['dev']}\ntest ({len(split['test'])}): {split['test']}\n-> {path}")


# ===========================================================================
# create: write the workbook
# ===========================================================================
def _style_header(ws, headers: list[str]) -> None:
    for col, name in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=name)
        cell.font, cell.fill = Font(bold=True), HEADER_FILL
    ws.freeze_panes = "A2"


def _add_list_validation(ws, column: str, options: list[str]) -> None:
    dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
    dv.error, dv.errorTitle = "Pick a value from the list.", "Invalid value"
    ws.add_data_validation(dv)
    dv.add(f"{column}2:{column}{MAX_ANNOTATION_ROWS + 1}")


def create_workbook(anon_id: str, force: bool = False, gold_dir=None):
    path = (Path(gold_dir) / "workbooks" if gold_dir else common.WORKBOOK_DIR) / f"{anon_id}.xlsx"
    if path.exists() and not force:
        sys.exit(f"{path} already exists - refusing to overwrite your annotations. "
                 "Use --force only if you really want to start over.")

    diarized = load_diarized(anon_id)
    turns = diarized["turns"]
    roles, _, _ = assign_roles(turns)
    student = next(s for s, r in roles.items() if r == "student")
    criteria = extractable_criteria(load_rubric())

    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    for i, line in enumerate(README_LINES, 1):
        ws.cell(row=i, column=1, value=line)
    ws["A1"].font = Font(bold=True, size=13)
    ws.column_dimensions["A"].width = 110

    meta = wb.create_sheet("Meta")
    for i, (k, v) in enumerate([
        ("id", anon_id), ("transcript_sha256", transcript_sha256(turns)),
        ("student_speaker", student), ("annotator", ""), ("annotated_at", ""),
    ], 1):
        meta.cell(row=i, column=1, value=k).font = Font(bold=True)
        meta.cell(row=i, column=2, value=v)
    meta["B3"].fill = INPUT_FILL
    meta["B4"].fill = INPUT_FILL
    meta["D3"] = "<- pre-filled guess of who is the student; correct it if wrong"
    meta.column_dimensions["A"].width = 20
    meta.column_dimensions["B"].width = 70

    tr = wb.create_sheet("Transcript")
    _style_header(tr, ["turn", "speaker", "role (guess)", "start", "end", "text"])
    for i, t in enumerate(turns):
        tr.append([i, t["speaker"], roles[t["speaker"]], fmt_ts(t["start"]), fmt_ts(t["end"]), t["text"]])
    for col, width in zip("ABCDEF", (7, 13, 13, 9, 9, 120)):
        tr.column_dimensions[col].width = width
    for row in tr.iter_rows(min_row=2):
        row[5].alignment = Alignment(wrap_text=True, vertical="top")

    cr = wb.create_sheet("Criteria")
    _style_header(cr, ["criterion_id", "name", "description", "max_score"])
    for c in criteria:
        cr.append([c["criterion_id"], c["name"], c["description"], c["max_score"]])
    for col, width in zip("ABCD", (13, 36, 120, 10)):
        cr.column_dimensions[col].width = width

    ent = wb.create_sheet("Entities")
    _style_header(ent, ENTITY_HEADERS)
    _add_list_validation(ent, "B", list(ENTITY_TYPES))
    _add_list_validation(ent, "E", list(MED_ROLES))
    for col, width in zip("ABCDEF", (7, 16, 36, 28, 12, 50)):
        ent.column_dimensions[col].width = width

    ev = wb.create_sheet("Criterion_Evidence")
    _style_header(ev, EVIDENCE_HEADERS)
    _add_list_validation(ev, "A", [c["criterion_id"] for c in criteria])
    for col, width in zip("ABCD", (13, 16, 90, 50)):
        ev.column_dimensions[col].width = width

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    suffix = f" --gold-dir {gold_dir}" if gold_dir else ""
    print(f"Created {path}\nOpen it in Excel, annotate the 'Entities' and 'Criterion_Evidence' sheets, "
          f"then run: python annotation.py load {anon_id}{suffix}")
    return path


# ===========================================================================
# load: workbook -> validated gold JSON
# ===========================================================================
def parse_turn_list(value) -> list[int]:
    """'8' / 8 / '20,21' / '20-22' / '20, 22-23' -> sorted unique ints. Raises ValueError."""
    text = str(value).strip()
    if not text:
        raise ValueError("empty")
    out: set[int] = set()
    for part in re.split(r"[,;\s]+", text):
        if not part:
            continue
        if re.fullmatch(r"\d+", part):
            out.add(int(part))
        elif re.fullmatch(r"\d+-\d+", part):
            a, b = (int(x) for x in part.split("-"))
            if a > b:
                raise ValueError(f"bad range '{part}'")
            out.update(range(a, b + 1))
        else:
            raise ValueError(f"cannot read '{part}'")
    return sorted(out)


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip()


def read_workbook(anon_id: str, workbook_path=None, gold_dir=None) -> tuple[dict | None, list[str]]:
    """Return (gold_dict_or_None, list_of_error_messages). Collects ALL errors, not just the first."""
    path = workbook_path or ((Path(gold_dir) / "workbooks" if gold_dir else common.WORKBOOK_DIR) / f"{anon_id}.xlsx")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python annotation.py create {anon_id}"
                                + (f" --gold-dir {gold_dir}" if gold_dir else ""))

    diarized = load_diarized(anon_id)
    turns = diarized["turns"]
    speakers = {t["speaker"] for t in turns}
    criteria_ids = {c["criterion_id"] for c in extractable_criteria(load_rubric())}
    errors: list[str] = []

    wb = load_workbook(path, data_only=True)
    for sheet in ("Meta", "Entities", "Criterion_Evidence"):
        if sheet not in wb.sheetnames:
            return None, [f"Sheet '{sheet}' is missing - was the workbook edited structurally?"]

    meta = {_cell(r[0].value): _cell(r[1].value) for r in wb["Meta"].iter_rows(min_row=1, max_col=2) if r[0].value}
    if meta.get("id") != anon_id:
        errors.append(f"Meta: id is '{meta.get('id')}' but you are loading {anon_id}.")
    if meta.get("transcript_sha256") != transcript_sha256(turns):
        errors.append("Meta: transcript fingerprint differs from the current diarized file "
                      "(diarization was re-run?). Turn numbers may no longer match - re-create the workbook.")
    if meta.get("student_speaker") not in speakers:
        errors.append(f"Meta: student_speaker '{meta.get('student_speaker')}' is not one of {sorted(speakers)}.")

    entities = []
    for row_no, row in enumerate(wb["Entities"].iter_rows(min_row=2, max_col=len(ENTITY_HEADERS)), start=2):
        turn_v, type_v, text_v, canon_v, role_v, notes_v = (_cell(c.value) for c in row)
        if not any((turn_v, type_v, text_v, canon_v, role_v, notes_v)):
            continue
        where = f"Entities row {row_no}"
        if type_v not in ENTITY_TYPES:
            errors.append(f"{where}: type '{type_v}' is not one of {list(ENTITY_TYPES)}."); continue
        if not re.fullmatch(r"\d+", turn_v) or int(turn_v) >= len(turns):
            errors.append(f"{where}: turn '{turn_v}' must be a number from 0 to {len(turns) - 1}."); continue
        turn = int(turn_v)
        if not text_v:
            errors.append(f"{where}: text is empty."); continue
        if not text_in_turn(text_v, turns[turn]["text"]):
            errors.append(f"{where}: text '{text_v}' does not appear in turn {turn} "
                          f"('{turns[turn]['text'][:60]}...'). Copy the words exactly, or fix the turn number.")
            continue
        if type_v == "MEDICATION":
            if role_v not in MED_ROLES:
                errors.append(f"{where}: MEDICATION needs med_role in {list(MED_ROLES)}."); continue
        elif role_v:
            errors.append(f"{where}: med_role is only for MEDICATION (type is {type_v})."); continue
        if canon_v and type_v not in common.GROUNDED_TYPES:
            errors.append(f"{where}: canonical is only for {list(common.GROUNDED_TYPES)}."); continue
        entities.append({"type": type_v, "text": text_v, "turn": turn,
                         "canonical": canon_v or None, "med_role": role_v or None,
                         "notes": notes_v or None})

    behaviours = []
    for row_no, row in enumerate(wb["Criterion_Evidence"].iter_rows(min_row=2, max_col=len(EVIDENCE_HEADERS)), start=2):
        cid, turns_v, quote_v, notes_v = (_cell(c.value) for c in row)
        if not any((cid, turns_v, quote_v, notes_v)):
            continue
        where = f"Criterion_Evidence row {row_no}"
        if cid not in criteria_ids:
            errors.append(f"{where}: criterion_id '{cid}' is not an annotatable criterion."); continue
        try:
            ids = parse_turn_list(turns_v)
        except ValueError as exc:
            errors.append(f"{where}: evidence_turns '{turns_v}': {exc}."); continue
        bad = [i for i in ids if i >= len(turns)]
        if bad:
            errors.append(f"{where}: turn(s) {bad} do not exist (0-{len(turns) - 1})."); continue
        if not quote_v or not any(text_in_turn(quote_v, turns[i]["text"]) for i in ids):
            errors.append(f"{where}: quote must be copied from the evidence turn(s) {ids}."); continue
        behaviours.append({"criterion_id": cid, "turn_ids": ids, "quote": quote_v, "notes": notes_v or None})

    if not errors and not entities and not behaviours:
        errors.append("The Entities and Criterion_Evidence sheets are both empty - nothing has been annotated yet.")

    if errors:
        return None, errors

    entities.sort(key=lambda e: (e["turn"], e["type"], e["text"].lower()))
    behaviours.sort(key=lambda b: (b["turn_ids"][0], b["criterion_id"]))
    for n, e in enumerate(entities, 1):
        e["id"] = f"G{n:03d}"
    for n, b in enumerate(behaviours, 1):
        b["id"] = f"GB{n:03d}"

    return {
        "id": anon_id, "schema_version": SCHEMA_VERSION,
        "source": {"n_turns": len(turns), "transcript_sha256": meta["transcript_sha256"]},
        "annotator": meta.get("annotator") or None,
        "annotated_at": meta.get("annotated_at") or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "student_speaker": meta["student_speaker"],
        "entities": entities, "behaviours": behaviours,
    }, []


def load_gold(anon_id: str, gold_dir=None) -> None:
    gold, errors = read_workbook(anon_id, gold_dir=gold_dir)
    if errors:
        print(f"{len(errors)} problem(s) in the workbook - nothing was written:\n", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)
    out = Path(gold_dir or common.GOLD_DIR) / f"{anon_id}.json"
    write_json(out, gold)
    print(f"{anon_id}: {len(gold['entities'])} entities, {len(gold['behaviours'])} behaviour rows -> {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="Create and load human annotations.")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="choose the annotation subset and dev/test split")
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--dev-fraction", type=float, default=0.6)
    s.add_argument("--force", action="store_true")
    c = sub.add_parser("create", help="create the annotation workbook for one transcript")
    c.add_argument("anon_id")
    c.add_argument("--force", action="store_true")
    c.add_argument("--gold-dir", default=None, help="use e.g. data/gold_pass2 for a second annotation pass")
    l = sub.add_parser("load", help="validate a finished workbook and write the gold JSON")
    l.add_argument("anon_id")
    l.add_argument("--gold-dir", default=None, help="same folder you used with create")
    args = p.parse_args()

    if args.cmd == "sample":
        sample(args.n, args.seed, args.dev_fraction, args.force)
    elif args.cmd == "create":
        create_workbook(args.anon_id, args.force, args.gold_dir)
    else:
        load_gold(args.anon_id, args.gold_dir)


if __name__ == "__main__":
    main()