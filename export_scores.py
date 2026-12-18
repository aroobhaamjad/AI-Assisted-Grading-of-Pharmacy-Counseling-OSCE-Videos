"""
export_scores.py -- export every recording's student scores as one spreadsheet (.xlsx)
or report (.pdf), laid out like the instructor's own scoring sheet: one row per
recording, one column per rubric criterion, plus a total.

For each recording the exported score per criterion is, in order of preference:
  * the instructor's reviewed score, if a review has been saved (final, else latest draft);
  * otherwise the AI-suggested score.
The "Status" column says which it is, so AI suggestions are never passed off as final grades.
C28 (instructor-only) is excluded, to match the instructor's sheet.

Used by the API:  GET /api/export/scores?format=xlsx|pdf
Command line:     python export_scores.py scores.xlsx     |     python export_scores.py scores.pdf
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from common import EXCLUDED_CRITERIA, load_rubric, read_json
from ingestion import STORAGE, display_name, get_db, list_recordings

RESULTS_DIR = STORAGE / "results"

NAVY = "17365D"
NAVY2 = "1F4E79"
ALT = "F4F7FA"
GREY = "8A94A0"


# --------------------------------------------------------------------------- data
def _latest_review(anon_id: str) -> dict | None:
    """The most recent saved review payload for a recording, or None."""
    with get_db() as conn:
        try:
            row = conn.execute(
                "SELECT payload, status FROM reviews WHERE anon_id=? ORDER BY version DESC LIMIT 1",
                (anon_id,),
            ).fetchone()
        except sqlite3.OperationalError:          # reviews table not created yet
            return None
    if row is None:
        return None
    payload = json.loads(row["payload"])
    payload["status"] = row["status"]
    return payload


def _ai_scores(anon_id: str) -> tuple[dict[str, int], str | None]:
    """{criterion_id: suggested_points} and the grading timestamp, from the AI result file."""
    path = RESULTS_DIR / f"{anon_id}.json"
    if not path.exists():
        return {}, None
    res = read_json(path)
    scores = {c["criterion_id"]: c.get("suggested_points") for c in res.get("criteria", [])}
    return scores, res.get("graded_at")


def gather(rubric: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Return (criteria, rows).

    criteria: the scored rubric criteria in order (C28 excluded), each the rubric dict.
    rows:     one dict per recording: id, scores{cid:pts|None}, total, penalty,
              final_total, status, reviewer, updated.
    """
    rubric = rubric or load_rubric()
    criteria = [c for c in rubric["criteria"] if c["criterion_id"] not in EXCLUDED_CRITERIA]
    ids = [c["criterion_id"] for c in criteria]

    rows: list[dict] = []
    for rec in list_recordings():
        anon_id = rec["anon_id"]
        ai, graded_at = _ai_scores(anon_id)
        review = _latest_review(anon_id)

        scores: dict[str, int | None] = {}
        if review:
            rev = {c["criterion_id"]: c.get("final_points") for c in review.get("criteria", [])}
            for cid in ids:
                scores[cid] = rev.get(cid) if rev.get(cid) is not None else ai.get(cid)
            status = "Final" if review.get("status") == "final" else "Draft review"
            reviewer = review.get("reviewer", "")
            penalty = int(review.get("penalty_points", 0) or 0)
            updated = review.get("saved_at") or review.get("ai_results_graded_at") or ""
        elif ai:
            scores = {cid: ai.get(cid) for cid in ids}
            status, reviewer, penalty, updated = "AI-suggested", "", 0, (graded_at or "")
        else:
            scores = {cid: None for cid in ids}
            status, reviewer, penalty, updated = "Not graded", "", 0, ""

        total = sum(v for v in scores.values() if isinstance(v, int))
        rows.append({
            "id": anon_id,
            "name": display_name(rec),
            "scores": scores,
            "total": total if status != "Not graded" else None,
            "penalty": penalty,
            "final_total": (total - penalty) if status != "Not graded" else None,
            "status": status,
            "reviewer": reviewer,
            "updated": (updated or "")[:10],
        })
    return criteria, rows


# --------------------------------------------------------------------------- xlsx
def build_xlsx(out_path: Path, rubric: dict | None = None) -> Path:
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    rubric = rubric or load_rubric()
    criteria, rows = gather(rubric)
    out_path = Path(out_path)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Student Scores"

    thin = Side(style="thin", color="D5DBE2")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    hdr_fill = PatternFill("solid", fgColor=NAVY)
    alt_fill = PatternFill("solid", fgColor=ALT)
    hdr_font = Font(name="Arial", size=9, bold=True, color="FFFFFF")
    base_font = Font(name="Arial", size=10)
    id_font = Font(name="Arial", size=10, bold=True)

    # columns: Student | ID | one per criterion | Total | Penalty | Final total | Status | Reviewer | Updated
    n_crit = len(criteria)
    first_crit = 3
    last_crit = first_crit + n_crit - 1
    col_total = last_crit + 1
    col_pen = col_total + 1
    col_final = col_pen + 1
    col_status = col_final + 1
    col_rev = col_status + 1
    col_upd = col_rev + 1
    last_col = col_upd

    # Row 1: title banner
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=last_col)
    t = ws.cell(1, 1, f"{rubric.get('title', 'Counseling Rubric')} — Student Scores (AI-assisted)")
    t.font = Font(name="Arial", size=13, bold=True, color=NAVY)
    t.alignment = Alignment(horizontal="left", vertical="center")
    ws.row_dimensions[1].height = 22

    # Row 2: sub-note
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=last_col)
    sub = ws.cell(2, 1, f"Generated {datetime.now():%Y-%m-%d %H:%M}.  Scores are the instructor's "
                        f"reviewed grade where a review exists, otherwise the AI suggestion (see Status). "
                        f"Maximum {sum(c['max_score'] for c in criteria)} points across {n_crit} criteria.")
    sub.font = Font(name="Arial", size=9, italic=True, color=GREY)
    ws.row_dimensions[2].height = 14

    # Row 3: headers
    hr = 3
    def put(col, value):
        c = ws.cell(hr, col, value)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = border
        return c

    put(1, "Student")
    put(2, "ID")
    for i, c in enumerate(criteria):
        put(first_crit + i, f"{c['criterion_id']}  ({c['max_score']})\n{c['description']}")
    put(col_total, "Total")
    put(col_pen, "Penalty")
    put(col_final, "Final total")
    put(col_status, "Status")
    put(col_rev, "Reviewer")
    put(col_upd, "Updated")
    ws.row_dimensions[hr].height = 58

    # Data
    for r, row in enumerate(rows):
        xr = hr + 1 + r
        shade = alt_fill if r % 2 else None

        def cell(col, value, *, bold=False, align="center"):
            c = ws.cell(xr, col, value)
            c.font = id_font if bold else base_font
            c.alignment = Alignment(horizontal=align, vertical="center", wrap_text=False)
            c.border = border
            if shade:
                c.fill = shade
            return c

        cell(1, row["name"], bold=True, align="left")
        cell(2, row["id"], align="left")
        for i, c in enumerate(criteria):
            v = row["scores"].get(c["criterion_id"])
            cell(first_crit + i, "" if v is None else v)
        rng = f"{get_column_letter(first_crit)}{xr}:{get_column_letter(last_crit)}{xr}"
        tc = cell(col_total, f"=SUM({rng})" if row["total"] is not None else "", bold=True)
        cell(col_pen, row["penalty"] if row["total"] is not None else "")
        fc = cell(col_final, f"={get_column_letter(col_total)}{xr}-{get_column_letter(col_pen)}{xr}"
                  if row["final_total"] is not None else "", bold=True)
        st = cell(col_status, row["status"], align="left")
        if row["status"] == "AI-suggested":
            st.font = Font(name="Arial", size=10, color="B06A00")
        elif row["status"] == "Not graded":
            st.font = Font(name="Arial", size=10, color=GREY)
        cell(col_rev, row["reviewer"], align="left")
        cell(col_upd, row["updated"], align="left")

    # Widths
    ws.column_dimensions["A"].width = 22          # Student
    ws.column_dimensions["B"].width = 12          # ID
    for i in range(n_crit):
        ws.column_dimensions[get_column_letter(first_crit + i)].width = 6.0
    ws.column_dimensions[get_column_letter(col_total)].width = 7
    ws.column_dimensions[get_column_letter(col_pen)].width = 8
    ws.column_dimensions[get_column_letter(col_final)].width = 9
    ws.column_dimensions[get_column_letter(col_status)].width = 14
    ws.column_dimensions[get_column_letter(col_rev)].width = 16
    ws.column_dimensions[get_column_letter(col_upd)].width = 12
    ws.freeze_panes = ws.cell(hr + 1, first_crit)

    # Second sheet: the criterion legend (id -> name -> full description -> max)
    leg = wb.create_sheet("Criteria")
    for col, head in enumerate(["Criterion", "Name", "Description", "Max points"], start=1):
        c = leg.cell(1, col, head)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="left", vertical="center")
    for r, c in enumerate(criteria, start=2):
        leg.cell(r, 1, c["criterion_id"]).font = id_font
        leg.cell(r, 2, c.get("name", "")).font = base_font
        d = leg.cell(r, 3, c.get("description", ""))
        d.font = base_font
        d.alignment = Alignment(wrap_text=True, vertical="top")
        leg.cell(r, 4, c["max_score"]).font = base_font
    leg.column_dimensions["A"].width = 11
    leg.column_dimensions["B"].width = 26
    leg.column_dimensions["C"].width = 90
    leg.column_dimensions["D"].width = 11
    leg.freeze_panes = "A2"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return out_path


# --------------------------------------------------------------------------- pdf
def build_pdf(out_path: Path, rubric: dict | None = None) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter, landscape
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

    rubric = rubric or load_rubric()
    criteria, rows = gather(rubric)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    navy = colors.HexColor("#17365D")
    navy2 = colors.HexColor("#1F4E79")
    alt = colors.HexColor("#F4F7FA")
    line = colors.HexColor("#D5DBE2")

    styles = getSampleStyleSheet()
    h = ParagraphStyle("h", parent=styles["Title"], fontName="Helvetica-Bold",
                       fontSize=15, textColor=navy, spaceAfter=2, alignment=0)
    sub = ParagraphStyle("sub", parent=styles["Normal"], fontName="Helvetica-Oblique",
                         fontSize=8, textColor=colors.HexColor("#5A6574"), spaceAfter=8)
    secs = ParagraphStyle("secs", parent=styles["Heading2"], fontName="Helvetica-Bold",
                          fontSize=11, textColor=navy2, spaceBefore=10, spaceAfter=4)
    small = ParagraphStyle("small", parent=styles["Normal"], fontName="Helvetica", fontSize=7, leading=9)

    doc = SimpleDocTemplate(str(out_path), pagesize=landscape(letter),
                            leftMargin=0.4 * inch, rightMargin=0.4 * inch,
                            topMargin=0.45 * inch, bottomMargin=0.45 * inch,
                            title="Student Scores")
    story = []
    story.append(Paragraph(f"{rubric.get('title', 'Counseling Rubric')} — Student Scores (AI-assisted)", h))
    story.append(Paragraph(
        f"Generated {datetime.now():%Y-%m-%d %H:%M}.  Scores are the instructor's reviewed grade where a "
        f"review exists, otherwise the AI suggestion (see Status). Maximum "
        f"{sum(c['max_score'] for c in criteria)} points across {len(criteria)} criteria. "
        f"Criterion codes are defined in the legend below.", sub))

    # Score matrix: Student | ID | criterion numbers (01..27) | Total | Final | Status
    head = ["Student", "ID"] + [c["criterion_id"][1:] for c in criteria] + ["Tot", "Fin", "Status"]
    data = [head]
    for row in rows:
        line_cells = [Paragraph(row["name"], small), row["id"].replace("OSCE_", "")]
        for c in criteria:
            v = row["scores"].get(c["criterion_id"])
            line_cells.append("" if v is None else str(v))
        line_cells.append("" if row["total"] is None else str(row["total"]))
        line_cells.append("" if row["final_total"] is None else str(row["final_total"]))
        line_cells.append({"AI-suggested": "AI", "Final": "Final", "Draft review": "Draft",
                           "Not graded": "—"}.get(row["status"], row["status"]))
        data.append(line_cells)

    avail = landscape(letter)[0] - 0.8 * inch
    name_w = 1.15 * inch
    id_w = 0.5 * inch
    tail_w = [0.3 * inch, 0.3 * inch, 0.5 * inch]
    crit_w = (avail - name_w - id_w - sum(tail_w)) / max(len(criteria), 1)
    col_widths = [name_w, id_w] + [crit_w] * len(criteria) + tail_w

    t = Table(data, colWidths=col_widths, repeatRows=1)
    ts = [
        ("BACKGROUND", (0, 0), (-1, 0), navy),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 6),
        ("FONTNAME", (1, 1), (1, -1), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("ALIGN", (0, 1), (0, -1), "LEFT"),
        ("ALIGN", (-1, 1), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, line),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]
    for r in range(1, len(data)):
        if r % 2 == 0:
            ts.append(("BACKGROUND", (0, r), (-1, r), alt))
    t.setStyle(TableStyle(ts))
    story.append(t)

    # Legend
    story.append(Paragraph("Criterion legend", secs))
    leg_data = [["Code", "Name", "Description", "Max"]]
    for c in criteria:
        leg_data.append([c["criterion_id"],
                         Paragraph(c.get("name", ""), small),
                         Paragraph(c.get("description", ""), small),
                         str(c["max_score"])])
    leg = Table(leg_data, colWidths=[0.6 * inch, 1.8 * inch, avail - 3.5 * inch, 0.5 * inch], repeatRows=1)
    leg.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), navy2),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 1), (0, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, line),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(leg)

    doc.build(story)
    return out_path


# --------------------------------------------------------------------------- cli
def main() -> None:
    import sys
    if len(sys.argv) < 2:
        sys.exit("usage: python export_scores.py <out.xlsx | out.pdf>")
    out = Path(sys.argv[1])
    if out.suffix.lower() == ".pdf":
        build_pdf(out)
    elif out.suffix.lower() in (".xlsx", ".xls"):
        build_xlsx(out)
    else:
        sys.exit("output must end in .xlsx or .pdf")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
