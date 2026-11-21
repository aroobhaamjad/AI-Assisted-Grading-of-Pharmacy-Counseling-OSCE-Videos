"""
station_meds.py -- the medication(s) counseled at the OSCE station of a recording.

The instructor types the drug once (e.g. "Viberzi") when uploading. This module looks it up in
RxNorm and stores its official names, so nobody maintains a drug list by hand:

    entered "Viberzi"  ->  brand: Viberzi    generic: eluxadoline   (from RxNorm)

The names are then used by
  * transcription.py : as the words speech recognition should expect (with --vocab)
  * grading.py       : so the grader knows the correct brand + generic pair (C11, accuracy)

Stored in data/station_meds/<id>.json. If RxNav cannot be reached, the entered names are
stored anyway (marked "not looked up") and can be looked up again later.

Usage:
    python station_meds.py OSCE_0002 Viberzi
    python station_meds.py OSCE_0001 "Trulance"
    python station_meds.py OSCE_0001            # show what is stored
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from common import read_json, write_json
from ingestion import STORAGE, get_recording

STATION_DIR = STORAGE / "station_meds"
MAX_BRANDS = 5            # a common generic can have dozens of brands; keep the most relevant few


def path_for(anon_id: str) -> Path:
    return STATION_DIR / f"{anon_id}.json"


def parse_names(text: str | list[str] | None) -> list[str]:
    """'Viberzi, eluxadoline' / ['Viberzi'] -> ['Viberzi', 'eluxadoline'] (trimmed, no duplicates)."""
    if text is None:
        return []
    items = text if isinstance(text, list) else str(text).replace(";", ",").split(",")
    seen, out = set(), []
    for item in items:
        name = " ".join(str(item).split())
        if name and name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out


def look_up(name: str, client, glossary: dict | None = None) -> dict:
    """One entered name -> its RxNorm brand and generic names."""
    from grounding import ground_term
    res = ground_term(name, client, glossary)
    entry = {"entered": name, "rxcui": res.get("rxcui"), "rxnorm_name": res.get("name"),
             "tty": res.get("tty"), "method": res.get("method"), "needs_review": res.get("needs_review"),
             "generic": [], "brand": []}
    if not res.get("rxcui"):
        entry["note"] = res.get("note") or "not found in RxNorm"
        return entry
    entry["generic"] = [i["name"] for i in res.get("ingredients") or [] if i.get("name")]
    if res.get("tty") == "BN":
        entry["brand"] = [res.get("name")]
    else:
        brands = []
        for ingr in res.get("ingredients") or []:
            if ingr.get("rxcui"):
                brands += [b["name"] for b in client.related(ingr["rxcui"], "BN") if b.get("name")]
        # a brand the instructor typed comes first, then the others
        brands = sorted(set(brands), key=lambda b: (b.lower() != name.lower(), b.lower()))
        entry["brand"] = brands[:MAX_BRANDS]
    return entry


def set_station_medications(anon_id: str, names, client=None) -> dict:
    """Look up and store the station medication(s) of a recording. Returns what was stored."""
    get_recording(anon_id)                                   # raises KeyError if unknown
    entered = parse_names(names)
    record = {"id": anon_id, "entered": entered, "medications": [], "looked_up": False,
              "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if entered:
        from grounding import RxNormClient, RxNormUnavailable, load_glossary
        try:
            client = client or RxNormClient()
            glossary = load_glossary()
            record["medications"] = [look_up(n, client, glossary) for n in entered]
            record["looked_up"] = True
        except RxNormUnavailable as exc:
            record["medications"] = [{"entered": n, "generic": [], "brand": [], "note": "not looked up"} for n in entered]
            record["note"] = f"RxNorm could not be reached ({exc}); run station_meds.py again later."
    write_json(path_for(anon_id), record)
    return record


def load_station(anon_id: str | None) -> dict | None:
    if not anon_id:
        return None
    p = path_for(anon_id)
    return read_json(p) if p.exists() else None


def station_terms(anon_id: str | None) -> list[str]:
    """All names to expect for this recording: entered, generic, brand (no duplicates)."""
    st = load_station(anon_id)
    if not st:
        return []
    terms = []
    for m in st.get("medications") or []:
        terms += [m.get("entered")] + list(m.get("brand") or []) + list(m.get("generic") or [])
    return parse_names([t for t in terms if t])


def describe(anon_id: str | None) -> str:
    """One line for the grader prompt, e.g.
    'Medication for this station (entered by the instructor): Viberzi -- brand name Viberzi; generic name eluxadoline.'"""
    st = load_station(anon_id)
    if not st or not st.get("medications"):
        return ""
    parts = []
    for m in st["medications"]:
        bits = []
        if m.get("brand"):
            bits.append("brand name " + ", ".join(m["brand"]))
        if m.get("generic"):
            bits.append("generic name " + ", ".join(m["generic"]))
        parts.append(m["entered"] + (" (" + "; ".join(bits) + ")" if bits else ""))
    return ("Medication for this station, entered by the instructor, with official names from RxNorm: "
            + "; ".join(parts) + ".")


def main() -> None:
    p = argparse.ArgumentParser(description="Set or show the station medication(s) of a recording.")
    p.add_argument("anon_id")
    p.add_argument("names", nargs="*", help='e.g. Viberzi   or   "Trulance, plecanatide"')
    args = p.parse_args()
    try:
        if args.names:
            rec = set_station_medications(args.anon_id, ", ".join(args.names))
        else:
            rec = load_station(args.anon_id)
            if rec is None:
                sys.exit(f"No station medication stored for {args.anon_id}.")
    except KeyError as exc:
        sys.exit(str(exc))
    for m in rec.get("medications", []):
        print(f"{m['entered']}: brand {m.get('brand') or '-'}  generic {m.get('generic') or '-'}"
              + (f"  ({m['note']})" if m.get("note") else "")
              + ("  [check: approximate match]" if m.get("needs_review") else ""))
    if rec.get("note"):
        print(rec["note"])
    print(f"-> {path_for(args.anon_id)}")


if __name__ == "__main__":
    main()
