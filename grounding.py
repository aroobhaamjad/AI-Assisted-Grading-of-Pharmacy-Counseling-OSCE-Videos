"""
grounding.py -- Step 4b: map medication mentions to RxNorm codes (RxCUI).

Why: speech and ASR give us strings like "True Lance" or "trulence". Downstream
code needs ONE identifier per drug so "Trulance", "trulance" and "plecanatide"
can be recognised as related. RxNorm (from the US National Library of Medicine)
provides that identifier, the RxCUI, plus the link brand -> generic ingredient.

We call the public RxNav REST API (no UMLS licence needed; limit 20 requests/sec
per IP; NLM asks users to cache results). Lookup order, cheapest and most
trustworthy first:

  1. your curated glossary  (data/glossary/medications.json, optional)
  2. RxNorm exact / normalized string match      (rxcui.json?search=2)
  3. RxNorm approximate match + our own fuzzy check (approximateTerm.json)

An approximate hit is only accepted if the candidate's NAME is also textually
similar to what was said (rapidfuzz). Weak matches are flagged `needs_review`
or rejected -- never silently accepted.

Quick connectivity test (do this first on your machine):
    python grounding.py trulance "true lance" penicillin
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import requests
from rapidfuzz import fuzz, utils

import common
from common import normalize_text, read_json, write_json

RXNAV_BASE = "https://rxnav.nlm.nih.gov/REST"
MIN_INTERVAL_SEC = 0.1      # <= 10 requests/sec, comfortably under NLM's 20/sec limit

# Provisional thresholds on rapidfuzz's 0-100 similarity. They are STARTING
# VALUES, not truths: tune them on your development transcripts (never on test).
FUZZY_ACCEPT = 80.0         # >= accept: use it, no review needed
FUZZY_REJECT = 50.0         # <  reject: treat as "no match"; between = use but flag

INGREDIENT_TTY = "IN"       # RxNorm term type for an ingredient (e.g. plecanatide)


class RxNormUnavailable(RuntimeError):
    """The RxNav service could not be reached / returned an error."""


class RxNormClient:
    """Thin, cached wrapper around the four RxNav calls we need."""

    def __init__(self, cache_path: Path | None = None, session=None,
                 min_interval: float = MIN_INTERVAL_SEC, timeout: float = 20):
        self.cache_path = Path(cache_path) if cache_path else common.CACHE_DIR / "rxnorm_cache.json"
        self.session = session or requests.Session()
        self.min_interval = min_interval
        self.timeout = timeout
        self._cache = read_json(self.cache_path) if self.cache_path.exists() else {}
        self._last_call = 0.0
        self.network_calls = 0

    # -- one HTTP GET, cached on disk ------------------------------------
    def _get(self, path: str, params: dict) -> dict:
        key = path + "?" + urlencode(sorted(params.items()))
        if key in self._cache:
            return self._cache[key]["data"]

        wait = self.min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        try:
            resp = self.session.get(RXNAV_BASE + path, params=params, timeout=self.timeout)
            self._last_call = time.monotonic()
            resp.raise_for_status()
            data = resp.json() if resp.text.strip() else {}   # empty body = "no result"
        except (requests.RequestException, ValueError) as exc:
            raise RxNormUnavailable(f"RxNav request failed for {path}: {exc}") from exc

        self.network_calls += 1
        self._cache[key] = {
            "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "data": data,
        }
        write_json(self.cache_path, self._cache)
        return data

    # -- the four lookups ---------------------------------------------------
    def find_exact(self, term: str) -> list[str]:
        """RxCUIs whose name matches `term` exactly, else after normalization."""
        data = self._get("/rxcui.json", {"name": term, "search": 2})
        return list((data.get("idGroup") or {}).get("rxnormId") or [])

    def approximate(self, term: str, max_entries: int = 5) -> list[dict]:
        """Best-guess candidates, best first, one entry per RxCUI."""
        data = self._get("/approximateTerm.json", {"term": term, "maxEntries": max_entries})
        raw = (data.get("approximateGroup") or {}).get("candidate") or []
        raw = sorted(raw, key=lambda c: int(c.get("rank") or 10**6))
        by_rxcui: dict[str, dict] = {}
        for cand in raw:                      # the API repeats an RxCUI once per matching atom
            rxcui = cand.get("rxcui")
            if not rxcui:
                continue
            if rxcui not in by_rxcui:
                by_rxcui[rxcui] = {"rxcui": rxcui, "rank": int(cand.get("rank") or 0),
                                   "score": float(cand.get("score") or 0), "name": cand.get("name")}
            elif not by_rxcui[rxcui]["name"] and cand.get("name"):
                by_rxcui[rxcui]["name"] = cand["name"]   # only some atoms carry the name: keep it
        return list(by_rxcui.values())

    def properties(self, rxcui: str) -> dict | None:
        """name + term type (tty) of a concept; None if the RxCUI is not active."""
        data = self._get(f"/rxcui/{rxcui}/properties.json", {})
        return data.get("properties") or None

    def ingredients(self, rxcui: str, tty: str | None) -> list[dict]:
        """Generic ingredient(s) behind a concept (brand -> generic)."""
        if tty == INGREDIENT_TTY:
            props = self.properties(rxcui) or {}
            return [{"rxcui": rxcui, "name": props.get("name")}]
        return self.related(rxcui, INGREDIENT_TTY)

    def related(self, rxcui: str, tty: str) -> list[dict]:
        """Concepts of term type `tty` related to `rxcui` (e.g. tty="BN": brand names of an ingredient)."""
        data = self._get(f"/rxcui/{rxcui}/related.json", {"tty": tty})
        out = []
        for group in (data.get("relatedGroup") or {}).get("conceptGroup") or []:
            for prop in group.get("conceptProperties") or []:
                out.append({"rxcui": prop.get("rxcui"), "name": prop.get("name")})
        return out


# ---------------------------------------------------------------------------
# Glossary + grounding logic
# ---------------------------------------------------------------------------
_LEADING = re.compile(r"^(?:the|a|an|my|your|this|that)\s+")


def clean_term(term: str) -> str:
    """'The Trulance(R).' -> 'trulance'  (the registered-trademark sign is punctuation)"""
    return _LEADING.sub("", normalize_text(term))


def load_glossary(path: Path | None = None) -> dict[str, str]:
    """{"aliases": {"true lance": "trulance"}} -> {normalized alias: canonical}"""
    path = Path(path or common.GLOSSARY_PATH)
    if not path.exists():
        return {}
    aliases = read_json(path).get("aliases", {})
    return {clean_term(alias): canonical for alias, canonical in aliases.items()}


def _empty_result(note: str | None = None) -> dict:
    return {"method": "none", "rxcui": None, "name": None, "tty": None, "ingredients": [],
            "fuzzy_score": None, "needs_review": True, "note": note}


def ground_term(term: str, client: RxNormClient, glossary: dict[str, str] | None = None,
                accept: float = FUZZY_ACCEPT, reject: float = FUZZY_REJECT) -> dict:
    """Map one spoken/transcribed term to RxNorm. Always returns a dict with the
    keys of _empty_result(); `method` says how (or whether) it was matched."""
    cleaned = clean_term(term)
    if not cleaned:
        return _empty_result("empty term")

    lookup, via_glossary = cleaned, False
    if glossary and cleaned in glossary:
        lookup, via_glossary = glossary[cleaned], True

    note = f"glossary alias -> {lookup!r}" if via_glossary else None
    fuzzy, needs_review, best_name = None, False, None

    ids = client.find_exact(lookup)
    if ids:
        rxcui = ids[0]
        method = "glossary" if via_glossary else "exact"
        if len(ids) > 1:
            note = (note + "; " if note else "") + f"{len(ids)} exact matches, used first"
    else:
        best = None                                  # (fuzzy score, rxcui, name)
        for cand in client.approximate(lookup)[:3]:
            name = cand.get("name") or (client.properties(cand["rxcui"]) or {}).get("name")
            if not name:
                continue
            score = fuzz.token_set_ratio(lookup, name, processor=utils.default_process)
            if best is None or score > best[0]:
                best = (score, cand["rxcui"], name)
        if best is None:
            return _empty_result((note + "; " if note else "") + "no RxNorm candidates")
        fuzzy, rxcui, cand_name = best
        if fuzzy < reject:
            result = _empty_result((note + "; " if note else "")
                                   + f"best candidate rejected: {cand_name!r} (fuzzy {fuzzy:.0f})")
            result["fuzzy_score"] = round(fuzzy, 1)
            return result
        method, needs_review = "approximate", fuzzy < accept
        fuzzy = round(fuzzy, 1)
        best_name = cand_name

    props = client.properties(rxcui) or {}
    tty = props.get("tty")
    return {
        "method": method, "rxcui": rxcui, "name": props.get("name") or best_name, "tty": tty,
        "ingredients": client.ingredients(rxcui, tty), "fuzzy_score": fuzzy,
        "needs_review": needs_review, "note": note,
    }


# ---------------------------------------------------------------------------
# Command line: connectivity / sanity probe
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Look up terms in RxNorm (probe tool).")
    parser.add_argument("terms", nargs="+", help='e.g. trulance "true lance" penicillin')
    args = parser.parse_args()

    client = RxNormClient()
    glossary = load_glossary()
    try:
        for term in args.terms:
            print(f"\n=== {term!r}")
            print(json.dumps(ground_term(term, client, glossary), indent=2))
    except RxNormUnavailable as exc:
        sys.exit(f"\nCould not reach RxNav: {exc}\nCheck your internet/proxy and try again.")
    print(f"\n({client.network_calls} network calls; cache: {client.cache_path})")


if __name__ == "__main__":
    main()