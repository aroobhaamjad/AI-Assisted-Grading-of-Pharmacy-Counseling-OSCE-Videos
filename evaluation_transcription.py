"""
evaluation_transcription.py  --  Step 2 evaluation: score an ASR transcript against a
human-made gold standard (the transcription stage, Step 2, is transcription.py).

What it measures
    1. WER (word error rate) over the whole transcript.
    2. Entity accuracy for the things that matter clinically:
       medication names, dosages, frequencies, medical/pharmacology terms.

Usage
    python evaluation_transcription.py OSCE_0001
        # data/gold/transcripts/OSCE_0001.txt  vs  data/transcripts/OSCE_0001.json
    python evaluation_transcription.py --all
        # every data/gold/transcripts/*.txt that has a transcript
    python evaluation_transcription.py DEMO --gold examples/demo_gold.txt --hyp examples/demo_hyp.json

Output: data/evaluations/<id>.json (and data/evaluations/summary.json with --all).
The lexicon is read from lexicon.json in the folder you run from (--lexicon to change).

Vocabulary:  "gold" / "reference" = the human-verified transcript (the truth)
             "hyp" / "hypothesis" = what the ASR system produced
"""
import argparse
import json
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from ingestion import STORAGE

GOLD_DIR = STORAGE / "gold/transcripts"
TRANSCRIPT_DIR = STORAGE / "transcripts"
EVAL_DIR = STORAGE / "evaluations"
LEXICON_PATH = Path("lexicon.json")
CATEGORIES = ("medications", "dosages", "frequencies", "terms")


# ============================================================================
# 1) NORMALIZATION
#    "five hundred milligrams" and "500 mg" mean the same thing. If we compared
#    them raw, WER would punish formatting, not listening. So both gold and
#    hypothesis go through the SAME normalizer before any comparison.
#    (Every rule here is a decision you should be able to defend and report.)
# ============================================================================
_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
          "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}
_TEENS = {"ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
          "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
         "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_NUMS = {**_UNITS, **_TEENS, **_TENS}

# Which kind of number-word may continue a number, given the previous word.
# "twenty one" is one number (tens -> unit); "one two" is two numbers (unit -> unit: not allowed).
_NEXT = {
    "unit": {"hundred", "thousand"},
    "teen": {"hundred", "thousand"},
    "tens": {"unit", "thousand"},
    "hundred": {"unit", "teen", "tens", "thousand"},
    "thousand": {"unit", "teen", "tens", "hundred"},
}


def _kind(word: str):
    if word in _UNITS:
        return "unit"
    if word in _TEENS:
        return "teen"
    if word in _TENS:
        return "tens"
    if word in ("hundred", "thousand"):
        return word
    return None


def _value(words: list[str]) -> int:
    """['five','hundred','fifty'] -> 550"""
    total = current = 0
    for w in words:
        if w == "hundred":
            current = (current or 1) * 100
        elif w == "thousand":
            total += (current or 1) * 1000
            current = 0
        else:
            current += _NUMS[w]
    return total + current


def words_to_numbers(text: str) -> str:
    """'five hundred and fifty' -> '550',  'two point five' -> '2.5',  'one two three' -> '1 2 3'."""
    toks = text.split()
    out, i = [], 0
    while i < len(toks):
        kind = _kind(toks[i])
        if kind in (None, "hundred", "thousand"):   # a number must start with unit/teen/tens
            out.append(toks[i])
            i += 1
            continue
        words, prev = [toks[i]], kind
        i += 1
        while i < len(toks):
            tok = toks[i]
            # "one hundred AND fifty": skip the 'and' if a number word follows it
            if (tok == "and" and prev in ("hundred", "thousand") and i + 1 < len(toks)
                    and _kind(toks[i + 1]) in ("unit", "teen", "tens")):
                i += 1
                continue
            k = _kind(tok)
            if k and k in _NEXT[prev]:
                words.append(tok)
                prev = k
                i += 1
            else:
                break
        number = str(_value(words))
        # decimals: "two point five" -> 2.5
        if i + 1 < len(toks) and toks[i] == "point" and toks[i + 1] in _UNITS:
            i += 1
            digits = ""
            while i < len(toks) and toks[i] in _UNITS:
                digits += str(_UNITS[toks[i]])
                i += 1
            number += "." + digits
        out.append(number)
    return " ".join(out)


# Spoken/written unit variants -> one canonical spelling.
UNIT_CANON = {
    "milligram": "mg", "milligrams": "mg", "mgs": "mg",
    "microgram": "mcg", "micrograms": "mcg", "mcgs": "mcg", "ug": "mcg",
    "gram": "g", "grams": "g", "gm": "g", "gms": "g",
    "milliliter": "ml", "milliliters": "ml", "millilitre": "ml", "millilitres": "ml", "mls": "ml",
    "millimole": "mmol", "millimoles": "mmol",
    "unit": "units", "percent": "%",
    "tablets": "tablet", "capsules": "capsule", "puffs": "puff", "drops": "drop",
}

# British -> American spellings (ASR and human transcribers disagree on these).
SPELLING = {
    "anaemia": "anemia", "oedema": "edema", "diarrhoea": "diarrhea", "haemorrhage": "hemorrhage",
    "paediatric": "pediatric", "anaesthetic": "anesthetic", "oesophagus": "esophagus",
    "hypoglycaemia": "hypoglycemia", "hyperglycaemia": "hyperglycemia",
    "hyperkalaemia": "hyperkalemia", "hypokalaemia": "hypokalemia", "hyponatraemia": "hyponatremia",
}


# Spoken/written variants that are the SAME words, not transcription mistakes.
# Applied to BOTH gold and hypothesis in "full" mode only (strict stays raw).
VARIANTS = {
    "ok": "okay",
    "thankyou": "thank you", "ofcourse": "of course", "everyday": "every day",
    "everytime": "every time", "makeup": "make up", "pickup": "pick up",
    "cause": "because", "mins": "minutes",
}
# Two-word forms collapsed to ONE canonical token (apostrophe kept, so "we're" != "were").
# "I am" and "I'm" both become "i'm"; "going to" and "gonna" both become "gonna".
BIGRAMS = {
    ("i", "am"): "i'm", ("i", "have"): "i've", ("i", "will"): "i'll", ("i", "would"): "i'd",
    ("you", "are"): "you're", ("you", "have"): "you've", ("you", "will"): "you'll", ("you", "would"): "you'd",
    ("we", "are"): "we're", ("we", "have"): "we've", ("we", "will"): "we'll",
    ("they", "are"): "they're", ("they", "have"): "they've", ("they", "will"): "they'll",
    ("he", "is"): "he's", ("she", "is"): "she's", ("it", "is"): "it's", ("that", "is"): "that's",
    ("what", "is"): "what's", ("there", "is"): "there's", ("here", "is"): "here's", ("let", "us"): "let's",
    ("do", "not"): "don't", ("does", "not"): "doesn't", ("did", "not"): "didn't",
    ("is", "not"): "isn't", ("are", "not"): "aren't", ("was", "not"): "wasn't", ("were", "not"): "weren't",
    ("have", "not"): "haven't", ("has", "not"): "hasn't", ("had", "not"): "hadn't",
    ("would", "not"): "wouldn't", ("could", "not"): "couldn't", ("should", "not"): "shouldn't",
    ("will", "not"): "won't", ("can", "not"): "can't", ("cannot",): "can't",
    ("going", "to"): "gonna", ("want", "to"): "wanna", ("got", "to"): "gotta",
    ("all", "right"): "alright",
}
# Apostrophe-less spellings a human typist may have used -> the same canonical token.
# (Only forms that cannot be ordinary words: "were", "well", "ill" are deliberately absent.)
NO_APOSTROPHE = {
    "im": "i'm", "ive": "i've", "youre": "you're", "youve": "you've", "youll": "you'll",
    "theyre": "they're", "theyve": "they've", "theyll": "they'll", "weve": "we've",
    "hes": "he's", "shes": "she's", "its": "it's", "thats": "that's", "whats": "what's",
    "theres": "there's", "heres": "here's", "lets": "let's",
    "dont": "don't", "doesnt": "doesn't", "didnt": "didn't", "isnt": "isn't", "arent": "aren't",
    "wasnt": "wasn't", "werent": "weren't", "havent": "haven't", "hasnt": "hasn't",
    "hadnt": "hadn't", "wouldnt": "wouldn't", "couldnt": "couldn't", "shouldnt": "shouldn't",
    "wont": "won't", "cant": "can't",
}
ORDINALS = {"1st": "first", "2nd": "second", "3rd": "third", "4th": "fourth", "5th": "fifth",
            "6th": "sixth", "7th": "seventh", "8th": "eighth", "9th": "ninth", "10th": "tenth"}
# Multi-word joins: "head ache" / "eye lid" are one word in the other spelling.
JOINS = {("head", "ache"): "headache", ("eye", "lid"): "eyelid", ("eye", "lids"): "eyelids"}


def _collapse(tokens: list[str], table: dict) -> list[str]:
    """Replace known word pairs (or single words, for 1-tuples) by one canonical token."""
    out, i = [], 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) in table:
            out.append(table[(tokens[i], tokens[i + 1])])
            i += 2
        elif (tokens[i],) in table:
            out.append(table[(tokens[i],)])
            i += 1
        else:
            out.append(tokens[i])
            i += 1
    return out


def normalize(text: str, full: bool = True) -> str:
    """
    full=False ("strict"): lowercase + strip punctuation only (apostrophes removed).
    full=True  (default):  also spellings, number words -> digits, unit variants,
                           contractions ("I am" == "I'm"), spacing variants ("every day" == "everyday").
    """
    t = text.lower()
    t = re.sub(r"\[[^\]]*\]", " ", t)               # drop annotations like [inaudible]
    t = t.replace("\u00b5", "u")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)       # 1,000 -> 1000
    t = t.replace("\u2019", "'")                     # curly apostrophe -> straight
    if not full:
        t = t.replace("'", "")                       # don't -> dont (strict, same on both sides)
    t = t.replace("%", " % ")
    t = re.sub(r"[^\w%.'\s]", " ", t)                # punctuation, hyphens, slashes -> space
    t = re.sub(r"(?<![a-z])'|'(?![a-z])", " ", t)    # quote marks that are not inside a word
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t)       # periods that are not decimal points
    if full:
        t = " ".join(SPELLING.get(w, w) for w in t.split())
        t = " ".join(ORDINALS.get(w, w) for w in t.split())
        t = words_to_numbers(t)
        t = re.sub(r"(\d)([a-z]+)", r"\1 \2", t)    # 500mg -> 500 mg
        t = " ".join(UNIT_CANON.get(w, w) for w in t.split())
        # --- same-words-different-spelling (decisions to report) ---
        toks = []
        for w in t.split():                          # "everyday" -> "every day", "ok" -> "okay"
            toks.extend(VARIANTS.get(w, w).split())
        toks = _collapse(toks, JOINS)
        toks = [NO_APOSTROPHE.get(w, w) for w in toks]
        toks = _collapse(toks, BIGRAMS)
        t = " ".join(toks)
    return " ".join(t.split())


# ============================================================================
# 2) WER  =  (Substitutions + Deletions + Insertions) / words in the reference
#    Computed with Levenshtein (edit) distance + a backtrace so we can also
#    list WHICH words were wrong. (Memory is O(n*m): fine for OSCE-length
#    recordings of ~10 min; chunk the text for hour-long audio.)
# ============================================================================
def compute_wer(ref: list[str], hyp: list[str], keep_errors: bool = True) -> dict:
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j - 1] + cost,   # match / substitution
                           dp[i - 1][j] + 1,          # deletion  (ref word missing in hyp)
                           dp[i][j - 1] + 1)          # insertion (extra word in hyp)

    # Walk back from the corner to recover the actual operations.
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", i - 1, ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", i - 1, ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", i, None, hyp[j - 1]))
            j -= 1
    ops.reverse()

    s = sum(1 for o in ops if o[0] == "sub")
    d = sum(1 for o in ops if o[0] == "del")
    ins = sum(1 for o in ops if o[0] == "ins")
    result = {"ref_words": n, "hyp_words": m, "substitutions": s, "deletions": d,
              "insertions": ins, "wer": (s + d + ins) / n if n else None}
    if keep_errors:
        result["errors"] = [{"type": o[0], "ref_position": o[1], "ref": o[2], "hyp": o[3]}
                            for o in ops if o[0] != "ok"]
    return result


# ============================================================================
# 3) ENTITY EXTRACTION
#    WER treats every word equally, but "the" -> "a" is harmless while
#    "5 mg" -> "15 mg" is dangerous. So we pull out the clinically important
#    items from BOTH texts and compare those separately.
# ============================================================================
def _num(s: str) -> str:
    """'500.0' -> '500', '2.50' -> '2.5'"""
    return format(float(s), "f").rstrip("0").rstrip(".")


DOSE_RE = re.compile(
    r"(?<!\S)(\d+(?:\.\d+)?) (mg|mcg|g|ml|units|iu|mmol|%|tablet|capsule|puff|drop)(?!\S)")

_PER = r"(?: (?:a|per|each|every))?"
# Order matters: specific rules first. Each match is blanked out so a later,
# more general rule (e.g. bare "daily") can't count the same words again.
FREQ_RULES = [
    (r"(?<!\S)(?:every|each) (\d+)(?: (?:to|or) (\d+))? hours?(?!\S)",
     lambda m: f"q{m.group(1)}{'-' + m.group(2) if m.group(2) else ''}h"),
    (r"(?<!\S)(?:every|each) other day(?!\S)|(?<!\S)alternate days(?!\S)", "every-other-day"),
    (r"(?<!\S)twice" + _PER + r" week(?:ly)?(?!\S)", "2x/week"),
    (r"(?<!\S)(?:once" + _PER + r" week|weekly|(?:every|each) week)(?!\S)", "1x/week"),
    (r"(?<!\S)(?:twice" + _PER + r" (?:day|daily)|2 times" + _PER + r" (?:day|daily)|bd|bid)(?!\S)", "2x/day"),
    (r"(?<!\S)(?:3 times" + _PER + r" (?:day|daily)|thrice daily|tds|tid)(?!\S)", "3x/day"),
    (r"(?<!\S)(?:4 times" + _PER + r" (?:day|daily)|qds|qid)(?!\S)", "4x/day"),
    (r"(?<!\S)(?:once" + _PER + r" (?:day|daily)|1 times?" + _PER + r" (?:day|daily)"
     r"|od|qd|daily|(?:every|each) day)(?!\S)", "1x/day"),
    (r"(?<!\S)(?:at night|nightly|nocte|at bedtime|before bed(?:time)?)(?!\S)", "nocte"),
    (r"(?<!\S)(?:in the morning|every morning|each morning|mane)(?!\S)", "mane"),
    (r"(?<!\S)(?:as needed|as required|when needed|when required|prn)(?!\S)", "prn"),
    (r"(?<!\S)(?:with|after) (?:meals|food)(?!\S)", "with-food"),
    (r"(?<!\S)before (?:meals|food)(?!\S)", "before-food"),
]


def extract_frequencies(text: str) -> list[str]:
    found, work = [], text
    for pattern, canon in FREQ_RULES:
        def repl(m, canon=canon):
            found.append(canon(m) if callable(canon) else canon)
            return " " * len(m.group(0))
        work = re.sub(pattern, repl, work)
    return found


def _stem(term: str) -> str:
    """'side effects' -> 'side effect';  'steroid' stays.  Used so singular/plural both count."""
    return term[:-1] if len(term) > 3 and term.endswith("s") and not term.endswith("ss") else term


def count_terms(text: str, terms: list[str], plural_ok: bool = False) -> list[str]:
    """Every occurrence of every lexicon term (whole-word / whole-phrase match).
    plural_ok=True: 'steroid' also matches 'steroids' (still reported under the lexicon term).
    Medication names always use plural_ok=False: a drug name must match exactly."""
    found = []
    if plural_ok:
        # "side effect" and "side effects" are ONE term: count each mention once, not once per spelling.
        seen, unique = set(), []
        for term in terms:
            if _stem(term) not in seen:
                seen.add(_stem(term))
                unique.append(term)
        terms = unique
    for term in terms:
        if plural_ok:
            pat = rf"(?<!\S){re.escape(_stem(term))}(?:s|es)?(?!\S)"
        else:
            pat = rf"(?<!\S){re.escape(term)}(?!\S)"
        n = len(re.findall(pat, text))
        found.extend([term] * n)
    return found


def extract_entities(norm_text: str, lexicon: dict) -> dict:
    return {
        "medications": count_terms(norm_text, lexicon["medications"]),
        "dosages": [f"{_num(m.group(1))} {m.group(2)}" for m in DOSE_RE.finditer(norm_text)],
        "frequencies": extract_frequencies(norm_text),
        "terms": count_terms(norm_text, lexicon["terms"], plural_ok=True),
    }


def load_lexicon(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    # Lexicon entries go through the same normalizer ("co-amoxiclav" -> "co amoxiclav").
    return {k: sorted({normalize(x) for x in raw[k]}) for k in ("medications", "terms")}


# ============================================================================
# 4) ENTITY SCORING: precision, recall, F1
#    recall    = of the entities that were really said, how many did we catch?
#    precision = of the entities we output, how many were really said?
#    A missed dose lowers recall; an invented/wrong dose lowers precision.
# ============================================================================
def prf(tp: int, n_gold: int, n_hyp: int) -> dict:
    recall = tp / n_gold if n_gold else None
    precision = tp / n_hyp if n_hyp else None
    if n_gold == 0 and n_hyp == 0:
        f1 = None
    elif tp == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def score_entities(gold: list[str], hyp: list[str]) -> dict:
    g, h = Counter(gold), Counter(hyp)
    tp = sum((g & h).values())               # multiset intersection: each mention counted once
    return {"gold_count": len(gold), "hyp_count": len(hyp), "true_positives": tp,
            **prf(tp, len(gold), len(hyp)),
            "missed": dict(g - h),           # said, but not found in the transcript
            "spurious": dict(h - g)}         # in the transcript, but never said


def heard_as(term: str, hyp_tokens: list[str], min_ratio: float = 0.6):
    """
    For a missed term, find the most similar word(s) in the hypothesis:
    shows HOW the ASR got it wrong ("metformin" -> "met forming").
    Compares against spans of n-1..n+1 words, since ASR often splits/merges words.
    """
    n = len(term.split())
    best_ratio, best = 0.0, None
    for size in range(max(1, n - 1), n + 2):
        for i in range(len(hyp_tokens) - size + 1):
            cand = " ".join(hyp_tokens[i:i + size])
            if cand == term:
                continue
            r = SequenceMatcher(None, term, cand).ratio()
            if r > best_ratio:
                best_ratio, best = r, cand
    if best and best_ratio >= min_ratio:
        return {"heard": best, "similarity": round(best_ratio, 2)}
    return None


# ============================================================================
# 5) PUTTING IT TOGETHER
# ============================================================================
def evaluate(gold_raw: str, hyp_raw: str, lexicon: dict) -> dict:
    if not normalize(gold_raw):
        raise ValueError("Gold transcript is empty after normalization")
    gold_n, hyp_n = normalize(gold_raw), normalize(hyp_raw)
    g_tok, h_tok = gold_n.split(), hyp_n.split()

    result = {
        "wer": compute_wer(g_tok, h_tok),   # headline number (normalized)
        "wer_strict": compute_wer(normalize(gold_raw, False).split(),
                                  normalize(hyp_raw, False).split(), keep_errors=False),
        "entities": {},
    }
    gold_ents, hyp_ents = extract_entities(gold_n, lexicon), extract_entities(hyp_n, lexicon)
    for cat in CATEGORIES:
        res = score_entities(gold_ents[cat], hyp_ents[cat])
        if cat in ("medications", "terms"):
            hints = {t: heard_as(t, h_tok) for t in res["missed"]}
            res["heard_as"] = {t: v for t, v in hints.items() if v}
        result["entities"][cat] = res
    return result


def load_text(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".json":      # our transcription.py output
        data = json.loads(path.read_text(encoding="utf-8"))
        segments = data["segments"] if isinstance(data, dict) else data
        return " ".join(s["text"] for s in segments)
    return path.read_text(encoding="utf-8")


def summarize(results: dict) -> dict:
    """Corpus-level numbers. Micro-average = pool all errors/mentions, then divide
    (so long recordings count more than short ones, which is what you want for WER)."""
    s = sum(r["wer"]["substitutions"] for r in results.values())
    d = sum(r["wer"]["deletions"] for r in results.values())
    i = sum(r["wer"]["insertions"] for r in results.values())
    n = sum(r["wer"]["ref_words"] for r in results.values())
    ss = sum(r["wer_strict"]["substitutions"] for r in results.values())
    sd = sum(r["wer_strict"]["deletions"] for r in results.values())
    si = sum(r["wer_strict"]["insertions"] for r in results.values())
    sn = sum(r["wer_strict"]["ref_words"] for r in results.values())
    out = {"recordings": sorted(results), "wer": {"ref_words": n, "substitutions": s, "deletions": d,
                                                  "insertions": i, "wer": (s + d + i) / n if n else None},
           "wer_strict": {"ref_words": sn, "substitutions": ss, "deletions": sd,
                          "insertions": si, "wer": (ss + sd + si) / sn if sn else None},
           "entities": {}}
    for cat in CATEGORIES:
        tp = sum(r["entities"][cat]["true_positives"] for r in results.values())
        ng = sum(r["entities"][cat]["gold_count"] for r in results.values())
        nh = sum(r["entities"][cat]["hyp_count"] for r in results.values())
        out["entities"][cat] = {"gold_count": ng, "hyp_count": nh, "true_positives": tp, **prf(tp, ng, nh)}
    return out


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
def pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def print_report(name: str, r: dict) -> None:
    w, ws = r["wer"], r["wer_strict"]
    print(f"\n=== {name} ===")
    print(f"WER (normalized): {pct(w['wer'])}   S={w['substitutions']} D={w['deletions']} "
          f"I={w['insertions']} over {w['ref_words']} reference words")
    print(f"WER (strict):     {pct(ws['wer'])}   (lowercase + punctuation only)")
    for cat in CATEGORIES:
        e = r["entities"][cat]
        print(f"\n{cat.capitalize():<12} recall {pct(e['recall'])}  precision {pct(e['precision'])}  "
              f"F1 {pct(e['f1'])}   (gold {e['gold_count']}, transcript {e['hyp_count']})")
        for item, n in e["missed"].items():
            hint = e.get("heard_as", {}).get(item)
            extra = f'   heard as "{hint["heard"]}" ({hint["similarity"]})' if hint else ""
            print(f"   missed:   {item} x{n}{extra}")
        for item, n in e["spurious"].items():
            print(f"   spurious: {item} x{n}")


def print_summary(s: dict) -> None:
    w = s["wer"]
    print(f"\n=== CORPUS SUMMARY ({len(s['recordings'])} recordings) ===")
    print(f"WER: {pct(w['wer'])}   S={w['substitutions']} D={w['deletions']} I={w['insertions']} "
          f"over {w['ref_words']} reference words")
    ws = s["wer_strict"]
    print(f"WER (strict): {pct(ws['wer'])}   S={ws['substitutions']} D={ws['deletions']} I={ws['insertions']} "
          f"over {ws['ref_words']} reference words")
    errs = w["substitutions"] + w["deletions"] + w["insertions"]
    if errs:
        print(f"Error mix: substitutions {w['substitutions'] / errs:.0%}, deletions {w['deletions'] / errs:.0%}, "
              f"insertions {w['insertions'] / errs:.0%}")
    for cat in CATEGORIES:
        e = s["entities"][cat]
        print(f"{cat.capitalize():<12} recall {pct(e['recall'])}  precision {pct(e['precision'])}  F1 {pct(e['f1'])}")


def save(name: str, data: dict) -> Path:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    path = EVAL_DIR / f"{name}.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a transcript against a gold standard")
    p.add_argument("anon_id", nargs="?", help="e.g. OSCE_0001")
    p.add_argument("--all", action="store_true", help="evaluate every data/gold/transcripts/*.txt that has a transcript")
    p.add_argument("--gold", type=Path, help="gold file (default data/gold/transcripts/<id>.txt)")
    p.add_argument("--hyp", type=Path, help="transcript file, .json or .txt (default data/transcripts/<id>.json)")
    p.add_argument("--lexicon", type=Path, default=LEXICON_PATH)
    args = p.parse_args()
    if not args.all and not args.anon_id:
        p.error("give an ID (e.g. OSCE_0001) or use --all")

    lexicon = load_lexicon(args.lexicon)

    if args.all:
        results = {}
        for gold_path in sorted(GOLD_DIR.glob("*.txt")):
            anon_id = gold_path.stem
            hyp_path = TRANSCRIPT_DIR / f"{anon_id}.json"
            if not hyp_path.is_file():
                print(f"skip {anon_id}: no transcript yet", file=sys.stderr)
                continue
            results[anon_id] = evaluate(load_text(gold_path), load_text(hyp_path), lexicon)
            save(anon_id, results[anon_id])
            print_report(anon_id, results[anon_id])
        if not results:
            sys.exit(f"Nothing to evaluate: put gold transcripts in {GOLD_DIR}/<ID>.txt")
        summary = summarize(results)
        save("summary", summary)
        print_summary(summary)
    else:
        gold_path = args.gold or GOLD_DIR / f"{args.anon_id}.txt"
        hyp_path = args.hyp or TRANSCRIPT_DIR / f"{args.anon_id}.json"
        result = evaluate(load_text(gold_path), load_text(hyp_path), lexicon)
        out = save(args.anon_id, result)
        print_report(args.anon_id, result)
        print(f"\nFull details (incl. every word error) -> {out}")


if __name__ == "__main__":
    main()