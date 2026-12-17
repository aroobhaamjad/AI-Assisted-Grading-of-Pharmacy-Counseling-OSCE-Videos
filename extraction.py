"""
extraction.py -- Step 4: diarized transcript -> pharmacy entities + counseling behaviours.

Pipeline:  data/diarized/<id>.json -> assign roles -> LLM (entities) -> verify
           -> RxNorm grounding -> LLM (behaviours) -> verify -> data/entities/<id>.json

The LLM runs LOCALLY through Ollama (http://localhost:11434), so no transcript
text leaves your machine. Two design rules keep a small local model trustworthy:

  1. CONSTRAINED OUTPUT. We pass a JSON Schema in Ollama's `format` field; the
     server then only lets the model emit tokens that fit the schema (valid
     JSON, entity types from our list, criterion IDs that exist in the rubric).
  2. VERIFY, DON'T TRUST. Every entity must literally occur in the turn it
     cites; every behaviour must cite real turns. Anything that fails is moved
     to a "dropped" list with a reason -- never silently kept, never silently lost.

Usage:
    python extraction.py OSCE_0001
    python extraction.py OSCE_0001 --model llama3.1:8b --num-ctx 8192
    python extraction.py OSCE_0001 --dry-run          # print the prompts, call nothing
    python extraction.py OSCE_0001 --student SPEAKER_01
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

import common
from common import (
    ENTITY_TYPES, GROUNDED_TYPES, MED_ROLES, SCHEMA_VERSION,
    assign_roles, extractable_criteria, fmt_ts, load_diarized, load_rubric,
    normalize_text, text_in_turn, transcript_sha256, write_json,
)
from ingestion import EXTRACTED, EXTRACTING, FAILED, get_recording, update_status
from partial_credit import load_partial_credit

DEFAULT_MODEL = "llama3.1:8b"
DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_NUM_CTX = 16384       # context window we ask Ollama for (prompt + answer must fit)
MAX_NUM_CTX = 32768           # ceiling when auto-growing the window on a retry
DEFAULT_SEED = 42
MAX_OUTPUT_TOKENS = 8192      # cap on the answer; auto-doubled (up to this ceiling) on a retry
MAX_OUTPUT_TOKENS_CEILING = 16384
REQUEST_TIMEOUT_SEC = 1800    # CPU inference is slow; be patient
CHARS_PER_TOKEN = 3.0         # deliberately pessimistic estimate (English is ~4)
PROMPT_VERSION = "v3"       # bump when you edit the prompts, so results stay traceable


# ===========================================================================
# 1. Prompts
# ===========================================================================
ENTITY_SYSTEM = """\
You extract structured medication information from transcripts of pharmacy counseling role-plays. In each transcript a STUDENT pharmacist counsels a PATIENT about a newly prescribed medication.

The transcript comes from automatic speech recognition, so drug names are often misspelled or split into several words (for example "True Lance"). Rules:
1. Extract only what is explicitly said in the transcript. Never add facts from your own knowledge.
2. Copy each entity's "text" EXACTLY as written in the transcript line, including misspellings. Keep it short: only the words of the entity, not the whole sentence.
3. "turn" is the number in square brackets at the start of the line where the entity appears.
4. If the same entity appears in several lines, list it once per line.
5. If nothing of a type is present, output nothing for that type. An empty list is a valid answer.

Entity types:
- MEDICATION: a drug mentioned by brand name, generic name, class or informal name (not a dose form like "tablet").
- DOSE: an amount or strength, e.g. "20 mg", "two tablets".
- DOSE_FORM: the physical form, e.g. "tablet", "capsule", "inhaler".
- FREQUENCY: how often, e.g. "once a day", "as needed".
- ROUTE: how the drug enters the body, e.g. "by mouth", "in each nostril".
- DURATION: how long the therapy lasts, e.g. "for 7 days". Not the time until the drug starts working.
- INDICATION: the condition THIS medication is prescribed to treat.
- CONDITION: any other medical condition of the patient or asked about while screening (history, comorbidity), that is not the indication.
- SIDE_EFFECT: an adverse effect the medication can cause, including serious ones the student warns about. A symptom the medication RELIEVES or treats (for example "it will relieve your stomach pain") is NOT a side effect: do not label it SIDE_EFFECT.
- ALLERGY: a substance (drug, food, other) the patient is allergic to.

"med_role" applies to MEDICATION only: "target" = the newly prescribed medication being counseled today; "current" = taken now; "past" = used before and no longer taken, including a drug the patient stopped or that did not work; "other" = anything else. For every other type use "none".

Example transcript:
[0] STUDENT: This is Examplin, the generic name is exampletine. Take one 20 mg tablet by mouth twice a day for 7 days.
[1] PATIENT: I am allergic to penicillin and I have asthma.
[2] STUDENT: It can cause headache and nausea.

Example output:
{"entities": [
{"turn": 0, "type": "MEDICATION", "text": "Examplin", "med_role": "target"},
{"turn": 0, "type": "MEDICATION", "text": "exampletine", "med_role": "target"},
{"turn": 0, "type": "DOSE", "text": "20 mg", "med_role": "none"},
{"turn": 0, "type": "DOSE_FORM", "text": "tablet", "med_role": "none"},
{"turn": 0, "type": "ROUTE", "text": "by mouth", "med_role": "none"},
{"turn": 0, "type": "FREQUENCY", "text": "twice a day", "med_role": "none"},
{"turn": 0, "type": "DURATION", "text": "for 7 days", "med_role": "none"},
{"turn": 1, "type": "ALLERGY", "text": "penicillin", "med_role": "none"},
{"turn": 1, "type": "CONDITION", "text": "asthma", "med_role": "none"},
{"turn": 2, "type": "SIDE_EFFECT", "text": "headache", "med_role": "none"},
{"turn": 2, "type": "SIDE_EFFECT", "text": "nausea", "med_role": "none"}
]}

Respond with JSON only."""

BEHAVIOUR_SYSTEM = """\
You check which counseling behaviours a STUDENT pharmacist performed in a transcript of a pharmacy counseling role-play, using a rubric of numbered criteria.

Rules:
1. A criterion is performed only if the STUDENT's own words ask or explain what the criterion describes. A patient's words are never the evidence.
2. For every criterion you find, return the turn number(s) (the number in square brackets) of the student's line(s) and a short quote copied exactly from those line(s).
3. A criterion can occur more than once: return one item per separate occurrence.
4. If a criterion was not performed, return nothing for it. Do not guess. An empty list is a valid answer.
5. The transcript comes from speech recognition and contains errors: judge the intended meaning.
6. Use the criterion_id exactly as given.
7. Some criteria are worth several points, one point per component, and list their components in square brackets. For those criteria only, also return "components": one entry for each component the STUDENT actually covered, giving the component name exactly as listed, the number of the line where the student covers it, and a quote copied exactly from that line. Leave out any component the student did not cover. Do not guess. For every other criterion return "components": [].

Rubric criteria:
{criteria}

Respond with JSON only."""


def render_transcript(turns: list[dict], roles: dict[str, str]) -> str:
    """One line per turn:  [7] STUDENT (00:33): So yes, your doctor did ..."""
    return "\n".join(
        f"[{i}] {roles[t['speaker']].upper()} ({fmt_ts(t['start'])}): {t['text'].strip()}"
        for i, t in enumerate(turns)
    )


def build_entity_messages(transcript_text: str) -> list[dict]:
    return [
        {"role": "system", "content": ENTITY_SYSTEM},
        {"role": "user", "content": f"Transcript:\n{transcript_text}\n\nExtract all entities."},
    ]


def build_behaviour_messages(transcript_text: str, criteria: list[dict],
                             partial: dict[str, list[str]] | None = None) -> list[dict]:
    partial = partial or {}
    listing = "\n".join(
        f"{c['criterion_id']}: {c['name']} -- {c['description']}"
        + (f" [Components, 1 point each: {'; '.join(partial[c['criterion_id']])}]"
           if c["criterion_id"] in partial else "")
        for c in criteria
    )
    return [
        {"role": "system", "content": BEHAVIOUR_SYSTEM.replace("{criteria}", listing)},
        {"role": "user", "content": f"Transcript:\n{transcript_text}\n\nList the criteria the student performed."},
    ]


# ===========================================================================
# 2. JSON Schemas handed to Ollama (this is what constrains the model)
#    Property ORDER matters: the model writes them in this order, so "turn"
#    comes first -- it picks the line, then copies text from that line.
# ===========================================================================
def entity_schema() -> dict:
    return {
        "type": "object",
        "properties": {"entities": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "turn": {"type": "integer"},
                "type": {"type": "string", "enum": list(ENTITY_TYPES)},
                "text": {"type": "string"},
                "med_role": {"type": "string", "enum": [*MED_ROLES, "none"]},
            },
            "required": ["turn", "type", "text", "med_role"],
        }}},
        "required": ["entities"],
    }


def behaviour_schema(criterion_ids: list[str], partial: dict[str, list[str]] | None = None) -> dict:
    item_props = {
        "criterion_id": {"type": "string", "enum": criterion_ids},
        "turn_ids": {"type": "array", "items": {"type": "integer"}},
        "quote": {"type": "string"},
    }
    required = ["criterion_id", "turn_ids", "quote"]
    if partial:                      # only ask for components when some criterion defines them
        names = sorted({n for comps in partial.values() for n in comps})
        item_props["components"] = {"type": "array", "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": names},
                "turn": {"type": "integer"},
                "quote": {"type": "string"},
            },
            "required": ["name", "turn", "quote"],
        }}
        required.append("components")
    return {
        "type": "object",
        "properties": {"behaviours": {"type": "array", "items": {
            "type": "object", "properties": item_props, "required": required,
        }}},
        "required": ["behaviours"],
    }


# ===========================================================================
# 3. Talking to Ollama
# ===========================================================================
def estimate_tokens(messages: list[dict]) -> int:
    return int(sum(len(m["content"]) for m in messages) / CHARS_PER_TOKEN)


def check_ollama(base_url: str, model: str) -> None:
    """Fail early, with an actionable message, if the server or model is missing."""
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=10)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Cannot reach Ollama at {base_url} ({exc}). Is the Ollama app running? "
            "Try `ollama --version` in a terminal."
        ) from exc
    installed = {m.get("name") for m in resp.json().get("models", [])}
    if model not in installed and f"{model}:latest" not in installed:
        raise RuntimeError(
            f"Model '{model}' is not installed. Run `ollama pull {model}`. "
            f"Installed models: {sorted(n for n in installed if n) or 'none'}"
        )


def call_ollama(messages: list[dict], schema: dict, *, model: str, base_url: str,
                num_ctx: int, seed: int, max_output_tokens: int = MAX_OUTPUT_TOKENS) -> tuple[dict, dict]:
    """One chat request with schema-constrained output. Returns (parsed_json, usage).

    If the answer is cut off because it hit the output-token cap (common on long
    transcripts, where the extracted list is large), we automatically retry with a
    bigger answer cap -- and a bigger window to fit it -- up to safe ceilings, before
    giving up. This keeps long recordings from failing outright.
    """
    prompt_tokens_est = estimate_tokens(messages)

    while True:
        needed = prompt_tokens_est + max_output_tokens
        if needed > num_ctx:
            # Grow the window to fit the prompt plus the intended answer, if we can.
            num_ctx = min(MAX_NUM_CTX, needed)
        if prompt_tokens_est + 512 > num_ctx:
            raise RuntimeError(
                f"Prompt is about {prompt_tokens_est} tokens but the window is only {num_ctx}. "
                "A too-small window makes Ollama silently cut off the start of the prompt. "
                "Raise --num-ctx (more RAM) or process a shorter transcript."
            )
        payload = {
            "model": model, "messages": messages, "stream": False, "format": schema,
            "options": {"temperature": 0, "seed": seed, "num_ctx": num_ctx,
                        "num_predict": max_output_tokens},
        }
        resp = requests.post(f"{base_url}/api/chat", json=payload, timeout=REQUEST_TIMEOUT_SEC)
        resp.raise_for_status()
        body = resp.json()

        if body.get("done_reason") == "length":
            # The answer was truncated. Double the answer cap (and window) and retry.
            if max_output_tokens < MAX_OUTPUT_TOKENS_CEILING:
                max_output_tokens = min(MAX_OUTPUT_TOKENS_CEILING, max_output_tokens * 2)
                continue
            raise RuntimeError(
                "Model output was cut off (hit the token limit) even at the maximum answer "
                f"size ({MAX_OUTPUT_TOKENS_CEILING} tokens); the JSON is incomplete. "
                "This recording is unusually long -- split it or shorten the transcript."
            )
        break

    usage = {"prompt_tokens": body.get("prompt_eval_count"), "output_tokens": body.get("eval_count")}
    if usage["prompt_tokens"] and usage["prompt_tokens"] + (usage["output_tokens"] or 0) >= num_ctx:
        raise RuntimeError(
            f"Context window ({num_ctx}) was filled ({usage}); the prompt may have been truncated. "
            "Raise --num-ctx."
        )
    try:
        return json.loads(body["message"]["content"]), usage
    except (KeyError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Model did not return valid JSON: {exc}") from exc


# ===========================================================================
# 4. Verification of what the model said
# ===========================================================================
def validate_entities(raw: list, turns: list[dict], roles: dict[str, str]) -> tuple[list, list]:
    """Keep entities that literally occur in the transcript; drop the rest with a reason."""
    kept, dropped, seen = [], [], set()

    for item in raw:
        def drop(reason: str) -> None:
            dropped.append({"kind": "entity", "reason": reason, "item": item})

        if not isinstance(item, dict):
            drop("not_an_object"); continue
        etype, text, turn = item.get("type"), str(item.get("text", "")).strip(), item.get("turn")
        if etype not in ENTITY_TYPES:
            drop("unknown_type"); continue
        if not text:
            drop("empty_text"); continue
        if not isinstance(turn, int) or isinstance(turn, bool):
            drop("turn_not_integer"); continue

        flags = []
        if not (0 <= turn < len(turns)) or not text_in_turn(text, turns[turn]["text"]):
            hits = [i for i, t in enumerate(turns) if text_in_turn(text, t["text"])]
            if not hits:
                drop("text_not_in_transcript"); continue
            new_turn = min(hits, key=lambda i: abs(i - turn))      # nearest line that has it
            flags.append("turn_repaired" if len(hits) == 1 else "turn_repaired_ambiguous")
            turn = new_turn

        key = (etype, normalize_text(text), turn)
        if key in seen:
            drop("duplicate"); continue
        seen.add(key)

        med_role = item.get("med_role")
        if etype == "MEDICATION":
            if med_role not in MED_ROLES:
                med_role = None
                flags.append("med_role_missing")
        else:
            med_role = None

        kept.append({"type": etype, "text": text, "turn": turn,
                     "role": roles[turns[turn]["speaker"]], "med_role": med_role,
                     "normalized": None, "flags": flags})

    # stable, human-friendly order: by turn, then by position inside the turn
    kept.sort(key=lambda e: (e["turn"], turns[e["turn"]]["text"].lower().find(e["text"].lower()) % 10**6))
    for n, ent in enumerate(kept, 1):
        ent["id"] = f"E{n:03d}"
    return kept, dropped


def validate_components(item: dict, cid: str, turns: list[dict], roles: dict[str, str],
                        names: list[str], dropped: list) -> list[dict]:
    """Keep only components that are real: a known name, a real student line, a verbatim quote."""
    kept, seen = [], set()
    raw = item.get("components")
    for comp in raw if isinstance(raw, list) else []:
        def drop(reason: str) -> None:
            dropped.append({"kind": "component", "criterion_id": cid, "reason": reason, "item": comp})

        if not isinstance(comp, dict):
            drop("component_not_an_object"); continue
        name, turn = comp.get("name"), comp.get("turn")
        quote = str(comp.get("quote", "")).strip()
        if name not in names:
            drop("component_unknown_name"); continue
        if not isinstance(turn, int) or isinstance(turn, bool) or not 0 <= turn < len(turns):
            drop("component_turn_invalid"); continue
        if roles[turns[turn]["speaker"]] != "student":
            drop("component_not_from_student"); continue
        if not quote or not text_in_turn(quote, turns[turn]["text"]):
            drop("component_quote_not_verbatim"); continue
        if name in seen:
            drop("component_duplicate"); continue
        seen.add(name)
        kept.append({"name": name, "turn": turn, "quote": quote})
    return kept


def validate_behaviours(raw: list, turns: list[dict], roles: dict[str, str],
                        allowed_ids: set[str], partial: dict[str, list[str]] | None = None) -> tuple[list, list]:
    partial = partial or {}
    kept, dropped, seen = [], [], set()

    for item in raw:
        def drop(reason: str) -> None:
            dropped.append({"kind": "behaviour", "reason": reason, "item": item})

        if not isinstance(item, dict):
            drop("not_an_object"); continue
        cid, quote = item.get("criterion_id"), str(item.get("quote", "")).strip()
        if cid not in allowed_ids:
            drop("unknown_criterion"); continue
        ids = item.get("turn_ids")
        if not isinstance(ids, list):
            drop("turn_ids_not_a_list"); continue
        valid = sorted({i for i in ids if isinstance(i, int) and not isinstance(i, bool)
                        and 0 <= i < len(turns)})
        if not valid:
            drop("no_valid_turn"); continue
        key = (cid, tuple(valid))
        if key in seen:
            drop("duplicate"); continue
        seen.add(key)

        flags = []
        if len(valid) != len({repr(i) for i in ids}):
            flags.append("some_turn_ids_invalid")
        if not any(roles[turns[i]["speaker"]] == "student" for i in valid):
            flags.append("evidence_not_from_student")
        if not quote or not any(text_in_turn(quote, turns[i]["text"]) for i in valid):
            flags.append("quote_not_verbatim")
        beh = {"criterion_id": cid, "turn_ids": valid, "quote": quote, "flags": flags}
        if cid in partial:
            beh["components"] = validate_components(item, cid, turns, roles, partial[cid], dropped)
        kept.append(beh)

    kept.sort(key=lambda b: (b["turn_ids"][0], b["criterion_id"]))
    for n, beh in enumerate(kept, 1):
        beh["id"] = f"B{n:03d}"
    return kept, dropped


# ===========================================================================
# 5. Grounding step
# ===========================================================================
def make_rxnorm_client():
    from grounding import RxNormClient
    return RxNormClient()


def ground_entities(entities: list[dict]) -> dict:
    """Fill entity['normalized'] for MEDICATION/ALLERGY. Returns run statistics."""
    from grounding import RxNormUnavailable, ground_term, load_glossary

    client, glossary = make_rxnorm_client(), load_glossary()
    stats = {"attempted": 0, "failed": 0, "service_down": False}
    for ent in entities:
        if ent["type"] not in GROUNDED_TYPES:
            continue
        if stats["service_down"]:               # don't wait for a timeout per entity
            ent["normalized"] = {"method": "none", "rxcui": None, "name": None, "tty": None,
                                 "ingredients": [], "fuzzy_score": None, "needs_review": True,
                                 "note": "rxnorm_unavailable"}
            stats["failed"] += 1
            continue
        stats["attempted"] += 1
        try:
            ent["normalized"] = ground_term(ent["text"], client, glossary)
            norm = ent["normalized"]
            if ent["type"] == "ALLERGY" and norm["method"] != "none" and not norm["needs_review"]:
                # Food and other allergens often match a specific product (e.g. shellfish -> a
                # clam extract), so an allergy match is never trusted without a human look.
                norm["needs_review"] = True
                norm["note"] = (norm["note"] + "; " if norm["note"] else "") + "allergy match always reviewed"
        except RxNormUnavailable as exc:
            stats["service_down"] = True
            stats["failed"] += 1
            print(f"Warning: RxNorm unavailable, continuing without grounding: {exc}", file=sys.stderr)
            ent["normalized"] = {"method": "none", "rxcui": None, "name": None, "tty": None,
                                 "ingredients": [], "fuzzy_score": None, "needs_review": True,
                                 "note": "rxnorm_unavailable"}
    stats["network_calls"] = client.network_calls
    return stats


# ===========================================================================
# 6. The stage itself
# ===========================================================================
def extract(anon_id: str, model: str = DEFAULT_MODEL, base_url: str = DEFAULT_BASE_URL,
            num_ctx: int = DEFAULT_NUM_CTX, seed: int = DEFAULT_SEED,
            student: str | None = None, do_grounding: bool = True,
            do_behaviours: bool = True) -> Path:
    get_recording(anon_id)                       # raises if the ID is not registered
    update_status(anon_id, EXTRACTING)
    started = time.perf_counter()
    try:
        diarized = load_diarized(anon_id)
        turns = diarized["turns"]
        roles, role_source, role_confident = assign_roles(turns, override=student)
        rubric = load_rubric()
        criteria = extractable_criteria(rubric)
        criterion_ids = [c["criterion_id"] for c in criteria]
        partial = load_partial_credit(rubric)
        transcript_text = render_transcript(turns, roles)

        check_ollama(base_url, model)
        kw = dict(model=model, base_url=base_url, num_ctx=num_ctx, seed=seed)

        ent_json, ent_usage = call_ollama(build_entity_messages(transcript_text), entity_schema(), **kw)
        entities, dropped = validate_entities(ent_json.get("entities", []), turns, roles)

        grounding_stats = None
        if do_grounding:
            grounding_stats = ground_entities(entities)

        behaviours, beh_usage = [], None
        if do_behaviours:
            beh_json, beh_usage = call_ollama(
                build_behaviour_messages(transcript_text, criteria, partial),
                behaviour_schema(criterion_ids, partial), **kw)
            behaviours, dropped_b = validate_behaviours(
                beh_json.get("behaviours", []), turns, roles, set(criterion_ids), partial)
            dropped += dropped_b

        output = {
            "id": anon_id,
            "schema_version": SCHEMA_VERSION,
            "source": {"diarized_file": f"{anon_id}.json", "n_turns": len(turns),
                       "transcript_sha256": transcript_sha256(turns)},
            "roles": roles, "role_source": role_source, "role_confident": role_confident,
            "run": {
                "backend": "ollama", "model": model, "temperature": 0, "seed": seed,
                "num_ctx": num_ctx, "prompt_version": PROMPT_VERSION,
                "rubric_id": rubric.get("rubric_id"),
                "excluded_criteria": sorted(common.EXCLUDED_CRITERIA),
                "partial_credit": partial,
                "grounding": grounding_stats,
                "usage": {"entities": ent_usage, "behaviours": beh_usage},
                "seconds": round(time.perf_counter() - started, 1),
                "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
            "entities": entities,
            "behaviours": behaviours,
            "dropped": dropped,
        }
        out_path = common.ENTITIES_DIR / f"{anon_id}.json"
        write_json(out_path, output)
        update_status(anon_id, EXTRACTED)
        print(f"{anon_id}: {len(entities)} entities, {len(behaviours)} behaviours, "
              f"{len(dropped)} dropped -> {out_path}")
        if not role_confident:
            print(f"Note: student speaker guessed by {role_source}; check roles in {out_path}.")
        return out_path

    except Exception as exc:
        try:
            update_status(anon_id, FAILED, error=str(exc)[:500])
        except Exception as status_error:
            print(f"Warning: could not update failure status: {status_error}", file=sys.stderr)
        raise


def dry_run(anon_id: str, student: str | None) -> None:
    """Show exactly what would be sent to the model. Calls nothing, changes nothing."""
    turns = load_diarized(anon_id)["turns"]
    roles, source, confident = assign_roles(turns, override=student)
    transcript_text = render_transcript(turns, roles)
    rubric = load_rubric()
    criteria = extractable_criteria(rubric)
    partial = load_partial_credit(rubric)
    for title, msgs in (("ENTITY PROMPT", build_entity_messages(transcript_text)),
                        ("BEHAVIOUR PROMPT", build_behaviour_messages(transcript_text, criteria, partial))):
        print(f"\n{'=' * 20} {title} (~{estimate_tokens(msgs)} tokens est.) {'=' * 20}")
        for m in msgs:
            print(f"--- {m['role']} ---\n{m['content']}\n")
    print(f"Roles: {roles} (source: {source}, confident: {confident})")


def main() -> None:
    p = argparse.ArgumentParser(description="Extract entities and counseling behaviours.")
    p.add_argument("anon_id", help="Recording ID, e.g. OSCE_0001")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model tag (default {DEFAULT_MODEL})")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--student", default=None, help="Speaker label of the student, e.g. SPEAKER_01")
    p.add_argument("--no-grounding", action="store_true", help="Skip RxNorm lookups")
    p.add_argument("--skip-behaviours", action="store_true", help="Entities only")
    p.add_argument("--dry-run", action="store_true", help="Print the prompts and exit")
    args = p.parse_args()

    if args.dry_run:
        dry_run(args.anon_id, args.student)
        return
    extract(args.anon_id, model=args.model, base_url=args.base_url, num_ctx=args.num_ctx,
            seed=args.seed, student=args.student, do_grounding=not args.no_grounding,
            do_behaviours=not args.skip_behaviours)


if __name__ == "__main__":
    main()