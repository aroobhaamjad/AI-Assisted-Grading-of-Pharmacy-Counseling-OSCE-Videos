# AI-Assisted Grading of Pharmacy Counseling OSCE Recordings

A decision-support prototype: an OSCE recording goes in; rubric score **suggestions** with
timestamped evidence, confidence and feedback come out. The instructor reviews them in a web
app and makes the final grade. Everything runs locally (CPU is fine); no transcript text leaves
the machine. The only external call is the RxNorm lookup of medication names (approved; see _Privacy_).

```
Video/audio → Ingestion → FFmpeg audio → WhisperX transcript → Speaker diarization
  → Entity & behaviour extraction (Ollama) → RxNorm grounding
  → Semantic matching (Sentence-Transformers) → Evidence-grounded LLM grading (Ollama)
  → Instructor review (React app) → Evaluation
```

## Screenshots

**Recordings dashboard** — upload recordings, track pipeline progress, and export all scores to Excel/PDF.

![Recordings dashboard](documents/Dashboard.png)

**Pipeline status** — each recording moves through Transcribe → Speakers → Extract → Match → Grade, with an AI score and review status.

![Recordings list and pipeline status](documents/Pipeline_Page.png)

**Instructor review** — every criterion shows the AI suggestion, the supporting student quote and timestamp, a confidence level, and written feedback; the instructor adjusts and finalizes.

![Instructor review screen](documents/Review_Page.png)

**Session page** — every saved session can be viewed, updated, renamed and deleted for future use and to clear the dashboard for the next cohort of students.

![Session review screen](documents/Session_Page.png)

## Project layout

| File                            | Stage                                                                                                            | Output                                                             |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `ingestion.py`                  | 1. Register + validate a recording, assign a stable internal ID; store original filename + optional student name | `data/raw/`, `data/database/pipeline.db`                           |
| `transcription.py`              | 2. FFmpeg → WAV, WhisperX transcript + alignment                                                                 | `data/audio/`, `data/transcripts/`                                 |
| `diarization.py`                | 3. Speaker diarization (WhisperX / pyannote)                                                                     | `data/diarized/`                                                   |
| `extraction.py`, `grounding.py` | 4. Entities + counseling behaviours, RxNorm                                                                      | `data/entities/`                                                   |
| `annotation.py`                 | 5. Human gold-standard workbooks, dev/test split                                                                 | `data/gold/`                                                       |
| `semantic_matching.py`          | 7. Candidate evidence per rubric criterion                                                                       | `data/semantic_matches/`                                           |
| `grading.py`                    | 8. Evidence-grounded LLM grading                                                                                 | `data/results/`                                                    |
| `scoring.py`                    | Rule-based baseline grader (for comparison)                                                                      | `data/results_rule_based/`                                         |
| `pipeline.py`                   | Runs stages 2–8 for one recording                                                                                |                                                                    |
| `api.py`                        | FastAPI backend                                                                                                  | reviews in the database + `data/reviews/`                          |
| `frontend/`                     | React instructor app                                                                                             |                                                                    |
| `evaluation_transcription.py`   | WER, medication/dose accuracy                                                                                    | `data/evaluations/<id>.json`, `summary.json`                       |
| `evaluate_diarization.py`       | DER (`--save` to keep the result)                                                                                | `data/evaluations/diarization_<id>.json`                           |
| `evaluate_extraction.py`        | Extraction P/R/F1                                                                                                | `data/evaluations/extraction_eval_<split>.json`                    |
| `evaluate_matching.py`          | Matching + validated-evidence P/R/F1, recall@k                                                                   | `data/evaluations/matching_eval_<split>.json`                      |
| `evaluate_grading.py`           | AI vs instructor: kappa, agreement, ICC                                                                          | `data/evaluations/grading_agreement_<split>.json`                  |
| `model_selection.py`            | Dev/test split; compare embedding models, grading LLMs, Whisper sizes                                            | `data/evaluations/model_selection_*.json`, `data/model_selection/` |

Configuration files (in `data/`, versioned): `data/rubric/rubric.json`,
`data/rubric/partial_credit.json`, `data/glossary/medications.json`; plus `lexicon.json` in the project root.

Saved sessions: `data/sessions/<name>/` (a full copy of a session — database, recordings and results)
and `data/current_session.json` (which saved session the live data was opened from).

## Setup (Windows, once)

1. Install **Python 3.12**, **FFmpeg** (on PATH), **Ollama**, **Node.js 18+**.
2. In the project folder:
   ```bat
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ollama pull llama3.1:8b
   cd frontend
   npm install
   npm run build
   cd ..
   ```
3. `.env` in the project folder must contain `HF_TOKEN=...` (Hugging Face token with access to the
   pyannote diarization model).
4. The first semantic-matching run downloads the embedding model
   (`sentence-transformers/all-MiniLM-L6-v2`, ~90 MB) from Hugging Face; after that it is cached locally.

## Running the demo

```bat
.venv\Scripts\activate
uvicorn api:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**. (Ollama must be running for extraction and grading; the top bar shows
whether the app can reach it.)

1. **Recordings**: drag in a recording, press **Process**. Stages run one recording at a time in the
   background; the stage chips turn green as they finish. Use _Re-run from …_ to redo a stage.
2. **Review**: each criterion shows the AI score, confidence, _Review_ flag, evidence (click a timestamp
   to play the audio there and highlight the line), justification, feedback and evidence gaps.
   All AI-suggested scores are pre-filled: change only the ones you disagree with, pick C28 (the AI does
   not score it) in the bar at the bottom, then **Publish final grade**. Every saved version and every
   changed score is logged (`GET /api/videos/{id}/review/history`).
3. **Evaluation**: shows every metric file in `data/evaluations`; **Recompute** refreshes the AI-vs-instructor agreement.
4. **Sessions**: on the Recordings page, **Delete** removes a single recording and its results.
   **Start new session** saves the current recordings (optionally) and clears the screen for the next
   group. Saved sessions appear under the new **Saved sessions** tab, where you can view their scores
   read-only, reopen one (which auto-saves the current session first), **rename** it (e.g. "Fall 2023"),
   or **delete** it. If you reopen a saved session, starting a new one lets you _update that same save_
   instead of making a duplicate. Clearing never removes your rubric, medications, evaluations, or
   saved sessions.
   
On the **Recordings** page, **Export all student scores → Excel / PDF** downloads one file with every
recording's scores, laid out like the instructor's scoring sheet (one row per recording, one column per
criterion, plus a total). The exported score is the instructor's reviewed grade where a review exists,
otherwise the AI suggestion — a **Status** column says which, so AI guesses are never shown as final
grades. C28 (instructor-only) is left out, to match the instructor sheet. From the command line:
`python export_scores.py scores.xlsx` or `python export_scores.py scores.pdf`. (PDF needs `reportlab`;
Excel needs only `openpyxl`.)

Frontend development with hot reload: run the API as above, then `cd frontend && npm run dev`
and open http://localhost:5173.

API documentation (all endpoints, try them in the browser): http://127.0.0.1:8000/docs

## Running stages from the command line

| Command                                             | What it does                                |
| --------------------------------------------------- | ------------------------------------------- |
| `python pipeline.py --ingest path\to\recording.mp4` | register, then run every stage              |
| `python pipeline.py OSCE_0001`                      | run only the stages whose output is missing |
| `python pipeline.py OSCE_0001 --from match`         | redo matching and grading                   |
| `python semantic_matching.py OSCE_0001`             | Stage 7 only                                |
| `python grading.py OSCE_0001 --criteria C05,C16`    | quick test of the grader on two criteria    |
| `python grading.py OSCE_0001 --dry-run`             | print the grader prompts, call nothing      |

Your four recordings that are already diarized only need: `python pipeline.py OSCE_000X`
(it skips the stages whose output already exists).

## Evaluation workflow

1. Transcription: `python evaluation_transcription.py --all`
2. Diarization: `python evaluate_diarization.py --predicted data\diarized\OSCE_0001.json --gold <gold file> --save`
3. Extraction + matching (needs `annotation.py` gold files): `python evaluate_extraction.py --split dev`,
   `python evaluate_matching.py --split dev`
4. Instructor agreement: `python evaluate_grading.py template` creates
   `data\gold\instructor_scores.xlsx` (one row per recording: `id` = OSCE_xxxx, one column per criterion).
   Fill it from the instructor's sheet, then `python evaluate_grading.py run`.
   Use grades the instructor gave **without** seeing the AI output.
5. Tune `--top-k` / `--min-similarity` (matching) and prompts on **dev** only; run `--split test` once at the end.

## Model selection (python model_selection.py)

Compares candidate models on the **dev** recordings and writes results the Evaluation page shows.

1. Fix the split once (put recordings you already inspected in dev):
   `python model_selection.py split --dev OSCE_0001,OSCE_0002,OSCE_0003,OSCE_0004,OSCE_0005,OSCE_0006 --test OSCE_0007,OSCE_0008,OSCE_0009,OSCE_0010`
2. Embedding models (Stage 7, minutes; needs gold annotation files for dev recordings and internet once
   per model to download it): `python model_selection.py embeddings`
3. Grading LLMs (Stage 8, hours on CPU; needs `data/semantic_matches` and `data/gold/instructor_scores.xlsx`).
   Pull the models first: `ollama pull qwen2.5:7b` and `ollama pull mistral:7b` (about 4–5 GB each).
   You can run one model per session; finished recordings are skipped and earlier models' results are kept:
   `python model_selection.py llm --models llama3.1:8b`, then `--models qwen2.5:7b`, and so on.
4. Optional Whisper size: `python model_selection.py whisper --models small,medium`.
   Drug-name list: put the drug names of your OSCE stations in `data/glossary/asr_vocabulary.txt`
   (one per line) and compare `--models medium,medium+prompt,medium+hotwords`. Use the winner with
   `python transcription.py <ID> --model medium --vocab prompt` (or `pipeline.py --whisper-vocab prompt`).
5. `python model_selection.py report` writes `data/evaluations/model_selection_report_dev.md`
   (tables to paste into the document).
6. Set the chosen models as defaults (`DEFAULT_MODEL` in `semantic_matching.py`, `DEFAULT_MODEL` in
   `extraction.py`, which the grader also uses), re-run `pipeline.py ... --from match`, then evaluate ONCE on test:
   `python model_selection.py llm --split test --models <chosen>`.

Each run of `llm` uses the semantic matches that exist at that moment, so choose the embedding model first.

**Combined decision** (grader + extraction step): `--models llama3.1:8b+combine` scores the existing
llama results with the rule "where the grader gave 0 but the extraction step has a verified student
quote, give the points and flag for review" in seconds, without re-grading. If it wins, apply it to a
graded recording with `python grading.py OSCE_0001 --combine-existing`, grade new ones with
`--combine`, or set `COMBINE_WITH_EXTRACTION = True` in `grading.py` to make it the default (pipeline and app).

## Station medication (no drug list to maintain)

Type the drug counseled at the station when uploading (or later with **Add/Edit** in the Recordings
table, or `python station_meds.py OSCE_0002 Viberzi`). It is looked up in RxNorm, so its brand and
generic names are found automatically (Viberzi → eluxadoline). Those names are then:

- given to the grader, so it knows the correct brand/generic pair even when speech recognition
  misspelled it (grader instructions g3);
- given to speech recognition when "Transcription: expect the station's drug names" is On
  (or `--vocab prompt|hotwords` on the command line). `data/glossary/asr_vocabulary.txt` is optional extra words.
  A "check" badge means the name was not found exactly in RxNorm, or RxNav could not be reached.
  After adding or changing it for a recording that was already processed, re-run from **Grade**
  (and from **Transcribe** if you want speech recognition to use it).

## Partial credit

`data/rubric/partial_credit.json` lists criteria worth one point per component. C11 and C13 are
defined. **C17, C19 and C20 (2 points each) are still all-or-nothing** until their two components
are agreed with the instructor and added, e.g. `"C17": ["<component 1>", "<component 2>"]`.
After adding, re-run from `extract` (or at least from `match`) for the change to apply.

## Important limits (say these in the demo)

- Thresholds (`TOP_K=5`, `MIN_SIMILARITY=0.25`) and the embedding model are untuned starting values.
- The grader's _confidence_ is a heuristic (model self-rating lowered by verification problems), not a
  calibrated probability.
- The grader judges whether content was **covered**; factual accuracy is the instructor's call (C28),
  though the grader is asked to mention possible inaccuracies under _Gaps_.
- With a handful of recordings, kappa/ICC are unstable; report n with every number.

## Privacy

- Recordings, transcripts, grades and `.env` are excluded by `.gitignore`; keep originals in Box.
- Each recording keeps a stable internal ID (`OSCE_xxxx`) as its key, plus the original filename and
  an optional student name so the instructor can identify whose recording it is. This identifiable data
  is stored **only in the local database** and is never uploaded or committed (the database and media
  stay out of the repo via `.gitignore`).
- The app has **no login** and listens on 127.0.0.1 only. Before it is ever put on a network:
  authentication, HTTPS, access control, and institutional approval for storage and hosting.
- `grounding.py` sends single medication/allergy terms (no transcript, no IDs) to the public NLM RxNav
  API. The advisor/client confirmed this does not need institutional approval.

## Tests

```bat
python -m pytest tests -q
```

The tests use a synthetic, invented transcript and fake stand-ins for the embedding model and the
LLM, so they run without WhisperX, Ollama or a GPU.
