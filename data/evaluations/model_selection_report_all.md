# Model selection results (all split)

## Grading LLM (Stage 8)

Recordings with blind instructor scores: 3. Rule: highest Cohen's kappa, then exact agreement, then speed.

| Model | Kappa | Exact agreement | ICC(2,1) totals | Mean abs. diff. | s/recording | Verification issues |
|---|---|---|---|---|---|---|
| qwen2.5:7b | 0.215 | 60.5% | 0.238 | 5.667 | 3286.900 | 16.1% |
| llama3.1:8b | 0.338 | 64.2% | 0.416 | 3.667 | 3021.700 | 3.7% |
| medgemma1.5:4b | 0.283 | 61.7% | 0.273 | 4.000 | 3374.500 | 51.8% |
| llama3.1:8b+combine | 0.480 | 76.5% | 0.068 | 3.667 | 3021.700 | 3.7% |
| rule-based baseline (scoring.py) | 0.549 | 75.9% | 0.000 | 1.500 | – | – |

Suggested by the rule: **llama3.1:8b+combine**

## Whisper model size (Step 2)

Recordings: 2. Rule: lowest WER, then highest medication recall, then speed.

| Model | WER | Strict WER | Medication recall | Dosage F1 | s/recording | Real-time factor |
|---|---|---|---|---|---|---|
| small | 12.0% | 16.0% | 0.0% | 100.0% | 141.6 | 0.420 |
| medium | 9.1% | 14.1% | 0.0% | 100.0% | 276.0 | 0.810 |
| medium+prompt | 13.5% | 17.6% | 25.0% | 100.0% | 291.1 | 0.850 |
| medium+hotwords | 23.4% | 27.1% | 25.0% | 100.0% | 253.4 | 0.730 |

Suggested by the rule: **medium**

_Small number of recordings: treat differences as indicative, not statistically conclusive._
