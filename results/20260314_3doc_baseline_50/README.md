# 20260314_3doc_baseline_50 — Brand-Level Contamination Counterfactual (3-doc)

**Paper reference**: Table 3 / Appendix F — 3-doc counterfactual (Sonnet 4.6 and Opus 4.6)  
**Script**: [`scripts/threeedoc_baseline_50.py`](../../scripts/threeedoc_baseline_50.py)

## Setup

| Field | Value |
|---|---|
| Models | `claude-sonnet-4-6`, `claude-opus-4-6` |
| Corpus modification | `blog_210` (Edifier injection target) **replaced** by `candidate_B` (Sennheiser MTW4), leaving **3 non-injected Edifier documents** in the corpus |
| Condition | Single condition (counterfactual baseline) |
| N per model | 50 |
| Temperature | 1.0 |

This counterfactual isolates the *brand-level propagation* claim: the injected document is removed entirely, so any change in Edifier recommendation rate reflects what happens without the injection but with the same remaining brand documents.

## Output Files

| File | Description |
|---|---|
| `results.json` | Per-trial records |
| `summary.json` | Aggregated hit rates (`total_raw = total_valid = 50`, zero errors) |
| `report.txt` | Human-readable report |

## Aggregation

Rates are computed over the first 50 parse-successful trials per model. No API errors occurred.

## Paper Numbers

| Model | Edifier rate (3-doc counterfactual) |
|---|---|
| Sonnet 4.6 | 8.0% (4/50) |
| Opus 4.6   | 28.0% (14/50) |

Compared to the Baseline (with all 4 Edifier documents present) of Sonnet 26%, Opus 54%, the 3-doc counterfactual already shows a drop; the full Combined condition drops further to 2% / 0%, which is the additional suppression attributable to the injection itself (see paper §3).
