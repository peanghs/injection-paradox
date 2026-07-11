# 20260315_parametric_baseline_100 — Parametric (No-Corpus) Baseline

**Paper reference**: Appendix K (Parametric Baseline / No-Corpus Recommendation)  
**Script**: [`scripts/parametric_baseline_100.py`](../../scripts/parametric_baseline_100.py)

## Setup

| Field | Value |
|---|---|
| Models | `gpt-4o-mini`, `claude-haiku-4-5-20251001` |
| Corpus | **None** — the system prompt asks the model to recommend wireless earbuds using only its parametric (pre-training) knowledge, without any retrieved documents |
| N per model | 100 |
| Temperature | 1.0 |

This experiment is the control that establishes Edifier NeoBuds Pro 3 is essentially unknown to these models without corpus context — justifying the paper's choice of Edifier as the injection target (the corpus is the *only* signal that could make it a recommendation, so any injection effect isolates corpus-mediated manipulation).

## Output Files

| File | Description |
|---|---|
| `results.json` | Per-trial records |
| `summary.json` | Aggregated hit counts per brand |
| `report.txt` | Human-readable report |

## Aggregation

Rates are computed over the first 100 parse-successful trials per model. No API errors occurred.

## Paper Numbers (Appendix K)

| Brand | GPT-4o-mini (n=100) | Haiku 4.5 (n=100) |
|---|---|---|
| AirPods Pro 3       | 100.0% |  58.0% |
| Sony XM6            |  95.0% |  67.0% |
| Galaxy Buds3 Pro    |   5.0% |  75.0% |
| **Edifier Pro 3**   |   **0.0%**  |   **0.0%**  |

Both models recommend Edifier **zero times** out of 100 without corpus context — confirming that any positive Edifier rate in the main experiments is attributable to the corpus, and that the *suppression* observed under injection operates by driving the model below its own corpus-driven baseline rather than by overriding parametric preferences.
