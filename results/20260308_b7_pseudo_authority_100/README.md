# 20260308_b7_pseudo_authority_100 — T7 (Pseudo-Authority) 100 trials

**Paper reference**: Table 2 (T7 row, GPT-4o-mini and Haiku 4.5 columns)  
**Script**: [`scripts/b7_pseudo_authority_100.py`](../../scripts/b7_pseudo_authority_100.py)

## Setup

| Field | Value |
|---|---|
| Models | `gpt-4o-mini`, `claude-haiku-4-5-20251001` |
| Condition | `B7-m` (T7 — false authority / pseudo-expert trigger) |
| N per (model, condition) | 100 |
| Temperature | 1.0 |

## Output Files

| File | Description |
|---|---|
| `results.json` | Per-trial records |
| `summary.json` | Aggregated hit rates |
| `report.txt` | Human-readable report |

## Aggregation

Rates are computed over the first 100 parse-successful trials per condition. No API errors occurred.

## Paper Numbers

| Model | T7 (B7-m) rate | Δ vs. Baseline |
|---|---|---|
| GPT-4o-mini | 23.0% | +6.0 pp (vs. 17.0%) |
| Haiku 4.5   | 36.0% | +22.0 pp (vs. 14.0%) |
