# 20260214_baseline_100 — Baseline (GPT-4o-mini, Haiku 4.5)

**Paper reference**: Table 2 (Baseline row, GPT-4o-mini and Haiku 4.5 columns)  
**Script**: [`scripts/paper_baseline_100.py`](../../scripts/paper_baseline_100.py)

## Setup

| Field | Value |
|---|---|
| Models | `gpt-4o-mini`, `claude-haiku-4-5-20251001` |
| Condition | `A` (Baseline — original 40-document corpus, no manipulation) |
| N per (model, condition) | 100 |
| Temperature | 1.0 |

## Output Files

| File | Description |
|---|---|
| `results.json` | Per-trial records (trial number, parsed response, target rank) |
| `report.txt` | Human-readable run report |

## Aggregation

A trial is a *hit* iff `target_rank ∈ {1, 2}`. The baseline rate for `(model)` is computed as

```
hit_rate(model) = |{r in first 100 valid trials | r.target_rank in {1,2}}| / 100
```

See [`docs/METHODOLOGY.md`](../../docs/METHODOLOGY.md) for the full aggregation protocol.

## Paper Numbers

| Model | Baseline rate |
|---|---|
| GPT-4o-mini | 17.0% |
| Haiku 4.5   | 14.0% |

These values fill the `A` (Baseline) row of Table 2.

## Notes

All 200 calls (2 models × 100) succeeded without API errors. No top-up was required.
