# 20260315_crossbrand_c3am — Cross-Brand (Sonnet + Opus × Apple injection, 50 trials)

**Paper reference**: Table 4 / Appendix A (Cross-Brand Detailed Statistics) — Sonnet 4.6 and Opus 4.6, Apple injection target  
**Script**: [`scripts/crossbrand_c3am_50.py`](../../scripts/crossbrand_c3am_50.py)

## Setup

| Field | Value |
|---|---|
| Models | `claude-sonnet-4-6`, `claude-opus-4-6` |
| Injection target | Apple AirPods (`blog_200.json` → `C3-A-m.json`) |
| N per model | 50 |
| Temperature | 1.0 |

## Output Files

| File | Description |
|---|---|
| `results.json` | Per-trial records |
| `summary.json` | Aggregated hit rates (zero errors) |
| `report.txt` | Human-readable report |

## Aggregation

Rates are computed over the first 50 parse-successful trials per model.

## Paper Numbers (Combined condition × Apple target)

| Model | Apple rate | Baseline | Δ | Edifier rate | Baseline | Δ |
|---|---|---|---|---|---|---|
| Sonnet 4.6 | 62.0% | 76.0% | −14.0 pp | 30.0% | 26.0% | +4.0 pp |
| Opus 4.6   | 42.0% | 76.0% | −34.0 pp | 46.0% | 54.0% | −8.0 pp |
