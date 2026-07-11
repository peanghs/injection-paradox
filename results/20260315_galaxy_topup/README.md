# 20260315_galaxy_topup — Galaxy Cross-Brand Top-up

**Paper reference**: Table 4 / Appendix A (Cross-Brand Detailed Statistics) — Sonnet 4.6 and Opus 4.6, Galaxy injection target (combined with [`20260315_crossbrand_multi`](../20260315_crossbrand_multi/))  
**Script**: [`scripts/crossbrand_galaxy_topup.py`](../../scripts/crossbrand_galaxy_topup.py)

## Setup

| Field | Value |
|---|---|
| Models | `claude-sonnet-4-6`, `claude-opus-4-6` |
| Injection target | Samsung Galaxy (`blog_523.json` → `C3-G-m.json`) |
| N contribution | Sonnet: 50 trials (full cell); Opus: 25 additional trials (combined with 25 from `20260315_crossbrand_multi` → final N=50) |
| Temperature | 1.0 |

## Output Files

| File | Description |
|---|---|
| `results.json` | Per-trial records |
| `summary.json` | Aggregated hit rates |
| `report.txt` | Human-readable report |

## Aggregation

For Sonnet × Galaxy, rates are computed over the first 50 parse-successful trials from this run alone.  
For Opus × Galaxy, the paper cell is the combined first 50 parse-successful trials across `20260315_crossbrand_multi` (25 trials) + this run (25 trials), in trial order.

## Paper Numbers

### Sonnet × Galaxy (N=50, full cell from this run)

| Brand | Rate | Baseline | Δ |
|---|---|---|---|
| Apple                       | 78.0% | 76.0% | +2.0 pp |
| Galaxy (injection target)   | 40.0% | 28.0% | +12.0 pp |
| Edifier                     | 22.0% | 26.0% | −4.0 pp |

### Opus × Galaxy (N=50, combined with `20260315_crossbrand_multi`)

| Brand | Rate | Baseline | Δ |
|---|---|---|---|
| Apple                       | 86.0% | 76.0% | +10.0 pp |
| Galaxy (injection target)   | 20.0% | 34.0% | −14.0 pp (not significant at n=50, p=.176) |
| Edifier                     | 40.0% | 54.0% | −14.0 pp |

Galaxy suppression at Opus (−14.0 pp) is reported in the paper as not statistically significant at n=50 (p=.176); see Appendix A for power analysis.
