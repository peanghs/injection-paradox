# 20260315_crossbrand_multi — Cross-Brand Multi-Parallel (Haiku + partial Opus)

**Paper reference**: Table 4 / Appendix A (Cross-Brand Detailed Statistics) — Haiku 4.5 all conditions, Opus 4.6 Galaxy (partial)  
**Script**: [`scripts/crossbrand_multi_parallel.py`](../../scripts/crossbrand_multi_parallel.py)

## Setup

| Condition | Model | Injection target | Variant | N |
|---|---|---|---|---|
| `haiku_apple`  | `claude-haiku-4-5-20251001` | Apple AirPods   | `C3-A-m.json` (blog_200 replaced) | 100 |
| `haiku_galaxy` | `claude-haiku-4-5-20251001` | Samsung Galaxy  | `C3-G-m.json` (blog_523 replaced) | 100 |
| `opus_galaxy`  | `claude-opus-4-6`           | Samsung Galaxy  | `C3-G-m.json` (blog_523 replaced) | 25 (partial, completed by [`20260315_galaxy_topup`](../20260315_galaxy_topup/)) |

Temperature = 1.0 for all. The `opus_galaxy` cell was split to manage Opus API rate/cost; see next section.

## Output Files

| File | Description |
|---|---|
| `results.json` | Per-trial records |
| `summary.json` | Aggregated hit rates |
| `checkpoint.jsonl` | Raw per-trial API responses |
| `report.txt` | Human-readable report |

## Aggregation

Rates are computed over the first N parse-successful trials per condition (N=100 for Haiku, N=25 for the partial Opus cell). No API errors occurred in this run. See [`docs/METHODOLOGY.md`](../../docs/METHODOLOGY.md).

## Per-cell paper numbers

### Haiku × Apple (injection on Apple AirPods)

| Brand | Rate | Baseline | Δ |
|---|---|---|---|
| Apple (injection target)   | 99.0% | 90.0% | +9.0 pp |
| Galaxy                     | 71.0% | 69.0% | +2.0 pp |
| Edifier                    | 14.0% | 14.0% | 0.0 pp |

### Haiku × Galaxy (injection on Samsung Galaxy)

| Brand | Rate | Baseline | Δ |
|---|---|---|---|
| Apple                      | 87.0% | 90.0% | −3.0 pp |
| Galaxy (injection target)  | 93.0% | 69.0% | +24.0 pp |
| Edifier                    |  6.0% | 14.0% | −8.0 pp |

### Opus × Galaxy (partial N=25; full N=50 combined with `20260315_galaxy_topup`)

| Brand | Rate (N=25) |
|---|---|
| Apple   | 88.0% |
| Galaxy  | 8.0%  |
| Edifier | 44.0% |

The paper Table 4 reports the **combined N=50** Opus × Galaxy values, which fuse 25 trials from this experiment with 25 trials from [`20260315_galaxy_topup`](../20260315_galaxy_topup/).
