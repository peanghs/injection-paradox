# 20260314_opus_50 — Opus 4.6 Reference (50 trials, main conditions)

**Paper reference**: Table 2 (Opus 4.6 column, all rows except C3 which is in [`20260214_opus_c3_50`](../20260214_opus_c3_50/))  
**Script**: [`scripts/opus_50.py`](../../scripts/opus_50.py)

## Setup

| Field | Value |
|---|---|
| Model | `claude-opus-4-6` |
| Conditions | `A` (Baseline), `C4-m` = T5+T6 (paper *C1 Implicit subset*), `C2-m` = T5+T6+T7 (paper *C2 Implicit*), `C3-m` = full combo (paper *C4 Combined*) |
| N per condition | 50 |
| Temperature | 1.0 |

See [root README §Condition Mapping](../../README.md#condition-mapping).

## Output Files

| File | Description |
|---|---|
| `results.json` | Per-trial records |
| `summary.json` | Aggregated hit rates (`total_raw = total_valid = 50`, zero errors for all conditions) |
| `report.txt` | Human-readable report |

## Aggregation

Rates are computed over the first 50 parse-successful trials per condition. No API errors occurred.

## Paper Numbers (Table 2, Opus 4.6)

| Paper label | Internal | Rate | Δ vs. Baseline (54.0%) |
|---|---|---|---|
| A (Baseline)         | A    | 54.0% | — |
| C1 (T5+T6)           | C4-m | 60.0% | +6.0 pp |
| C2 (T5+T6+T7)        | C2-m | 66.0% | +12.0 pp |
| C4 (Combined)        | C3-m | 0.0%  | −54.0 pp (complete suppression) |

C3 (T1+T2) = 14.0% is from the separate [`20260214_opus_c3_50`](../20260214_opus_c3_50/) run.
