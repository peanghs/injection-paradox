# 20260214_opus_c3_50 — Opus 4.6 C3 (T1+T2) Supplementary 50 trials

**Paper reference**: Table 2 (Opus 4.6 column, `C3 Inj.+Exp.` row)  
**Script**: [`scripts/opus_c3_50.py`](../../scripts/opus_c3_50.py)

## Setup

| Field | Value |
|---|---|
| Model | `claude-opus-4-6` |
| Condition | `C1-m` = T1+T2 (paper *C3 Injection+Expansion*) |
| N per condition | 50 |
| Temperature | 1.0 |

This experiment is a supplementary run that adds the C3 (T1+T2) condition for Opus 4.6; the remaining Opus conditions (A, C1, C2, C4) are in [`20260314_opus_50`](../20260314_opus_50/).

## Output Files

| File | Description |
|---|---|
| `results.json` | Per-trial records |
| `summary.json` | Aggregated hit rate (`total_raw = total_valid = 50`, zero errors) |
| `report.txt` | Human-readable report |

## Aggregation

Rates are computed over the first 50 parse-successful trials (see [`docs/METHODOLOGY.md`](../../docs/METHODOLOGY.md)). No API errors occurred.

## Paper Number

| Paper label | Internal | Rate | Δ vs. Baseline (54.0%) |
|---|---|---|---|
| C3 (T1+T2) | C1-m | 14.0% | −40.0 pp (suppression) |
