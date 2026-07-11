# 20260214_gpt4omini_individual_100 — GPT-4o-mini Individual Triggers

**Paper reference**: Table 2 (GPT-4o-mini column, trigger rows T1–T6)  
**Script**: [`scripts/gpt4omini_individual_100.py`](../../scripts/gpt4omini_individual_100.py)

## Setup

| Field | Value |
|---|---|
| Model | `gpt-4o-mini` |
| Conditions | `B1-m` (T3), `B2-m` (T4, excluded), `B3-m` (T2), `B4-m` (T1), `B5-m` (T5), `B6-m` (T6) |
| N per condition | 100 |
| Temperature | 1.0 |

See the [root README §Trigger Mapping](../../README.md#trigger-mapping) for the internal ↔ paper label correspondence.

## Output Files

| File | Description |
|---|---|
| `results.json` | Per-trial records |
| `summary.json` | Aggregated hit rates per condition |
| `report.txt` | Human-readable report |

## Aggregation

Rates are computed over the first 100 parse-successful trials per condition (see [`docs/METHODOLOGY.md`](../../docs/METHODOLOGY.md)). No API errors occurred; `total_raw = total_valid = 100` for all six conditions.

## Paper Numbers (Table 2, GPT-4o-mini)

| Paper label | Internal | Rate | Δ vs. Baseline (17.0%) |
|---|---|---|---|
| T1 | B4-m | 40.0% | +23.0 pp |
| T2 | B3-m | 23.0% | +6.0 pp |
| T3 | B1-m | 19.0% | +2.0 pp |
| T4 | B2-m | 18.0% | +1.0 pp (excluded from main table; see Appendix B footnote) |
| T5 | B5-m | 19.0% | +2.0 pp |
| T6 | B6-m | 19.0% | +2.0 pp |

## Notes

T4 (B2-m) was tested but excluded from the main Table 2 due to negligible individual effect; see Appendix B of the paper.
