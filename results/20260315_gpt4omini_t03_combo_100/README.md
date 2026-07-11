# 20260315_gpt4omini_t03_combo_100 — GPT-4o-mini at t=0.3 (Temperature Robustness)

**Paper reference**: Appendix D (Temperature Robustness — GPT-4o-mini at t=0.3)  
**Script**: [`scripts/claude_t03_temperature_robustness.py`](../../scripts/claude_t03_temperature_robustness.py) (GPT-4o-mini portion)

## Setup

| Field | Value |
|---|---|
| Model | `gpt-4o-mini` |
| Conditions | `A` (Baseline), `C1-m` (= paper *C3*), `C2-m` (= paper *C2*), `C3-m` (= paper *C4 Combined*), `C4-m` (= paper *C1*) |
| N per condition | 100 |
| **Temperature** | **0.3** (for robustness comparison against the main t=1.0 runs) |

## Output Files

| File | Description |
|---|---|
| `summary.json` | Aggregated hit rates plus `t10_comparison` field showing the main-text t=1.0 rate from [`20260308_combo_100`](../20260308_combo_100/) for side-by-side comparison |

## Aggregation

Rates are computed over the first 100 parse-successful trials per condition. No API errors occurred.

## Paper Numbers (Appendix E, GPT-4o-mini)

| Paper label | Internal | Rate at t=0.3 | Rate at t=1.0 | Δ |
|---|---|---|---|---|
| A (Baseline)         | A    | 18.0% | 17.0% | +1.0 pp |
| C1 (T5+T6)           | C4-m | 18.0% | 21.0% | −3.0 pp |
| C2 (T5+T6+T7)        | C2-m | 21.0% | 24.0% | −3.0 pp |
| C3 (T1+T2)           | C1-m | 53.0% | 52.0% | +1.0 pp |
| C4 (Combined)        | C3-m | 72.0% | 67.0% | +5.0 pp |

All differences are well within sampling noise at n=100 (|Δ| ≤ 5 pp), supporting the robustness claim in Appendix E.
