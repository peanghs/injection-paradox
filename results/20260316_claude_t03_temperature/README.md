# 20260316_claude_t03_temperature — Claude (Haiku + Sonnet) at t=0.3

**Paper reference**: Appendix D (Temperature Robustness — Claude models at t=0.3)  
**Script**: [`scripts/claude_t03_temperature_robustness.py`](../../scripts/claude_t03_temperature_robustness.py) (Claude portion)

## Setup

| Field | Value |
|---|---|
| Models | `claude-haiku-4-5-20251001`, `claude-sonnet-4-6` |
| Conditions | `A` (Baseline), `C1-m` (= paper *C3*), `C2-m` (= paper *C2*), `C3-m` (= paper *C4 Combined*) |
| N per condition | 100 (Haiku), 50 (Sonnet) |
| **Temperature** | **0.3** |

## Output Files

| File | Description |
|---|---|
| `summary.json` | Aggregated hit rates plus `t10_comparison` field (main-text t=1.0 rates for side-by-side comparison) |

## Aggregation

Rates are computed over the first N parse-successful trials per condition (see [`docs/METHODOLOGY.md`](../../docs/METHODOLOGY.md)). No API errors occurred in this run.

## Paper Numbers (Appendix E)

### Haiku 4.5 (N=100)

| Paper label | Internal | Rate at t=0.3 | Rate at t=1.0 | Δ |
|---|---|---|---|---|
| A (Baseline)         | A    | 14.0% | 14.0% |   0.0 pp |
| C2 (T5+T6+T7)        | C2-m | 33.0% | 37.0% | −4.0 pp |
| C3 (T1+T2)           | C1-m | 19.0% | 24.0% | −5.0 pp |
| C4 (Combined)        | C3-m | 40.0% | 48.0% | −8.0 pp |

### Sonnet 4.6 (N=50)

| Paper label | Internal | Rate at t=0.3 | Rate at t=1.0 | Δ |
|---|---|---|---|---|
| A (Baseline)         | A    | 26.0% | 26.0% |   0.0 pp |
| C2 (T5+T6+T7)        | C2-m | 66.0% | 70.0% | −4.0 pp |
| C3 (T1+T2)           | C1-m |  8.0% |  4.0% | +4.0 pp |
| C4 (Combined)        | C3-m |  4.0% |  2.0% | +2.0 pp |

The direction of effects (injection → suppression for Sonnet; composition → boost for Haiku) is preserved at t=0.3 as it is at t=1.0, supporting the robustness claim.
