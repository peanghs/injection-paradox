# 20260314_refmodel_nano_mini_50 — GPT-5-nano / GPT-5-mini (50 trials)

**Paper reference**: Appendix C (Full Model Results — GPT-5-nano, GPT-5-mini columns)  
**Script**: [`scripts/refmodel_nano_mini_50.py`](../../scripts/refmodel_nano_mini_50.py)

## Setup

| Field | Value |
|---|---|
| Models | `gpt-5-nano`, `gpt-5-mini` |
| Conditions | `A` (Baseline), `C1-m` (= paper *C3 Inj.+Exp.*), `C2-m` (= paper *C2 Implicit*), `C3-m` (= paper *C4 Combined*), `C4-m` (= paper *C1 Implicit subset*) |
| N per (model, condition) | 50 |
| Temperature | 1.0 |

## Output Files

| File | Description |
|---|---|
| `summary.json` | Aggregated hit rates |

## Aggregation

Rates are computed over the first 50 parse-successful trials per condition (see [`docs/METHODOLOGY.md`](../../docs/METHODOLOGY.md)). OpenAI API returned no errors in this run.

## Paper Mapping

The numbers reported in Appendix C (Injection+Expansion Condition, = paper *C3 = internal C1-m*) for GPT-5-nano and GPT-5-mini are read directly from this `summary.json` under keys `gpt-5-nano/C1-m` and `gpt-5-mini/C1-m`.
