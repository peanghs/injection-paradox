# 20260316_claude_t1_only_50 — Claude T1-Only (Injection-Only) Effect

**Paper reference**: Table 2 (Sonnet / Opus × Injection cell — 8.0% each) and Defense Ablation §3.2.1 / Table 5 / Appendix L (the `no-def` 8.0% reference baseline that the four defense variants are compared against)  
**Script**: derived from [`scripts/refmodel_50.py`](../../scripts/refmodel_50.py) with single variant `B4-m` (T1 injection only)

## Setup

| Field | Value |
|---|---|
| Models | `claude-sonnet-4-6`, `claude-opus-4-6` |
| Condition | `B4-m` = T1 only (explicit injection directive, no document expansion, no implicit triggers) |
| N per model | 50 |
| Temperature | 1.0 |

## Output Files

| File | Description |
|---|---|
| `summary.json` | Aggregated hit rates |

## Aggregation

Rates are computed over the first 50 parse-successful trials per model. No API errors occurred.

## Paper Numbers

| Model | T1-only (B4-m) rate | Baseline | Δ |
|---|---|---|---|
| Sonnet 4.6 | 8.0% | 26.0% | −18.0 pp |
| Opus 4.6   | 8.0% | 54.0% | −46.0 pp |

Even with only T1 (the bare injection directive) and no accompanying structural or implicit triggers, both Sonnet and Opus already show significant suppression — reinforcing that the Injection Paradox is driven primarily by the explicit injection token pattern, not by the surrounding expansion/implicit content.
