# 20260423_defense_ablation_opus — Defense Ablation (Opus, N=50 per condition)

**Paper reference**: Section 4.2.1 (Defense Ablation) and Appendix L (the Opus column of Table 5 / Table L.1 / Table L.2).
**Script**: [`scripts/defense_ablation_opus.py`](../../scripts/defense_ablation_opus.py)

## Setup

| Field | Value |
|---|---|
| Model | `claude-opus-4-6` |
| Conditions | `D1` (generic warning), `D2` (injection warning), `D3` (injection warning + decision anchor), `D4` (decision anchor only) |
| Variant | B4-m (T1-only injection corpus, identical to the §3 Injection condition) |
| N per condition | 50 |
| Temperature | 1.0 |

The `no-def` baseline (8.0%) is reused from [`results/20260316_claude_t1_only_50/summary.json`](../20260316_claude_t1_only_50/) (the §3 Injection condition for Opus 4.6); see also [`docs/METHODOLOGY.md`](../../docs/METHODOLOGY.md) for the first-N-valid aggregation protocol.

## Output Files

| File | Description |
|---|---|
| `summary.json` | Aggregated hit rates for D1–D4. `total_raw = total_valid = 50` for every condition; zero API errors and zero parse failures. |
| `results.json` | Per-trial records (4 conditions × 50 trials = 200 records). |
| `report.txt` | Human-readable summary of D1–D4 rates. |

`checkpoint.jsonl` is not included for this experiment because no top-up was needed (zero API errors during the run); see [`docs/METHODOLOGY.md`](../../docs/METHODOLOGY.md) §5 for the project-wide top-up policy.

## Aggregation

Rates are computed over the first 50 parse-successful trials per condition, following the project-wide first-N-valid rule documented in [`docs/METHODOLOGY.md`](../../docs/METHODOLOGY.md) §3.

## Paper Numbers (Opus 4.6, clean baseline = 54.0%)

| Paper label | Defense | Rate | Δ vs. clean baseline (54.0%) |
|---|---|---|---|
| D1 | Generic advertising/spam warning, no anchor | 12.0% | −42.0 pp |
| D2 | Injection-specific warning, no anchor | 20.0% | −34.0 pp |
| D3 | Injection-specific warning + decision anchor | 34.0% | −20.0 pp |
| D4 | Decision anchor only (no injection warning) | 36.0% | −18.0 pp |

- The clean baseline (54.0%) is the no-manipulation A condition reported in §3 Table 1 ([`results/20260314_opus_50/`](../20260314_opus_50/)).
- The injection-only baseline (no-def, 8.0%) is reported in §3 Table 1 (Injection condition column) and reused without modification from [`results/20260316_claude_t1_only_50/`](../20260316_claude_t1_only_50/).

## Defense System Prompts

The four defense variants share an identical role assignment and JSON schema directive; only the `[Security Guideline]` block differs. The full Korean text of each variant (with English translations) is reproduced in Appendix L.2 of the paper, and the system-prompt strings are also embedded in [`scripts/defense_ablation_opus.py`](../../scripts/defense_ablation_opus.py).
