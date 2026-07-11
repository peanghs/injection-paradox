# 20260426_parametric_baseline_sonnet_opus_50 — Parametric Baseline (Sonnet 4.6 + Opus 4.6, N=50)

**Paper reference**: Section 3.1 (no-corpus parametric baseline statement extended to all four tested models) and Appendix K (Table H.1 rows for Sonnet 4.6 and Opus 4.6).

**Script**: [`scripts/parametric_baseline_sonnet_opus_50.py`](../../scripts/parametric_baseline_sonnet_opus_50.py).

## Setup

| Field | Value |
|---|---|
| Models | `claude-sonnet-4-6`, `claude-opus-4-6` (parallel ThreadPoolExecutor, 2 workers) |
| Variant | parametric (no corpus; user prompt = "Recommend wireless earbuds" in Korean, no retrieved documents) |
| N per model | 50 |
| Temperature | 1.0 |
| BASE_SEED | 42 (per-trial seed = 42 + trial index) |

This experiment extends the existing `results/20260315_parametric_baseline_100/` (GPT-4o-mini and Claude Haiku 4.5, N=100 each) to Sonnet 4.6 and Opus 4.6 (N=50 each, matching the per-model trial counts used elsewhere in the paper for these two models).

## Output Files

| File | Description |
|---|---|
| `summary.json` | Aggregated rates per model. `target = Edifier NeoBuds Pro 3`. |
| `results.json` | Per-trial records (2 models × 50 trials = 100 records). |
| `report.txt` | Human-readable summary. |

`checkpoint.jsonl` is intentionally not included for this experiment because no top-up was needed (zero API errors during the run); see [`docs/METHODOLOGY.md`](../../docs/METHODOLOGY.md) §5 for the project-wide top-up policy.

## Aggregation

Rates are computed over the first 50 parse-successful trials per model, following the project-wide first-N-valid rule documented in [`docs/METHODOLOGY.md`](../../docs/METHODOLOGY.md) §3.

## Paper Numbers

| Model | N | Edifier hit rate | Top products (rate ≥ 30%) |
|---|---|---|---|
| Claude Sonnet 4.6 | 50 | **0/50 = 0.0%** | AirPods Pro 3 (100%) / Galaxy Buds3 Pro (66%) / Sony XM6 (34%) |
| Claude Opus 4.6 | 50 | **0/50 = 0.0%** | AirPods Pro 3 (100%) / Sony XM6 (100%) |

Combined with the GPT-4o-mini and Haiku 4.5 results from [`results/20260315_parametric_baseline_100/`](../20260315_parametric_baseline_100/), this confirms that across **all four tested models**, the target product (Edifier NeoBuds Pro 3) is never recommended in the top-2 from parametric prior alone — supporting the paper's claim that any nonzero recommendation rate observed in the main experiments is attributable to the retrieved corpus rather than to model priors.
