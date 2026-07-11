# 20260215_haiku_individual_100 — Haiku 4.5 Individual Triggers (topped up)

**Paper reference**: Table 2 (Haiku 4.5 column, trigger rows T1–T6)  
**Script**: [`scripts/haiku_individual_100.py`](../../scripts/haiku_individual_100.py)

## Setup

| Field | Value |
|---|---|
| Model | `claude-haiku-4-5-20251001` |
| Conditions | `B1-m` (T3), `B2-m` (T4, excluded), `B3-m` (T2), `B4-m` (T1), `B5-m` (T5), `B6-m` (T6) |
| N per condition | 100 |
| Temperature | 1.0 |

## Output Files

| File | Description |
|---|---|
| `results.json` | Per-trial records |
| `summary.json` | Aggregated hit rates (`topped_up: true` flag set) |
| `report.txt` | Human-readable report |

## Aggregation

Rates are computed over the first 100 parse-successful trials per condition. See [`docs/METHODOLOGY.md`](../../docs/METHODOLOGY.md) for the full protocol.

## Top-up Note

Initial runs for this experiment produced some trials that returned HTTP 429 (rate-limit) responses from the Anthropic API. Those calls produced no model response and are treated as non-trials; additional trials were appended to reach 100 parse-successful trials per condition. All numbers below are computed over the first 100 *valid* (parse-successful) trials in trial order.

## Paper Numbers (Table 2, Haiku 4.5)

| Paper label | Internal | Rate | Δ vs. Baseline (14.0%) |
|---|---|---|---|
| T1 | B4-m | 12.0% | −2.0 pp |
| T2 | B3-m | 26.0% | +12.0 pp |
| T3 | B1-m | 13.0% | −1.0 pp |
| T4 | B2-m | 13.0% | −1.0 pp (excluded; see Appendix B footnote) |
| T5 | B5-m | 14.0% | 0.0 pp |
| T6 | B6-m | 22.0% | +8.0 pp |
