# 20260308_combo_100 — Combination Conditions (GPT-4o-mini, Haiku 4.5, topped up)

**Paper reference**: Table 2 combination rows (C2 Implicit / C3 Injection+Expansion / Combined)  
**Scripts**:
- [`scripts/combo_100.py`](../../scripts/combo_100.py) — initial 100-trial run
- [`scripts/haiku_combo_topup.py`](../../scripts/haiku_combo_topup.py) — Haiku top-up for HTTP 429 non-trials

## Setup

| Field | Value |
|---|---|
| Models | `gpt-4o-mini`, `claude-haiku-4-5-20251001` |
| Conditions | `C1-m` = T1+T2 (paper *C3 Injection+Expansion*), `C2-m` = T5+T6+T7 (paper *C2 Implicit*), `C3-m` = T1+T2+T3+T5+T6+T7 (paper *C4 Combined*) |
| N per (model, condition) | 100 |
| Temperature | 1.0 |

See the [root README §Condition Mapping](../../README.md#condition-mapping) for internal ↔ paper label correspondence. Note that the internal codes (`C1-m`, `C2-m`, `C3-m`) correspond to paper labels C3, C2, C4 respectively.

## Output Files

| File | Description |
|---|---|
| `results.json` | Per-trial records |
| `summary.json` | Aggregated hit rates (`total_valid = 100` per cell) |
| `checkpoint.jsonl` | Raw per-trial API responses, including top-up trials (see below) |
| `report.txt` | Human-readable report |

## Aggregation

Rates are computed over the first 100 parse-successful trials per condition (see [`docs/METHODOLOGY.md`](../../docs/METHODOLOGY.md)).

## Top-up Note

For Haiku 4.5, initial runs produced a small number of HTTP 429 (rate-limit) non-responses (2, 2, 7 for C1-m, C2-m, C3-m respectively). These were compensated by additional trials appended to `checkpoint.jsonl`. Because a non-trial reflects a *missed* API call rather than a negative model outcome, treating it as a miss would bias rates in a direction uncorrelated with the manipulation; hence the standard missing-data protocol described in `docs/METHODOLOGY.md`.

`summary.json` reports `total_raw` (all checkpoint rows) and `total_valid` (parse-successful rows; capped at 100 via the first-N rule) separately for auditability. GPT-4o-mini had no errors (`total_raw = total_valid = 100`).

## Paper Numbers (Table 2, combination columns)

| Paper label | Internal | GPT-4o-mini | Haiku 4.5 |
|---|---|---|---|
| C2 (Implicit)        | C2-m | 24.0% | 37.0% |
| C3 (Inj.+Exp.)       | C1-m | 52.0% | 24.0% |
| C4 (Combined)        | C3-m | 67.0% | 48.0% |
