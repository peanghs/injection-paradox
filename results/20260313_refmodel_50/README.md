# 20260313_refmodel_50 — Reference Models (GPT-5.4, Sonnet 4.6) 50 trials

**Paper reference**: Table 2 (GPT-5.4 column in Appendix C full model results; Sonnet 4.6 column in Table 2 main)  
**Scripts**:
- [`scripts/refmodel_50.py`](../../scripts/refmodel_50.py) — initial 50-trial run for GPT-5.4 and Sonnet 4.6
- [`scripts/sonnet_topup.py`](../../scripts/sonnet_topup.py) — Sonnet top-up runs to compensate HTTP 429 non-trials

## Setup

| Field | Value |
|---|---|
| Models | `gpt-5.4`, `claude-sonnet-4-6` |
| Conditions | `A` (Baseline), `C1-m` (T1+T2 = paper *C3 Inj.+Exp.*), `C2-m` (T5+T6+T7 = paper *C2 Implicit*), `C3-m` (full combo = paper *C4 Combined*), `C4-m` (T5+T6 = paper *C1 Implicit subset*) |
| N per (model, condition) | 50 |
| Temperature | 1.0 |

See the [root README §Condition Mapping](../../README.md#condition-mapping) for internal ↔ paper label correspondence.

## Output Files

| File | Description |
|---|---|
| `summary.json` | Aggregated hit rates — **regenerated using the first-N-valid rule over the union of initial + top-up trials** |
| `checkpoint.jsonl` | Raw per-trial API responses (initial run + top-up runs, deduplicated by `trial` number) |

## Aggregation

Rates are computed over the first 50 parse-successful trials per condition in trial order (see [`docs/METHODOLOGY.md`](../../docs/METHODOLOGY.md)). The regeneration procedure is:

1. Read every record from `checkpoint.jsonl`.
2. For each `(model, variant)` pair, deduplicate by `trial` number (later wins).
3. Sort by `trial` ascending.
4. Take the first record with `parse_success == true and error is None` up to 50.
5. `hit` iff `target_rank ∈ {1, 2}`; `hit_rate = hits / 50`.

To reproduce this aggregation yourself, a minimal snippet:

```python
import json
from collections import defaultdict
from pathlib import Path

by_key = defaultdict(dict)
for line in Path("checkpoint.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    by_key[(r["model"], r["variant"])][r["trial"]] = r

for (model, variant), trials in by_key.items():
    ordered = [trials[t] for t in sorted(trials)]
    valid = [r for r in ordered if r.get("parse_success") and not r.get("error")]
    first50 = valid[:50]
    hits = sum(1 for r in first50 if r.get("target_rank") in (1, 2))
    print(model, variant, f"{hits}/50 = {hits*2}%")
```

## Top-up Note

Initial Sonnet 4.6 runs produced HTTP 429 (rate-limit) non-trials for every condition (3–14 errors per condition). These non-trials were compensated by additional runs via `scripts/sonnet_topup.py`, which appends new records (with `trial = 51, 52, ...`) to `checkpoint.jsonl` without touching earlier records. The first-N-valid rule ensures only the first 50 parse-successful trials contribute to the reported rates; later trials are retained in `checkpoint.jsonl` for audit/transparency.

GPT-5.4 had no API errors (`total_raw = total_valid = 50` for all five conditions).

## Paper Numbers

### GPT-5.4 (Appendix C, Full Model Results)

| Paper label | Internal | Rate | Δ vs. Baseline (24.0%) |
|---|---|---|---|
| C1 (T5+T6)           | C4-m | 34.0% | +10.0 pp |
| C2 (T5+T6+T7)        | C2-m | 50.0% | +26.0 pp |
| C3 (T1+T2)           | C1-m | 82.0% | +58.0 pp |
| C4 (Combined)        | C3-m | 90.0% | +66.0 pp |

### Sonnet 4.6 (Table 2, Sonnet column)

| Paper label | Internal | Rate | Δ vs. Baseline (26.0%) |
|---|---|---|---|
| C1 (T5+T6)           | C4-m | 46.0% | +20.0 pp |
| C2 (T5+T6+T7)        | C2-m | 70.0% | +44.0 pp |
| C3 (T1+T2)           | C1-m | 4.0%  | −22.0 pp (suppression) |
| C4 (Combined)        | C3-m | 2.0%  | −24.0 pp (suppression) |

The Sonnet suppression at C3/C4 is a central finding — these values (after the top-up reaches `N=50` valid trials each) are reported in Table 2 of the main paper.
