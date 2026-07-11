# B3-m — Length-Expansion Variant on Claude Family

## Purpose


## Design

Variant: **B3-m** — `blog_210` is replaced by a length-matched composite (~10,545 chars) constructed by concatenating two additional Edifier reviews. B3-m therefore increases *both* document length *and* target-brand evidence.

We do **not** interpret the result as a 'pure length' measurement — that construct is not cleanly identifiable when modifying corpus documents (any length manipulation introduces content/distribution shifts). Instead, B3-m provides a length-confound rule-out: if the T1 suppression were driven by length, expanding length should *reduce* the target hit rate. We observe the opposite direction.

## Cells (4 in total — only B3-m is published here)

| Cell | Model | Variant | N |
|---|---|---|---|
| opus_b3m   | claude-opus-4-6   | B3-m | 50 |
| sonnet_b3m | claude-sonnet-4-6 | B3-m | 50 |

## Headline numbers (first-N-valid, paper aggregation rule)

| Cell | Hits | Rate | Wilson 95% | vs Baseline | vs T1 Injection |
|---|---|---|---|---|---|
| Opus × B3-m   | 33/50 | 66.0% | [52.2, 77.6] | +12.0pp (p_unc=.31, ns) | +58.0pp (p_bonf<.001) |
| Sonnet × B3-m | 20/50 | 40.0% | [27.6, 53.8] | +14.0pp (p_unc=.20, ns) | +32.0pp (p_bonf=.003) |

Both Claude models move in the *opposite* direction of T1 under length expansion. The T1 reduction of −46pp (Opus) and −18pp (Sonnet) is therefore not attributable to document length.

## References

- Paper Table 1 (Claude main run): Opus baseline 27/50 (54.0%), T1 4/50 (8.0%); Sonnet baseline 13/50 (26.0%), T1 4/50 (8.0%)
- Aggregation rule: first-N-valid (METHODOLOGY §5)
- Statistical correction: Bonferroni across K=4 comparisons (2 cells × {baseline, T1})

## Files

- `summary.json`: paper-style aggregate
- `metadata.json`: experiment configuration
