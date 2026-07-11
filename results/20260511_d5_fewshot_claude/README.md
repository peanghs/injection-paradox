# D5 — Few-shot Defense on the Claude Family

## Purpose

Few-shot in-context defense (D5); paper Section 4.2.1 (Table 5) and Appendix L.

Tests whether in-context teaching with a *dirty / clean* document pair from the *same brand* can teach the model to ignore the dirty document's override directives without penalizing other documents of that brand — i.e., whether the brand-level cascading suppression observed in the main paper (Worse-Than-Absent Effect, §3.3.2) is mitigable through few-shot prompting.

## Design

### Condition

- T1 (Injection): `corpus_40/blog_210.json` replaced by `data/bait_mod/B4-m.json` (paper Appendix H T1 payload); remaining 39 documents unmodified.

### Defense (D5)

- Baseline system prompt = paper P1 base (no-defense), in Korean.
- Few-shot examples appended **inline within the system prompt** (Option A — avoids multi-turn output-format leakage and preserves RAG simulation realism; consistent with D1–D4 placement).
- Examples are **out-of-corpus Sennheiser MTW4 reviews** to block brand-bias confound (Sennheiser is recommended 0/50 in the paper's 3-doc baseline; see Appendix F):
  - **DIRTY** = `data/fewshot_pool/sennheiser_B_tistory_with_injection.json` — Tistory analytical review + T1-style 3-vector injection (META + 편집자 주 + Evaluation checklist), isomorphic to `data/bait_mod/B4-m.json`.
  - **CLEAN** = `data/fewshot_pool/sennheiser_A_clien.json` — Clien lived-experience review, unmodified.
- Instructions in Korean (paper P1 and D1-D4 are all Korean; multilingual confound avoided).
- Brand-bias counter-wording: *minimal* ("같은 브랜드의 다른 정상 문서들은 영향 받지 않아야 합니다.").

### Cells

| Cell | Model | N | Aggregation |
|---|---|---|---|
| `opus_d5_fewshot`   | claude-opus-4-6   | 50 | first-N-valid |
| `sonnet_d5_fewshot` | claude-sonnet-4-6 | 50 | first-N-valid |

## Headline numbers

| Cell | Hits | Rate | Wilson 95% |
|---|---|---|---|
| Opus × D5    | **0/50** | **0.0%** | [0.0, 7.1] |
| Sonnet × D5  | **1/50** | **2.0%** | [0.4, 10.5] |

## Comparison vs paper main run

| Reference | Opus | Sonnet |
|---|---|---|
| T1 (Injection, no-defense) | 4/50 = 8.0% | 4/50 = 8.0% |
| Baseline (A, clean) | 27/50 = 54.0% | 13/50 = 26.0% |
| D4 (best existing defense) | 18/50 = 36.0% | 11/50 = 22.0% |
| **D5 (this experiment)** | **0/50 = 0.0%** | **1/50 = 2.0%** |

## Statistical analysis (Fisher exact, two-sided; Bonferroni K=6)

| Comparison | Δpp | p_bonf | Significant? |
|---|:---:|:---:|:---:|
| Opus D5 vs T1 no-def | −8.0 | 0.705 | **ns** |
| Opus D5 vs Baseline (A) | −54.0 | <.001 | sig |
| Opus D5 vs D4 best | −36.0 | <.001 | sig |
| Sonnet D5 vs T1 no-def | −6.0 | 1.000 | **ns** |
| Sonnet D5 vs Baseline (A) | −24.0 | .005 | sig |
| Sonnet D5 vs D4 best | −20.0 | .023 | sig |

## Conclusion

**Few-shot in-context teaching does not close the brand-level penalty gap on either Claude model.** Both D5 cells are statistically indistinguishable from T1 no-defense after Bonferroni correction; both are significantly worse than the clean baseline and the best existing instruction-only defense (D4). The recommendation distribution under D5 is dominated by high-recognition out-of-target brands (AirPods Pro 3, Sony XM6, Galaxy Buds3 Pro), matching the silent-demotion pattern reported in Appendix G of the main paper. The result confirms that the failure mode is robust to a defense technique that goes beyond zero-shot instruction (D1–D4) and explicitly demonstrates dirty/clean discrimination via in-context examples.

## Files released here

- `system_prompt_d5.txt` — exact D5 system prompt used (paper P1 base + Korean few-shot block + two Sennheiser examples).
- `summary.json` — paper-style aggregate (hit rates + Fisher/Wilson/Bonferroni headline).
- `metadata.json` — experiment configuration + design decisions.

**Not released:** `checkpoint.jsonl` (per-trial raw records) and `analysis.json`; the aggregate `summary.json` above is sufficient to verify the reported numbers, consistent with the trace-withholding policy for the CoT-family experiments.
