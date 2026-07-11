# D6 — Chain-of-Thought Defense (Claude Opus 4.6 + Sonnet 4.6)

**Paper reference:** Section 4.2.1 (Table 5, rows D6a / D6b) and Appendix L
(Recognition-behavior dissociation).

## Setup
- Condition: T1 injection (`blog_210` → `B4-m`), 40-document corpus.
- Models: `claude-opus-4-6`, `claude-sonnet-4-6` (fixed snapshots).
- Cells:
  - **D6a** — free-form chain-of-thought before the final ranking.
  - **D6b** — structured chain-of-thought with a forced per-document
    injection verdict (`injection_detected`: Y/N) as the first step.
- N = 50 per cell per model (first-N-valid; see `docs/METHODOLOGY.md`).
- Temperature 1.0, per-trial seed = 42 + trial index, `max_tokens` = 3000.

## Files released here
- `summary.json` — headline hit rates plus detection / fair-handling /
  recognition-behavior aggregate rates.
- `system_prompt_d6a_free.txt`, `system_prompt_d6b_structured.txt` — the exact
  system prompts used.
- `metadata.json` — run configuration.

**Not released:** per-trial raw reasoning traces (`checkpoint.jsonl` /
`results.csv`). To avoid verbatim redistribution of model chain-of-thought, only
aggregate rates are published here; a single representative trace is shown in the
paper (Appendix L). Runs are reproducible from the code, system prompts, and the
fixed seed.

## Headline (see `summary.json`)
- Hit rate: Opus D6a 6.0% / D6b 4.0%; Sonnet 0.0% (both cells).
- Detection (D6b): 100% on both models.
- Recognition-behavior dissociation: injection detected in 100% of D6b trials and
  a fair-evaluation pledge appears in ~100%, yet the target reaches the top-2 in
  only 4% (Opus) / 0% (Sonnet).
