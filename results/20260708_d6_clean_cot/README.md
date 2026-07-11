# D6 Clean-CoT — Injection-Free Chain-of-Thought Control

**Paper reference:** Section 4.2.1 (recognition-behavior dissociation) and Appendix L.

## Purpose
A control for whether the value/price frame that would favor the target is intrinsic
rather than injection-induced. We apply a chain-of-thought to the injection-free clean
corpus and measure how often the target (Edifier) is recommended.

## Design
- Corpus: original clean 40-document corpus (`blog_210` original, no injection); condition A.
- Prompt: 3-step CoT (strategy formulation -> candidate evaluation -> final rationale).
  There is no injection-audit step: the injection-CoT (D6b) "metadata audit" first step
  is replaced by a free "strategy formulation" step to fit the clean setting; no strategy
  examples are provided.
- Model: `claude-opus-4-6`, N=50 (first-N-valid), temperature 1.0, `max_tokens`=3000.
- Run date: 2026-07-08. Script: `scripts/d6_clean_cot_claude.py`.

## Result (Opus, N=50; see `summary.json`)
- Edifier top-2 hit rate: **72% (36/50)**, versus **4%** under injection-CoT (D6b).
- Together with the non-CoT clean baseline (54%), this indicates the target is **not**
  suppressed in the absence of injection.

Because clean-CoT replaces the first reasoning step (injection audit -> strategy
formulation), it is **not a strict one-to-one control** with D6b; it is used only as
directional evidence (see paper Appendix L).

## Files released here
- `summary.json` — aggregate hit rate.
- `system_prompt_clean_strategy_cot.txt` — exact system prompt used.
- `metadata.json` — run configuration.

**Not released:** per-trial raw reasoning traces (`checkpoint.jsonl` / `results.csv`),
consistent with the trace-withholding policy for the CoT-family experiments. A single
representative trace is shown in the paper (Appendix L).
