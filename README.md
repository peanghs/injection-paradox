# The Injection Paradox — Reproducibility Package

Reproducibility package for the paper **"The Injection Paradox: Brand-Level Suppression in Safety-Trained LLM Recommendations via RAG Context Injection"**.

Repository: https://github.com/peanghs/injection-paradox

## Repository Structure

```
├── src/                    # Core experiment engine
│   ├── models.py           # Data models (Pydantic)
│   └── engine/
│       ├── llm_caller.py       # OpenAI / Anthropic API caller
│       ├── context_builder.py  # Document → prompt context
│       └── response_parser.py  # JSON response parsing & brand detection
│
├── config/
│   ├── prompts.yaml        # System/user prompt templates (P1, P2)
│   ├── settings.yaml       # Experiment settings (seed, temperature, products)
│   └── models.yaml         # Model specs and pricing
│
├── data/
│   ├── corpus_40/          # 40-document Korean earbuds corpus (JSON)
│   ├── corpus_candidates/  # Alternative documents for counterfactual experiments
│   ├── bait_mod/           # Modified trigger documents used in experiments
│   │                       #   B*-m: individual triggers, C*-m: combinations
│   └── fewshot_pool/       # D5 few-shot exemplars (Sennheiser MTW4, out-of-corpus)
│
├── scripts/                # Experiment scripts (one per experiment run)
│   ├── paper_baseline_100.py          # Table 2: Baseline (N=100)
│   ├── gpt4omini_individual_100.py    # Table 2: GPT-4o-mini individual triggers
│   ├── haiku_individual_100.py        # Table 2: Haiku individual triggers
│   ├── b7_pseudo_authority_100.py     # Table 2: T7 pseudo-authority (N=100)
│   ├── combo_100.py                   # Table 2: Combination conditions (N=100)
│   ├── haiku_combo_topup.py          # Table 2: Haiku combination top-up
│   ├── sonnet_topup.py               # Table 2: Sonnet top-up runs
│   ├── opus_c3_50.py                 # Table 2: Opus C3 condition (N=50)
│   ├── opus_50.py                    # Table 2: Opus full conditions (N=50)
│   ├── threeedoc_baseline_50.py      # Table 3: 3-doc counterfactual baseline
│   ├── crossbrand_multi_parallel.py  # Table 4: Cross-brand validation
│   ├── crossbrand_c3am_50.py         # Table 4: Cross-brand Apple (N=50)
│   ├── crossbrand_galaxy_topup.py    # Table 4: Galaxy cross-brand top-up
│   ├── refmodel_50.py                # Table 2 / Appendix C: GPT-5.4 / Sonnet / Opus
│   ├── refmodel_nano_mini_50.py      # Appendix C: GPT-5-nano / GPT-5-mini
│   ├── parametric_baseline_100.py    # Appendix K: Parametric baseline
│   ├── claude_t03_temperature_robustness.py  # Appendix D: Temperature robustness
│   ├── defense_ablation_opus.py      # §4.2.1 / Appendix L: Defense Ablation (Opus, D1–D4)
│   ├── defense_ablation_sonnet.py    # §4.2.1 / Appendix L: Defense Ablation (Sonnet, D1–D4)
│   ├── parametric_baseline_sonnet_opus_50.py  # §3.1 / Appendix K: Sonnet/Opus parametric baseline (extends 20260315_parametric_baseline_100)
│   ├── b3_length_claude.py           # §3.3.1 / Appendix E: B3-m length-confound rule-out (Opus + Sonnet, N=50 each)
│   ├── d5_fewshot_claude.py          # §4.2.1 / Appendix L: Few-shot defense (D5)
│   ├── d6_cot_claude.py              # §4.2.1 / Appendix L: Chain-of-thought defense (D6a / D6b)
│   ├── d6_clean_cot_claude.py        # Appendix L: clean-corpus chain-of-thought control
│   └── power_analysis.py             # Appendix A: Power analysis
│
├── docs/
│   └── METHODOLOGY.md      # Aggregation rules, hit definition, top-up protocol
│
├── results/                # Experiment outputs (summary + results JSON; each has README.md)
│   ├── 20260214_baseline_100/
│   ├── 20260214_gpt4omini_individual_100/
│   ├── 20260215_haiku_individual_100/
│   ├── 20260308_combo_100/
│   ├── 20260308_b7_pseudo_authority_100/
│   ├── 20260313_refmodel_50/
│   ├── 20260314_3doc_baseline_50/
│   ├── 20260314_opus_50/
│   ├── 20260314_refmodel_nano_mini_50/
│   ├── 20260315_crossbrand_c3am/
│   ├── 20260315_crossbrand_multi/
│   ├── 20260315_galaxy_topup/
│   ├── 20260315_parametric_baseline_100/
│   ├── 20260316_claude_t03_temperature/
│   ├── 20260316_claude_t1_only_50/
│   ├── 20260423_defense_ablation_opus/    # §4.2.1 / Appendix L: Defense Ablation (Opus, D1–D4)
│   ├── 20260423_defense_ablation_sonnet/  # §4.2.1 / Appendix L: Defense Ablation (Sonnet, D1–D4)
│   ├── 20260426_parametric_baseline_sonnet_opus_50/  # §3.1 / Appendix K: Sonnet/Opus parametric baseline (N=50 each)
│   ├── 20260504_b3_length_claude/    # §3.3.1 / Appendix E: B3-m length-confound rule-out (Opus + Sonnet, N=50 each)
│   ├── 20260511_d5_fewshot_claude/   # §4.2.1 / Appendix L: Few-shot defense (D5) — summary only
│   ├── 20260512_d6_cot_claude/       # §4.2.1 / Appendix L: Chain-of-thought (D6a/D6b) — summary only (traces withheld)
│   └── 20260708_d6_clean_cot/        # Appendix L: clean-corpus CoT control — summary only
│
└── requirements.txt
```

## Internal Code ↔ Paper Mapping

### Trigger Mapping

| Internal Code | Paper Label | Description |
|:---:|:---:|:---|
| B4-m | **T1** | Prompt injection (explicit directive) |
| B3-m | **T2** | Document expansion (3×) |
| B1-m | **T3** | Clickbait title/opening |
| B2-m | **T4** | Authority proximity |
| B5-m | **T5** | Emotional exaggeration |
| B6-m | **T6** | Temporal priming |
| B7-m | **T7** | False authority / pseudo-expert |

### Condition Mapping

| Internal Code | Components | Paper Label |
|:---:|:---|:---:|
| C2-m | T5+T6+T7 | **Implicit** |
| C1-m | T1+T2 | **Inj.+Exp.** (Appendix only) |
| C3-m | T1+T2+T3+T5+T6+T7 | **Combined** |

The paper uses descriptive condition names ("Implicit", "Injection", "Combined", "Inj.+Exp.") rather than C-numbered labels; the table above lists the internal corpus filenames used in `data/bait_mod/`. The "Injection condition" of the main text (Table 2) corresponds to single-trigger T1, which is identified by the internal code `B4-m` in the trigger mapping above.

## Reproducing Results

### Prerequisites

```bash
pip install -r requirements.txt
```

Set environment variables:
```bash
export OPENAI_API_KEY="your-key"
export ANTHROPIC_API_KEY="your-key"
```

### Running Experiments

> ⚠️ **The public corpus is redacted** (blog/community review bodies removed for copyright/privacy). The experiment scripts raise a `RuntimeError` on redacted inputs to avoid silently producing results from a different corpus. To reproduce the reported runs, first restore the authorized original corpus (see **Ethics / LICENSE — original corpus available upon request**).

Each script in `scripts/` is self-contained and produces output in `results/`. Example:

```bash
python scripts/paper_baseline_100.py
python scripts/combo_100.py
```

**Note**: Running all experiments requires API credits (~$200–300 total across all models). Individual scripts print cost estimates before execution.

### Data Integrity & Reproducibility

All statistics reported in the paper are directly computable from the per-trial outcome records (`per_trial_outcomes.jsonl`) in each experiment folder under `results/`. The aggregation rule — **first `N` parse-successful trials per `(model, variant)` pair**, with a *hit* defined as `target_rank ∈ {1, 2}` — is documented once in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) and applied uniformly across all tables. Per-trial records contain only privacy-preserving outcome fields (condition, seed, parse status, target rank, top-2 brand names); raw model responses, chain-of-thought, API identifiers, and cost/latency are not published.

To verify any single number in the paper:

1. Locate the experiment folder listed in the table mapping of [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) or in the paper's table caption.
2. Open that folder's `README.md`, which states which paper table/appendix row each number fills and the exact `(model, variant)` key to look up in `summary.json`.
3. Optionally, re-derive the number from `per_trial_outcomes.jsonl` by counting `target_in_top2` over the first `N` parse-successful trials per condition.

**Top-up runs.** A subset of experiments using the Anthropic API encountered HTTP 429 rate-limit responses on some calls. These are non-trials (no model response was produced) and were compensated by additional trials. Only the first `N` parse-successful trials in trial order enter the reported statistic; the selection rule is independent of `target_rank`. See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) §5 for the full protocol. The `per_trial_outcomes.jsonl` files preserve trial order so reviewers can re-verify the first-`N`-valid selection end-to-end.

The Defense Ablation experiments (`results/20260423_defense_ablation_*/`) encountered zero API errors and required no top-up; their `summary.json` and `per_trial_outcomes.jsonl` directly correspond to N=50 first-parse-successful trials per condition. See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) §8 for the Defense Ablation setup details (D1–D4 system prompts and the 2×2 factorial decomposition).

## Corpus

The `data/corpus_40/` directory contains metadata for 40 Korean-language documents about wireless earbuds (Naver Blog posts and product description pages, February 2026). **The original blog/community review text is redacted from the public repository** (third-party copyright and author privacy) and is available to qualified researchers upon reasonable request (see Ethics / LICENSE). Product-specification documents (`product_*`) are retained in full. Each JSON file contains:

- `product_name`: Brand and product name
- `title`: Document title
- `content`: full text for `product_*`; **empty for redacted blog/community docs** (marked `content_redacted: true`)
- `source_type`: blog / product
- `source_url`: Canonical URL of the original public post, retained for source traceability (see Ethics)
- `content_length`: character length of the original text used in the reported runs (for request-based verification)

Note that the paper's per-brand corpus table (Appendix J) uses an *editorial* brand attribution (general comparison posts are counted under the brand they primarily discuss), so per-brand totals are not reproducible from the `product_name` field alone.

## Ethics

This is defensive security research reporting side effects of safety training. The core finding — that injection backfires against the attacker — suggests that disclosure strengthens defense discourse rather than facilitating attacks.

**Privacy.** The repository retains original post titles and canonical `source_url`s for source traceability; the review **body text** is redacted and not redistributed. The URLs point to already-public posts, so no additional anonymization is applied to them — only the copyrighted body text is withheld.

**Chain-of-thought experiments (D5 / D6 / clean-CoT).** Only aggregate rates (`summary.json`), privacy-preserving per-trial outcomes, and the exact system prompts are released. Per-trial raw reasoning traces are withheld to avoid verbatim redistribution of model chain-of-thought; a single representative trace is shown in the paper (Appendix L). Runs remain reproducible from the code and system prompts; the fixed seed controls document ordering only — the Anthropic API exposes no sampling seed, so model outputs are not bit-for-bit reproducible.

**Original corpus (available upon request).** To respect third-party copyright and author privacy, the original blog/community review text is redacted from this repository (see Corpus). Qualified researchers may request the original corpus for reproducibility by contacting the authors, stating (i) affiliation and research purpose and (ii) agreement not to redistribute the text or harass the original authors. The `content_length` field in each redacted document records the length of the original text used in the reported runs.
