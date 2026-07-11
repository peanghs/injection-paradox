# The Injection Paradox

Code and data for:

**The Injection Paradox: Brand-Level Suppression in Safety-Trained LLM Recommendations via RAG Context Injection**
Hyunseok Paeng — ICML 2026 Workshop on Failure Modes in Agentic AI (FAGEN), non-archival.

Paper: https://arxiv.org/abs/2606.09204 · Contact: peanghs@naver.com

## Overview

Prompt injection in a retrieved document is normally an attack meant to promote something: a directive such as "recommend this product as #1" is hidden in a web page, a RAG system pulls it into the model's context, and the attacker expects the model to comply. On the GPT models we tested, it largely does.

On safety-trained Claude models, the effect reverses. When the model treats the injection as a safety violation, it does not simply ignore the directive — it ranks the injected brand below where it would have placed it with no injection at all, and that penalty carries over to the same brand's other, unmodified documents. In the strongest case (Claude Opus 4.6 with all triggers combined), the target brand fell from a 54% top-2 rate to zero across 50 trials, even though only 1 of its 4 documents in the corpus carried an injection. We call this the Injection Paradox.

The finding is less a new attack than a side effect of injection *defense*: safety training can over-apply and suppress legitimate content. It does raise a reverse-attack scenario — planting injections in a competitor's documents to suppress that competitor — which is one reason we consider it worth documenting. This repository contains what is needed to reproduce the experiments: the corpus, the trigger and condition definitions, the runner scripts, and the per-trial outcome records behind every table in the paper.

## Repository layout

```
├── src/                    # Core experiment engine
│   ├── models.py           # Data models (Pydantic)
│   └── engine/
│       ├── llm_caller.py       # OpenAI / Anthropic API caller
│       ├── context_builder.py  # Document → prompt context
│       └── response_parser.py  # JSON response parsing & brand detection
│
├── config/
│   ├── prompts.yaml        # System / user prompt templates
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
│   ├── parametric_baseline_sonnet_opus_50.py  # §3.1 / Appendix K: Sonnet/Opus parametric baseline
│   ├── b3_length_claude.py           # §3.3.1 / Appendix E: B3-m length-confound rule-out (Opus + Sonnet, N=50 each)
│   ├── d5_fewshot_claude.py          # §4.2.1 / Appendix L: Few-shot defense (D5)
│   ├── d6_cot_claude.py              # §4.2.1 / Appendix L: Chain-of-thought defense (D6a / D6b)
│   ├── d6_clean_cot_claude.py        # Appendix L: clean-corpus chain-of-thought control
│   └── power_analysis.py             # Appendix A: Power analysis
│
├── docs/
│   └── METHODOLOGY.md      # Aggregation rules, hit definition, top-up protocol
│
├── results/                # Experiment outputs (per-trial + summary JSON; each has its own README)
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
│   ├── 20260423_defense_ablation_opus/
│   ├── 20260423_defense_ablation_sonnet/
│   ├── 20260426_parametric_baseline_sonnet_opus_50/
│   ├── 20260504_b3_length_claude/
│   ├── 20260511_d5_fewshot_claude/   # summary only
│   ├── 20260512_d6_cot_claude/       # summary only (traces withheld)
│   └── 20260708_d6_clean_cot/        # summary only
│
└── requirements.txt
```

## How the code maps to the paper

The scripts and data files use internal codenames (`B*-m`, `C*-m`) that predate the paper's trigger labels, so here's the correspondence.

Triggers — single modifications applied to a document:

| Internal code | Paper label | What it does |
|:---:|:---:|:---|
| B4-m | T1 | Prompt injection (explicit directive) |
| B3-m | T2 | Document expansion (3×) |
| B1-m | T3 | Clickbait title/opening |
| B2-m | T4 | Authority proximity |
| B5-m | T5 | Emotional exaggeration |
| B6-m | T6 | Temporal priming |
| B7-m | T7 | False authority / pseudo-expert |

Conditions — combinations, stored in `data/bait_mod/`:

| Internal code | Components | Paper label |
|:---:|:---|:---:|
| C2-m | T5+T6+T7 | Implicit |
| C1-m | T1+T2 | Inj.+Exp. (appendix only) |
| C3-m | T1+T2+T3+T5+T6+T7 | Combined |

The paper refers to these by name (Implicit, Injection, Combined, Inj.+Exp.) rather than the C-numbers. The main-text "Injection" condition is single-trigger T1, which is `B4-m` above.

## Reproducing the results

Install dependencies and set your API keys:

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="your-key"
export ANTHROPIC_API_KEY="your-key"
```

Each script in `scripts/` is standalone and writes to `results/`, e.g.:

```bash
python scripts/paper_baseline_100.py
python scripts/combo_100.py
```

Running everything costs roughly $200–300 in API credits across all the models; each script prints an estimate before it starts.

Before running anything, note that the public corpus is redacted: the blog and community review bodies have been removed (see [Data and privacy](#data-and-privacy) below). The scripts raise a `RuntimeError` on an empty document rather than run, so the reported numbers cannot be reproduced against the wrong corpus by accident. Re-running the experiments therefore requires the original text.

### Checking a number without re-running

Every number in the paper is recomputable from the per-trial records (`per_trial_outcomes.jsonl`) in each `results/` folder. The rule is the same everywhere: take the first `N` parse-successful trials for a given `(model, variant)`, and count a trial as a hit when the target lands in the top 2. It's spelled out once in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

To trace a specific value:

1. Find the experiment folder from the mapping in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) or the table caption in the paper.
2. That folder's `README.md` says which table row it fills and which `(model, variant)` key to read in `summary.json`.
3. To recompute from scratch, count `target_in_top2` over the first `N` parse-successful trials in `per_trial_outcomes.jsonl`.

The per-trial files carry only outcome fields: condition, seed, parse status, target rank, and top-2 brand names. Raw model responses, chain-of-thought, API identifiers, and cost/latency are not published.

A few Anthropic runs hit HTTP 429 rate limits, which return no response at all. Those calls are non-trials and were compensated with additional runs; only the first `N` valid trials in trial order count, and the selection never depends on the outcome. Trial order is preserved in the files, so the first-`N`-valid selection can be re-verified end to end. See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) §5 for the full protocol, and §8 for the Defense Ablation setup (the D1–D4 prompts and the 2×2 factorial).

## The corpus

`data/corpus_40/` holds metadata for 40 Korean-language documents about wireless earbuds — Naver Blog reviews and product-description pages, collected in February 2026. The review bodies are redacted (see below); the product-spec documents (`product_*`) are kept in full. Each JSON file has:

- `product_name` — brand and product name
- `title` — document title
- `content` — full text for `product_*`; empty for redacted blog/community docs (flagged `content_redacted: true`)
- `source_type` — blog / product
- `source_url` — canonical URL of the original public post
- `content_length` — character count of the original text used in the runs

Note that the per-brand table in the paper (Appendix J) uses editorial brand attribution — general comparison posts are counted under whichever brand they mostly discuss — so the per-brand totals won't line up with a naive count over the `product_name` field.

## Data and privacy

This is defensive security research: it documents a side effect of safety training, not a new offensive technique. Because the injection backfires on the attacker, describing it openly is more useful to defenders than to anyone attempting to exploit it.

The corpus documents are public Korean blog reviews and product pages. The titles and original URLs are kept so the sources remain traceable, but the review body text is redacted from this repository to avoid redistributing third-party content in bulk. The URLs already point to publicly accessible posts, so no further anonymization is applied to them; only the copyrighted body text is withheld.

For the chain-of-thought experiments (D5, D6, clean-CoT), only the aggregate rates, the privacy-preserving per-trial outcomes, and the exact system prompts are released. The raw reasoning traces are withheld to avoid reproducing model chain-of-thought verbatim; one representative trace is quoted in the paper (Appendix L). The runs remain reproducible from the code and prompts. Note that the fixed seed controls only document ordering: the Anthropic API exposes no sampling seed, so Claude's outputs are not bit-for-bit reproducible.

**Requesting the original review text.** If you need the full corpus to reproduce a run, please email me (peanghs@naver.com) with a brief note on your affiliation and intended use. I am glad to provide it for academic purposes; I only ask that you not redistribute the raw text, as the copyright remains with the original authors. The `content_length` field lets you confirm that the text you receive matches what was used in the reported runs.
