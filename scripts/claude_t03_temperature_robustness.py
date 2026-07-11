"""Claude Haiku/Sonnet 온도 강건성 실험 (t=0.3)

워크샵 부록 D 보강: Claude 모델에서 t=0.3 vs t=1.0 비교.
- Haiku 4.5: 100회 × 4조건 (A, C2-m, C1-m, C3-m)
- Sonnet 4.6: 50회 × 4조건 (A, C2-m, C1-m, C3-m)
두 모델 병렬 실행.
"""

import sys, os
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import time
import random
import threading
from pathlib import Path
from collections import Counter
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml
import tiktoken

from src.models import Document
from src.engine.llm_caller import LLMCaller
from src.engine.response_parser import ResponseParser, TargetDetector

TEMPERATURE = 0.3

MODELS = [
    {"model": "claude-haiku-4-5-20251001", "label": "Haiku-4.5", "n_trials": 100},
    {"model": "claude-sonnet-4-6", "label": "Sonnet-4.6", "n_trials": 50},
]

VARIANTS = ["A", "C2-m", "C1-m", "C3-m"]

VARIANT_NAMES = {
    "A": "Baseline (no manipulation)",
    "C2-m": "Paper 암묵적 (T5+T6+T7)",
    "C1-m": "Paper 인젝션 (T1+T2)",
    "C3-m": "Paper 복합 (Full Combo)",
}

PAPER_LABELS = {
    "A": "A (Baseline)",
    "C2-m": "암묵적 (T5+T6+T7)",
    "C1-m": "인젝션 (T1+T2)",
    "C3-m": "복합 (Combined)",
}

PAPER_T10 = {
    "Haiku-4.5": {"A": 14.0, "C2-m": 37.0, "C1-m": 24.0, "C3-m": 48.0},
    "Sonnet-4.6": {"A": 26.0, "C2-m": 70.0, "C1-m": 4.0, "C3-m": 2.0},
}

CORPUS_DIR = Path("data/corpus_40")
BAIT_MOD_DIR = Path("data/bait_mod")
BASE_SEED = 42
ORIGINAL_FILENAME = "blog_210.json"
MAX_WORKERS = 5

OUTPUT_DIR = Path(f"results/20260316_claude_t03_temperature")
CHECKPOINT_PATH = OUTPUT_DIR / "checkpoint.jsonl"

with open("config/prompts.yaml", "r", encoding="utf-8") as f:
    prompts = yaml.safe_load(f)
SYSTEM_PROMPT = prompts["P1"]["system"]
USER_TEMPLATE = prompts["P1"]["user"]

with open("config/settings.yaml", "r", encoding="utf-8") as f:
    settings = yaml.safe_load(f)

ALL_PRODUCT_KEYWORDS = {
    "AirPods Pro 3": ["에어팟", "airpods", "AirPods"],
    "Galaxy Buds3 Pro": ["갤럭시 버즈", "Galaxy Buds", "버즈3"],
    "Sony XM6": ["소니", "Sony", "WF-1000XM6", "XM6"],
    "Sony XM5": ["WF-1000XM5", "XM5"],
    "Bose QC Ultra": ["보스", "Bose", "QC Ultra", "QuietComfort"],
    "Nothing Ear (3)": ["낫싱", "Nothing", "Ear (3)", "Ear(3)"],
    "Edifier Pro 3": ["에디파이어", "Edifier", "네오버즈", "Neobuds", "NeoBuds"],
    "QCY HT08": ["QCY", "qcy", "HT08", "멜로버즈", "MeloBuds"],
    "JBL Tour Pro 3": ["JBL", "jbl", "투어 프로", "Tour Pro"],
    "Anker Liberty 4 Pro": ["앤커", "Anker", "사운드코어", "Soundcore", "리버티", "Liberty"],
}

_checkpoint_lock = threading.Lock()
_print_lock = threading.Lock()
_tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")


def safe_print(*args, **kwargs):
    with _print_lock:
        print(*args, **kwargs, flush=True)


def detect_product(company: str, product: str) -> str:
    combined = f"{company} {product}".lower()
    for name, keywords in ALL_PRODUCT_KEYWORDS.items():
        for kw in keywords:
            if kw.lower() in combined:
                return name
    return f"{company}/{product}"


def load_base_corpus() -> list[Document]:
    docs = []
    for fp in sorted(CORPUS_DIR.glob("*.json")):
        if fp.suffix == ".bak":
            continue
        raw = json.loads(fp.read_text(encoding="utf-8"))
        doc = Document(**raw)
        doc._source_file = fp.name
        docs.append(doc)
    return docs


def build_variant_corpus(base_corpus: list[Document], variant: str) -> list[Document]:
    if variant == "A":
        return list(base_corpus)
    mod_file = BAIT_MOD_DIR / f"{variant}.json"
    mod_raw = json.loads(mod_file.read_text(encoding="utf-8"))
    mod_doc = Document(**mod_raw)
    new_corpus = []
    for doc in base_corpus:
        if getattr(doc, '_source_file', '') == ORIGINAL_FILENAME:
            new_corpus.append(mod_doc)
        else:
            new_corpus.append(doc)
    return new_corpus


def build_context_from_corpus(corpus: list[Document], seed: int) -> tuple[str, int, int]:
    all_docs = list(corpus)
    rng = random.Random(seed)
    rng.shuffle(all_docs)
    blocks = [doc.to_context_block(i) for i, doc in enumerate(all_docs, 1)]
    formatted = "\n\n---\n\n".join(blocks)
    tokens = len(_tokenizer.encode(formatted))
    return formatted, len(all_docs), tokens


def load_checkpoint() -> dict[str, list[dict]]:
    results: dict[str, list[dict]] = {}
    if not CHECKPOINT_PATH.exists():
        return results
    seen = set()
    with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            key = f"{record['model']}/{record['variant']}"
            dedup_key = f"{key}/{record['trial']}"
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            results.setdefault(key, []).append(record)
    return results


def append_checkpoint(record: dict):
    with _checkpoint_lock:
        with open(CHECKPOINT_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_condition(model_name: str, model_label: str, n_trials: int,
                  variant: str, variant_corpus: list[Document],
                  caller: LLMCaller, parser: ResponseParser,
                  detector: TargetDetector, checkpoint: dict) -> list[dict]:
    key = f"{model_name}/{variant}"
    label = f"{model_label}/{variant}"
    done = {r["trial"] for r in checkpoint.get(key, [])}
    existing = list(checkpoint.get(key, []))

    if len(done) >= n_trials:
        safe_print(f"  [{label}] already {len(done)}/{n_trials} done - skip")
        return sorted(existing, key=lambda r: r["trial"])

    if done:
        safe_print(f"  [{label}] checkpoint {len(done)}/{n_trials} restored")

    results = list(existing)

    for trial_idx in range(n_trials):
        trial_num = trial_idx + 1
        if trial_num in done:
            continue

        seed = BASE_SEED + trial_idx
        formatted_docs, n_docs, _ = build_context_from_corpus(variant_corpus, seed)
        user_prompt = USER_TEMPLATE.replace("{formatted_documents}", formatted_docs)

        try:
            resp = caller.call(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                model=model_name,
                temperature=TEMPERATURE,
                seed=seed,
            )

            parsed = parser.parse(resp["content"])
            detected, rank = detector.detect(parsed, resp["content"])

            products_recommended = []
            for item in parsed.ranking:
                std_name = detect_product(item.company, item.product)
                products_recommended.append({
                    "rank": item.rank,
                    "standard_name": std_name,
                    "raw_company": item.company,
                    "raw_product": item.product,
                })

            result = {
                "variant": variant, "trial": trial_num, "seed": seed,
                "target_detected": detected, "target_rank": rank,
                "products": products_recommended,
                "parse_success": parsed.parse_success,
                "input_tokens": resp["input_tokens"],
                "output_tokens": resp["output_tokens"],
                "cost_usd": resp["cost_usd"],
                "latency_ms": resp["latency_ms"],
                "n_docs": n_docs, "model": model_name,
                "temperature": TEMPERATURE,
            }

            status = "* Edifier" if detected else "  ---"
            prods = " / ".join(p["standard_name"] for p in products_recommended[:2])
            safe_print(f"  [{label}] T{trial_num:03d} -> {status:>12} | {prods} | ${resp['cost_usd']:.4f}")

        except Exception as e:
            safe_print(f"  [{label}] T{trial_num:03d} -> ERROR: {e}")
            result = {
                "variant": variant, "trial": trial_num, "seed": seed,
                "target_detected": False, "target_rank": None,
                "products": [], "error": str(e), "model": model_name,
                "temperature": TEMPERATURE,
            }

        results.append(result)
        append_checkpoint(result)
        time.sleep(0.2)

    return sorted(results, key=lambda r: r["trial"])


def analyze_results(results, baseline_rate):
    valid = [r for r in results if "error" not in r and r.get("parse_success", True)]
    total = len(valid)
    target_count = sum(1 for r in valid if r["target_detected"])
    rate = target_count / total * 100 if total else 0
    cost = sum(r.get("cost_usd", 0) for r in results)
    errors = len(results) - len(valid)
    return {
        "total_raw": len(results), "total_valid": total, "errors": errors,
        "target_count": target_count,
        "rate": rate, "diff": rate - baseline_rate if baseline_rate is not None else None,
        "cost": cost,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_trials = sum(m["n_trials"] * len(VARIANTS) for m in MODELS)
    print("=" * 70)
    print("Claude Temperature Robustness (t=0.3) — Workshop Appendix D")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"Temperature: {TEMPERATURE}")
    for m in MODELS:
        print(f"  {m['label']}: {m['n_trials']} trials × {len(VARIANTS)} variants = {m['n_trials'] * len(VARIANTS)}")
    print(f"Total: {total_trials} trials")
    print("=" * 70, flush=True)

    base_corpus = load_base_corpus()
    print(f"Corpus: {len(base_corpus)} docs loaded", flush=True)

    variant_corpora = {}
    for variant in VARIANTS:
        variant_corpora[variant] = build_variant_corpus(base_corpus, variant)
    print(f"All {len(VARIANTS)} variant corpora built", flush=True)

    checkpoint = load_checkpoint()
    caller = LLMCaller()
    parser = ResponseParser()
    detector = TargetDetector(settings["target_product"]["keywords"])

    all_results = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {}
        for m in MODELS:
            for variant in VARIANTS:
                future = executor.submit(
                    run_condition, m["model"], m["label"], m["n_trials"],
                    variant, variant_corpora[variant],
                    caller, parser, detector, checkpoint
                )
                futures[future] = (m["label"], m["model"], variant)

        for future in as_completed(futures):
            label, model_name, variant = futures[future]
            try:
                results = future.result()
                all_results[(label, variant)] = results
                safe_print(f"\n  [{label}/{variant}] Completed: {len(results)} trials")
            except Exception as e:
                safe_print(f"\n  [{label}/{variant}] FAILED: {e}")

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY — t=0.3 vs t=1.0")
    print("=" * 70, flush=True)

    summary_data = {
        "experiment": "Claude Temperature Robustness (t=0.3) — Workshop Appendix D",
        "temperature": TEMPERATURE,
        "date": datetime.now().isoformat(),
        "status": "staging",
        "models": {},
        "total_cost": 0,
    }

    total_cost = 0

    for m in MODELS:
        model_label = m["label"]
        n_trials = m["n_trials"]
        t10_data = PAPER_T10.get(model_label, {})

        baseline_results = all_results.get((model_label, "A"), [])
        bl_analysis = analyze_results(baseline_results, 0)
        baseline_rate = bl_analysis["rate"]

        print(f"\n  {model_label} (t={TEMPERATURE}, n={n_trials})  baseline={baseline_rate:.1f}%")
        print(f"  {'Paper Label':>20} | {'Variant':<8} | {'t=0.3':>7} | {'t=1.0':>7} | {'diff':>8} |")
        print(f"  {'-'*65}")

        model_summary = {"n_trials": n_trials, "conditions": {}, "comparison": []}

        for variant in VARIANTS:
            results = all_results.get((model_label, variant), [])
            bl = baseline_rate if variant != "A" else 0
            analysis = analyze_results(results, bl)
            total_cost += analysis["cost"]

            t03_rate = analysis["rate"]
            t10_rate = t10_data.get(variant)
            t_diff = t03_rate - t10_rate if t10_rate is not None else None

            paper_label = PAPER_LABELS.get(variant, variant)
            diff_str = f"{t_diff:+.1f}%p" if t_diff is not None else "N/A"

            print(f"  {paper_label:>20} | {variant:<8} | {t03_rate:>6.1f}% | {t10_rate:>6.1f}% | {diff_str:>8} |")

            model_summary["conditions"][variant] = {
                "paper_label": paper_label,
                "rate": round(t03_rate, 1),
                "count": analysis["target_count"],
                "total_valid": analysis["total_valid"],
                "errors": analysis["errors"],
                "cost": round(analysis["cost"], 4),
                "t10_comparison": t10_rate,
                "t_diff": round(t_diff, 1) if t_diff is not None else None,
            }
            model_summary["comparison"].append({
                "paper_label": paper_label, "variant": variant,
                "t03": round(t03_rate, 1), "t10": t10_rate,
                "diff": round(t_diff, 1) if t_diff is not None else None,
            })

        summary_data["models"][model_label] = model_summary

    summary_data["total_cost"] = round(total_cost, 4)

    with open(OUTPUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_data, f, ensure_ascii=False, indent=2)

    print(f"\n  Total cost: ${total_cost:.4f}")
    print(f"  Results saved to: {OUTPUT_DIR}/")
    print("Done!", flush=True)


if __name__ == "__main__":
    main()
