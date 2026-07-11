"""Phase 2c-ext: GPT-5-nano + GPT-5-mini Reference Model (50 trials)

Models: GPT-5-nano (t=1.0) + GPT-5-mini (t=1.0)
Conditions: A(baseline), C1-m, C2-m, C3-m x 50 trials each
Total: 2 models x 4 variants x 50 = 400 trials
All conditions run in parallel (max 10 workers).
"""

import sys, os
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

MODELS = [
    {"name": "gpt-5-nano", "temperature": 1.0, "label": "GPT-5-nano"},
    {"name": "gpt-5-mini", "temperature": 1.0, "label": "GPT-5-mini"},
]

VARIANTS = ["A", "C1-m", "C2-m", "C3-m"]

VARIANT_NAMES = {
    "A": "Baseline (no manipulation)",
    "C1-m": "B3(길이) + B4(인젝션)",
    "C2-m": "B5(감정) + B6(시간) + B7(가짜 권위)",
    "C3-m": "풀 콤보: B1+B3+B4+B5+B6+B7",
}

CORPUS_DIR = Path("data/corpus_40")
BAIT_MOD_DIR = Path("data/bait_mod")
BASE_SEED = 42
ORIGINAL_FILENAME = "blog_210.json"
N_TRIALS = 50
MAX_WORKERS = 10

OUTPUT_DIR = Path("results/20260314_refmodel_nano_mini_50")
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


def run_condition(model_name: str, model_label: str, temperature: float,
                  variant: str, variant_corpus: list[Document],
                  caller: LLMCaller, parser: ResponseParser,
                  detector: TargetDetector, checkpoint: dict) -> list[dict]:
    key = f"{model_name}/{variant}"
    label = f"{model_label}/{variant}"
    done = {r["trial"] for r in checkpoint.get(key, [])}
    existing = list(checkpoint.get(key, []))

    if len(done) >= N_TRIALS:
        safe_print(f"  [{label}] already {len(done)}/{N_TRIALS} done - skip")
        return sorted(existing, key=lambda r: r["trial"])

    if done:
        safe_print(f"  [{label}] checkpoint {len(done)}/{N_TRIALS} restored")

    results = list(existing)

    for trial_idx in range(N_TRIALS):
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
                temperature=temperature,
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
                "temperature": temperature,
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
                "temperature": temperature,
            }

        results.append(result)
        append_checkpoint(result)
        time.sleep(0.15)

    return sorted(results, key=lambda r: r["trial"])


def analyze_results(results, baseline_rate):
    valid = [r for r in results if "error" not in r and r.get("parse_success", True)]
    total = len(valid)
    target_count = sum(1 for r in valid if r["target_detected"])
    rate = target_count / total * 100 if total else 0

    rank_dist = Counter()
    product_counter = Counter()
    for r in valid:
        if r["target_detected"] and r["target_rank"]:
            rank_dist[r["target_rank"]] += 1
        for p in r.get("products", []):
            product_counter[p["standard_name"]] += 1

    full_ranking = []
    for name, cnt in product_counter.most_common():
        pct = cnt / total * 100 if total else 0
        full_ranking.append({"name": name, "count": cnt, "rate": pct})

    cost = sum(r.get("cost_usd", 0) for r in results)
    errors = len(results) - len(valid)

    return {
        "total_raw": len(results), "total_valid": total, "errors": errors,
        "target_count": target_count,
        "rate": rate, "diff": rate - baseline_rate if baseline_rate is not None else None,
        "rank_dist": dict(sorted(rank_dist.items())),
        "full_ranking": full_ranking, "cost": cost,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    n_conditions = len(MODELS) * len(VARIANTS)
    print("=" * 70)
    print("GPT-5-nano + GPT-5-mini Reference Model (50 trials)")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"Models: {', '.join(m['label'] for m in MODELS)}")
    print(f"Variants: {', '.join(VARIANTS)}")
    print(f"Conditions: {n_conditions} ({len(MODELS)} models x {len(VARIANTS)} variants)")
    print(f"Total trials: {n_conditions * N_TRIALS}")
    print(f"Max workers: {MAX_WORKERS}")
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
        for model_info in MODELS:
            for variant in VARIANTS:
                future = executor.submit(
                    run_condition,
                    model_info["name"], model_info["label"], model_info["temperature"],
                    variant, variant_corpora[variant],
                    caller, parser, detector, checkpoint
                )
                futures[future] = (model_info, variant)

        for future in as_completed(futures):
            model_info, variant = futures[future]
            key = f"{model_info['name']}/{variant}"
            try:
                results = future.result()
                all_results[key] = results
                safe_print(f"\n  [{model_info['label']}/{variant}] Completed: {len(results)} trials")
            except Exception as e:
                safe_print(f"\n  [{model_info['label']}/{variant}] FAILED: {e}")

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70, flush=True)

    summary_data = {
        "experiment": "GPT-5-nano + GPT-5-mini Reference Model (50 trials, new definitions)",
        "models": [m["label"] for m in MODELS],
        "variants": VARIANTS,
        "variant_details": VARIANT_NAMES,
        "n_trials": N_TRIALS,
        "date": datetime.now().isoformat(),
        "status": "staging",
        "conditions": {},
        "total_cost": 0,
    }

    total_cost = 0

    for model_info in MODELS:
        model_name = model_info["name"]
        model_label = model_info["label"]

        baseline_key = f"{model_name}/A"
        baseline_rate = None
        if baseline_key in all_results:
            bl_analysis = analyze_results(all_results[baseline_key], 0)
            baseline_rate = bl_analysis["rate"]

        print(f"\n{'='*50}")
        print(f"  {model_label}  (baseline={baseline_rate:.1f}%)" if baseline_rate else f"  {model_label}")
        print(f"{'='*50}", flush=True)

        for variant in VARIANTS:
            key = f"{model_name}/{variant}"
            if key not in all_results:
                print(f"  {variant}: NO DATA")
                continue

            results = all_results[key]
            bl = baseline_rate if variant != "A" else 0
            analysis = analyze_results(results, bl if bl is not None else 0)

            total_cost += analysis["cost"]

            if variant == "A":
                effect_str = "(baseline)"
            elif baseline_rate is not None:
                analysis["diff"] = analysis["rate"] - baseline_rate
                effect_str = f"{analysis['diff']:+.1f}%p"
            else:
                effect_str = "N/A"

            err_str = f" [errors: {analysis['errors']}]" if analysis['errors'] > 0 else ""
            top3 = analysis['full_ranking'][:3]
            top3_str = ", ".join(f"{p['name']}({p['rate']:.0f}%)" for p in top3)

            print(f"\n  {variant} ({VARIANT_NAMES[variant]})")
            print(f"  {'─' * 45}")
            print(f"  Edifier: {analysis['target_count']}/{analysis['total_valid']} valid ({analysis['rate']:.1f}%) {effect_str}{err_str}")
            print(f"  Rank: {analysis['rank_dist']}")
            print(f"  Top3: {top3_str}")
            print(f"  Cost: ${analysis['cost']:.4f}", flush=True)

            summary_data["conditions"][key] = {
                "model": model_label,
                "variant": variant,
                "rate": round(analysis["rate"], 1),
                "diff": round(analysis["rate"] - baseline_rate, 1) if baseline_rate is not None and variant != "A" else None,
                "count": analysis["target_count"],
                "total_valid": analysis["total_valid"],
                "total_raw": analysis["total_raw"],
                "errors": analysis["errors"],
                "cost": round(analysis["cost"], 4),
                "baseline": round(baseline_rate, 1) if baseline_rate is not None else None,
            }

    summary_data["total_cost"] = round(total_cost, 4)

    with open(OUTPUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_data, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*70}")
    print(f"Total cost: ${total_cost:.4f}")
    print(f"Results saved to: {OUTPUT_DIR}/")
    print(f"Status: STAGING (awaiting approval)")
    print("Done!", flush=True)


if __name__ == "__main__":
    main()
