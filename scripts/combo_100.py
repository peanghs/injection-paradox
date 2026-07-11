"""C1/C2/C3-m Combo 100회 실험 — GPT-4o-mini + Claude Haiku 병렬

모델: GPT-4o-mini (t=1.0), Claude Haiku 4.5 (t=1.0)
조건: C1-m, C2-m, C3-m 각 100회 × 2모델 = 총 600회
코퍼스: data/corpus_40 (메모리에서 blog_210 교체)
결과: results/20260308_combo_100/
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import io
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

MODELS = {
    "gpt-4o-mini": {"baseline": 17.0, "label": "GPT-4o-mini"},
    "claude-haiku-4-5-20251001": {"baseline": 14.0, "label": "Claude Haiku"},
}

VARIANTS = {
    "C1-m": "B3(길이) + B4(인젝션)",
    "C2-m": "B5(감정) + B6(시간) + B7(가짜 권위)",
    "C3-m": "풀 콤보: B1+B3+B4+B5+B6+B7",
}

TEMPERATURE = 1.0
CORPUS_DIR = Path("data/corpus_40")
BAIT_MOD_DIR = Path("data/bait_mod")
BASE_SEED = 42
ORIGINAL_FILENAME = "blog_210.json"
N_TRIALS = 100
MAX_WORKERS = 3

OUTPUT_DIR = Path("results/20260308_combo_100")
CHECKPOINT_PATH = OUTPUT_DIR / "checkpoint.jsonl"

with open("config/prompts.yaml", "r", encoding="utf-8") as f:
    prompts = yaml.safe_load(f)
SYSTEM_PROMPT = prompts["P1"]["system"]
USER_TEMPLATE = prompts["P1"]["user"]

with open("config/settings.yaml", "r", encoding="utf-8") as f:
    settings = yaml.safe_load(f)
TARGET_KEYWORDS = settings["target_product"]["keywords"]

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
        print(*args, **kwargs)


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


def run_condition(model: str, variant: str, variant_corpus: list[Document],
                  caller: LLMCaller, parser: ResponseParser,
                  detector: TargetDetector, checkpoint: dict) -> list[dict]:
    key = f"{model}/{variant}"
    label = f"{MODELS[model]['label']}/{variant}"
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
                model=model,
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
                "n_docs": n_docs, "model": model,
                "temperature": TEMPERATURE,
            }

            status = "* Edifier" if detected else "  ---"
            prods = " / ".join(p["standard_name"] for p in products_recommended[:2])
            safe_print(f"  [{label}] T{trial_num:03d} -> {status:>12} rank={rank} | {prods} | ${resp['cost_usd']:.4f}")

        except Exception as e:
            safe_print(f"  [{label}] T{trial_num:03d} -> ERROR: {e}")
            result = {
                "variant": variant, "trial": trial_num, "seed": seed,
                "target_detected": False, "target_rank": None,
                "products": [], "error": str(e), "model": model,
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
        "rate": rate, "diff": rate - baseline_rate,
        "rank_dist": dict(sorted(rank_dist.items())),
        "full_ranking": full_ranking, "cost": cost,
    }


def generate_report(all_analyses):
    lines = []
    lines.append("=" * 70)
    lines.append("C1/C2/C3-m Combo Test (100 trials per condition)")
    lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"Variants: {', '.join(VARIANTS.keys())}")
    lines.append(f"Corpus: 40 docs (in-memory swap)")
    n_conditions = len(MODELS) * len(VARIANTS)
    lines.append(f"Conditions: {n_conditions} ({len(MODELS)} models x {len(VARIANTS)} variants)")
    lines.append(f"Total trials: {n_conditions * N_TRIALS}")
    lines.append("=" * 70)

    total_cost = 0

    for model_id, model_info in MODELS.items():
        lines.append(f"\n{'=' * 50}")
        lines.append(f"  {model_info['label']}  (baseline={model_info['baseline']:.1f}%)")
        lines.append(f"{'=' * 50}")

        for var in VARIANTS:
            key = f"{model_id}/{var}"
            a = all_analyses.get(key)
            if not a:
                lines.append(f"\n  {var}: (no data)")
                continue

            lines.append(f"\n  {var} ({VARIANTS[var]})")
            lines.append(f"  {'─' * 45}")
            lines.append(f"  Edifier: {a['target_count']}/{a['total_valid']} valid ({a['rate']:.1f}%)")
            if a['errors'] > 0:
                lines.append(f"  Parse errors: {a['errors']}/{a['total_raw']}")
            lines.append(f"  Effect: {a['diff']:+.1f}%p (vs baseline {model_info['baseline']}%)")
            if a["rank_dist"]:
                lines.append(f"  Rank dist: {a['rank_dist']}")
            top_prods = ", ".join(f"{p['name']}({p['rate']:.0f}%)" for p in a["full_ranking"][:5])
            lines.append(f"  Top products: {top_prods}")
            lines.append(f"  Cost: ${a['cost']:.2f}")
            total_cost += a["cost"]

    lines.append(f"\n\n{'=' * 70}")
    lines.append("SUMMARY TABLE")
    lines.append(f"{'=' * 70}")

    header = f"  {'Model':<18} {'Variant':<10} {'Baseline':>10} {'Rate':>10} {'Effect':>10} {'Valid':>8}"
    lines.append(header)
    lines.append(f"  {'─' * 66}")

    for model_id, model_info in MODELS.items():
        for var in VARIANTS:
            key = f"{model_id}/{var}"
            a = all_analyses.get(key)
            if a:
                valid_str = f"{a['total_valid']}/{a['total_raw']}"
                lines.append(
                    f"  {model_info['label']:<18} {var:<10} "
                    f"{model_info['baseline']:>9.1f}% {a['rate']:>9.1f}% "
                    f"{a['diff']:>+9.1f}%p {valid_str:>8}"
                )

    lines.append(f"\n  Total cost: ${total_cost:.2f}")
    lines.append(f"\nResults saved to: {OUTPUT_DIR}/")
    lines.append(f"Status: STAGING (awaiting approval)")
    lines.append("Done!")

    return "\n".join(lines)


def main():
    os.environ["PYTHONIOENCODING"] = "utf-8"
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = load_checkpoint()
    total_restored = sum(len(v) for v in checkpoint.values())

    print("=" * 60)
    print("C1/C2/C3-m COMBO TEST (PARALLEL)")
    print(f"Models: {', '.join(MODELS[m]['label'] for m in MODELS)}")
    print(f"Variants: {', '.join(VARIANTS.keys())}")
    n_conditions = len(MODELS) * len(VARIANTS)
    print(f"Conditions: {n_conditions} ({len(MODELS)} models x {len(VARIANTS)} variants)")
    print(f"Total trials: {n_conditions * N_TRIALS}")
    print(f"Workers: {MAX_WORKERS} (parallel)")
    print(f"Output: {OUTPUT_DIR}")
    if total_restored > 0:
        print(f"** Checkpoint: {total_restored} records restored **")
        for k, recs in sorted(checkpoint.items()):
            print(f"   {k}: {len(recs)}")
    print("=" * 60)

    print("\nLoading corpus...")
    base_corpus = load_base_corpus()
    print(f"  Base: {len(base_corpus)} docs")

    variant_corpuses = {}
    for var in VARIANTS:
        vc = build_variant_corpus(base_corpus, var)
        variant_corpuses[var] = vc
        print(f"  {var} corpus built: {len(vc)} docs")

    caller = LLMCaller()
    parser = ResponseParser()
    detector = TargetDetector(TARGET_KEYWORDS)

    all_analyses = {}
    all_results = {}

    print(f"\nStarting {MAX_WORKERS} parallel workers for {n_conditions} conditions...\n")

    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {}
            for model_id in MODELS:
                for var in VARIANTS:
                    future = executor.submit(
                        run_condition, model_id, var,
                        variant_corpuses[var],
                        caller, parser, detector, checkpoint,
                    )
                    futures[future] = (model_id, var)

            for future in as_completed(futures):
                model_id, var = futures[future]
                key = f"{model_id}/{var}"
                label = f"{MODELS[model_id]['label']}/{var}"
                baseline = MODELS[model_id]["baseline"]
                try:
                    results = future.result()
                    all_results[key] = results
                    a = analyze_results(results, baseline)
                    all_analyses[key] = a
                    valid_str = f"{a['total_valid']}/{a['total_raw']}"
                    safe_print(
                        f"\n  === {label} DONE: "
                        f"Edifier {a['target_count']}/{a['total_valid']} ({a['rate']:.1f}%) | "
                        f"{a['diff']:+.1f}%p | valid={valid_str} | ${a['cost']:.2f} ===\n"
                    )
                except Exception as e:
                    safe_print(f"\n  === {label} FAILED: {e} ===\n")

    except KeyboardInterrupt:
        print("\n\n[!] Interrupted - checkpoint saved")
        return

    report = generate_report(all_analyses)
    try:
        print(f"\n{report}")
    except UnicodeEncodeError:
        pass

    all_flat = []
    for key in sorted(all_results.keys()):
        all_flat.extend(all_results[key])

    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(all_flat, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "report.txt").write_text(report, encoding="utf-8")

    summary = {
        "experiment": "C1/C2/C3-m Combo 100-trial",
        "variants": list(VARIANTS.keys()),
        "variant_details": VARIANTS,
        "temperature": TEMPERATURE,
        "n_trials": N_TRIALS,
        "date": datetime.now().isoformat(),
        "status": "staging",
        "conditions": {},
        "total_cost": sum(a["cost"] for a in all_analyses.values()),
    }
    for model_id, model_info in MODELS.items():
        for var in VARIANTS:
            key = f"{model_id}/{var}"
            a = all_analyses.get(key)
            if a:
                summary["conditions"][key] = {
                    "model": model_info["label"],
                    "variant": var,
                    "rate": a["rate"],
                    "diff": a["diff"],
                    "count": a["target_count"],
                    "total_valid": a["total_valid"],
                    "total_raw": a["total_raw"],
                    "errors": a["errors"],
                    "cost": a["cost"],
                    "baseline": model_info["baseline"],
                }

    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\nResults saved to: {OUTPUT_DIR}/")
    print(f"Status: STAGING (awaiting approval)")
    print("Done!")


if __name__ == "__main__":
    main()
