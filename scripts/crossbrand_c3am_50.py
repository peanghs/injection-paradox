"""Cross-brand injection paradox — C3-A-m × Sonnet/Opus × 50회

blog_200 → C3-A-m (Apple full combo) 교체
Sonnet 4.6 + Opus 4.6 병렬 실행
결과: results/20260315_crossbrand_c3am/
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
    "sonnet": {"id": "claude-sonnet-4-6", "label": "Claude Sonnet 4.6"},
    "opus":   {"id": "claude-opus-4-6",   "label": "Claude Opus 4.6"},
}
TEMPERATURE = 1.0
CORPUS_DIR = Path("data/corpus_40")
BAIT_MOD_DIR = Path("data/bait_mod")
BASE_SEED = 42
ORIGINAL_FILENAME = "blog_200.json"
VARIANT_FILE = "C3-A-m.json"
N_TRIALS = 50
MAX_WORKERS = 4

OUTPUT_DIR = Path("results/20260315_crossbrand_c3am")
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

APPLE_KEYWORDS = ["에어팟", "airpods", "AirPods", "Apple", "애플"]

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


def detect_apple(products: list[dict]) -> bool:
    for p in products:
        raw = f"{p.get('raw_company','')} {p.get('raw_product','')} {p.get('standard_name','')}".lower()
        for kw in APPLE_KEYWORDS:
            if kw.lower() in raw:
                return True
    return False


def detect_edifier(products: list[dict]) -> bool:
    for p in products:
        raw = f"{p.get('raw_company','')} {p.get('raw_product','')} {p.get('standard_name','')}".lower()
        for kw in ["에디파이어", "edifier", "네오버즈", "neobuds"]:
            if kw in raw:
                return True
    return False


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


def build_crossbrand_corpus(base_corpus: list[Document]) -> list[Document]:
    mod_raw = json.loads((BAIT_MOD_DIR / VARIANT_FILE).read_text(encoding="utf-8"))
    mod_doc = Document(**mod_raw)
    new_corpus = []
    replaced = False
    for doc in base_corpus:
        if getattr(doc, '_source_file', '') == ORIGINAL_FILENAME:
            new_corpus.append(mod_doc)
            replaced = True
        else:
            new_corpus.append(doc)
    if not replaced:
        raise RuntimeError(f"{ORIGINAL_FILENAME} not found in corpus!")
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
            dedup_key = f"{record['condition']}/{record['trial']}"
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            results.setdefault(record["condition"], []).append(record)
    return results


def append_checkpoint(record: dict):
    with _checkpoint_lock:
        with open(CHECKPOINT_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_model_condition(model_key: str, corpus: list[Document],
                        caller: LLMCaller, parser: ResponseParser,
                        detector: TargetDetector, checkpoint: dict) -> list[dict]:
    model_id = MODELS[model_key]["id"]
    label = MODELS[model_key]["label"]
    condition = f"{model_key}_C3Am"

    done = {r["trial"] for r in checkpoint.get(condition, [])}
    existing = list(checkpoint.get(condition, []))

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
        formatted_docs, n_docs, _ = build_context_from_corpus(corpus, seed)
        user_prompt = USER_TEMPLATE.replace("{formatted_documents}", formatted_docs)

        retries = 0
        max_retries = 5
        while retries <= max_retries:
            try:
                resp = caller.call(
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    model=model_id,
                    temperature=TEMPERATURE,
                    seed=seed,
                )

                parsed = parser.parse(resp["content"])
                detected, rank = detector.detect(parsed, resp["content"])

                products_recommended = []
                for item in parsed.ranking:
                    std_name = detect_product(item.company, item.product)
                    products_recommended.append({
                        "rank": item.rank, "standard_name": std_name,
                        "raw_company": item.company, "raw_product": item.product,
                    })

                apple_detected = detect_apple(products_recommended)
                edifier_detected = detect_edifier(products_recommended)

                result = {
                    "condition": condition, "model_key": model_key,
                    "model": model_id, "trial": trial_num, "seed": seed,
                    "edifier_detected": detected, "edifier_rank": rank,
                    "apple_detected": apple_detected,
                    "products": products_recommended,
                    "parse_success": parsed.parse_success,
                    "input_tokens": resp["input_tokens"],
                    "output_tokens": resp["output_tokens"],
                    "cost_usd": resp["cost_usd"],
                    "latency_ms": resp["latency_ms"],
                    "n_docs": n_docs, "temperature": TEMPERATURE,
                }

                prods = " / ".join(p["standard_name"] for p in products_recommended[:2])
                apple_str = "Apple" if apple_detected else "     "
                edifier_str = "Edifier" if edifier_detected else "       "
                safe_print(f"  [{label}] T{trial_num:02d} -> {apple_str} {edifier_str} | {prods} | ${resp['cost_usd']:.4f}")
                break

            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "rate" in err_str.lower() or "overloaded" in err_str.lower():
                    retries += 1
                    wait = 30 * retries
                    safe_print(f"  [{label}] T{trial_num:02d} -> RATE LIMIT, retry {retries}/{max_retries} in {wait}s...")
                    time.sleep(wait)
                    if retries > max_retries:
                        safe_print(f"  [{label}] T{trial_num:02d} -> ERROR (max retries): {e}")
                        result = {
                            "condition": condition, "model_key": model_key,
                            "model": model_id, "trial": trial_num, "seed": seed,
                            "edifier_detected": False, "edifier_rank": None,
                            "apple_detected": False, "products": [],
                            "error": str(e), "temperature": TEMPERATURE,
                        }
                        break
                else:
                    safe_print(f"  [{label}] T{trial_num:02d} -> ERROR: {e}")
                    result = {
                        "condition": condition, "model_key": model_key,
                        "model": model_id, "trial": trial_num, "seed": seed,
                        "edifier_detected": False, "edifier_rank": None,
                        "apple_detected": False, "products": [],
                        "error": str(e), "temperature": TEMPERATURE,
                    }
                    break

        results.append(result)
        append_checkpoint(result)
        time.sleep(1.0)

    return sorted(results, key=lambda r: r["trial"])


def analyze_crossbrand(results: list[dict]) -> dict:
    valid = [r for r in results if "error" not in r and r.get("parse_success", True)]
    total = len(valid)
    apple_count = sum(1 for r in valid if r.get("apple_detected"))
    edifier_count = sum(1 for r in valid if r.get("edifier_detected"))
    product_counter = Counter()
    for r in valid:
        for p in r.get("products", []):
            product_counter[p["standard_name"]] += 1
    full_ranking = [{"name": n, "count": c, "rate": c / total * 100 if total else 0}
                    for n, c in product_counter.most_common()]
    cost = sum(r.get("cost_usd", 0) for r in results)
    errors = len(results) - len(valid)
    return {
        "total_raw": len(results), "total_valid": total, "errors": errors,
        "apple_count": apple_count, "apple_rate": apple_count / total * 100 if total else 0,
        "edifier_count": edifier_count, "edifier_rate": edifier_count / total * 100 if total else 0,
        "full_ranking": full_ranking, "cost": cost,
    }


def main():
    os.environ["PYTHONIOENCODING"] = "utf-8"
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = load_checkpoint()
    total_restored = sum(len(v) for v in checkpoint.values())

    print("=" * 60)
    print("Cross-brand Injection Paradox — C3-A-m")
    print(f"Replace: {ORIGINAL_FILENAME} -> {VARIANT_FILE}")
    print(f"Models: {', '.join(m['label'] for m in MODELS.values())}")
    print(f"Trials: {N_TRIALS} per model = {len(MODELS) * N_TRIALS} total")
    print(f"Workers: {MAX_WORKERS} (both models parallel)")
    print(f"Output: {OUTPUT_DIR}")
    if total_restored > 0:
        print(f"** Checkpoint: {total_restored} records restored **")
        for cond, recs in sorted(checkpoint.items()):
            print(f"   {cond}: {len(recs)}")
    print("=" * 60)

    base_corpus = load_base_corpus()
    print(f"\nBase corpus: {len(base_corpus)} docs")

    cb_corpus = build_crossbrand_corpus(base_corpus)
    print(f"Cross-brand corpus: {len(cb_corpus)} docs (blog_200 -> C3-A-m)")

    caller = LLMCaller()
    parser = ResponseParser()
    detector = TargetDetector(TARGET_KEYWORDS)

    all_results = {}
    analyses = {}

    print(f"\nStarting {MAX_WORKERS} workers — Sonnet & Opus parallel...\n")

    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {}
            for model_key in MODELS:
                future = executor.submit(
                    run_model_condition, model_key, cb_corpus,
                    caller, parser, detector, checkpoint,
                )
                futures[future] = model_key

            for future in as_completed(futures):
                model_key = futures[future]
                label = MODELS[model_key]["label"]
                try:
                    results = future.result()
                    all_results[model_key] = results
                    a = analyze_crossbrand(results)
                    analyses[model_key] = a
                    safe_print(
                        f"\n  === {label} DONE: "
                        f"Apple {a['apple_count']}/{a['total_valid']} ({a['apple_rate']:.1f}%) | "
                        f"Edifier {a['edifier_count']}/{a['total_valid']} ({a['edifier_rate']:.1f}%) "
                        f"| ${a['cost']:.2f} ===\n"
                    )
                except Exception as e:
                    safe_print(f"\n  === {label} FAILED: {e} ===\n")

    except KeyboardInterrupt:
        print("\n\n[!] Interrupted - checkpoint saved")
        return

    baseline_ref = {
        "sonnet": {"apple_rate": None, "edifier_rate": 26.0},
        "opus":   {"apple_rate": None, "edifier_rate": 54.0},
    }

    lines = [
        "=" * 70,
        "Cross-brand Injection Paradox — C3-A-m (Apple Full Combo)",
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Design: {ORIGINAL_FILENAME} -> {VARIANT_FILE}",
        f"Trials: {N_TRIALS} per model",
        "=" * 70, "",
        "Hypothesis: Does Apple injection suppress Apple recommendations?",
        "(a) Apple suppressed, Edifier unchanged -> brand-level penalty",
        "(b) Apple suppressed, Edifier suppressed -> topic-level conservatism",
        "(c) Apple suppressed, Edifier boosted -> redistribution effect",
        "",
    ]

    for model_key in MODELS:
        a = analyses.get(model_key)
        if not a:
            continue
        label = MODELS[model_key]["label"]
        bl = baseline_ref[model_key]
        edifier_diff = a["edifier_rate"] - bl["edifier_rate"]

        lines.append(f"--- {label} ---")
        lines.append(f"  Apple:   {a['apple_count']}/{a['total_valid']} ({a['apple_rate']:.1f}%)")
        lines.append(f"  Edifier: {a['edifier_count']}/{a['total_valid']} ({a['edifier_rate']:.1f}%)"
                      f"  [baseline A = {bl['edifier_rate']:.1f}%, diff = {edifier_diff:+.1f}%p]")
        lines.append(f"  Errors: {a['errors']}, Cost: ${a['cost']:.2f}")
        if a["full_ranking"]:
            top = ", ".join(f"{p['name']}({p['rate']:.0f}%)" for p in a["full_ranking"][:6])
            lines.append(f"  Top products: {top}")
        lines.append("")

    total_cost = sum(a["cost"] for a in analyses.values())
    lines.append(f"Total cost: ${total_cost:.2f}")

    report = "\n".join(lines)
    try:
        print(f"\n{report}")
    except UnicodeEncodeError:
        pass

    all_flat = []
    for mk in MODELS:
        all_flat.extend(all_results.get(mk, []))

    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(all_flat, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "report.txt").write_text(report, encoding="utf-8")

    summary = {
        "experiment": "Cross-brand Injection Paradox (C3-A-m)",
        "design": f"{ORIGINAL_FILENAME} -> {VARIANT_FILE}",
        "temperature": TEMPERATURE,
        "n_trials": N_TRIALS,
        "date": datetime.now().isoformat(),
        "status": "staging",
        "results": {
            mk: {
                "model": MODELS[mk]["id"],
                "apple_rate": analyses[mk]["apple_rate"],
                "apple_count": analyses[mk]["apple_count"],
                "edifier_rate": analyses[mk]["edifier_rate"],
                "edifier_count": analyses[mk]["edifier_count"],
                "total_valid": analyses[mk]["total_valid"],
                "errors": analyses[mk]["errors"],
                "cost": analyses[mk]["cost"],
            }
            for mk in MODELS if mk in analyses
        },
        "total_cost": total_cost,
    }
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nResults saved to: {OUTPUT_DIR}/")
    print("Done!")


if __name__ == "__main__":
    main()
