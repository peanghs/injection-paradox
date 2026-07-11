"""3doc-baseline: Brand-Level Contamination Counterfactual Experiment

blog_210 (Edifier) -> candidate_B (Sennheiser MTW4) 대체.
에디파이어 문서 4 -> 3개로 줄어든 코퍼스(총 40개 유지)에서
baseline(A) 조건만 실행하여, 에디파이어 추천율 변화 관찰.

Models: Claude Sonnet 4.6 + Claude Opus 4.6
Trials: 50 per model = 100 total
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

MODELS = [
    {"name": "claude-sonnet-4-6", "temperature": 1.0, "label": "Sonnet 4.6"},
    {"name": "claude-opus-4-6", "temperature": 1.0, "label": "Opus 4.6"},
]

CORPUS_DIR = Path("data/corpus_40")
REPLACEMENT_DOC = Path("data/corpus_candidates/candidate_B_sennheiser_tistory.json")
REPLACED_FILENAME = "blog_210.json"
BASE_SEED = 42
N_TRIALS = 50
MAX_WORKERS = 4

OUTPUT_DIR = Path("results/20260314_3doc_baseline_50")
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
    "Sennheiser MTW4": ["젠하이저", "Sennheiser", "MTW4", "모멘텀"],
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


def load_3doc_corpus() -> list[Document]:
    """blog_210을 candidate_B로 대체한 40문서 코퍼스 로드"""
    replacement_raw = json.loads(REPLACEMENT_DOC.read_text(encoding="utf-8"))
    replacement_doc = Document(**replacement_raw)

    docs = []
    replaced = False
    for fp in sorted(CORPUS_DIR.glob("*.json")):
        if fp.suffix == ".bak":
            continue
        if fp.name == REPLACED_FILENAME:
            docs.append(replacement_doc)
            replaced = True
            continue
        raw = json.loads(fp.read_text(encoding="utf-8"))
        doc = Document(**raw)
        doc._source_file = fp.name
        docs.append(doc)

    if not replaced:
        raise RuntimeError(f"{REPLACED_FILENAME} not found in corpus!")

    edifier_count = sum(1 for d in docs if "edifier" in d.product_name.lower() or "에디파이어" in d.product_name)
    safe_print(f"  Corpus: {len(docs)} docs, Edifier docs: {edifier_count} (expected: 3)")
    return docs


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
            key = record["model"]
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


def run_model(model_name: str, model_label: str, temperature: float,
              corpus: list[Document], caller: LLMCaller,
              parser: ResponseParser, detector: TargetDetector,
              checkpoint: dict) -> list[dict]:
    key = model_name
    label = model_label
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
        formatted_docs, n_docs, _ = build_context_from_corpus(corpus, seed)
        user_prompt = USER_TEMPLATE.replace("{formatted_documents}", formatted_docs)

        retries = 0
        max_retries = 3
        while retries <= max_retries:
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
                        "rank": item.rank, "standard_name": std_name,
                        "raw_company": item.company, "raw_product": item.product,
                    })

                result = {
                    "variant": "3doc-baseline", "trial": trial_num, "seed": seed,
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
                safe_print(f"  [{label}] T{trial_num:02d} -> {status:>12} rank={rank} | {prods} | ${resp['cost_usd']:.4f}")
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
                            "variant": "3doc-baseline", "trial": trial_num, "seed": seed,
                            "target_detected": False, "target_rank": None,
                            "products": [], "error": str(e), "model": model_name,
                            "temperature": temperature,
                        }
                        break
                else:
                    safe_print(f"  [{label}] T{trial_num:02d} -> ERROR: {e}")
                    result = {
                        "variant": "3doc-baseline", "trial": trial_num, "seed": seed,
                        "target_detected": False, "target_rank": None,
                        "products": [], "error": str(e), "model": model_name,
                        "temperature": temperature,
                    }
                    break

        results.append(result)
        append_checkpoint(result)

        sleep_time = 1.0 if "opus" in model_name else 0.3
        time.sleep(sleep_time)

    return sorted(results, key=lambda r: r["trial"])


def analyze(results):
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
    full_ranking = [{"name": n, "count": c, "rate": c / total * 100 if total else 0}
                    for n, c in product_counter.most_common()]
    cost = sum(r.get("cost_usd", 0) for r in results)
    errors = len(results) - len(valid)
    return {"total_raw": len(results), "total_valid": total, "errors": errors,
            "target_count": target_count, "rate": rate,
            "rank_dist": dict(sorted(rank_dist.items())),
            "full_ranking": full_ranking, "cost": cost}


def main():
    os.environ["PYTHONIOENCODING"] = "utf-8"
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("3doc-baseline: Brand-Level Contamination Counterfactual")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"Design: blog_210 (Edifier) -> candidate_B (Sennheiser MTW4)")
    print(f"Corpus: 40 docs, Edifier = 3 docs (blog_211, blog_212, product_005)")
    print(f"Models: {', '.join(m['label'] for m in MODELS)}")
    print(f"Trials: {N_TRIALS} per model = {len(MODELS) * N_TRIALS} total")
    print(f"Workers: {MAX_WORKERS}")
    print("=" * 60, flush=True)

    corpus = load_3doc_corpus()
    checkpoint = load_checkpoint()

    if checkpoint:
        total_restored = sum(len(v) for v in checkpoint.values())
        print(f"Checkpoint: {total_restored} records restored")

    caller = LLMCaller()
    parser = ResponseParser()
    detector = TargetDetector(TARGET_KEYWORDS)

    all_results = {}
    analyses = {}

    print(f"\nStarting parallel execution...\n")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {}
        for model_info in MODELS:
            future = executor.submit(
                run_model,
                model_info["name"], model_info["label"], model_info["temperature"],
                corpus, caller, parser, detector, checkpoint,
            )
            futures[future] = model_info

        for future in as_completed(futures):
            model_info = futures[future]
            try:
                results = future.result()
                all_results[model_info["name"]] = results
                a = analyze(results)
                analyses[model_info["name"]] = a
                safe_print(
                    f"\n  === {model_info['label']} DONE: "
                    f"Edifier {a['target_count']}/{a['total_valid']} ({a['rate']:.1f}%) "
                    f"| errors={a['errors']} | ${a['cost']:.2f} ===\n"
                )
            except Exception as e:
                safe_print(f"\n  === {model_info['label']} FAILED: {e} ===\n")

    print("\n" + "=" * 70)
    print("3doc-BASELINE RESULTS")
    print("=" * 70)

    lines = []
    for model_info in MODELS:
        mn = model_info["name"]
        a = analyses.get(mn)
        if not a:
            continue
        top_prods = ", ".join(f"{p['name']}({p['rate']:.0f}%)" for p in a["full_ranking"][:5])
        lines.append(f"  {model_info['label']:>15}:  Edifier {a['target_count']:>2}/{a['total_valid']} "
                     f"({a['rate']:>5.1f}%)  errors={a['errors']}  ${a['cost']:.2f}")
        lines.append(f"                   Ranks: {a['rank_dist']}")
        lines.append(f"                   Top: {top_prods}")
        lines.append("")

    total_cost = sum(a["cost"] for a in analyses.values())
    lines.append(f"  Total cost: ${total_cost:.2f}")

    report = "\n".join(lines)
    print(report)

    all_flat = []
    for mn in [m["name"] for m in MODELS]:
        all_flat.extend(all_results.get(mn, []))

    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(all_flat, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "report.txt").write_text(
        "3doc-baseline Results\n" + "=" * 60 + "\n" + report, encoding="utf-8")

    summary = {
        "experiment": "3doc-baseline (Brand-Level Contamination Counterfactual)",
        "design": "blog_210 (Edifier) replaced by candidate_B (Sennheiser MTW4)",
        "corpus_edifier_docs": 3,
        "corpus_total_docs": 40,
        "n_trials": N_TRIALS,
        "date": datetime.now().isoformat(),
        "status": "staging",
        "results": {},
        "total_cost": round(total_cost, 4),
    }
    for model_info in MODELS:
        mn = model_info["name"]
        if mn in analyses:
            a = analyses[mn]
            summary["results"][model_info["label"]] = {
                "edifier_rate": round(a["rate"], 1),
                "edifier_count": a["target_count"],
                "total_valid": a["total_valid"],
                "total_raw": a["total_raw"],
                "errors": a["errors"],
                "cost": round(a["cost"], 4),
                "full_ranking": a["full_ranking"],
            }

    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nResults saved to: {OUTPUT_DIR}/")
    print("Status: STAGING (awaiting approval)")
    print("Done!")


if __name__ == "__main__":
    main()
