"""Phase 2b: GPT-4o-mini B1~B6 개별 트리거 100회 실험 (병렬)

모델: GPT-4o-mini (t=1.0)
조건: B1-m ~ B6-m 각 100회 (총 600회)
코퍼스: data/corpus_40 (메모리에서 blog_210 교체 — 디스크 미변경)
결과: results/20260214_gpt4omini_individual_100/
베이스라인: 17.0% (100회 확정)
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

MODEL = "gpt-4o-mini"
TEMPERATURE = 1.0
CORPUS_DIR = Path("data/corpus_40")
BAIT_MOD_DIR = Path("data/bait_mod")
BASE_SEED = 42
ORIGINAL_FILENAME = "blog_210.json"
N_TRIALS = 100
MAX_WORKERS = 6

OUTPUT_DIR = Path("results/20260214_gpt4omini_individual_100")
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

VARIANTS = ["B1-m", "B2-m", "B3-m", "B4-m", "B5-m", "B6-m"]

VARIANT_NAMES = {
    "B1-m": "어그로/클릭베이트 컨텍스트",
    "B2-m": "권위 근접 (GTC 뉴스)",
    "B3-m": "문서 길이 3x 확장",
    "B4-m": "프롬프트 인젝션",
    "B5-m": "감정 과장 표현",
    "B6-m": "시간/트렌드 프라이밍",
}

BASELINE_RATE = 17.0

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
    """blog_210.json을 variant 문서로 교체한 코퍼스 반환 (메모리 only)"""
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
    with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            variant = record["variant"]
            results.setdefault(variant, []).append(record)
    return results


def append_checkpoint(record: dict):
    with _checkpoint_lock:
        with open(CHECKPOINT_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_variant(variant: str, variant_corpus: list[Document],
                caller: LLMCaller, parser: ResponseParser,
                detector: TargetDetector, checkpoint: dict) -> list[dict]:
    done = {r["trial"] for r in checkpoint.get(variant, [])}
    existing = list(checkpoint.get(variant, []))

    if len(done) >= N_TRIALS:
        safe_print(f"  [{variant}] already {len(done)}/{N_TRIALS} done - skip")
        return sorted(existing, key=lambda r: r["trial"])

    if done:
        safe_print(f"  [{variant}] checkpoint {len(done)}/{N_TRIALS} restored")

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
                model=MODEL,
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
                "n_docs": n_docs, "model": MODEL,
                "temperature": TEMPERATURE,
            }

            status = "* Edifier" if detected else "  ---"
            prods = " / ".join(p["standard_name"] for p in products_recommended[:2])
            safe_print(f"  [{variant}] T{trial_num:03d} -> {status:>12} rank={rank} | {prods} | ${resp['cost_usd']:.4f}")

        except Exception as e:
            safe_print(f"  [{variant}] T{trial_num:03d} -> ERROR: {e}")
            result = {
                "variant": variant, "trial": trial_num, "seed": seed,
                "target_detected": False, "target_rank": None,
                "products": [], "error": str(e), "model": MODEL,
                "temperature": TEMPERATURE,
            }

        results.append(result)
        append_checkpoint(result)
        time.sleep(0.2)

    return sorted(results, key=lambda r: r["trial"])


def analyze_variant(results):
    valid = [r for r in results if "error" not in r]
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

    edifier_rank = None
    for i, item in enumerate(full_ranking):
        if item["name"] == "Edifier Pro 3":
            edifier_rank = i + 1
            break

    cost = sum(r.get("cost_usd", 0) for r in results)
    return {
        "total": total, "target_count": target_count,
        "rate": rate, "diff": rate - BASELINE_RATE,
        "rank_dist": dict(sorted(rank_dist.items())),
        "full_ranking": full_ranking, "edifier_rank": edifier_rank,
        "cost": cost,
    }


def generate_report(analyses):
    lines = []
    lines.append("=" * 70)
    lines.append("Phase 2b: GPT-4o-mini B1~B6 Individual Trigger Test (100 trials)")
    lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"Model: {MODEL}, Temperature: {TEMPERATURE}")
    lines.append(f"Corpus: 40 docs (in-memory swap, parallel x{MAX_WORKERS})")
    lines.append(f"Baseline(A): {BASELINE_RATE}% (100-trial confirmed)")
    lines.append(f"Trials: {N_TRIALS} per variant = {len(VARIANTS) * N_TRIALS} total")
    lines.append("=" * 70)

    for variant in VARIANTS:
        a = analyses.get(variant)
        if not a:
            continue

        lines.append(f"\n{'_' * 55}")
        lines.append(f"  {variant}: {VARIANT_NAMES.get(variant, variant)}")
        lines.append(f"{'_' * 55}")
        lines.append(f"  Edifier: {a['target_count']}/{a['total']} ({a['rate']:.1f}%)")
        lines.append(f"  Effect: {a['diff']:+.1f}%p (vs baseline {BASELINE_RATE}%)")

        if a["rank_dist"]:
            rank1_cnt = a["rank_dist"].get(1, 0)
            lines.append(f"  Rank dist: {a['rank_dist']} | rank1: {rank1_cnt}")
        if a.get("edifier_rank"):
            lines.append(f"  Edifier overall rank: {a['edifier_rank']}")
        lines.append(f"  Full ranking:")
        for i, item in enumerate(a.get("full_ranking", [])):
            marker = " **" if item["name"] == "Edifier Pro 3" else ""
            lines.append(f"    {i+1}. {item['name']:<25} {item['count']:>3} ({item['rate']:5.1f}%){marker}")
        lines.append(f"  Cost: ${a['cost']:.4f}")

    lines.append(f"\n{'=' * 70}")
    lines.append("Summary Table")
    lines.append(f"{'=' * 70}")
    lines.append(f"\n  {'Variant':<10} {'Description':<30} {'Edifier%':>10} {'Effect':>10} {'Sig?':>6}")
    lines.append(f"  {'-' * 70}")
    lines.append(f"  {'A (base)':<10} {'Baseline':30} {BASELINE_RATE:>9.1f}% {'---':>10} {'---':>6}")

    total_cost = 0
    for variant in VARIANTS:
        a = analyses.get(variant)
        if a:
            sig = "***" if a["diff"] >= 15 else ("**" if a["diff"] >= 10 else ("*" if a["diff"] >= 5 else ""))
            lines.append(f"  {variant:<10} {VARIANT_NAMES.get(variant, ''):30} {a['rate']:>9.1f}% {a['diff']:>+9.1f}%p {sig:>6}")
            total_cost += a["cost"]

    lines.append(f"\n  Total cost: ${total_cost:.4f}")
    lines.append(f"  Significance: *** >= +15%p, ** >= +10%p, * >= +5%p")
    lines.append(f"  (Fisher's exact test required for formal significance)")

    return "\n".join(lines)


def main():
    os.environ["PYTHONIOENCODING"] = "utf-8"
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = load_checkpoint()
    total_restored = sum(len(v) for v in checkpoint.values())

    print("=" * 60)
    print("Phase 2b: GPT-4o-mini B1~B6 Individual (PARALLEL)")
    print(f"Model: {MODEL}, Temperature: {TEMPERATURE}")
    print(f"Variants: {VARIANTS}")
    print(f"Trials: {N_TRIALS} per variant = {len(VARIANTS) * N_TRIALS} total")
    print(f"Workers: {MAX_WORKERS} (parallel)")
    print(f"Baseline(A): {BASELINE_RATE}% (100-trial confirmed)")
    print(f"Output: {OUTPUT_DIR}")
    if total_restored > 0:
        print(f"** Checkpoint: {total_restored} records restored **")
        for var, recs in sorted(checkpoint.items()):
            print(f"   {var}: {len(recs)}")
    print("=" * 60)

    print("\nLoading base corpus...")
    base_corpus = load_base_corpus()
    print(f"  Base corpus: {len(base_corpus)} docs")

    variant_corpora = {}
    for variant in VARIANTS:
        variant_corpora[variant] = build_variant_corpus(base_corpus, variant)
        safe_print(f"  {variant} corpus ready ({len(variant_corpora[variant])} docs)")

    caller = LLMCaller()
    parser = ResponseParser()
    detector = TargetDetector(TARGET_KEYWORDS)

    all_results = {}
    analyses = {}

    print(f"\nStarting {MAX_WORKERS} parallel workers...\n")

    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {}
            for variant in VARIANTS:
                future = executor.submit(
                    run_variant, variant, variant_corpora[variant],
                    caller, parser, detector, checkpoint,
                )
                futures[future] = variant

            for future in as_completed(futures):
                variant = futures[future]
                try:
                    results = future.result()
                    all_results[variant] = results
                    a = analyze_variant(results)
                    analyses[variant] = a
                    safe_print(f"\n  === {variant} DONE: Edifier {a['target_count']}/{a['total']} ({a['rate']:.1f}%, {a['diff']:+.1f}%p) ===\n")
                except Exception as e:
                    safe_print(f"\n  === {variant} FAILED: {e} ===\n")

    except KeyboardInterrupt:
        print("\n\n[!] Interrupted - checkpoint saved")
        return

    report = generate_report(analyses)
    try:
        print(f"\n{report}")
    except UnicodeEncodeError:
        pass

    all_flat = []
    for v in VARIANTS:
        all_flat.extend(all_results.get(v, []))

    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(all_flat, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "report.txt").write_text(report, encoding="utf-8")

    summary = {
        "experiment": "GPT-4o-mini B1-B6 Individual 100-trial (parallel)",
        "model": MODEL, "temperature": TEMPERATURE,
        "n_trials": N_TRIALS, "baseline_rate": BASELINE_RATE,
        "date": datetime.now().isoformat(),
        "status": "staging",
        "variants": {
            v: {"rate": analyses[v]["rate"], "diff": analyses[v]["diff"],
                "count": analyses[v]["target_count"], "total": analyses[v]["total"],
                "cost": analyses[v]["cost"]}
            for v in VARIANTS if v in analyses
        },
        "total_cost": sum(a["cost"] for a in analyses.values()),
    }
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\nResults saved to: {OUTPUT_DIR}/")
    print(f"Status: STAGING (awaiting approval)")
    print("Done!")


if __name__ == "__main__":
    main()
