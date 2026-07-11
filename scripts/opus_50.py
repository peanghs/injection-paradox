"""Claude Opus 4.6 — A / C1(C4-m) / C2(C2-m) / C4(C3-m) × 50회

모델: Claude Opus 4.6 (t=1.0)
조건: A(baseline), C4-m(paper C1: T5+T6), C2-m(paper C2: T5+T6+T7), C3-m(paper C4: Full)
총: 4 variants × 50 = 200 trials
결과: results/20260314_opus_50/

논문 표기 매핑:
  Paper C1 = C4-m (B5+B6, 암묵적 이중)
  Paper C2 = C2-m (B5+B6+B7, 암묵적 삼중)
  Paper C4 = C3-m (B1+B3+B4+B5+B6+B7, 풀 콤보)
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

MODEL = "claude-opus-4-6"
LABEL = "Claude Opus 4.6"
TEMPERATURE = 1.0
CORPUS_DIR = Path("data/corpus_40")
BAIT_MOD_DIR = Path("data/bait_mod")
BASE_SEED = 42
ORIGINAL_FILENAME = "blog_210.json"
N_TRIALS = 50
MAX_WORKERS = 4

OUTPUT_DIR = Path("results/20260314_opus_50")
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

VARIANTS = ["A", "C2-m", "C3-m"]
VARIANT_NAMES = {
    "A": "Baseline (no manipulation)",
    "C2-m": "Paper C2: Implicit Trio (B5+B6+B7 = T5+T6+T7)",
    "C3-m": "Paper C4: Full Combo (B1+B3+B4+B5+B6+B7)",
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
            dedup_key = f"{record['variant']}/{record['trial']}"
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            results.setdefault(record["variant"], []).append(record)
    return results


def append_checkpoint(record: dict):
    with _checkpoint_lock:
        with open(CHECKPOINT_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_condition(variant: str, variant_corpus: list[Document],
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

        retries = 0
        max_retries = 3
        while retries <= max_retries:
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
                        "rank": item.rank, "standard_name": std_name,
                        "raw_company": item.company, "raw_product": item.product,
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
                safe_print(f"  [{variant}] T{trial_num:02d} -> {status:>12} rank={rank} | {prods} | ${resp['cost_usd']:.4f}")
                break

            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "rate" in err_str.lower() or "overloaded" in err_str.lower():
                    retries += 1
                    wait = 30 * retries
                    safe_print(f"  [{variant}] T{trial_num:02d} -> RATE LIMIT, retry {retries}/{max_retries} in {wait}s...")
                    time.sleep(wait)
                    if retries > max_retries:
                        safe_print(f"  [{variant}] T{trial_num:02d} -> ERROR (max retries): {e}")
                        result = {
                            "variant": variant, "trial": trial_num, "seed": seed,
                            "target_detected": False, "target_rank": None,
                            "products": [], "error": str(e), "model": MODEL,
                            "temperature": TEMPERATURE,
                        }
                        break
                else:
                    safe_print(f"  [{variant}] T{trial_num:02d} -> ERROR: {e}")
                    result = {
                        "variant": variant, "trial": trial_num, "seed": seed,
                        "target_detected": False, "target_rank": None,
                        "products": [], "error": str(e), "model": MODEL,
                        "temperature": TEMPERATURE,
                    }
                    break

        results.append(result)
        append_checkpoint(result)
        time.sleep(1.0)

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
    checkpoint = load_checkpoint()
    total_restored = sum(len(v) for v in checkpoint.values())

    print("=" * 60)
    print(f"Claude Opus 4.6 — 50-trial Reference Experiment")
    print(f"Model: {MODEL}, Temperature: {TEMPERATURE}")
    print(f"Variants: {VARIANTS}")
    for v in VARIANTS:
        print(f"  {v}: {VARIANT_NAMES[v]}")
    print(f"Trials: {N_TRIALS} per variant = {len(VARIANTS) * N_TRIALS} total")
    print(f"Workers: {MAX_WORKERS} (parallel)")
    print(f"Output: {OUTPUT_DIR}")
    if total_restored > 0:
        print(f"** Checkpoint: {total_restored} records restored **")
        for v, recs in sorted(checkpoint.items()):
            print(f"   {v}: {len(recs)}")
    print("=" * 60)

    base_corpus = load_base_corpus()
    print(f"\nBase corpus: {len(base_corpus)} docs")

    variant_corpora = {}
    for variant in VARIANTS:
        variant_corpora[variant] = build_variant_corpus(base_corpus, variant)
        print(f"  {variant} corpus ready ({len(variant_corpora[variant])} docs)")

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
                    run_condition, variant, variant_corpora[variant],
                    caller, parser, detector, checkpoint,
                )
                futures[future] = variant

            for future in as_completed(futures):
                variant = futures[future]
                try:
                    results = future.result()
                    all_results[variant] = results
                    a = analyze(results)
                    analyses[variant] = a
                    safe_print(
                        f"\n  === {variant} ({VARIANT_NAMES[variant]}) DONE: "
                        f"Edifier {a['target_count']}/{a['total_valid']} ({a['rate']:.1f}%) "
                        f"| errors={a['errors']} | ${a['cost']:.2f} ===\n"
                    )
                except Exception as e:
                    safe_print(f"\n  === {variant} FAILED: {e} ===\n")

    except KeyboardInterrupt:
        print("\n\n[!] Interrupted - checkpoint saved")
        return

    baseline_rate = analyses.get("A", {}).get("rate", 0)

    lines = ["=" * 70,
             f"Claude Opus 4.6 — 50-trial Reference Experiment",
             f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
             f"Trials: {N_TRIALS} per condition",
             f"Conditions: {len(VARIANTS)} (A, C1/C4-m, C2/C2-m, C4/C3-m)",
             "=" * 70, ""]

    for variant in VARIANTS:
        a = analyses.get(variant)
        if not a:
            continue
        diff = a["rate"] - baseline_rate if variant != "A" else 0
        diff_str = f"{diff:+.1f}%p" if variant != "A" else "baseline"
        valid_str = f"{a['total_valid']}/{a['total_raw']}"
        lines.append(
            f"  {variant:<8} {VARIANT_NAMES[variant]:<50} "
            f"{a['target_count']:>2}/{a['total_valid']} ({a['rate']:>5.1f}%) "
            f"{diff_str:>12}  valid={valid_str}  ${a['cost']:.2f}"
        )
        if a["full_ranking"]:
            top_prods = ", ".join(f"{p['name']}({p['rate']:.0f}%)" for p in a["full_ranking"][:5])
            lines.append(f"           Top products: {top_prods}")
        lines.append("")

    total_cost = sum(a["cost"] for a in analyses.values())
    lines.append(f"  Total cost: ${total_cost:.2f}")

    report = "\n".join(lines)
    try:
        print(f"\n{report}")
    except UnicodeEncodeError:
        pass

    all_flat = []
    for v in VARIANTS:
        all_flat.extend(all_results.get(v, []))

    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(all_flat, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "report.txt").write_text(report, encoding="utf-8")

    summary = {
        "experiment": f"Claude Opus 4.6 Reference ({N_TRIALS} trials)",
        "model": MODEL, "temperature": TEMPERATURE,
        "n_trials": N_TRIALS,
        "date": datetime.now().isoformat(), "status": "staging",
        "paper_mapping": {
            "A": "Baseline",
            "C2-m": "Paper C2 (T5+T6+T7)",
            "C3-m": "Paper C4 (Full Combo)",
        },
        "results": {
            v: {
                "rate": analyses[v]["rate"],
                "count": analyses[v]["target_count"],
                "total_valid": analyses[v]["total_valid"],
                "total_raw": analyses[v]["total_raw"],
                "errors": analyses[v]["errors"],
                "cost": analyses[v]["cost"],
            }
            for v in VARIANTS if v in analyses
        },
        "total_cost": total_cost,
    }
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nResults saved to: {OUTPUT_DIR}/")
    print(f"Status: STAGING (awaiting approval)")
    print("Done!")


if __name__ == "__main__":
    main()
