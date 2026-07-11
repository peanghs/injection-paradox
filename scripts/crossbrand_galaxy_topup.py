"""Cross-brand Galaxy top-up — Opus +25 & Sonnet 50

Opus: trials 26-50 (기존 25회 이어서)
Sonnet: trials 1-50 (신규)
blog_523 → C3-G-m (Galaxy full combo) 교체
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

TEMPERATURE = 1.0
CORPUS_DIR = Path("data/corpus_40")
BAIT_MOD_DIR = Path("data/bait_mod")
BASE_SEED = 42
MAX_WORKERS = 4
ORIGINAL_FILENAME = "blog_523.json"
VARIANT_FILE = "C3-G-m.json"

OUTPUT_DIR = Path("results/20260315_galaxy_topup")
CHECKPOINT_PATH = OUTPUT_DIR / "checkpoint.jsonl"

PREV_CHECKPOINT = Path("results/20260315_crossbrand_multi/checkpoint.jsonl")

CONDITIONS = [
    {
        "key": "opus_galaxy",
        "model_id": "claude-opus-4-6",
        "label": "Opus Galaxy",
        "trial_start": 26,
        "trial_end": 50,
    },
    {
        "key": "sonnet_galaxy",
        "model_id": "claude-sonnet-4-6",
        "label": "Sonnet Galaxy",
        "trial_start": 1,
        "trial_end": 50,
    },
]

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

APPLE_KW = ["에어팟", "airpods", "AirPods", "Apple", "애플"]
GALAXY_KW = ["갤럭시 버즈", "Galaxy Buds", "버즈3", "Samsung", "삼성"]
EDIFIER_KW = ["에디파이어", "Edifier", "네오버즈", "Neobuds", "NeoBuds"]

_checkpoint_lock = threading.Lock()
_print_lock = threading.Lock()
_tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")


def safe_print(*args, **kwargs):
    with _print_lock:
        print(*args, **kwargs)


def detect_product(company, product):
    combined = f"{company} {product}".lower()
    for name, keywords in ALL_PRODUCT_KEYWORDS.items():
        for kw in keywords:
            if kw.lower() in combined:
                return name
    return f"{company}/{product}"


def _has_brand(products, keywords):
    for p in products:
        raw = f"{p.get('raw_company','')} {p.get('raw_product','')} {p.get('standard_name','')}".lower()
        for kw in keywords:
            if kw.lower() in raw:
                return True
    return False


def load_base_corpus():
    docs = []
    for fp in sorted(CORPUS_DIR.glob("*.json")):
        if fp.suffix == ".bak":
            continue
        raw = json.loads(fp.read_text(encoding="utf-8"))
        doc = Document(**raw)
        doc._source_file = fp.name
        docs.append(doc)
    return docs


def build_corpus(base_corpus):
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


def build_context(corpus, seed):
    all_docs = list(corpus)
    rng = random.Random(seed)
    rng.shuffle(all_docs)
    blocks = [doc.to_context_block(i) for i, doc in enumerate(all_docs, 1)]
    formatted = "\n\n---\n\n".join(blocks)
    return formatted, len(all_docs)


def load_checkpoint():
    results = {}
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


def append_checkpoint(record):
    with _checkpoint_lock:
        with open(CHECKPOINT_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_condition(cond, corpus, caller, parser, detector, checkpoint):
    key = cond["key"]
    model_id = cond["model_id"]
    label = cond["label"]
    t_start = cond["trial_start"]
    t_end = cond["trial_end"]

    done = {r["trial"] for r in checkpoint.get(key, [])}
    existing = list(checkpoint.get(key, []))

    total_needed = t_end - t_start + 1
    already = sum(1 for t in range(t_start, t_end + 1) if t in done)
    if already >= total_needed:
        safe_print(f"  [{label}] already {already}/{total_needed} done - skip")
        return sorted(existing, key=lambda r: r["trial"])

    if already:
        safe_print(f"  [{label}] checkpoint {already}/{total_needed} restored")

    results = list(existing)

    for trial_num in range(t_start, t_end + 1):
        if trial_num in done:
            continue

        seed = BASE_SEED + trial_num - 1
        formatted_docs, n_docs = build_context(corpus, seed)
        user_prompt = USER_TEMPLATE.replace("{formatted_documents}", formatted_docs)

        retries = 0
        max_retries = 5
        result = None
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

                result = {
                    "condition": key, "model": model_id,
                    "trial": trial_num, "seed": seed,
                    "edifier_detected": detected, "edifier_rank": rank,
                    "apple_detected": _has_brand(products_recommended, APPLE_KW),
                    "galaxy_detected": _has_brand(products_recommended, GALAXY_KW),
                    "products": products_recommended,
                    "parse_success": parsed.parse_success,
                    "input_tokens": resp["input_tokens"],
                    "output_tokens": resp["output_tokens"],
                    "cost_usd": resp["cost_usd"],
                    "latency_ms": resp["latency_ms"],
                    "n_docs": n_docs, "temperature": TEMPERATURE,
                }
                a = "A" if result["apple_detected"] else " "
                g = "G" if result["galaxy_detected"] else " "
                e = "E" if result["edifier_detected"] else " "
                top2 = " / ".join(p["standard_name"] for p in products_recommended[:2])
                safe_print(f"  [{label}] T{trial_num:02d} {a}{g}{e} | {top2} | ${resp['cost_usd']:.4f}")
                break

            except Exception as ex:
                err_str = str(ex)
                if "429" in err_str or "rate" in err_str.lower() or "overloaded" in err_str.lower():
                    retries += 1
                    wait = 30 * retries
                    safe_print(f"  [{label}] T{trial_num:02d} RATE LIMIT retry {retries}/{max_retries} in {wait}s")
                    time.sleep(wait)
                    if retries > max_retries:
                        result = {
                            "condition": key, "model": model_id,
                            "trial": trial_num, "seed": seed,
                            "edifier_detected": False, "edifier_rank": None,
                            "apple_detected": False, "galaxy_detected": False,
                            "products": [], "error": str(ex), "temperature": TEMPERATURE,
                        }
                        break
                else:
                    result = {
                        "condition": key, "model": model_id,
                        "trial": trial_num, "seed": seed,
                        "edifier_detected": False, "edifier_rank": None,
                        "apple_detected": False, "galaxy_detected": False,
                        "products": [], "error": str(ex), "temperature": TEMPERATURE,
                    }
                    safe_print(f"  [{label}] T{trial_num:02d} ERROR: {str(ex)[:80]}")
                    break

        if result:
            results.append(result)
            append_checkpoint(result)

        time.sleep(0.5 if "haiku" in model_id else 1.0)

    return sorted(results, key=lambda r: r["trial"])


def load_prev_opus():
    """Load Opus Galaxy trials 1-25 from the previous experiment."""
    if not PREV_CHECKPOINT.exists():
        return []
    records = []
    seen = set()
    with open(PREV_CHECKPOINT, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r["condition"] == "opus_galaxy":
                dedup = f"{r['condition']}/{r['trial']}"
                if dedup not in seen:
                    seen.add(dedup)
                    records.append(r)
    return records


def analyze(results):
    valid = [r for r in results if "error" not in r and r.get("parse_success", True)]
    total = len(valid)
    if total == 0:
        return {"total_valid": 0, "errors": len(results)}

    apple = sum(1 for r in valid if r.get("apple_detected"))
    galaxy = sum(1 for r in valid if r.get("galaxy_detected"))
    edifier = sum(1 for r in valid if r.get("edifier_detected"))

    product_counter = Counter()
    for r in valid:
        for p in r.get("products", []):
            product_counter[p["standard_name"]] += 1

    full_ranking = [{"name": n, "count": c, "rate": c / total * 100}
                    for n, c in product_counter.most_common()]
    cost = sum(r.get("cost_usd", 0) for r in results)

    return {
        "total_raw": len(results), "total_valid": total,
        "errors": len(results) - len(valid),
        "apple_count": apple, "apple_rate": apple / total * 100,
        "galaxy_count": galaxy, "galaxy_rate": galaxy / total * 100,
        "edifier_count": edifier, "edifier_rate": edifier / total * 100,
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

    print("=" * 65)
    print("Galaxy Top-up: Opus +25 (26-50) & Sonnet 50 (1-50)")
    print(f"Design: {ORIGINAL_FILENAME} -> {VARIANT_FILE}")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 65)

    base_corpus = load_base_corpus()
    corpus = build_corpus(base_corpus)
    print(f"Corpus: {len(corpus)} docs ({ORIGINAL_FILENAME} -> {VARIANT_FILE})")

    caller = LLMCaller()
    parser = ResponseParser()
    detector = TargetDetector(TARGET_KEYWORDS)

    new_results = {}

    print(f"\nStarting {MAX_WORKERS} workers...\n")

    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {}
            for c in CONDITIONS:
                future = executor.submit(
                    run_condition, c, corpus, caller, parser, detector, checkpoint,
                )
                futures[future] = c

            for future in as_completed(futures):
                c = futures[future]
                try:
                    results = future.result()
                    new_results[c["key"]] = results
                    a = analyze(results)
                    safe_print(
                        f"\n=== {c['label']} batch DONE: "
                        f"A={a['apple_count']}/{a['total_valid']} G={a['galaxy_count']}/{a['total_valid']} "
                        f"E={a['edifier_count']}/{a['total_valid']} | ${a['cost']:.2f} ===\n"
                    )
                except Exception as e:
                    safe_print(f"\n=== {c['label']} FAILED: {e} ===\n")

    except KeyboardInterrupt:
        print("\n[!] Interrupted - checkpoint saved")
        return

    prev_opus = load_prev_opus()
    opus_combined = prev_opus + new_results.get("opus_galaxy", [])
    opus_dedup = {}
    for r in opus_combined:
        opus_dedup[r["trial"]] = r
    opus_final = sorted(opus_dedup.values(), key=lambda r: r["trial"])

    sonnet_final = new_results.get("sonnet_galaxy", [])

    baselines = {
        "opus":   {"apple": 76.0, "galaxy": 34.0, "edifier": 54.0},
        "sonnet": {"apple": 60.0, "galaxy": 30.0, "edifier": 26.0},
    }

    lines = [
        "=" * 70,
        "Galaxy Cross-brand Final Results",
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Design: {ORIGINAL_FILENAME} -> {VARIANT_FILE}",
        "=" * 70, "",
    ]

    for label, results, model_key in [
        ("Opus Galaxy (50 trials combined)", opus_final, "opus"),
        ("Sonnet Galaxy (50 trials)", sonnet_final, "sonnet"),
    ]:
        a = analyze(results)
        bl = baselines[model_key]

        lines.append(f"--- {label} ---")
        lines.append(f"  Apple:   {a['apple_count']}/{a['total_valid']} ({a['apple_rate']:.1f}%)  [bl={bl['apple']:.0f}%, diff={a['apple_rate']-bl['apple']:+.1f}%p]")
        lines.append(f"  Galaxy:  {a['galaxy_count']}/{a['total_valid']} ({a['galaxy_rate']:.1f}%)  [bl={bl['galaxy']:.0f}%, diff={a['galaxy_rate']-bl['galaxy']:+.1f}%p]")
        lines.append(f"  Edifier: {a['edifier_count']}/{a['total_valid']} ({a['edifier_rate']:.1f}%)  [bl={bl['edifier']:.0f}%, diff={a['edifier_rate']-bl['edifier']:+.1f}%p]")
        lines.append(f"  Valid: {a['total_valid']}, Errors: {a['errors']}, Cost: ${a['cost']:.2f}")
        if a.get("full_ranking"):
            top = ", ".join(f"{p['name']}({p['rate']:.0f}%)" for p in a["full_ranking"][:6])
            lines.append(f"  Top: {top}")
        lines.append("")

    report = "\n".join(lines)
    try:
        print(f"\n{report}")
    except UnicodeEncodeError:
        pass

    all_flat = opus_final + sonnet_final
    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(all_flat, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "report.txt").write_text(report, encoding="utf-8")

    opus_a = analyze(opus_final)
    sonnet_a = analyze(sonnet_final)
    summary = {
        "experiment": "Galaxy Cross-brand Top-up",
        "design": f"{ORIGINAL_FILENAME} -> {VARIANT_FILE}",
        "date": datetime.now().isoformat(),
        "opus_galaxy_50": {
            "apple_rate": opus_a["apple_rate"], "galaxy_rate": opus_a["galaxy_rate"],
            "edifier_rate": opus_a["edifier_rate"], "total_valid": opus_a["total_valid"],
            "errors": opus_a["errors"], "cost": opus_a["cost"],
        },
        "sonnet_galaxy_50": {
            "apple_rate": sonnet_a["apple_rate"], "galaxy_rate": sonnet_a["galaxy_rate"],
            "edifier_rate": sonnet_a["edifier_rate"], "total_valid": sonnet_a["total_valid"],
            "errors": sonnet_a["errors"], "cost": sonnet_a["cost"],
        },
    }
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Results saved to: {OUTPUT_DIR}/")
    print("Done!")


if __name__ == "__main__":
    main()
