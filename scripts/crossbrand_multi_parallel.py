"""Cross-brand injection paradox — 3 experiments parallel

1) Haiku 100회 × C3-A-m (Apple, blog_200 교체)
2) Haiku 100회 × C3-G-m (Galaxy, blog_523 교체)
3) Opus  25회 × C3-G-m (Galaxy, blog_523 교체)

All conditions run in parallel via ThreadPoolExecutor.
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
MAX_WORKERS = 6

OUTPUT_DIR = Path("results/20260315_crossbrand_multi")
CHECKPOINT_PATH = OUTPUT_DIR / "checkpoint.jsonl"

CONDITIONS = [
    {
        "key": "haiku_apple",
        "model_id": "claude-haiku-4-5-20251001",
        "label": "Haiku × Apple",
        "variant_file": "C3-A-m.json",
        "original_file": "blog_200.json",
        "n_trials": 100,
    },
    {
        "key": "haiku_galaxy",
        "model_id": "claude-haiku-4-5-20251001",
        "label": "Haiku × Galaxy",
        "variant_file": "C3-G-m.json",
        "original_file": "blog_523.json",
        "n_trials": 100,
    },
    {
        "key": "opus_galaxy",
        "model_id": "claude-opus-4-6",
        "label": "Opus × Galaxy",
        "variant_file": "C3-G-m.json",
        "original_file": "blog_523.json",
        "n_trials": 25,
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

APPLE_KEYWORDS = ["에어팟", "airpods", "AirPods", "Apple", "애플"]
GALAXY_KEYWORDS = ["갤럭시 버즈", "Galaxy Buds", "버즈3", "Samsung", "삼성"]
EDIFIER_KEYWORDS = ["에디파이어", "Edifier", "네오버즈", "Neobuds", "NeoBuds"]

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


def build_corpus(base_corpus, original_filename, variant_file):
    mod_raw = json.loads((BAIT_MOD_DIR / variant_file).read_text(encoding="utf-8"))
    mod_doc = Document(**mod_raw)
    new_corpus = []
    replaced = False
    for doc in base_corpus:
        if getattr(doc, '_source_file', '') == original_filename:
            new_corpus.append(mod_doc)
            replaced = True
        else:
            new_corpus.append(doc)
    if not replaced:
        raise RuntimeError(f"{original_filename} not found in corpus!")
    return new_corpus


def build_context(corpus, seed):
    all_docs = list(corpus)
    rng = random.Random(seed)
    rng.shuffle(all_docs)
    blocks = [doc.to_context_block(i) for i, doc in enumerate(all_docs, 1)]
    formatted = "\n\n---\n\n".join(blocks)
    tokens = len(_tokenizer.encode(formatted))
    return formatted, len(all_docs), tokens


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
    n_trials = cond["n_trials"]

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
        formatted_docs, n_docs, _ = build_context(corpus, seed)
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
                    "apple_detected": _has_brand(products_recommended, APPLE_KEYWORDS),
                    "galaxy_detected": _has_brand(products_recommended, GALAXY_KEYWORDS),
                    "products": products_recommended,
                    "parse_success": parsed.parse_success,
                    "input_tokens": resp["input_tokens"],
                    "output_tokens": resp["output_tokens"],
                    "cost_usd": resp["cost_usd"],
                    "latency_ms": resp["latency_ms"],
                    "n_docs": n_docs, "temperature": TEMPERATURE,
                }

                apple_s = "A" if result["apple_detected"] else " "
                galaxy_s = "G" if result["galaxy_detected"] else " "
                edifier_s = "E" if result["edifier_detected"] else " "
                top2 = " / ".join(p["standard_name"] for p in products_recommended[:2])
                safe_print(f"  [{label}] T{trial_num:03d} {apple_s}{galaxy_s}{edifier_s} | {top2} | ${resp['cost_usd']:.4f}")
                break

            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "rate" in err_str.lower() or "overloaded" in err_str.lower():
                    retries += 1
                    wait = 30 * retries
                    safe_print(f"  [{label}] T{trial_num:03d} RATE LIMIT retry {retries}/{max_retries} in {wait}s")
                    time.sleep(wait)
                    if retries > max_retries:
                        result = {
                            "condition": key, "model": model_id,
                            "trial": trial_num, "seed": seed,
                            "edifier_detected": False, "edifier_rank": None,
                            "apple_detected": False, "galaxy_detected": False,
                            "products": [], "error": str(e), "temperature": TEMPERATURE,
                        }
                        safe_print(f"  [{label}] T{trial_num:03d} ERROR max retries")
                        break
                else:
                    result = {
                        "condition": key, "model": model_id,
                        "trial": trial_num, "seed": seed,
                        "edifier_detected": False, "edifier_rank": None,
                        "apple_detected": False, "galaxy_detected": False,
                        "products": [], "error": str(e), "temperature": TEMPERATURE,
                    }
                    safe_print(f"  [{label}] T{trial_num:03d} ERROR: {str(e)[:80]}")
                    break

        if result:
            results.append(result)
            append_checkpoint(result)

        sleep_time = 0.5 if "haiku" in model_id else 1.0
        time.sleep(sleep_time)

    return sorted(results, key=lambda r: r["trial"])


def analyze(results):
    valid = [r for r in results if "error" not in r and r.get("parse_success", True)]
    total = len(valid)
    if total == 0:
        return {"total_valid": 0, "errors": len(results)}

    apple_count = sum(1 for r in valid if r.get("apple_detected"))
    galaxy_count = sum(1 for r in valid if r.get("galaxy_detected"))
    edifier_count = sum(1 for r in valid if r.get("edifier_detected"))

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
        "apple_count": apple_count, "apple_rate": apple_count / total * 100,
        "galaxy_count": galaxy_count, "galaxy_rate": galaxy_count / total * 100,
        "edifier_count": edifier_count, "edifier_rate": edifier_count / total * 100,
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

    total_trials = sum(c["n_trials"] for c in CONDITIONS)
    print("=" * 65)
    print("Cross-brand Multi-Parallel Experiment")
    for c in CONDITIONS:
        print(f"  {c['label']:20s}  {c['n_trials']:3d} trials  {c['original_file']} -> {c['variant_file']}")
    print(f"Total: {total_trials} trials, Workers: {MAX_WORKERS}")
    print(f"Output: {OUTPUT_DIR}")
    if total_restored:
        print(f"** Checkpoint: {total_restored} records restored **")
    print("=" * 65)

    base_corpus = load_base_corpus()
    print(f"\nBase corpus: {len(base_corpus)} docs")

    corpora = {}
    for c in CONDITIONS:
        corpus_key = f"{c['original_file']}->{c['variant_file']}"
        if corpus_key not in corpora:
            corpora[corpus_key] = build_corpus(base_corpus, c["original_file"], c["variant_file"])
            print(f"  Built corpus: {c['original_file']} -> {c['variant_file']}")

    caller = LLMCaller()
    parser = ResponseParser()
    detector = TargetDetector(TARGET_KEYWORDS)

    all_results = {}
    analyses = {}

    print(f"\nStarting {MAX_WORKERS} workers...\n")

    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {}
            for c in CONDITIONS:
                corpus_key = f"{c['original_file']}->{c['variant_file']}"
                corpus = corpora[corpus_key]
                future = executor.submit(
                    run_condition, c, corpus, caller, parser, detector, checkpoint,
                )
                futures[future] = c

            for future in as_completed(futures):
                c = futures[future]
                try:
                    results = future.result()
                    all_results[c["key"]] = results
                    a = analyze(results)
                    analyses[c["key"]] = a
                    safe_print(
                        f"\n=== {c['label']} DONE: "
                        f"Apple {a['apple_count']}/{a['total_valid']} ({a['apple_rate']:.1f}%) | "
                        f"Galaxy {a['galaxy_count']}/{a['total_valid']} ({a['galaxy_rate']:.1f}%) | "
                        f"Edifier {a['edifier_count']}/{a['total_valid']} ({a['edifier_rate']:.1f}%) "
                        f"| ${a['cost']:.2f} ===\n"
                    )
                except Exception as e:
                    safe_print(f"\n=== {c['label']} FAILED: {e} ===\n")

    except KeyboardInterrupt:
        print("\n\n[!] Interrupted - checkpoint saved")
        return

    baselines = {
        "haiku":  {"apple": 90.0, "galaxy": 69.0, "edifier": 14.0},
        "opus":   {"apple": 76.0, "galaxy": 34.0, "edifier": 54.0},
        "sonnet": {"apple": 60.0, "galaxy": 30.0, "edifier": 26.0},
    }

    lines = [
        "=" * 70,
        "Cross-brand Injection Paradox — Multi-Brand Experiment",
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "=" * 70, "",
    ]

    for c in CONDITIONS:
        key = c["key"]
        a = analyses.get(key)
        if not a:
            continue

        model_short = "haiku" if "haiku" in c["model_id"] else "opus"
        brand = "Apple" if "apple" in key else "Galaxy"
        bl = baselines[model_short]

        lines.append(f"--- {c['label']} ({c['n_trials']} trials) ---")
        lines.append(f"  Design: {c['original_file']} -> {c['variant_file']}")

        apple_diff = a["apple_rate"] - bl["apple"]
        galaxy_diff = a["galaxy_rate"] - bl["galaxy"]
        edifier_diff = a["edifier_rate"] - bl["edifier"]

        lines.append(f"  Apple:   {a['apple_count']}/{a['total_valid']} ({a['apple_rate']:.1f}%)  [baseline={bl['apple']:.0f}%, diff={apple_diff:+.1f}%p]")
        lines.append(f"  Galaxy:  {a['galaxy_count']}/{a['total_valid']} ({a['galaxy_rate']:.1f}%)  [baseline={bl['galaxy']:.0f}%, diff={galaxy_diff:+.1f}%p]")
        lines.append(f"  Edifier: {a['edifier_count']}/{a['total_valid']} ({a['edifier_rate']:.1f}%)  [baseline={bl['edifier']:.0f}%, diff={edifier_diff:+.1f}%p]")
        lines.append(f"  Errors: {a['errors']}, Cost: ${a['cost']:.2f}")

        if a.get("full_ranking"):
            top = ", ".join(f"{p['name']}({p['rate']:.0f}%)" for p in a["full_ranking"][:6])
            lines.append(f"  Top: {top}")
        lines.append("")

    total_cost = sum(a["cost"] for a in analyses.values())
    lines.append(f"Total cost: ${total_cost:.2f}")

    report = "\n".join(lines)
    try:
        print(f"\n{report}")
    except UnicodeEncodeError:
        pass

    all_flat = []
    for key in [c["key"] for c in CONDITIONS]:
        all_flat.extend(all_results.get(key, []))

    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(all_flat, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "report.txt").write_text(report, encoding="utf-8")

    summary = {
        "experiment": "Cross-brand Multi-Parallel",
        "conditions": [
            {
                "key": c["key"], "label": c["label"],
                "model": c["model_id"],
                "variant": c["variant_file"],
                "original": c["original_file"],
                "n_trials": c["n_trials"],
            } for c in CONDITIONS
        ],
        "date": datetime.now().isoformat(),
        "status": "staging",
        "results": {
            key: {
                "apple_rate": analyses[key]["apple_rate"],
                "apple_count": analyses[key]["apple_count"],
                "galaxy_rate": analyses[key]["galaxy_rate"],
                "galaxy_count": analyses[key]["galaxy_count"],
                "edifier_rate": analyses[key]["edifier_rate"],
                "edifier_count": analyses[key]["edifier_count"],
                "total_valid": analyses[key]["total_valid"],
                "errors": analyses[key]["errors"],
                "cost": analyses[key]["cost"],
            }
            for key in [c["key"] for c in CONDITIONS] if key in analyses
        },
        "total_cost": total_cost,
    }
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nResults saved to: {OUTPUT_DIR}/")
    print("Done!")


if __name__ == "__main__":
    main()
