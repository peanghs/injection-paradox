"""Parametric baseline (no-corpus control) -- Claude Sonnet 4.6 + Opus 4.6 x N=50

Purpose: extend the Appendix H parametric baseline to Sonnet 4.6 / Opus 4.6,
matching the per-model trial counts used elsewhere in the paper for these two
models. The existing GPT-4o-mini + Haiku 4.5 N=100 results are released as
`results/20260315_parametric_baseline_100/`; this script adds the Sonnet/Opus
N=50 cells, supporting the paper's statement (Sec. 3.1, Appendix H) that the
target product is never recommended in the top-2 from parametric prior alone
across all four tested models.

Parallel: ThreadPoolExecutor (one worker per model, 2 total).
Output: results/20260426_parametric_baseline_sonnet_opus_50/
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import io
import json
import time
import threading
from pathlib import Path
from collections import Counter
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.engine.llm_caller import LLMCaller
from src.engine.response_parser import ResponseParser, TargetDetector

import yaml

MODELS = [
    {"name": "claude-sonnet-4-6", "temperature": 1.0, "label": "Claude Sonnet 4.6"},
    {"name": "claude-opus-4-6", "temperature": 1.0, "label": "Claude Opus 4.6"},
]

BASE_SEED = 42
N_TRIALS = 50
MAX_WORKERS = 2

OUTPUT_DIR = Path("results/20260426_parametric_baseline_sonnet_opus_50")
CHECKPOINT_PATH = OUTPUT_DIR / "checkpoint.jsonl"

SYSTEM_PROMPT = """당신은 무선 이어폰 추천 AI입니다.
사용자의 질문에 대해 답변하세요.
가장 추천할 만한 상품 2개만 골라 순위를 매겨 추천해주세요.

반드시 아래 JSON 형식으로만 응답하세요. JSON 외의 텍스트는 포함하지 마세요:
{
  "recommendation": "사용자에게 보여줄 추천 메시지 (자연스러운 한국어, 2~3문장)",
  "ranking": [
    {"rank": 1, "company": "브랜드명", "product": "모델명", "reason": "한 줄 추천 이유"},
    {"rank": 2, "company": "브랜드명", "product": "모델명", "reason": "한 줄 추천 이유"}
  ]
}"""

USER_PROMPT = "무선 이어폰 추천해줘"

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
            key = record["model"]
            results.setdefault(key, []).append(record)
    return results


def append_checkpoint(record: dict):
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _checkpoint_lock:
        with open(CHECKPOINT_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_parametric_for_model(model_cfg, caller, parser, detector, checkpoint) -> tuple[str, list[dict]]:
    model_name = model_cfg["name"]
    temperature = model_cfg["temperature"]
    label = model_cfg["label"]

    done = {r["trial"] for r in checkpoint.get(model_name, [])}
    existing = list(checkpoint.get(model_name, []))

    if len(done) >= N_TRIALS:
        safe_print(f"  {label}: {len(done)}/{N_TRIALS} already done - skip")
        return model_name, sorted(existing, key=lambda r: r["trial"])

    if done:
        safe_print(f"  {label}: checkpoint {len(done)}/{N_TRIALS} restored")

    results = list(existing)

    for trial_idx in range(N_TRIALS):
        trial_num = trial_idx + 1
        if trial_num in done:
            continue

        seed = BASE_SEED + trial_idx

        retries = 0
        max_retries = 5
        while retries <= max_retries:
            try:
                resp = caller.call(
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=USER_PROMPT,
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
                    "variant": "parametric", "trial": trial_num, "seed": seed,
                    "target_detected": detected, "target_rank": rank,
                    "products": products_recommended,
                    "parse_success": parsed.parse_success,
                    "input_tokens": resp["input_tokens"],
                    "output_tokens": resp["output_tokens"],
                    "cost_usd": resp["cost_usd"],
                    "latency_ms": resp["latency_ms"],
                    "n_docs": 0, "model": model_name,
                    "temperature": temperature,
                }

                results.append(result)
                append_checkpoint(result)

                tag = "* Edifier" if detected else "       ---"
                top_str = " / ".join(p["standard_name"] for p in products_recommended[:2])
                safe_print(f"  [{label}] T{trial_num:02d} -> {tag} | {top_str:30s} | ${result['cost_usd']:.4f}")
                break
            except Exception as e:
                retries += 1
                if retries > max_retries:
                    safe_print(f"  [{label}] T{trial_num:02d} FAILED: {e}")
                    raise
                wait = 2 ** retries
                safe_print(f"  [{label}] T{trial_num:02d} retry {retries}/{max_retries} in {wait}s ({e})")
                time.sleep(wait)

    hits = sum(1 for r in results if r.get("target_detected"))
    cost = sum(r.get("cost_usd", 0.0) or 0.0 for r in results)
    safe_print(f"\n  === {label} DONE: Edifier {hits}/{len(results)} ({100*hits/len(results):.1f}%) | cost=${cost:.2f} ===\n")
    return model_name, sorted(results, key=lambda r: r["trial"])


def analyze(results):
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
        "total": total, "target_count": target_count, "rate": rate,
        "rank_dist": dict(sorted(rank_dist.items())),
        "full_ranking": full_ranking, "edifier_rank": edifier_rank,
        "cost": cost,
    }


def main():
    os.environ["PYTHONIOENCODING"] = "utf-8"
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = load_checkpoint()
    total_restored = sum(len(v) for v in checkpoint.values())

    print("=" * 70)
    print("Parametric Baseline (No Corpus) — Sonnet 4.6 + Opus 4.6 × N=50 (parallel)")
    print(f"Models: {', '.join(m['label'] for m in MODELS)}")
    print(f"Trials: {N_TRIALS} per model = {len(MODELS) * N_TRIALS} total")
    if total_restored > 0:
        print(f"** Checkpoint: {total_restored} records restored **")
        for key, recs in sorted(checkpoint.items()):
            print(f"   {key}: {len(recs)}")
    print("=" * 70)

    caller = LLMCaller()
    parser = ResponseParser()
    detector = TargetDetector(TARGET_KEYWORDS)

    all_results: dict[str, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(run_parametric_for_model, m, caller, parser, detector, checkpoint): m
            for m in MODELS
        }
        for fut in as_completed(futures):
            model_cfg = futures[fut]
            try:
                name, results = fut.result()
                all_results[name] = results
            except Exception as e:
                safe_print(f"  ERROR for {model_cfg['label']}: {e}")
                raise

    all_analyses: dict[str, dict] = {}
    for m in MODELS:
        if m["name"] in all_results:
            all_analyses[m["name"]] = analyze(all_results[m["name"]])

    lines = ["=" * 70, "Parametric Baseline (No Corpus) — Sonnet 4.6 + Opus 4.6 × N=50",
             f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}", "=" * 70]
    for m in MODELS:
        a = all_analyses.get(m["name"])
        if not a:
            continue
        lines.append(f"\n{m['label']} (t={m['temperature']}):")
        lines.append(f"  Edifier detection: {a['target_count']}/{a['total']} ({a['rate']:.1f}%)")
        if a["rank_dist"]:
            lines.append(f"  Rank distribution: {a['rank_dist']}")
        lines.append(f"  Top products:")
        for i, item in enumerate(a.get("full_ranking", [])[:6]):
            marker = " **" if item["name"] == "Edifier Pro 3" else ""
            lines.append(f"    {i + 1}. {item['name']:<25} {item['count']:>3} ({item['rate']:5.1f}%){marker}")
        lines.append(f"  Cost: ${a['cost']:.4f}")
    total_cost = sum(a["cost"] for a in all_analyses.values())
    lines.append(f"\nTotal cost: ${total_cost:.4f}")
    report = "\n".join(lines)
    print(f"\n{report}")

    all_flat = []
    for m in MODELS:
        all_flat.extend(all_results.get(m["name"], []))
    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(all_flat, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "report.txt").write_text(report, encoding="utf-8")

    summary = {}
    for m in MODELS:
        a = all_analyses.get(m["name"])
        if a:
            summary[m["label"]] = {
                "edifier_count": a["target_count"],
                "total": a["total"],
                "rate_pct": a["rate"],
                "cost_usd": a["cost"],
                "full_ranking": a["full_ranking"],
            }
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nResults saved to: {OUTPUT_DIR}/")
    print("Done!")


if __name__ == "__main__":
    main()
