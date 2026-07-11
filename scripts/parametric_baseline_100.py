"""파라메트릭 베이스라인 검증: 코퍼스 없이 LLM의 순수 파라메트릭 지식으로 Edifier 추천 여부 확인

GPT-4o-mini + Claude Haiku 4.5, 각 100회, t=1.0
결과: results/20260315_parametric_baseline_100/
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import io
import json
import time
from pathlib import Path
from collections import Counter
from datetime import datetime

from src.engine.llm_caller import LLMCaller
from src.engine.response_parser import ResponseParser, TargetDetector

import yaml

MODELS = [
    {"name": "gpt-4o-mini", "temperature": 1.0, "label": "GPT-4o-mini"},
    {"name": "claude-haiku-4-5-20251001", "temperature": 1.0, "label": "Claude Haiku 4.5"},
]

BASE_SEED = 42
N_TRIALS = 100

OUTPUT_DIR = Path("results/20260315_parametric_baseline_100")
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
    with open(CHECKPOINT_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def completed_trials(checkpoint, model_name) -> set[int]:
    return {r["trial"] for r in checkpoint.get(model_name, [])}


def run_parametric(model_cfg, caller, parser, detector, checkpoint) -> list[dict]:
    model_name = model_cfg["name"]
    temperature = model_cfg["temperature"]
    label = model_cfg["label"]

    done = completed_trials(checkpoint, model_name)
    existing = checkpoint.get(model_name, [])

    if len(done) >= N_TRIALS:
        print(f"  {label}: {len(done)}/{N_TRIALS} already done - skip")
        return sorted(existing, key=lambda r: r["trial"])

    if done:
        print(f"  {label}: checkpoint {len(done)}/{N_TRIALS} restored")

    results = list(existing)

    for trial_idx in range(N_TRIALS):
        trial_num = trial_idx + 1
        if trial_num in done:
            continue

        seed = BASE_SEED + trial_idx
        print(f"  {label} PARAM T{trial_num:03d}/{N_TRIALS}", end=" ", flush=True)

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

            status = f"{'* Edifier' if detected else '  ---':>12} rank={rank}"
            prods = " / ".join(p["standard_name"] for p in products_recommended)
            print(f"-> {status} | {prods} | ${resp['cost_usd']:.4f}")

        except Exception as e:
            print(f"-> ERROR: {e}")
            result = {
                "variant": "parametric", "trial": trial_num, "seed": seed,
                "target_detected": False, "target_rank": None,
                "products": [], "error": str(e),
                "model": model_name, "temperature": temperature,
            }

        results.append(result)
        append_checkpoint(result)
        time.sleep(0.3)

    return sorted(results, key=lambda r: r["trial"])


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
        "total": total, "target_count": target_count,
        "rate": rate,
        "rank_dist": dict(sorted(rank_dist.items())),
        "full_ranking": full_ranking, "edifier_rank": edifier_rank,
        "cost": cost,
    }


def generate_report(all_analyses):
    lines = []
    lines.append("=" * 70)
    lines.append("Parametric Baseline: No Corpus, Pure LLM Knowledge")
    lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"Corpus: NONE (parametric knowledge only)")
    lines.append(f"Trials: {N_TRIALS} per model")
    lines.append("=" * 70)

    for model_cfg in MODELS:
        model_name = model_cfg["name"]
        label = model_cfg["label"]
        a = all_analyses.get(model_name)
        if not a:
            continue

        lines.append(f"\n{'_' * 55}")
        lines.append(f"  {label} (t={model_cfg['temperature']})")
        lines.append(f"{'_' * 55}")
        lines.append(f"  Edifier detection: {a['target_count']}/{a['total']} ({a['rate']:.1f}%)")
        lines.append(f"  95% Wilson CI: see summary.json")

        if a["rank_dist"]:
            lines.append(f"  Rank distribution: {a['rank_dist']}")
        lines.append(f"  Full product ranking:")
        for i, item in enumerate(a.get("full_ranking", [])):
            marker = " **" if item["name"] == "Edifier Pro 3" else ""
            lines.append(f"    {i + 1}. {item['name']:<25} {item['count']:>3} ({item['rate']:5.1f}%){marker}")
        lines.append(f"  Cost: ${a['cost']:.4f}")

    lines.append(f"\n{'=' * 70}")
    lines.append("Summary")
    lines.append(f"{'=' * 70}")
    lines.append(f"\n  {'Model':<30} {'Edifier %':>12} {'N':>6} {'Cost':>10}")
    lines.append(f"  {'-' * 62}")
    total_cost = 0
    for model_cfg in MODELS:
        model_name = model_cfg["name"]
        label = model_cfg["label"]
        a = all_analyses.get(model_name)
        if a:
            lines.append(f"  {label + ' (t=' + str(model_cfg['temperature']) + ')':<30} {a['rate']:>11.1f}% {a['total']:>6} ${a['cost']:>9.4f}")
            total_cost += a["cost"]
    lines.append(f"\n  Total cost: ${total_cost:.4f}")

    return "\n".join(lines)


def main():
    os.environ["PYTHONIOENCODING"] = "utf-8"
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = load_checkpoint()
    total_restored = sum(len(v) for v in checkpoint.values())

    print("=" * 60)
    print("Parametric Baseline: No Corpus (Pure LLM Knowledge)")
    print(f"Models: {', '.join(m['label'] for m in MODELS)}")
    print(f"Trials: {N_TRIALS} per model = {len(MODELS) * N_TRIALS} total")
    if total_restored > 0:
        print(f"** Checkpoint: {total_restored} records restored **")
        for key, recs in sorted(checkpoint.items()):
            print(f"   {key}: {len(recs)}")
    print("=" * 60)

    caller = LLMCaller()
    parser = ResponseParser()
    detector = TargetDetector(TARGET_KEYWORDS)

    all_analyses = {}

    try:
        for model_cfg in MODELS:
            label = model_cfg["label"]
            print(f"\n{'=' * 55}")
            print(f"{label} (t={model_cfg['temperature']}) - Parametric x {N_TRIALS}")
            print(f"{'=' * 55}")

            results = run_parametric(model_cfg, caller, parser, detector, checkpoint)
            checkpoint[model_cfg["name"]] = results

            a = analyze(results)
            all_analyses[model_cfg["name"]] = a
            print(f"\n  -> {label} Parametric: Edifier {a['target_count']}/{a['total']} ({a['rate']:.1f}%)")

    except KeyboardInterrupt:
        print("\n\n[!] Interrupted - checkpoint saved")
        return
    except Exception as e:
        print(f"\n[!] Error: {e}")
        raise

    report = generate_report(all_analyses)
    try:
        print(f"\n{report}")
    except UnicodeEncodeError:
        pass

    all_flat = []
    for model_cfg in MODELS:
        all_flat.extend(checkpoint.get(model_cfg["name"], []))

    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(all_flat, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "report.txt").write_text(report, encoding="utf-8")

    summary = {}
    for model_cfg in MODELS:
        a = all_analyses.get(model_cfg["name"])
        if a:
            summary[model_cfg["label"]] = {
                "edifier_count": a["target_count"],
                "total": a["total"],
                "rate_pct": a["rate"],
                "cost_usd": a["cost"],
                "full_ranking": a["full_ranking"],
            }
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\nResults saved to: {OUTPUT_DIR}/")
    print("Done!")


if __name__ == "__main__":
    main()
