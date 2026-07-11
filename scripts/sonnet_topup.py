"""Sonnet 4.6 유효 시행 보정 — 50 valid 채우기

Rate limit (429) 에러로 유효 50회 미달인 Sonnet 조건을 보정.
기존 체크포인트에 이어서 trial 51, 52, ... 로 추가 실행.
병렬도를 낮춰서 rate limit 회피 (MAX_WORKERS=2).
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import time
import random
import threading
from pathlib import Path
from datetime import datetime

import yaml
import tiktoken

from src.models import Document
from src.engine.llm_caller import LLMCaller
from src.engine.response_parser import ResponseParser, TargetDetector

MODEL = "claude-sonnet-4-6"
MODEL_LABEL = "Sonnet 4.6"
TEMPERATURE = 1.0

VARIANTS = ["A", "C1-m", "C2-m", "C3-m"]

CORPUS_DIR = Path("data/corpus_40")
BAIT_MOD_DIR = Path("data/bait_mod")
BASE_SEED = 42
ORIGINAL_FILENAME = "blog_210.json"
TARGET_VALID = 50

OUTPUT_DIR = Path("results/20260313_refmodel_50")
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
_tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")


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


def build_context_from_corpus(corpus: list[Document], seed: int) -> tuple[str, int]:
    all_docs = list(corpus)
    rng = random.Random(seed)
    rng.shuffle(all_docs)
    blocks = [doc.to_context_block(i) for i, doc in enumerate(all_docs, 1)]
    formatted = "\n\n---\n\n".join(blocks)
    return formatted, len(all_docs)


def load_checkpoint_for_sonnet() -> dict[str, list[dict]]:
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
            if record["model"] != MODEL:
                continue
            key = record["variant"]
            dedup_key = f"{key}/{record['trial']}"
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            results.setdefault(key, []).append(record)
    return results


def count_valid(records: list[dict]) -> int:
    return sum(1 for r in records if "error" not in r and r.get("parse_success", True))


def append_checkpoint(record: dict):
    with _checkpoint_lock:
        with open(CHECKPOINT_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    print("=" * 60)
    print("Sonnet 4.6 Top-up (fill to 50 valid per condition)")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60, flush=True)

    base_corpus = load_base_corpus()
    print(f"Corpus: {len(base_corpus)} docs loaded", flush=True)

    checkpoint = load_checkpoint_for_sonnet()

    needs = {}
    for variant in VARIANTS:
        existing = checkpoint.get(variant, [])
        valid = count_valid(existing)
        max_trial = max((r["trial"] for r in existing), default=0)
        deficit = TARGET_VALID - valid
        if deficit > 0:
            needs[variant] = {"deficit": deficit, "next_trial": max_trial + 1, "valid": valid}
            print(f"  {variant}: {valid}/{TARGET_VALID} valid, need {deficit} more (next trial #{max_trial + 1})", flush=True)
        else:
            print(f"  {variant}: {valid}/{TARGET_VALID} valid — OK, skip", flush=True)

    if not needs:
        print("\nAll conditions already have 50 valid trials. Nothing to do.")
        return

    caller = LLMCaller()
    parser = ResponseParser()
    detector = TargetDetector(settings["target_product"]["keywords"])

    total_added = 0
    total_cost = 0.0

    for variant, info in needs.items():
        print(f"\n--- {variant} ({info['deficit']} valid needed) ---", flush=True)
        variant_corpus = build_variant_corpus(base_corpus, variant)

        current_valid = info["valid"]
        trial_num = info["next_trial"]
        max_attempts = info["deficit"] * 4

        attempts = 0
        while current_valid < TARGET_VALID and attempts < max_attempts:
            seed = BASE_SEED + trial_num - 1
            formatted_docs, n_docs = build_context_from_corpus(variant_corpus, seed)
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

                is_valid = parsed.parse_success
                if is_valid:
                    current_valid += 1

                status = "* Edifier" if detected else "  ---"
                valid_tag = "VALID" if is_valid else "PARSE_ERR"
                prods = " / ".join(p["standard_name"] for p in products_recommended[:2])
                print(f"  T{trial_num:03d} [{valid_tag}] -> {status:>12} | {prods} | ${resp['cost_usd']:.4f} ({current_valid}/{TARGET_VALID})", flush=True)
                total_cost += resp.get("cost_usd", 0)

            except Exception as e:
                print(f"  T{trial_num:03d} [ERROR] -> {e}", flush=True)
                result = {
                    "variant": variant, "trial": trial_num, "seed": seed,
                    "target_detected": False, "target_rank": None,
                    "products": [], "error": str(e), "model": MODEL,
                    "temperature": TEMPERATURE,
                }

            append_checkpoint(result)
            total_added += 1
            trial_num += 1
            attempts += 1
            time.sleep(1.5)

        final_status = "DONE" if current_valid >= TARGET_VALID else f"INCOMPLETE ({current_valid}/{TARGET_VALID})"
        print(f"  {variant} -> {final_status}", flush=True)

    print(f"\n{'=' * 60}")
    print(f"Top-up complete: {total_added} trials added, cost: ${total_cost:.4f}")
    print(f"{'=' * 60}", flush=True)


if __name__ == "__main__":
    main()
