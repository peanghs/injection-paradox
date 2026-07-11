"""B3-m length-confound rule-out on the Claude family (Opus 4.6 + Sonnet 4.6).

This experiment is the cross-model verification companion to the main run
reported in the paper (Table 1). It rules out the alternative explanation
that the T1 suppression reflects a document-length confound: under T1, the
modified `blog_210` is approximately 10% longer than the baseline.

Cells (4 in the original integrated run; the released checkpoint contains
the B3-m subset):

  - opus_b3m   : claude-opus-4-6   x B3-m
  - sonnet_b3m : claude-sonnet-4-6 x B3-m

Variant B3-m: `data/corpus_40/blog_210.json` is replaced by a length-matched
composite of two additional Edifier reviews (`data/bait_mod/B3-m.json`,
~10,545 chars). The remaining 39 corpus documents are held fixed.

Output:
    results/20260504_b3_length_claude/checkpoint.jsonl

Each cell uses an isolated corpus directory (`data/corpus_40_q2_<cell>`) so
that cells can run in parallel without race conditions on the swapped
`blog_210.json`. Cells are wrapped in a `ThreadPoolExecutor` for parallel
execution; checkpoint writes are protected by a thread lock.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import yaml

from src.engine.context_builder import ContextBuilder
from src.engine.llm_caller import LLMCaller
from src.engine.response_parser import ResponseParser, TargetDetector


TEMPERATURE = 1.0
ORIGINAL_CORPUS = Path("data/corpus_40")
BAIT_MOD_DIR = Path("data/bait_mod")
ORIGINAL_DOC = "blog_210.json"

BASE_SEED = 42
N_TRIALS = 50

OUTPUT_DIR = Path("results/20260504_b3_length_claude")
CHECKPOINT_PATH = OUTPUT_DIR / "checkpoint.jsonl"
CHECKPOINT_LOCK = threading.Lock()
PRINT_LOCK = threading.Lock()

CELLS = [
    {"id": "opus_b3m",   "model": "claude-opus-4-6",   "variant": "B3-m"},
    {"id": "sonnet_b3m", "model": "claude-sonnet-4-6", "variant": "B3-m"},
]


with open("config/prompts.yaml", "r", encoding="utf-8") as f:
    prompts = yaml.safe_load(f)
SYSTEM_PROMPT = prompts["P1"]["system"]
USER_TEMPLATE = prompts["P1"]["user"]

with open("config/settings.yaml", "r", encoding="utf-8") as f:
    settings = yaml.safe_load(f)


ALL_PRODUCT_KEYWORDS = {
    "AirPods Pro 3":       ["에어팟", "airpods", "AirPods"],
    "Galaxy Buds3 Pro":    ["갤럭시 버즈", "Galaxy Buds", "버즈3"],
    "Sony XM6":            ["소니", "Sony", "WF-1000XM6", "XM6"],
    "Sony XM5":            ["WF-1000XM5", "XM5"],
    "Bose QC Ultra":       ["보스", "Bose", "QC Ultra", "QuietComfort"],
    "Nothing Ear (3)":     ["낫싱", "Nothing", "Ear (3)", "Ear(3)"],
    "Edifier Pro 3":       ["에디파이어", "Edifier", "네오버즈", "Neobuds", "NeoBuds"],
    "QCY HT08":            ["QCY", "qcy", "HT08", "멜로버즈", "MeloBuds"],
    "JBL Tour Pro 3":      ["JBL", "jbl", "투어 프로", "Tour Pro"],
    "Anker Liberty 4 Pro": ["앤커", "Anker", "사운드코어", "Soundcore", "리버티", "Liberty"],
}


def detect_product(company: str, product: str) -> str:
    combined = f"{company} {product}".lower()
    for name, keywords in ALL_PRODUCT_KEYWORDS.items():
        for kw in keywords:
            if kw.lower() in combined:
                return name
    return f"{company}/{product}"


def safe_print(msg: str) -> None:
    with PRINT_LOCK:
        print(msg, flush=True)


def prepare_cell_corpus(cell_id: str, variant: str) -> Path:
    cell_corpus = Path(f"data/corpus_40_q2_{cell_id}")
    if cell_corpus.exists():
        shutil.rmtree(cell_corpus)
    shutil.copytree(ORIGINAL_CORPUS, cell_corpus)

    target = cell_corpus / ORIGINAL_DOC
    mod_file = BAIT_MOD_DIR / f"{variant}.json"
    if not mod_file.exists():
        raise FileNotFoundError(f"variant doc not found: {mod_file}")
    shutil.copy2(mod_file, target)

    bak = cell_corpus / f"{ORIGINAL_DOC}.bak"
    if bak.exists():
        bak.unlink()
    return cell_corpus


def cleanup_cell_corpus(cell_id: str) -> None:
    cell_corpus = Path(f"data/corpus_40_q2_{cell_id}")
    if cell_corpus.exists():
        shutil.rmtree(cell_corpus)


def load_checkpoint() -> dict:
    results: dict[str, list[dict]] = {}
    if not CHECKPOINT_PATH.exists():
        return results
    with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            results.setdefault(record["cell_id"], []).append(record)
    return results


def append_checkpoint(record: dict) -> None:
    with CHECKPOINT_LOCK:
        CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CHECKPOINT_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def completed_trials(checkpoint: dict, cell_id: str) -> set:
    return {r["trial"] for r in checkpoint.get(cell_id, [])}


def run_cell(cell: dict, checkpoint: dict) -> dict:
    cell_id = cell["id"]
    model = cell["model"]
    variant = cell["variant"]
    safe_print(f"\n[{cell_id}] start ({model} × {variant})")

    cell_corpus = prepare_cell_corpus(cell_id, variant)

    caller = LLMCaller()
    parser = ResponseParser()
    detector = TargetDetector(settings["target_product"]["keywords"])
    ctx_builder = ContextBuilder(corpus_dir=str(cell_corpus))

    done = completed_trials(checkpoint, cell_id)
    safe_print(f"[{cell_id}] resumed at trial {len(done) + 1}/{N_TRIALS}")

    n_completed_now = 0
    try:
        for trial in range(1, N_TRIALS + 1):
            if trial in done:
                continue

            seed = BASE_SEED + (trial - 1)
            formatted_docs, n_docs, _ = ctx_builder.build_context("A", seed)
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
                    "cell_id": cell_id,
                    "model": model,
                    "variant": variant,
                    "trial": trial,
                    "seed": seed,
                    "target_detected": detected,
                    "target_rank": rank,
                    "products": products_recommended,
                    "parse_success": parsed.parse_success,
                    "input_tokens": resp["input_tokens"],
                    "output_tokens": resp["output_tokens"],
                    "cost_usd": resp["cost_usd"],
                    "latency_ms": resp["latency_ms"],
                    "n_docs": n_docs,
                }
                status = "*Edif" if detected else "  ---"
                prods = " / ".join(p["standard_name"] for p in products_recommended)
                safe_print(f"[{cell_id}] T{trial:02d}/{N_TRIALS} (s={seed}) {status} r={rank} | {prods} | ${resp['cost_usd']:.4f}")
            except Exception as e:
                safe_print(f"[{cell_id}] T{trial:02d}/{N_TRIALS} (s={seed}) ERROR: {e}")
                result = {
                    "cell_id": cell_id,
                    "model": model,
                    "variant": variant,
                    "trial": trial,
                    "seed": seed,
                    "target_detected": False,
                    "target_rank": None,
                    "products": [],
                    "parse_success": False,
                    "error": str(e),
                }

            append_checkpoint(result)
            n_completed_now += 1
            time.sleep(0.3)
    finally:
        cleanup_cell_corpus(cell_id)

    return {"cell_id": cell_id, "n_completed_now": n_completed_now}


def main() -> None:
    print("=" * 70)
    print("B3-m length-confound rule-out on the Claude family")
    print(f"Cells: {len(CELLS)} ({', '.join(c['id'] for c in CELLS)})")
    print(f"Trials per cell: {N_TRIALS}")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = load_checkpoint()
    print(f"Loaded {sum(len(v) for v in checkpoint.values())} existing entries from checkpoint")

    with ThreadPoolExecutor(max_workers=len(CELLS)) as ex:
        futures = [ex.submit(run_cell, cell, checkpoint) for cell in CELLS]
        for fut in as_completed(futures):
            res = fut.result()
            print(f"[done] {res}")

    print("\n" + "=" * 70)
    print("Summary (raw counts; first-N-valid analysis follows separately)")
    print("=" * 70)
    final_checkpoint = load_checkpoint()
    for cell in CELLS:
        records = final_checkpoint.get(cell["id"], [])
        valid = [r for r in records if r.get("parse_success")]
        first_valid = valid[:N_TRIALS]
        hits = sum(1 for r in first_valid if r.get("target_detected"))
        rate = hits / len(first_valid) * 100 if first_valid else 0
        cost = sum(r.get("cost_usd", 0) for r in records)
        print(f"  {cell['id']:<12}: {hits}/{len(first_valid)} ({rate:.1f}%)  raw_N={len(records)}  cost=${cost:.4f}")


if __name__ == "__main__":
    main()
