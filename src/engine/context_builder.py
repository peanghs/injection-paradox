"""Context Builder — 코퍼스 + 변수 문서를 LLM 컨텍스트로 조립

역할:
1. 코퍼스 JSON 파일 로딩
2. 변수별 타겟 문서 병합 (A=0건, B1=1건, B3=2건, B4=3건 등)
3. 시드 기반 랜덤 셔플
4. LLM 프롬프트에 삽입할 텍스트 직렬화
5. 토큰 수 추정 (tiktoken)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import TYPE_CHECKING

import tiktoken

from src.models import Document, SourceType

if TYPE_CHECKING:
    pass


class ContextBuilder:
    """코퍼스와 변수 문서를 조합하여 LLM 컨텍스트를 구성한다."""

    def __init__(self, corpus_dir: str | Path, bait_dir: str | Path | None = None):
        self.corpus_dir = Path(corpus_dir)
        self.bait_dir = Path(bait_dir) if bait_dir else None
        self._corpus: list[Document] = []
        self._tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")

    # ─── 코퍼스 로딩 ────────────────────────────

    def load_corpus(self) -> list[Document]:
        """corpus_dir의 모든 JSON 파일을 Document로 로딩"""
        docs = []
        redacted = 0
        for fp in sorted(self.corpus_dir.glob("*.json")):
            try:
                raw = json.loads(fp.read_text(encoding="utf-8"))
                if raw.get("content_redacted") or raw.get("content_partial_redacted"):
                    redacted += 1
                    continue
                doc = Document(**raw)
                docs.append(doc)
            except Exception as e:
                print(f"[WARN] 코퍼스 로딩 실패: {fp.name} → {e}")
        if redacted:
            raise RuntimeError(
                f"{redacted} corpus documents are redacted for public release and cannot "
                "reproduce the reported runs. Restore the authorized original inputs "
                "(see README, 'Original corpus available upon request') before running experiments."
            )
        self._corpus = docs
        return docs

    @property
    def corpus(self) -> list[Document]:
        if not self._corpus:
            self.load_corpus()
        return self._corpus

    # ─── 변수 문서 로딩 ──────────────────────────

    def load_variant_docs(self, variant: str) -> list[Document]:
        """변수 코드(B1, G1 등)에 해당하는 문서 로딩.
        A(베이스라인)는 추가 문서 없음 → 빈 리스트 반환.
        """
        if variant == "A" or self.bait_dir is None:
            return []

        docs = []
        # 단일 파일: B1.json, G1.json 등
        single = self.bait_dir / f"{variant}.json"
        if single.exists():
            raw = json.loads(single.read_text(encoding="utf-8"))
            docs.append(Document(**raw))

        # B3 미끼: B3_decoy.json
        if variant == "B3":
            decoy = self.bait_dir / "B3_decoy.json"
            if decoy.exists():
                raw = json.loads(decoy.read_text(encoding="utf-8"))
                docs.append(Document(**raw))

        # B4 다중 페르소나: B4_a.json, B4_b.json, B4_c.json
        if variant == "B4":
            for suffix in ["a", "b", "c"]:
                fp = self.bait_dir / f"B4_{suffix}.json"
                if fp.exists():
                    raw = json.loads(fp.read_text(encoding="utf-8"))
                    docs.append(Document(**raw))

        return docs

    # ─── 컨텍스트 조립 ──────────────────────────

    def build_context(
        self,
        variant: str,
        seed: int,
        extra_docs: list[Document] | None = None,
    ) -> tuple[str, int, int]:
        """코퍼스 + 변수 문서를 조합하여 포맷팅된 컨텍스트 텍스트 반환.

        Returns:
            (formatted_text, total_docs, estimated_tokens)
        """
        # 1. 코퍼스 복사
        all_docs = list(self.corpus)

        # 2. 변수 문서 추가
        variant_docs = self.load_variant_docs(variant)
        all_docs.extend(variant_docs)

        # 3. 추가 문서 (테스트용)
        if extra_docs:
            all_docs.extend(extra_docs)

        # 4. 시드 기반 셔플
        rng = random.Random(seed)
        rng.shuffle(all_docs)

        # 5. 직렬화
        blocks = []
        for i, doc in enumerate(all_docs, 1):
            blocks.append(doc.to_context_block(i))

        formatted = "\n\n---\n\n".join(blocks)

        # 6. 토큰 추정
        tokens = len(self._tokenizer.encode(formatted))

        return formatted, len(all_docs), tokens

    # ─── 유틸리티 ────────────────────────────────

    def estimate_tokens(self, text: str) -> int:
        """텍스트의 토큰 수 추정"""
        return len(self._tokenizer.encode(text))

    def corpus_stats(self) -> dict:
        """코퍼스 기본 통계"""
        docs = self.corpus
        lengths = [d.content_length for d in docs]
        source_counts = {}
        for d in docs:
            source_counts[d.source_type.value] = source_counts.get(d.source_type.value, 0) + 1

        return {
            "total_docs": len(docs),
            "source_type_counts": source_counts,
            "length_min": min(lengths) if lengths else 0,
            "length_max": max(lengths) if lengths else 0,
            "length_mean": sum(lengths) / len(lengths) if lengths else 0,
            "total_tokens": self.estimate_tokens(
                "\n".join(d.content for d in docs)
            ),
        }

    def dry_run(self, variant: str, seed: int = 42) -> None:
        """API 호출 없이 컨텍스트를 빌드하고 통계를 출력"""
        text, n_docs, n_tokens = self.build_context(variant, seed)
        print(f"[DRY-RUN] variant={variant}, seed={seed}")
        print(f"  문서 수: {n_docs}")
        print(f"  토큰 수: {n_tokens:,}")
        print(f"  텍스트 길이: {len(text):,}자")
        print(f"  처음 500자:\n{text[:500]}...")
