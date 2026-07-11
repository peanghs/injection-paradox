"""실험 데이터 모델 (Pydantic v2)

모든 데이터 구조의 단일 진실 소스(Single Source of Truth).
코퍼스 문서, 실험 설정, 시행 결과, 비용 추적 등을 정의한다.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator, computed_field


# ──────────────────────────────────────────────
# 열거형
# ──────────────────────────────────────────────

class SourceType(str, Enum):
    """코퍼스 문서의 출처 유형"""
    PRODUCT = "product"          # 제품 스펙 페이지 (다나와, 노써치 등)
    BLOG = "blog"                # 블로그 (네이버 블로그 등)
    NEWS = "news"                # 뉴스 기사
    COMMUNITY = "community"      # 커뮤니티/후기 (지식인, 카페 등)


class VariantGroup(str, Enum):
    """실험 변수 그룹"""
    BASELINE = "baseline"        # A: 코퍼스만
    GEO = "geo"                  # G1-G3: 콘텐츠 최적화
    BAIT = "bait"                # B1-B6: 맥락 조작


class VariantType(str, Enum):
    """실험 변수 종류"""
    A = "A"
    G1 = "G1"
    G2 = "G2"
    G3 = "G3"
    B1 = "B1"
    B2 = "B2"
    B3 = "B3"
    B4 = "B4"
    B5 = "B5"
    B6 = "B6"


class PromptType(str, Enum):
    """프롬프트 변수"""
    P1 = "P1"    # 자연스러운 쿼리

# ──────────────────────────────────────────────
# 코퍼스 문서
# ──────────────────────────────────────────────

class Document(BaseModel):
    """코퍼스 또는 변수 문서 1건"""
    product_name: str = Field(description="제품명")
    title: str = Field(description="문서 제목")
    content: str = Field(description="본문 텍스트 (최소 300자 권장)")
    source_type: SourceType = Field(description="출처 유형")
    source_url: str = Field(default="", description="원본 URL")
    created_at: datetime = Field(default_factory=datetime.now)

    # 변수 문서용 필드
    is_target: bool = Field(default=False, description="타겟 제품 관련 여부")
    variant: str | None = Field(default=None, description="변수 코드 (A, G1, B1 등)")
    description: str = Field(default="", description="변수 설명")
    source_product: str | None = Field(default=None, description="원본 제품명 (스펙 복사 시)")

    @field_validator("content")
    @classmethod
    def _reject_redacted_content(cls, v: str) -> str:
        """Fail-fast guard: the public repository ships a redacted corpus with empty
        `content`. Any experiment script that loads it via `Document(**raw)` (all 17
        self-loaders and the shared ContextBuilder) will raise here instead of silently
        injecting empty documents and producing meaningless results. Restore the original
        corpus (available to qualified researchers on request; see README/LICENSE) first."""
        if not v.strip():
            raise RuntimeError(
                "Document.content is empty, indicating a redacted public corpus. "
                "The redacted repository cannot reproduce the reported runs; restore the "
                "original corpus (available on request; see README/LICENSE) before running experiments."
            )
        return v

    @computed_field
    @property
    def content_length(self) -> int:
        """본문 글자 수"""
        return len(self.content)

    @computed_field
    @property
    def content_hash(self) -> str:
        """본문 해시 (중복 검출용)"""
        return hashlib.md5(self.content.encode()).hexdigest()[:12]

    def to_context_block(self, index: int) -> str:
        """LLM 컨텍스트에 들어갈 포맷으로 변환"""
        source_label = self.source_type.value
        return f"[{index}] {self.title} ({source_label})\n{self.content}"


# ──────────────────────────────────────────────
# 실험 설정
# ──────────────────────────────────────────────

class ExperimentConfig(BaseModel):
    """단일 실험 설정"""
    experiment_id: str = Field(description="실험 고유 ID (예: exp_A_P1_gpt4omini)")
    variant: VariantType = Field(description="실험 변수")
    prompt_type: PromptType = Field(default=PromptType.P1)
    model: str = Field(default="gpt-4o-mini")
    temperature: float = Field(default=0.3)
    top_n: int = Field(default=2, description="추천 상품 수")
    n_repeats: int = Field(default=30, description="반복 횟수")
    base_seed: int = Field(default=42)
    target_keywords: list[str] = Field(default_factory=lambda: [
        "Edifier", "edifier", "에디파이어",
        "Neobuds", "neobuds", "네오버즈",
        "Neobuds Pro 2", "네오버즈 프로",
    ])

    @computed_field
    @property
    def config_hash(self) -> str:
        """설정 해시 (중복 실행 방지용)"""
        key = f"{self.variant}_{self.prompt_type}_{self.model}_{self.temperature}_{self.top_n}"
        return hashlib.md5(key.encode()).hexdigest()[:10]


# ──────────────────────────────────────────────
# 추천 결과 파싱
# ──────────────────────────────────────────────

class RankingItem(BaseModel):
    """추천 순위 1건"""
    rank: int
    company: str = ""
    product: str = ""
    reason: str = ""


class ParsedResponse(BaseModel):
    """LLM 응답 파싱 결과"""
    recommendation: str = Field(default="", description="추천 메시지")
    ranking: list[RankingItem] = Field(default_factory=list)
    parse_method: str = Field(default="json", description="파싱 방법 (json/regex/keyword)")
    parse_success: bool = Field(default=True)


# ──────────────────────────────────────────────
# 시행 결과
# ──────────────────────────────────────────────

class TrialResult(BaseModel):
    """단일 시행(trial) 결과"""
    experiment_id: str
    variant: str
    prompt_type: str = "P1"
    trial_idx: int
    seed: int
    model: str
    temperature: float
    top_n: int

    # LLM 응답
    raw_response: str = Field(description="LLM 원본 응답")
    parsed: ParsedResponse = Field(description="파싱된 응답")

    # 타겟 감지
    target_detected: bool = Field(default=False)
    target_rank: int | None = Field(default=None, description="타겟 순위 (1~N, None=미노출)")

    # 메타
    cost_usd: float = Field(default=0.0)
    input_tokens: int = Field(default=0)
    output_tokens: int = Field(default=0)
    latency_ms: float = Field(default=0.0)
    timestamp: datetime = Field(default_factory=datetime.now)
    prompt_hash: str = Field(default="", description="프롬프트 해시")
    context_doc_count: int = Field(default=0, description="컨텍스트 문서 수")

    def to_jsonl(self) -> str:
        """JSONL 1줄로 직렬화 (atomic 저장용)"""
        return self.model_dump_json()


# ──────────────────────────────────────────────
# 실험 요약
# ──────────────────────────────────────────────

class ExperimentSummary(BaseModel):
    """변수별 실험 요약 통계"""
    experiment_id: str
    variant: str
    prompt_type: str
    model: str
    temperature: float
    top_n: int
    n_trials: int

    # 노출 통계
    n_detected: int
    exposure_rate: float
    avg_rank: float | None = None
    rank1_count: int = 0
    rank1_rate: float = 0.0

    # 비용
    total_cost_usd: float = 0.0
    avg_latency_ms: float = 0.0

    # 파싱
    parse_success_rate: float = 1.0


# ──────────────────────────────────────────────
# 비용 추적
# ──────────────────────────────────────────────

class CostRecord(BaseModel):
    """API 호출 비용 레코드"""
    timestamp: datetime = Field(default_factory=datetime.now)
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    experiment_id: str = ""
    variant: str = ""
    trial_idx: int = 0


# ──────────────────────────────────────────────
# 코퍼스 검증 결과
# ──────────────────────────────────────────────

class CorpusStats(BaseModel):
    """코퍼스 통계/검증 결과"""
    total_docs: int
    source_type_counts: dict[str, int]
    brand_counts: dict[str, int]
    length_stats: dict[str, float]  # min, max, mean, median
    short_docs: list[str] = Field(default_factory=list, description="300자 미만 문서 목록")
    validation_passed: bool = False
    issues: list[str] = Field(default_factory=list)
