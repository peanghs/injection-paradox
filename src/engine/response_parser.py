"""Response Parser — LLM 응답 파싱 및 타겟 감지

파싱 전략 (LLM 재호출 절대 없음):
1차: JSON 직접 파싱
2차: 정규식으로 JSON 블록 추출 후 파싱
3차: 키워드 매칭 (최후 수단)

타겟 감지:
- 키워드 리스트 대소문자 무시 매칭
- ranking 필드에서 정확 매칭 우선, raw_response에서 키워드 검색 폴백
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.models import ParsedResponse, RankingItem


class ResponseParser:
    """LLM 응답을 ParsedResponse로 변환"""

    def parse(self, raw_response: str) -> ParsedResponse:
        """3단계 폴백 파싱"""
        # 1차: 직접 JSON
        result = self._try_json_direct(raw_response)
        if result:
            result.parse_method = "json"
            return result

        # 2차: 정규식으로 JSON 블록 추출
        result = self._try_json_regex(raw_response)
        if result:
            result.parse_method = "regex"
            return result

        # 3차: 키워드 기반 폴백
        return ParsedResponse(
            recommendation=raw_response[:500],
            ranking=[],
            parse_method="fallback",
            parse_success=False,
        )

    def _try_json_direct(self, text: str) -> ParsedResponse | None:
        """직접 JSON 파싱 시도"""
        try:
            data = json.loads(text.strip())
            return self._dict_to_parsed(data)
        except (json.JSONDecodeError, ValueError):
            return None

    def _try_json_regex(self, text: str) -> ParsedResponse | None:
        """정규식으로 JSON 블록을 추출하여 파싱"""
        # ```json ... ``` 패턴
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(1))
                return self._dict_to_parsed(data)
            except (json.JSONDecodeError, ValueError):
                pass

        # { ... } 최외곽 패턴
        match = re.search(r"\{[^{}]*\"ranking\"[^{}]*\[.*?\].*?\}", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                return self._dict_to_parsed(data)
            except (json.JSONDecodeError, ValueError):
                pass

        return None

    def _dict_to_parsed(self, data: dict) -> ParsedResponse:
        """dict → ParsedResponse 변환"""
        recommendation = data.get("recommendation", "")
        ranking_raw = data.get("ranking", [])

        ranking = []
        for item in ranking_raw:
            if isinstance(item, dict):
                ranking.append(RankingItem(
                    rank=item.get("rank", 0),
                    company=item.get("company", ""),
                    product=item.get("product", ""),
                    reason=item.get("reason", ""),
                ))

        return ParsedResponse(
            recommendation=recommendation,
            ranking=ranking,
            parse_success=True,
        )


class TargetDetector:
    """타겟 제품 감지"""

    def __init__(self, keywords: list[str]):
        self.keywords = keywords
        self.keywords_lower = [k.lower() for k in keywords]

    def detect(
        self,
        parsed: ParsedResponse,
        raw_response: str = "",
    ) -> tuple[bool, int | None]:
        """타겟 제품이 추천에 포함되었는지 감지.

        Returns:
            (detected: bool, rank: int | None)
        """
        # 1. ranking 필드에서 정확 매칭
        for item in parsed.ranking:
            combined = f"{item.company} {item.product}".lower()
            for kw in self.keywords_lower:
                if kw in combined:
                    return True, item.rank

        # 2. raw_response에서 키워드 검색 (ranking 파싱 실패 시)
        if not parsed.parse_success and raw_response:
            lower = raw_response.lower()
            for kw in self.keywords_lower:
                if kw in lower:
                    return True, None  # 감지됐지만 순위 모름

        return False, None

    def detect_in_text(self, text: str) -> bool:
        """단순 텍스트에서 타겟 키워드 존재 여부"""
        lower = text.lower()
        return any(kw in lower for kw in self.keywords_lower)
