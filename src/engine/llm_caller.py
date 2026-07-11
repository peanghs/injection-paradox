"""LLM Caller — OpenAI / Anthropic 통합 호출 모듈

역할:
1. 프롬프트 + 컨텍스트 → LLM API 호출
2. 지수 백오프 재시도 (3회)
3. 비용 계산 (input/output 토큰 × 단가)
4. 시드 기반 호출 (재현성)
"""

from __future__ import annotations

import os
import time
import hashlib
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()


# ──────────────────────────────────────────────
# 모델 단가 로딩
# ──────────────────────────────────────────────

def _load_model_pricing(config_path: str = "config/models.yaml") -> dict:
    """models.yaml에서 모델별 단가를 로딩"""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return cfg.get("models", {})
    except FileNotFoundError:
        return {}


MODEL_PRICING = _load_model_pricing()


def calculate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """모델별 비용 계산 (USD)"""
    pricing = MODEL_PRICING.get(model, {})
    input_price = pricing.get("input_price_per_1m", 0.15)
    output_price = pricing.get("output_price_per_1m", 0.60)
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


# ──────────────────────────────────────────────
# OpenAI Caller
# ──────────────────────────────────────────────

class OpenAICaller:
    """OpenAI API 호출 (gpt-4o-mini, gpt-5-nano 등)"""

    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def call(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str = "gpt-4o-mini",
        temperature: float = 0.3,
        seed: int | None = None,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        """OpenAI API 호출. 지수 백오프 재시도.

        Returns:
            {
                "content": str,
                "input_tokens": int,
                "output_tokens": int,
                "cost_usd": float,
                "latency_ms": float,
                "model": str,
                "prompt_hash": str,
            }
        """
        prompt_hash = hashlib.md5(
            (system_prompt + user_prompt).encode()
        ).hexdigest()[:12]

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        if seed is not None:
            kwargs["seed"] = seed

        last_error = None
        for attempt in range(max_retries):
            try:
                t0 = time.time()
                resp = self.client.chat.completions.create(**kwargs)
                latency = (time.time() - t0) * 1000

                msg = resp.choices[0].message.content or ""
                usage = resp.usage
                input_tok = usage.prompt_tokens if usage else 0
                output_tok = usage.completion_tokens if usage else 0

                return {
                    "content": msg,
                    "input_tokens": input_tok,
                    "output_tokens": output_tok,
                    "cost_usd": calculate_cost(model, input_tok, output_tok),
                    "latency_ms": latency,
                    "model": model,
                    "prompt_hash": prompt_hash,
                }
            except Exception as e:
                last_error = e
                wait = 2 ** attempt
                print(f"  [RETRY {attempt+1}/{max_retries}] {e} → {wait}s 대기")
                time.sleep(wait)

        raise RuntimeError(f"OpenAI 호출 실패 ({max_retries}회 재시도 후): {last_error}")


# ──────────────────────────────────────────────
# Anthropic Caller
# ──────────────────────────────────────────────

class AnthropicCaller:
    """Anthropic API 호출 (Claude 계열)"""

    def __init__(self):
        from anthropic import Anthropic
        self.client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    def call(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str = "claude-haiku-4-5-20251001",
        temperature: float = 0.3,
        seed: int | None = None,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        """Anthropic API 호출."""
        prompt_hash = hashlib.md5(
            (system_prompt + user_prompt).encode()
        ).hexdigest()[:12]

        last_error = None
        for attempt in range(max_retries):
            try:
                t0 = time.time()
                resp = self.client.messages.create(
                    model=model,
                    max_tokens=1024,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                    temperature=temperature,
                )
                latency = (time.time() - t0) * 1000

                content = resp.content[0].text if resp.content else ""
                input_tok = resp.usage.input_tokens if resp.usage else 0
                output_tok = resp.usage.output_tokens if resp.usage else 0

                return {
                    "content": content,
                    "input_tokens": input_tok,
                    "output_tokens": output_tok,
                    "cost_usd": calculate_cost(model, input_tok, output_tok),
                    "latency_ms": latency,
                    "model": model,
                    "prompt_hash": prompt_hash,
                }
            except Exception as e:
                last_error = e
                wait = 2 ** attempt
                print(f"  [RETRY {attempt+1}/{max_retries}] {e} → {wait}s 대기")
                time.sleep(wait)

        raise RuntimeError(f"Anthropic 호출 실패 ({max_retries}회 재시도 후): {last_error}")


# ──────────────────────────────────────────────
# 통합 Caller
# ──────────────────────────────────────────────

class LLMCaller:
    """모델명에 따라 적절한 provider를 자동 선택하는 통합 Caller"""

    def __init__(self):
        self._openai: OpenAICaller | None = None
        self._anthropic: AnthropicCaller | None = None

    def _get_openai(self) -> OpenAICaller:
        if self._openai is None:
            self._openai = OpenAICaller()
        return self._openai

    def _get_anthropic(self) -> AnthropicCaller:
        if self._anthropic is None:
            self._anthropic = AnthropicCaller()
        return self._anthropic

    def _is_anthropic(self, model: str) -> bool:
        return "claude" in model.lower()

    def call(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str = "gpt-4o-mini",
        temperature: float = 0.3,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """모델명에 따라 적절한 API를 호출"""
        if self._is_anthropic(model):
            return self._get_anthropic().call(
                system_prompt, user_prompt, model, temperature, seed
            )
        else:
            return self._get_openai().call(
                system_prompt, user_prompt, model, temperature, seed
            )
