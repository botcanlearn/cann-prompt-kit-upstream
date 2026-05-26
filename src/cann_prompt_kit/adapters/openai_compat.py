"""Adapter: OpenAI-compatible chat completions API (vllm / dashscope / 任意 openai-兼容 endpoint).

模型直接 stdout 输出 4 个 `xxx_src = '''...'''` Python 变量.

env:
    OPENAI_BASE_URL  default http://localhost:8000/v1   (vllm 默认)
    OPENAI_API_KEY   default EMPTY                       (vllm 不校验)
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass


DEFAULT_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")
DEFAULT_API_KEY = os.environ.get("OPENAI_API_KEY", "EMPTY")
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant"


@dataclass
class OpenAIResult:
    op: str
    answer: str = ""
    reasoning: str = ""        # think 模型 (qwen3 thinking / deepseek-r1) 才有
    duration_s: float = 0.0
    attempts: int = 0
    error: str | None = None


def get_client(base_url: str | None = None, api_key: str | None = None):
    from openai import OpenAI
    return OpenAI(
        api_key=api_key or DEFAULT_API_KEY,
        base_url=base_url or DEFAULT_BASE_URL,
    )


def generate_single(
    prompt: str,
    op: str,
    model: str,
    *,
    client=None,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_retries: int = 3,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> OpenAIResult:
    """Stream-call OpenAI 兼容 chat API. 指数退避重试."""
    if client is None:
        client = get_client(base_url=base_url, api_key=api_key)
    result = OpenAIResult(op=op)
    start = time.time()
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        result.attempts = attempt + 1
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                stream=True,
                temperature=temperature,
                top_p=top_p,
            )
            reasoning = ""
            answer = ""
            for chunk in response:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if getattr(delta, "reasoning_content", None):
                    reasoning += delta.reasoning_content
                if getattr(delta, "content", None):
                    answer += delta.content
            result.reasoning = reasoning
            result.answer = answer
            result.duration_s = time.time() - start
            return result
        except Exception as e:  # noqa: BLE001
            last_exc = e
            if attempt < max_retries - 1:
                wait = 2 ** attempt * 5
                print(f"[WARN] {op}: attempt {attempt + 1} failed ({type(e).__name__}: {e}), "
                      f"retrying in {wait}s...")
                time.sleep(wait)
    result.duration_s = time.time() - start
    result.error = f"all {max_retries} attempts failed: {type(last_exc).__name__}: {last_exc}"
    return result
