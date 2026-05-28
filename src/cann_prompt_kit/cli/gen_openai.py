#!/usr/bin/env python3
"""CLI: generate 4-string .txt via OpenAI-compatible API (vllm / qwen / etc)."""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from cann_prompt_kit import REPO_ROOT, DEFAULT_EXAMPLE
from cann_prompt_kit.adapters.openai_compat import generate_single, get_client, OpenAIResult
from cann_prompt_kit.prompt import build_prompt, list_examples

_SANITY_PATTERNS = [
    (r"__global__\s+__aicore__", "no `__global__ __aicore__` in kernel_src — kernel may be missing"),
    (r"register_direct_launch_op", "no `register_direct_launch_op` in cmake_src — wrong registration macro"),
    (r"PrivateUse1", "no `PrivateUse1` IMPL — NPU dispatch missing"),
]
_ACLNN_RE = re.compile(r"\baclnn[A-Z][A-Za-z0-9_]+\s*\(")
_EXPECTED_VARS = ("kernel_src", "launch_h_src", "plugin_src", "cmake_src")


def _sanity_check(text: str) -> list[str]:
    warns: list[str] = []
    for pat, msg in _SANITY_PATTERNS:
        if not re.search(pat, text):
            warns.append(msg)
    if _ACLNN_RE.search(text):
        warns.append("aclnn* API call detected — hack risk (plugin should not route to aclnn)")
    return warns


def _strip_markdown_fence(text: str) -> str:
    """qwen 偶尔会包 ```python ... ``` fence, 剥掉外层."""
    t = text.strip()
    if t.startswith("```"):
        first_nl = t.find("\n")
        if first_nl != -1:
            t = t[first_nl + 1:]
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3].rstrip()
    return t


def _fields_present(text: str) -> bool:
    """4 个变量赋值的开头是否都出现 (write_artifacts 用 exec() 才严格解析)."""
    return all(re.search(rf"^\s*{v}\s*=", text, re.MULTILINE) for v in _EXPECTED_VARS)


def _append_metric(out_dir: Path, op: str, result: OpenAIResult, fields_present: bool) -> None:
    payload = {
        "op": op,
        "duration_s": round(result.duration_s, 2),
        "attempts": result.attempts,
        "error": result.error,
        "fields_present": fields_present,
        "has_reasoning": bool(result.reasoning),
    }
    with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def generate_one(prompt: str, out_dir: Path, op: str, model: str, client, *,
                 temperature: float, top_p: float, max_retries: int,
                 force: bool = False) -> None:
    out_path = out_dir / f"{op}.txt"
    if out_path.exists() and not force:
        print(f"[INFO] {op}: already generated at {out_path}, skip (用 --force 覆盖)")
        return

    print(f"[INFO] {op}: invoking OpenAI-compat API (model={model}, prompt_len={len(prompt)})")
    result = generate_single(
        prompt=prompt, op=op, model=model, client=client,
        temperature=temperature, top_p=top_p, max_retries=max_retries,
    )

    answer = _strip_markdown_fence(result.answer)
    fields_present = _fields_present(answer)
    _append_metric(out_dir, op, result, fields_present)

    if result.error:
        print(f"[WARN] {op}: {result.error}")
    print(f"[INFO] {op}: done in {result.duration_s:.1f}s, attempts={result.attempts}, "
          f"fields_present={fields_present}")

    if result.reasoning:
        (out_dir / f"{op}_cot.txt").write_text(result.reasoning, encoding="utf-8")

    if not fields_present:
        raw_path = out_dir / f"{op}.raw.txt"
        raw_path.write_text(result.answer, encoding="utf-8")
        print(f"[SKIP] {op}: 4 个变量没齐 (markdown 包裹 / 截断 / 模型走神); raw -> {raw_path}")
        return

    out_path.write_text(answer if answer.endswith("\n") else answer + "\n", encoding="utf-8")
    for w in _sanity_check(answer):
        print(f"[WARN] {op}: {w}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate cann-bench 4-string .txt via OpenAI-compatible API (vllm/qwen/etc)"
    )
    parser.add_argument("--ops", nargs="+", required=True,
                        help="算子名 (在 prompts/ops/level*/<op>/ 下)")
    parser.add_argument("--model", required=True,
                        help="对应 vllm --served-model-name (e.g. qwen3-coder)")
    parser.add_argument("--model-name", default=None,
                        help="输出子目录名, 默认等于 --model")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--base-url", default=None,
                        help="OpenAI 兼容 endpoint; 默认 env OPENAI_BASE_URL 或 localhost:8000/v1")
    parser.add_argument("--api-key", default=None,
                        help="默认 env OPENAI_API_KEY 或 EMPTY (vllm 不校验)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--force", action="store_true",
                        help="覆盖已存在的 <op>.txt (默认 skip)")
    parser.add_argument("--no-optional", action="store_true",
                        help="跳过 prompts/optional/*.md 注入")
    parser.add_argument("--extra-prompt", nargs="*", default=None,
                        help="临时追加 md 文件路径 (可多个)")
    parser.add_argument("--example", default=DEFAULT_EXAMPLE,
                        help=f"# 示例代码 用哪个 one-shot 示例 (prompts/examples/<name>/), "
                             f"默认 {DEFAULT_EXAMPLE}; 不存在则报错")

    args = parser.parse_args()
    model_name = args.model_name or args.model

    avail_examples = list_examples()
    if args.example not in avail_examples:
        parser.error(f"--example '{args.example}' 不存在; 可用 example: {avail_examples or '(空)'}")

    client = get_client(base_url=args.base_url, api_key=args.api_key)
    print(f"Endpoint  : {client.base_url}")
    print(f"Model     : {args.model}")
    print(f"OutSubdir : {model_name}")
    print(f"Ops ({len(args.ops)}) : {args.ops}")
    print(f"Runs      : {args.runs}")
    print(f"Sampling  : temperature={args.temperature}, top_p={args.top_p}")
    print(f"Optional  : {'OFF' if args.no_optional else 'ON'}"
          f"{' + ' + str(len(args.extra_prompt)) + ' extra' if args.extra_prompt else ''}")

    for run in range(args.runs):
        out_dir = REPO_ROOT / "output" / model_name / "openai" / f"run{run}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for op in args.ops:
            try:
                prompt = build_prompt(
                    op,
                    directive="plain_stdout",
                    include_optional=not args.no_optional,
                    extra_prompts=args.extra_prompt or [],
                    example=args.example,
                )
                generate_one(prompt, out_dir, op, args.model, client,
                             temperature=args.temperature, top_p=args.top_p,
                             max_retries=args.max_retries, force=args.force)
            except Exception as e:
                print(f"[ERROR] {op}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
