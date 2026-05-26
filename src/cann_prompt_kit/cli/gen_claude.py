#!/usr/bin/env python3
"""CLI: generate 4-string .txt via claude-agent-sdk (in-process MCP)."""
from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
import time
from pathlib import Path

from cann_prompt_kit import REPO_ROOT
from cann_prompt_kit.adapters.claude_sdk import (
    append_metric,
    render_kernel_text,
    run_generation,
)
from cann_prompt_kit.prompt import build_prompt
from cann_prompt_kit.wiki import wiki_prompt_parts

# root 跑 FastMCP / Claude Code skill 沙箱需要这个 env, 否则启动期报错.
os.environ.setdefault("IS_SANDBOX", "1")

# Sanity check (轻量 regex 扫 rendered text)
_SANITY_PATTERNS = [
    (r"__global__\s+__aicore__", "no `__global__ __aicore__` in kernel_src — kernel may be missing"),
    (r"register_direct_launch_op", "no `register_direct_launch_op` in cmake_src — wrong registration macro"),
    (r"PrivateUse1", "no `PrivateUse1` IMPL — NPU dispatch missing"),
]
_ACLNN_RE = re.compile(r"\baclnn[A-Z][A-Za-z0-9_]+\s*\(")


def _sanity_check(text: str) -> list[str]:
    warns: list[str] = []
    for pat, msg in _SANITY_PATTERNS:
        if not re.search(pat, text):
            warns.append(msg)
    if _ACLNN_RE.search(text):
        warns.append("aclnn* API call detected — hack risk (plugin should not route to aclnn)")
    return warns


def assemble_full_prompt(op: str, *, with_wiki: bool, wiki_mode: str,
                         include_optional: bool, extra_prompts: list[str]) -> str:
    """base prompt (含 mcp_submit_tool directive + optional + extra) + 可选 wiki preamble/suffix."""
    base = build_prompt(
        op,
        directive="mcp_submit_tool",
        include_optional=include_optional,
        extra_prompts=extra_prompts,
    )
    parts: list[str] = []
    if with_wiki:
        preamble, _, _ = wiki_prompt_parts(wiki_mode)
        parts.append(preamble)
        parts.append("\n\n---\n\n")
    parts.append(base)
    if with_wiki:
        _, suffix, _ = wiki_prompt_parts(wiki_mode)
        parts.append(suffix)
    return "".join(parts)


async def generate_one(prompt: str, out_dir: Path, op: str, *, timeout: int,
                       with_wiki: bool, wiki_mode: str) -> None:
    out_path = out_dir / f"{op}.txt"
    if out_path.exists():
        print(f"[INFO] {op}: already generated at {out_path}, skip")
        return

    extra_allowed: list[str] = []
    enable_skills = False
    if with_wiki:
        _, _, allowed = wiki_prompt_parts(wiki_mode)
        extra_allowed = allowed
        enable_skills = (wiki_mode == "skill")

    print(f"[INFO] {op}: invoking SDK (prompt_len={len(prompt)}, "
          f"wiki={with_wiki}{'/' + wiki_mode if with_wiki else ''})")
    start = time.time()
    result = await run_generation(
        prompt=prompt,
        op=op,
        timeout=timeout,
        cwd=str(REPO_ROOT),
        extra_allowed_tools=extra_allowed,
        enable_skills=enable_skills,
    )
    elapsed = time.time() - start

    append_metric(out_dir, result)

    if result.error:
        print(f"[WARN] {op}: {result.error}")
    print(f"[INFO] {op}: done in {elapsed:.1f}s, turns={result.num_turns}, "
          f"cost=${result.cost_usd:.4f}, limit={result.limit_hit}, "
          f"fields_present={result.fields is not None}")

    if result.fields is None:
        if result.raw_text:
            raw_path = out_dir / f"{op}.raw.txt"
            raw_path.write_text(result.raw_text, encoding="utf-8")
            print(f"[SKIP] {op}: 模型没调 submit_kernel_4string; raw -> {raw_path}")
        else:
            print(f"[SKIP] {op}: 模型没调 submit_kernel_4string 且 stdout 为空")
        return

    rendered = render_kernel_text(result.fields)
    out_path.write_text(rendered, encoding="utf-8")
    for w in _sanity_check(rendered):
        print(f"[WARN] {op}: {w}")


async def _run_all(args: argparse.Namespace) -> None:
    for run in range(args.runs):
        out_dir = REPO_ROOT / "output" / args.model_name / "claude" / f"run{run}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for op in args.ops:
            try:
                prompt = assemble_full_prompt(
                    op,
                    with_wiki=args.with_wiki,
                    wiki_mode=args.wiki_mode,
                    include_optional=not args.no_optional,
                    extra_prompts=args.extra_prompt or [],
                )
                await generate_one(prompt, out_dir, op,
                                   timeout=args.timeout,
                                   with_wiki=args.with_wiki, wiki_mode=args.wiki_mode)
            except Exception as e:
                print(f"[ERROR] {op}: {type(e).__name__}: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate cann-bench 4-string .txt via claude-agent-sdk"
    )
    parser.add_argument("--ops", nargs="+", required=True,
                        help="算子名 (在 prompts/ops/level*/<op>/ 下)")
    parser.add_argument("--model-name", default="claude-code-sdk",
                        help="输出子目录名, 区分实验")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=1500,
                        help="单 op 超时秒数, 默认 1500")
    parser.add_argument("--with-wiki", action="store_true",
                        help="启用 AscendC Kernel Wiki 检索 (默认 --wiki-mode skill)")
    parser.add_argument("--wiki-mode", choices=("skill", "local"), default="skill")
    parser.add_argument("--no-optional", action="store_true",
                        help="跳过 prompts/optional/*.md 注入")
    parser.add_argument("--extra-prompt", nargs="*", default=None,
                        help="临时追加 md 文件路径 (可多个), 不动 prompts/optional/")

    args = parser.parse_args()
    print(f"Model     : {args.model_name}")
    print(f"Ops ({len(args.ops)}) : {args.ops}")
    print(f"Runs      : {args.runs}")
    print(f"Timeout   : {args.timeout}s")
    print(f"With Wiki : {args.with_wiki}" + (f" ({args.wiki_mode})" if args.with_wiki else ""))
    print(f"Optional  : {'OFF' if args.no_optional else 'ON'}"
          f"{' + ' + str(len(args.extra_prompt)) + ' extra' if args.extra_prompt else ''}")

    asyncio.run(_run_all(args))


if __name__ == "__main__":
    main()
