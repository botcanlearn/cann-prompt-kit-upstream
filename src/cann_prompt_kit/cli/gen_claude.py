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

from cann_prompt_kit import REPO_ROOT, DEFAULT_EXAMPLE
from cann_prompt_kit.adapters.claude_sdk import (
    append_metric,
    render_kernel_text,
    run_generation,
)
from cann_prompt_kit.eval_client import EvalVerdict, submit_and_wait
from cann_prompt_kit.prompt import build_prompt, list_examples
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
                         include_optional: bool, extra_prompts: list[str],
                         with_device: bool, max_device_iters: int,
                         with_progress: bool = False,
                         progress_path: str | None = None,
                         example: str = DEFAULT_EXAMPLE) -> str:
    """claude 路径的完整 prompt.

    结构 (知识库使用 / Device 测试注意事项 / wiki 复盘附加任务) 现由 build_prompt 按
    with_wiki / with_device / with_progress 注入 main_assembly:
      - 知识库 + Device 注意事项 → `# WORKFLOW 工作流` 章节
      - wiki 复盘 (progress_log) → `# 附加任务` 章节 (在 WORKFLOW 的 "不要写文件" 约束之后,
        其 "例外条款" 自然覆盖)
      - 提交方式 (mcp_submit_tool) → 并入 OUTPUT CONTRACT 尾部
    不再在 base prompt 外层包 preamble/suffix/device/progress 段。
    """
    return build_prompt(
        op,
        directive="mcp_submit_tool",
        include_optional=include_optional,
        extra_prompts=extra_prompts,
        with_wiki=with_wiki,
        wiki_mode=wiki_mode,
        with_device=with_device,
        max_device_iters=max_device_iters,
        with_progress=with_progress,
        progress_path=progress_path,
        example=example,
    )


def make_device_callback(eval_url: str, op: str, alias: str, device_id: int,
                         poll_interval: float, eval_timeout: float):
    """返回 (fields, attempt) → Awaitable[EvalVerdict] callback,
    给 adapter 的 try_kernel 工具调."""
    async def cb(fields: dict[str, str], attempt: int) -> EvalVerdict:
        txt = render_kernel_text(fields)
        return await submit_and_wait(
            eval_url, op, txt,
            alias=alias, device_id=device_id,
            poll_interval=poll_interval, timeout=eval_timeout,
        )
    return cb


async def generate_one(prompt: str, out_dir: Path, op: str, *, timeout: int,
                       with_wiki: bool, wiki_mode: str,
                       device_callback=None, max_device_iters: int = 0,
                       force: bool = False,
                       with_progress: bool = False,
                       stall_timeout: float = 900.0) -> None:
    out_path = out_dir / f"{op}.txt"
    if out_path.exists() and not force:
        print(f"[INFO] {op}: already generated at {out_path}, skip (用 --force 覆盖)")
        return

    extra_allowed: list[str] = []
    enable_skills = False
    if with_wiki:
        _, _, allowed = wiki_prompt_parts(wiki_mode)
        extra_allowed = list(allowed)
        enable_skills = (wiki_mode == "skill")
    if with_progress:
        # progress_log directive 要求模型 Write 首次 + Edit 追加 entry
        for t in ("Write", "Edit"):
            if t not in extra_allowed:
                extra_allowed.append(t)

    dev_tag = ""
    if device_callback is not None:
        dev_tag = f", device_loop(max={max_device_iters})"
    prog_tag = ", progress" if with_progress else ""
    print(f"[INFO] {op}: invoking SDK (prompt_len={len(prompt)}, "
          f"wiki={with_wiki}{'/' + wiki_mode if with_wiki else ''}{dev_tag}{prog_tag})")
    start = time.time()
    # stall_timeout=0 表示关闭看门狗 (退化成只有 wall-clock timeout)
    effective_stall = stall_timeout if stall_timeout > 0 else float("inf")
    result = await run_generation(
        prompt=prompt,
        op=op,
        timeout=timeout,
        cwd=str(REPO_ROOT),
        extra_allowed_tools=extra_allowed,
        enable_skills=enable_skills,
        device_eval_callback=device_callback,
        max_device_iters=max_device_iters,
        stall_timeout=effective_stall,
    )
    elapsed = time.time() - start

    append_metric(out_dir, result)

    if result.error:
        print(f"[WARN] {op}: {result.error}")
    print(f"[INFO] {op}: done in {elapsed:.1f}s, turns={result.num_turns}, "
          f"cost=${result.cost_usd:.4f}, limit={result.limit_hit}, "
          f"fields_present={result.fields is not None}, "
          f"try_count={result.try_count}")
    if result.try_verdicts:
        verdicts = [tv['verdict'] for tv in result.try_verdicts]
        best = max((tv['case_pass'] for tv in result.try_verdicts), default=0)
        print(f"       try summary: {verdicts}, best case_pass={best}/{result.try_verdicts[-1]['case_total']}")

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

    if with_progress:
        progress_path = out_dir / f"{op}.progress.md"
        if not progress_path.exists():
            print(f"[WARN] {op}: progress 已开但模型未写 {progress_path.name}")


async def _run_all(args: argparse.Namespace) -> None:
    progress_on = args.with_wiki and not args.no_progress
    for run in range(args.runs):
        out_dir = REPO_ROOT / "output" / args.model_name / "claude" / f"run{run}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for op in args.ops:
            try:
                progress_path = str((out_dir / f"{op}.progress.md").resolve()) if progress_on else None
                prompt = assemble_full_prompt(
                    op,
                    with_wiki=args.with_wiki,
                    wiki_mode=args.wiki_mode,
                    include_optional=not args.no_optional,
                    extra_prompts=args.extra_prompt or [],
                    with_device=args.with_device,
                    max_device_iters=args.device_iterations,
                    with_progress=progress_on,
                    progress_path=progress_path,
                    example=args.example,
                )
                device_cb = None
                if args.with_device:
                    device_cb = make_device_callback(
                        args.device_eval_url, op, args.alias, args.device_id,
                        args.device_poll_interval, args.device_eval_timeout,
                    )
                await generate_one(prompt, out_dir, op,
                                   timeout=args.timeout,
                                   with_wiki=args.with_wiki, wiki_mode=args.wiki_mode,
                                   device_callback=device_cb,
                                   max_device_iters=args.device_iterations,
                                   force=args.force,
                                   with_progress=progress_on,
                                   stall_timeout=args.stall_timeout)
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
                        help="单 op 的 SDK 总超时秒, 默认 1500; --with-device 建议提到 3600+ "
                             "(每次 try ~3-5 分钟含 perf, 5 次 + thinking + wiki 容易超 1500)")
    parser.add_argument("--with-wiki", action="store_true",
                        help="启用 AscendC Kernel Wiki 检索 (默认 --wiki-mode skill)")
    parser.add_argument("--wiki-mode", choices=("skill", "local"), default="skill")
    parser.add_argument("--example", default=DEFAULT_EXAMPLE,
                        help=f"# 示例代码 用哪个 one-shot 示例 (prompts/examples/<name>/), "
                             f"默认 {DEFAULT_EXAMPLE}; 不存在则报错")
    parser.add_argument("--no-progress", action="store_true",
                        help="关闭 wiki 反馈复盘日志 (默认: --with-wiki 时开, 落到 "
                             "<out_dir>/<op>.progress.md; 需 Write/Edit 工具权限)")
    parser.add_argument("--force", action="store_true",
                        help="覆盖已存在的 <op>.txt (默认 skip)")
    parser.add_argument("--no-optional", action="store_true",
                        help="跳过 prompts/optional/*.md 注入")
    parser.add_argument("--extra-prompt", nargs="*", default=None,
                        help="临时追加 md 文件路径 (可多个), 不动 prompts/optional/")
    parser.add_argument("--with-device", action="store_true",
                        help="启用上板反馈 loop (经 cann-eval-web 跑 try_kernel)")
    parser.add_argument("--device-iterations", type=int, default=5,
                        help="try_kernel 上限次数, 默认 5")
    parser.add_argument("--device-eval-url",
                        default=os.environ.get("CANN_EVAL_URL", "http://localhost:8765"),
                        help="cann-eval-web base URL, 默认 env CANN_EVAL_URL 或 http://localhost:8765")
    parser.add_argument("--alias", default=None,
                        help="cann-eval-web alias (--with-device 用; 不传则 fallback 到 --model-name. "
                             "决定 cann-eval-web group_id 用作多版本 tracking)")
    parser.add_argument("--device-id", type=int, default=0,
                        help="cann-eval-web 提交时占用的 NPU 卡号 (0-15), 默认 0")
    parser.add_argument("--device-poll-interval", type=float, default=5.0,
                        help="轮询 cann-eval-web job status 间隔秒, 默认 5")
    parser.add_argument("--device-eval-timeout", type=float, default=3900.0,
                        help="单次 try_kernel 等待 eval 完成超时秒, 默认 3900 (65 分钟). "
                             "需 >= 服务端 CANN_EVAL_TIMEOUT_SEC (建议 server=3600, 这里留 5min "
                             "收集余量)。关性能(CANN_EVAL_NO_PERF=true)可调小到 600")
    parser.add_argument("--stall-timeout", type=float, default=4200.0,
                        help="SDK 看门狗: 单条 stream 消息间最大间隔秒, 默认 4200 (70 分钟). "
                             "超时视为 SDK/CLI stdin/stdout 桥死锁, abort 整轮并写 "
                             "metric.error='stalled: ...'. 0 = 关闭看门狗. "
                             "必须 > --device-eval-timeout, 否则 try_kernel 阻塞等 eval "
                             "期间无 stream 消息会被误判成死锁 (开性能后 eval 更慢, 尤其要留够)")

    args = parser.parse_args()

    # --example 提前校验, 不存在直接报错 (含可用列表)
    avail_examples = list_examples()
    if args.example not in avail_examples:
        parser.error(f"--example '{args.example}' 不存在; 可用 example: {avail_examples or '(空)'}")

    # --alias fallback 到 --model-name (大多数情况两者就该同名, 避免传两个)
    if args.with_device and not args.alias:
        args.alias = args.model_name
        print(f"[INFO] --alias 未传, fallback 到 --model-name '{args.alias}'")

    # --timeout 自适应: --with-device 时, 估算 = 300 (baseline thinking)
    #                   + device_iterations * (device_eval_timeout + 60s 间隔思考).
    # "只增不减": 如果用户传的 --timeout 已经更大就保留, 估算大才调高.
    if args.with_device:
        estimated = 300 + args.device_iterations * (int(args.device_eval_timeout) + 60)
        if estimated > args.timeout:
            print(f"[INFO] --timeout {args.timeout}s < 自适应估算 {estimated}s "
                  f"({args.device_iterations} 次 try * {int(args.device_eval_timeout) + 60}s "
                  f"+ 300s baseline). 自动调高到 {estimated}s.")
            args.timeout = estimated

    print(f"Model     : {args.model_name}")
    print(f"Ops ({len(args.ops)}) : {args.ops}")
    print(f"Runs      : {args.runs}")
    print(f"Timeout   : {args.timeout}s (stall watchdog: "
          f"{args.stall_timeout if args.stall_timeout > 0 else 'OFF'}{'s' if args.stall_timeout > 0 else ''})")
    print(f"With Wiki : {args.with_wiki}" + (f" ({args.wiki_mode})" if args.with_wiki else ""))
    progress_on = args.with_wiki and not args.no_progress
    print(f"Progress  : {'ON' if progress_on else 'OFF'}"
          + (" (默认随 --with-wiki 开)" if progress_on else ""))
    print(f"With Device: {args.with_device}" +
          (f" (max_iters={args.device_iterations}, eval={args.device_eval_url}, "
           f"alias={args.alias}, device_id={args.device_id})" if args.with_device else ""))
    print(f"Optional  : {'OFF' if args.no_optional else 'ON'}"
          f"{' + ' + str(len(args.extra_prompt)) + ' extra' if args.extra_prompt else ''}")

    asyncio.run(_run_all(args))


if __name__ == "__main__":
    main()
