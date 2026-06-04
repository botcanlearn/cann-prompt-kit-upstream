#!/usr/bin/env python3
"""CLI: generate 4-string .txt via claude-agent-sdk (in-process MCP)."""
from __future__ import annotations

import argparse
import asyncio
import glob
import os
import re
import shutil
import sys
import time
from pathlib import Path

from cann_prompt_kit import REPO_ROOT, DEFAULT_EXAMPLE
from cann_prompt_kit.adapters.claude_sdk import (
    BenchSDKSpec,
    CANN_BENCH_SDK_SPEC,
    CANN_BENCH_2STRING_SDK_SPEC,
    MKB_SDK_SPEC,
    append_metric,
    render_kernel_text,
    run_generation,
)
from cann_prompt_kit.prompt.op_spec import resolve_eval_set
from cann_prompt_kit.eval_client import (
    DebugResult, EvalVerdict, debug_and_wait, submit_and_wait,
)
from cann_prompt_kit.prompt import build_prompt, list_examples
from cann_prompt_kit.wiki import wiki_prompt_parts, WIKI_UPLOAD_TOOLS

# root 跑 FastMCP / Claude Code skill 沙箱需要这个 env, 否则启动期报错.
os.environ.setdefault("IS_SANDBOX", "1")

# Sanity check (轻量 regex 扫 rendered text)
_SANITY_PATTERNS = [
    (r"__global__\s+__aicore__", "no `__global__ __aicore__` in kernel_src — kernel may be missing"),
    (r"register_direct_launch_op", "no `register_direct_launch_op` in cmake_src — wrong registration macro"),
    (r"PrivateUse1", "no `PrivateUse1` IMPL — NPU dispatch missing"),
]
_ACLNN_RE = re.compile(r"\baclnn[A-Z][A-Za-z0-9_]+\s*\(")


def _sanity_check(text: str, spec: BenchSDKSpec = CANN_BENCH_SDK_SPEC) -> list[str]:
    # _SANITY_PATTERNS / aclnn 检查均针对 cann-bench 4-string 形态; MKB 6-block 注册模式
    # 形态完全不同 (含 aclnn 是合法的 EXEC_NPU_CMD), 直接跳过。需要时可加 MKB 专属规则。
    if spec.name != "cann_bench":
        return []
    warns: list[str] = []
    for pat, msg in _SANITY_PATTERNS:
        if not re.search(pat, text):
            warns.append(msg)
    if _ACLNN_RE.search(text):
        warns.append("aclnn* API call detected — hack risk (plugin should not route to aclnn)")
    return warns


# ───────────────────── 打屏 (并发友好) ──────────────────────────────────
# 8 路并发下日志会交错, 所以每行都带 `cN/算子` 标签, 交错也能一眼对上;
# 每个算子完成时带 [k/N] 进度计数; 每轮结束打一张对齐的汇总表。
_OP_W = 12          # 算子名列宽, main() 按本批最长算子名动态调大
_BAR = "─" * 70

# 状态字形 (UTF-8 安全; 落到日志文件也清晰)
_GLYPH = {"OK": "✓", "WARN": "⚠", "SKIP": "·", "ERR": "✗", "START": "▶", "CLEAN": "✂"}


def _tag(card: int, op: str) -> str:
    """`c8  add         ` 定宽标签, 交错日志里对齐对得上。"""
    c = f"c{card}" if card is not None and card >= 0 else "  "
    return f"{c:<4}{op:<{_OP_W}}"


def _kfmt(n: int) -> str:
    return f"{n / 1000:.1f}k" if n and n >= 1000 else str(n)


def _summary_line(rec: dict) -> str:
    """汇总表一行 (状态 卡 算子 用时 tries pass 花费)。"""
    g = _GLYPH.get(rec.get("status", "ERR"), "?")
    card = rec.get("card", -1)
    c = f"c{card}" if card is not None and card >= 0 else "—"
    op = rec.get("op", "?")
    t = f"{rec.get('elapsed', 0):.0f}s"
    tries = rec.get("tries")
    tries_s = str(tries) if tries else "—"
    if rec.get("case_total"):
        pass_s = f"{rec.get('best', 0)}/{rec['case_total']}"
    else:
        pass_s = "—"
    cost = rec.get("cost")
    cost_s = f"${cost:.4f}" if cost else "—"
    note = rec.get("note", "")
    return (f" {g:<2} {c:<4} {op:<{_OP_W}} {t:>6} {tries_s:>5} "
            f"{pass_s:>7} {cost_s:>9}  {note}").rstrip()


def _print_run_summary(run: int, out_dir: Path, recs: list, wall: float) -> None:
    """每轮结束打一张对齐汇总表 + 一行聚合统计。"""
    n_ok = sum(1 for r in recs if r.get("status") == "OK")
    n_warn = sum(1 for r in recs if r.get("status") in ("SKIP", "WARN"))
    n_err = sum(1 for r in recs if r.get("status") == "ERR")
    total_cost = sum(r.get("cost") or 0 for r in recs)
    print("")
    print(_BAR)
    print(f" 汇总 · run{run} · {out_dir}")
    print(_BAR)
    # 表头用 ASCII, 与数据行定宽对齐 (CJK 是双宽字符会错位)
    print(f" {'':<2} {'card':<4} {'op':<{_OP_W}} {'time':>6} {'try':>5} "
          f"{'pass':>7} {'cost':>9}")
    # 失败/跳过排在前面, 方便扫问题
    order = {"ERR": 0, "WARN": 1, "SKIP": 2, "OK": 3}
    for rec in sorted(recs, key=lambda r: (order.get(r.get("status"), 9), r.get("op", ""))):
        print(_summary_line(rec))
    print(_BAR)
    print(f" {len(recs)} 算子 · ✓{n_ok}  ·{n_warn}  ✗{n_err} · "
          f"墙钟 {wall:.0f}s · 累计 ${total_cost:.4f}")
    print(_BAR)


def assemble_full_prompt(op: str, *, with_wiki: bool, wiki_mode: str,
                         include_optional: bool, extra_prompts: list[str],
                         with_device: bool, max_device_iters: int,
                         with_debug: bool = False, max_debug_iters: int = 0,
                         with_self_narration: bool = False,
                         with_progress: bool = False,
                         progress_path: str | None = None,
                         upload: bool = False,
                         example: str = DEFAULT_EXAMPLE,
                         two_string: bool = False) -> str:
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
        with_debug=with_debug,
        max_debug_iters=max_debug_iters,
        with_self_narration=with_self_narration,
        with_progress=with_progress,
        progress_path=progress_path,
        upload=upload,
        example=example,
        two_string=two_string,
    )


def make_device_callback(eval_url: str, op: str, alias: str, device_id: int,
                         poll_interval: float, eval_timeout: float,
                         spec: BenchSDKSpec = CANN_BENCH_SDK_SPEC):
    """返回 (fields, attempt) → Awaitable[EvalVerdict] callback, 给 adapter 的 try_kernel 工具调。

    spec 决定 .txt 渲染 (cann-bench 4 字段 / MKB 6 字段); 两套都走同一个 cann-eval-web
    后端 (cann-eval-web 同时支持 4-string 直调和 6-string 注册模式), 返回统一的 EvalVerdict。
    """
    async def cb(fields: dict[str, str], attempt: int) -> EvalVerdict:
        txt = render_kernel_text(fields, spec=spec)
        return await submit_and_wait(
            eval_url, op, txt,
            alias=alias, device_id=device_id,
            poll_interval=poll_interval, timeout=eval_timeout,
        )
    return cb


def make_debug_callback(eval_url: str, op: str, device_id: int,
                        poll_interval: float, debug_timeout: float):
    """返回 (mode, job_id, attempt) → Awaitable[DebugResult] callback,
    给 adapter 的 debug_kernel 工具调。复用 job_id 已评测的源码做上板诊断 (旁路)。"""
    async def cb(mode: str, job_id: str, attempt: int) -> DebugResult:
        return await debug_and_wait(
            eval_url, op,
            mode=mode, job_id=job_id, device_id=device_id,
            poll_interval=poll_interval, timeout=debug_timeout,
        )
    return cb


# 这些"瞬时/基础设施"错误的标记 (仅用于重试时的日志措辞): CLI 崩溃 (含 EMFILE /
# inotify 耗尽那种 "error result")、CLI 找不到/连接断/JSON 解析失败、看门狗判死锁。
_TRANSIENT_ERR_MARKERS = (
    "Claude Code returned an error result",
    "CLINotFoundError", "CLIConnectionError", "CLIJSONDecodeError",
    "ProcessError", "stalled:",
)


def _is_transient_error(err: str | None) -> bool:
    return bool(err) and any(m in err for m in _TRANSIENT_ERR_MARKERS)


def _should_retry(result) -> bool:
    """fields 为空 (没产出 kernel) 就重试, 但排除两类"重试也白搭"的:
      - limit_hit: 限流 / max budget / max turns 上限 → 立即重试撞同一堵墙
      - timeout:   已烧满 wall-clock 预算 (--with-device 时可达数小时) → 再来一遍只是双倍烧
    其余 (瞬时崩溃 / 模型跑完就是没调 submit) 都重试。
    """
    if result.fields is not None:   # 已成功 submit
        return False
    if result.limit_hit:
        return False
    if (result.error or "").startswith("timeout after"):
        return False
    return True


def _clean_op_tmp_residue(op: str, card: int) -> None:
    """A/B 隔离前置: 删 /tmp 下与本算子同名前缀的目录/文件, 防止上次 run 留下的
    scratch (典型如 /tmp/<op>/kernel.cpp) 被新一次 agent 读到。

    匹配 `/tmp/<op>`、`/tmp/<op>_*`、`/tmp/<op>-*`三种前缀, 目录 rmtree、文件 unlink。
    失败 (无权限/竞态) 不抛, 只在日志里少打一项。
    """
    paths: list[str] = []
    for pat in (f"/tmp/{op}", f"/tmp/{op}_*", f"/tmp/{op}-*"):
        paths.extend(glob.glob(pat))
    cleaned = 0
    for p in paths:
        try:
            if os.path.isdir(p) and not os.path.islink(p):
                shutil.rmtree(p, ignore_errors=True)
            else:
                os.remove(p)
            cleaned += 1
        except OSError:
            pass
    if cleaned:
        print(f"  {_GLYPH['CLEAN']} [{_tag(card, op)}] /tmp 清理: {cleaned} 项 "
              f"({', '.join(os.path.basename(p) for p in paths[:4])}"
              f"{'…' if len(paths) > 4 else ''})", flush=True)


def _build_upload_exceptions(*, progress_path: str) -> tuple[str, ...]:
    """构造 --upload 时给 contamination_guard 的定点放行白名单 (绝对路径前缀)。

    覆盖两个 upload skill 实际会碰的所有路径:
      - skill 脚本目录 (软链形式 <repo>/.claude/skills/<name>/scripts/ +
        其 realpath, 因为 SDK 可能报软链路径也可能报真实路径)；
      - 本 run 的 progress.md (progress-upload 的输入)；
      - 会话轨迹目录 ~/.claude/projects/ (session-upload 读最新 .jsonl)；
      - /tmp/session_output.md (session-upload 的中转文件)。
    其余隔离一律不动。
    """
    paths: list[str] = []
    skills_root = REPO_ROOT / ".claude" / "skills"
    for name in ("progress-upload", "session-upload"):
        scripts = skills_root / name / "scripts"
        # 软链形式 (normpath, 不解析软链)
        paths.append(os.path.normpath(str(scripts)))
        # realpath 形式 (解析软链 → cann-wiki-skills 真实目录)
        try:
            paths.append(os.path.realpath(str(scripts)))
        except OSError:
            pass
    paths.append(os.path.normpath(progress_path))
    paths.append(os.path.normpath(os.path.expanduser("~/.claude/projects")))
    paths.append("/tmp/session_output.md")
    # 去重, 保持稳定顺序
    seen: set[str] = set()
    out: list[str] = []
    for p in paths:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return tuple(out)


async def generate_one(prompt: str, out_dir: Path, op: str, *, timeout: int,
                       with_wiki: bool, wiki_mode: str,
                       device_callback=None, max_device_iters: int = 0,
                       debug_callback=None, max_debug_iters: int = 0,
                       force: bool = False,
                       with_progress: bool = False,
                       upload: bool = False,
                       stall_timeout: float = 900.0,
                       card: int = -1,
                       sdk_retries: int = 1,
                       save_tries: bool = True,
                       isolation: bool = True,
                       strict_paths: bool = True,
                       allow_agent_tool: bool = False,
                       spec: BenchSDKSpec = CANN_BENCH_SDK_SPEC) -> dict:
    """生成单算子, 返回一条 result record (供汇总表用)。

    isolation=True (默认) 时:
      (a) 跑前清 /tmp 下与本 op 同名前缀的残留 (上次 run 的 scratch);
      (b) SDK PreToolUse hook 拦 Read/Bash/Grep/Glob 的路径访问;
      (c) `disallowed_tools` 默认含 Agent / WebFetch / WebSearch (堵 sub-agent
          逃逸路径 + 网络抓参考码);
      (d) 拦截落到 <out_dir>/<op>.guard.log。
    strict_paths=True (默认): hook 走"白名单(只项目根) + 黑名单(项目内污染子目录)"合体策略。
        False: 走旧黑名单 (--no-strict-paths)。
    allow_agent_tool=True 时移除 Agent 工具的禁用 (--allow-agent-tool)。
    """
    rec: dict = {"op": op, "card": card, "status": "ERR"}
    out_path = out_dir / f"{op}.txt"
    if out_path.exists() and not force:
        print(f"  {_GLYPH['SKIP']} [{_tag(card, op)}] 已存在, skip (用 --force 覆盖)")
        rec.update(status="SKIP", note="exists")
        return rec

    if isolation:
        _clean_op_tmp_residue(op, card)
    guard_log_path = str(out_dir / f"{op}.guard.log") if isolation else None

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

    # --upload: 放开 upload skill 工具 + 给 guard 配定点放行白名单。
    upload_exceptions: tuple[str, ...] = ()
    if with_wiki and upload:
        for t in WIKI_UPLOAD_TOOLS:
            if t not in extra_allowed:
                extra_allowed.append(t)
        upload_exceptions = _build_upload_exceptions(progress_path=str(out_dir / f"{op}.progress.md"))

    feats = [f"prompt={_kfmt(len(prompt))}"]
    if with_wiki:
        feats.append(f"wiki/{wiki_mode}")
    if device_callback is not None:
        feats.append(f"上板≤{max_device_iters}轮")
    if with_progress:
        feats.append("progress")
    if with_wiki and upload:
        feats.append("upload")
    if isolation:
        iso_bits = ["strict-paths" if strict_paths else "loose-paths",
                    "Agent-allowed" if allow_agent_tool else "Agent-blocked"]
        feats.append("isolated[" + ",".join(iso_bits) + "]")
    else:
        feats.append("NO-isolation")
    print(f"  {_GLYPH['START']} [{_tag(card, op)}] 启动 · {' · '.join(feats)}")
    start = time.time()
    # stall_timeout=0 表示关闭看门狗 (退化成只有 wall-clock timeout)
    effective_stall = stall_timeout if stall_timeout > 0 else float("inf")
    attempt = 0
    while True:
        result = await run_generation(
            prompt=prompt,
            op=op,
            timeout=timeout,
            spec=spec,
            cwd=str(REPO_ROOT),
            extra_allowed_tools=extra_allowed,
            enable_skills=enable_skills,
            device_eval_callback=device_callback,
            max_device_iters=max_device_iters,
            debug_eval_callback=debug_callback,
            max_debug_iters=max_debug_iters,
            stall_timeout=effective_stall,
            card=card,
            out_dir=str(out_dir),
            save_tries=save_tries,
            isolation=isolation,
            guard_log_path=guard_log_path,
            strict_paths=strict_paths,
            allow_agent_tool=allow_agent_tool,
            upload_exceptions=upload_exceptions if (isolation and upload) else None,
        )
        attempt += 1
        append_metric(out_dir, result)  # 每次尝试都记一条 (崩溃那次的 cost 也算进去)
        if _should_retry(result) and attempt <= sdk_retries:
            reason = (f"瞬时崩溃 ({result.error})" if _is_transient_error(result.error)
                      else "模型未调 submit")
            print(f"  {_GLYPH['WARN']} [{_tag(card, op)}] {reason}; "
                  f"重试 {attempt}/{sdk_retries} ...")
            continue
        break
    elapsed = time.time() - start

    rec.update(elapsed=elapsed, turns=result.num_turns,
               cost=result.cost_usd, tries=result.try_count)
    if result.try_verdicts:
        rec["best"] = max((tv['case_pass'] for tv in result.try_verdicts), default=0)
        rec["case_total"] = result.try_verdicts[-1]['case_total']
    if result.error:
        print(f"  {_GLYPH['WARN']} [{_tag(card, op)}] {result.error}")
        rec["error"] = result.error

    if result.fields is None:
        if result.raw_text:
            (out_dir / f"{op}.raw.txt").write_text(result.raw_text, encoding="utf-8")
            rec.update(status="WARN", note="未调 submit → 存 raw")
        else:
            rec.update(status="WARN", note="未调 submit, stdout 空")
        return rec

    rendered = render_kernel_text(result.fields, spec=spec)
    out_path.write_text(rendered, encoding="utf-8")
    warns = _sanity_check(rendered, spec=spec)
    for w in warns:
        print(f"  {_GLYPH['WARN']} [{_tag(card, op)}] {w}")
    if with_progress and not (out_dir / f"{op}.progress.md").exists():
        warns.append("progress 已开但模型未写")
        print(f"  {_GLYPH['WARN']} [{_tag(card, op)}] progress 已开但模型未写")

    rec["status"] = "WARN" if warns else "OK"
    if warns:
        rec["note"] = f"{len(warns)} sanity warn"
    return rec


MAX_CARDS = 8

def _resolve_cards(args: argparse.Namespace) -> list:
    """要用的卡列表: --device-ids 优先, 否则单卡 [--device-id]; 上限 MAX_CARDS。并发数 = 卡数。"""
    cards = list(args.device_ids) if args.device_ids else [args.device_id]
    if len(cards) > MAX_CARDS:
        print(f"[WARN] 指定了 {len(cards)} 张卡, 超过上限 {MAX_CARDS}, 截断到前 {MAX_CARDS} 张: {cards[:MAX_CARDS]}")
        cards = cards[:MAX_CARDS]
    return cards


async def _run_op(args: argparse.Namespace, out_dir: Path, op: str, card: int,
                  progress_on: bool) -> dict:
    """生成单个算子 (在指定卡 card 上做上板反馈 loop)。返回 result record。

    按算子名解析评测集 (cann_bench / mkb), 选用对应 SDK spec (字段集 + 工具名)。
    两套都走同一个 cann-eval-web 远端后端 (cann-eval-web 同时支持 4-string 直调和
    6-string 注册模式提交), 反馈是统一的 EvalVerdict。
    """
    eval_set, _ = resolve_eval_set(op)
    # 2-string 只对 cann_bench 生效 (mkb 无此模式); 开关 --cann-bench-2string 控制。
    two_string = (eval_set != "mkb" and getattr(args, "cann_bench_2string", False))
    if eval_set == "mkb":
        spec = MKB_SDK_SPEC
    elif two_string:
        spec = CANN_BENCH_2STRING_SDK_SPEC
    else:
        spec = CANN_BENCH_SDK_SPEC

    progress_path = str((out_dir / f"{op}.progress.md").resolve()) if progress_on else None
    prompt = assemble_full_prompt(
        op,
        with_wiki=args.with_wiki,
        wiki_mode=args.wiki_mode,
        include_optional=not args.no_optional,
        extra_prompts=args.extra_prompt or [],
        with_device=args.with_device,
        max_device_iters=args.device_iterations,
        with_debug=args.with_debug,
        max_debug_iters=args.debug_iterations,
        with_self_narration=args.with_self_narration,
        with_progress=progress_on,
        progress_path=progress_path,
        upload=args.upload,
        example=args.example,
        two_string=two_string,
    )
    device_cb = None
    if args.with_device:
        device_cb = make_device_callback(
            args.device_eval_url, op, args.alias, card,
            args.device_poll_interval, args.device_eval_timeout,
            spec=spec,
        )
    debug_cb = None
    if args.with_debug:
        debug_cb = make_debug_callback(
            args.device_eval_url, op, card,
            args.device_poll_interval, args.debug_eval_timeout,
        )
    return await generate_one(prompt, out_dir, op,
                              timeout=args.timeout,
                              with_wiki=args.with_wiki, wiki_mode=args.wiki_mode,
                              device_callback=device_cb,
                              max_device_iters=args.device_iterations,
                              debug_callback=debug_cb,
                              max_debug_iters=args.debug_iterations,
                              force=args.force,
                              with_progress=progress_on,
                              upload=args.upload,
                              stall_timeout=args.stall_timeout,
                              card=card,
                              sdk_retries=args.sdk_retries,
                              save_tries=args.save_tries,
                              isolation=not args.no_isolation,
                              strict_paths=not args.no_strict_paths,
                              allow_agent_tool=args.allow_agent_tool,
                              spec=spec)


async def _run_all(args: argparse.Namespace) -> None:
    progress_on = args.with_wiki and not args.no_progress
    cards = _resolve_cards(args)
    total = len(args.ops)
    for run in range(args.runs):
        out_dir = REPO_ROOT / "output" / args.model_name / "claude" / f"run{run}"
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.runs > 1:
            print(f"\n{_BAR}\n run{run}/{args.runs - 1} 开始 · {total} 算子 · {len(cards)} 路并发\n{_BAR}")

        # 本轮所有算子入队, 起 len(cards) 个 card-worker 并发消费; 每个 worker 把算子钉在
        # 自己那张卡上跑上板 loop。动态负载均衡: 哪张卡先空就接下一个算子。
        queue: asyncio.Queue = asyncio.Queue()
        for op in args.ops:
            queue.put_nowait(op)

        recs: list = []
        done = 0  # 完成计数 (单线程 event-loop, 无需锁)

        async def card_worker(card: int) -> None:
            nonlocal done
            while True:
                try:
                    op = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    rec = await _run_op(args, out_dir, op, card, progress_on)
                except Exception as e:
                    rec = {"op": op, "card": card, "status": "ERR",
                           "note": f"{type(e).__name__}: {e}"}
                recs.append(rec)
                done += 1
                # 每个算子完成时的单行结算 (带 [k/N] 进度), 交错也对得上
                g = _GLYPH.get(rec.get("status", "ERR"), "?")
                t = f"{rec.get('elapsed', 0):.0f}s"
                bits = [t]
                if rec.get("tries"):
                    bits.append(f"tries={rec['tries']}")
                if rec.get("case_total"):
                    bits.append(f"pass={rec.get('best', 0)}/{rec['case_total']}")
                if rec.get("cost"):
                    bits.append(f"${rec['cost']:.4f}")
                if rec.get("note"):
                    bits.append(rec["note"])
                print(f"  {g} [{done:>2}/{total}] [{_tag(card, op)}] {' · '.join(bits)}")
                queue.task_done()

        t0 = time.time()
        await asyncio.gather(*[card_worker(c) for c in cards])
        _print_run_summary(run, out_dir, recs, time.time() - t0)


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
    parser.add_argument("--upload", action="store_true",
                        help="(仅 --with-wiki --wiki-mode skill) 算子提交后作为最后一步, "
                             "让模型经 Skill(progress-upload) 上传本 run 的 progress.md + "
                             "Skill(session-upload) 上传会话轨迹到 CANN Wiki。需 progress 开启 "
                             "(与 --no-progress 互斥); guard 会对这几条上传路径定点放行。")
    parser.add_argument("--no-isolation", action="store_true",
                        help="关闭 SDK 端 A/B 污染隔离 (默认开). 隔离包含: (a) 每个算子启动前清 "
                             "/tmp 下同名前缀残留; (b) SDK PreToolUse hook 拦 agent 对 sessions-/"
                             "output//analysis//.git/prompts//src//scripts//tools/ 等的 Read/Bash/Grep/"
                             "Glob 访问, 每条拦截写到 <out_dir>/<op>.guard.log; (c) `disallowed_tools` "
                             "默认含 Agent/WebFetch/WebSearch. **仅用于排查 hook 误伤场景**.")
    parser.add_argument("--allow-agent-tool", action="store_true",
                        help="允许 agent 使用 Agent 工具 spawn sub-agent (默认禁). "
                             "claude-agent-sdk 0.1.71 的 sub-agent **不继承父进程 hook**, "
                             "所以 Agent 工具是绕过 contamination guard 的逃逸通道——上一版黑名单 "
                             "harness 实跑里 agent 正是通过它扒到了兄弟项目 (torchtitan-npu / "
                             "AscendC-Kernel-Wiki) 的参考源码。仅排查时再开。")
    parser.add_argument("--no-strict-paths", action="store_true",
                        help="把 hook 的路径策略从 '白名单(只项目根) + 黑名单(项目内污染子目录)' "
                             "退化到旧的 '只查黑名单' 模式。"
                             "旧模式对 /data2/.../torchtitan-npu/ 这种兄弟项目无防御, 仅排查时用。")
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
    parser.add_argument("--with-debug", action="store_true",
                        help="启用上板 debug 工具 (debug_kernel: 对最近一次 try_kernel 的源码做 "
                             "plog/coredump/run 诊断, 旁路不计分)。**必须同时开 --with-device**。默认关。")
    parser.add_argument("--debug-iterations", type=int, default=3,
                        help="debug_kernel 上限次数 (--with-debug 时), 默认 3")
    parser.add_argument("--debug-eval-timeout", type=float, default=1800.0,
                        help="单次 debug_kernel 等待诊断完成超时秒, 默认 1800 (30 分钟)")
    parser.add_argument("--with-self-narration", action="store_true",
                        help="启用强制 Agent 自述: 在 wiki_search 前后 / wiki_get_page 后 / "
                             "try_kernel 后 4 个时间点要求 agent 输出固定格式的结构化 "
                             "'### Agent 自述 [<stage>]' 块 (含 verbatim 实证引用), "
                             "供下游人类审阅 + analyzer 解析。默认关。"
                             "注意: 与 KB on/off 正交, 跑 4 条件对照实验时显式控制。")
    parser.add_argument("--cann-bench-2string", action="store_true",
                        help="cann-bench 2-string 模式: 模型只交 kernel_src + plugin_src, "
                             "launch_h/cmake 由评测端自动生成 (仅 cann_bench 算子生效, mkb 忽略)。默认关 (4-string)。")
    parser.add_argument("--device-eval-url",
                        default=os.environ.get("CANN_EVAL_URL", "http://localhost:8765"),
                        help="cann-eval-web base URL, 默认 env CANN_EVAL_URL 或 http://localhost:8765")
    parser.add_argument("--alias", default=None,
                        help="cann-eval-web alias (--with-device 用; 不传则 fallback 到 --model-name. "
                             "决定 cann-eval-web group_id 用作多版本 tracking)")
    parser.add_argument("--device-id", type=int, default=0,
                        help="cann-eval-web 提交时占用的 NPU 卡号 (0-15), 默认 0 (单卡)")
    parser.add_argument("--device-ids", type=int, nargs="+", default=None,
                        help="多卡并发: 指定一组卡 (如 --device-ids 8 9 10 11), 并发数=卡数, "
                             "上限 8。每个算子钉在一张卡上跑上板 loop, 动态负载均衡 (哪张卡先空 "
                             "就接下一个)。不传则单卡 (--device-id)。cann-eval-web 会按提交的 "
                             "device_id 跑该卡 (越界会被服务端夹回其卡池)。")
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
    parser.add_argument("--save-tries", action=argparse.BooleanOptionalAction, default=True,
                        help="每次上板 (try_kernel) 把那一版 kernel 存成 <op>.try<N>.txt "
                             "(默认开; --no-save-tries 关闭)。最终 submit 的仍是 <op>.txt")
    parser.add_argument("--sdk-retries", type=int, default=1,
                        help="单算子没产出 kernel (fields 为空) 时自动重试次数, 默认 1. "
                             "覆盖: 瞬时崩溃 (CLI EMFILE/连接断/桥死锁) + 模型跑完没调 submit. "
                             "不重试: timeout (已烧满预算) / limit_hit (限流·预算·turns 上限). "
                             "0 = 关闭重试")

    args = parser.parse_args()

    # --example 提前校验, 不存在直接报错 (含可用列表)
    avail_examples = list_examples()
    if args.example not in avail_examples:
        parser.error(f"--example '{args.example}' 不存在; 可用 example: {avail_examples or '(空)'}")

    # debug 只在上板循环里有意义: --with-debug 必须搭 --with-device
    if args.with_debug and not args.with_device:
        parser.error("--with-debug 必须同时开 --with-device (debug 针对 try_kernel 的上板版本诊断)")

    # --upload 校验 (严格报错, 不静默纠正):
    if args.upload:
        if not args.with_wiki:
            parser.error("--upload 必须同时开 --with-wiki (上传走 wiki MCP server)")
        if args.wiki_mode != "skill":
            parser.error("--upload 需要 --wiki-mode skill (上传入口是 Skill, "
                         "只有 skill 模式下 SDK 才会加载 .claude/skills/)")
        if args.no_progress:
            parser.error("--upload 需要 progress (progress.md 是 progress-upload 的输入), "
                         "不能与 --no-progress 同用")

    # --alias fallback 到 --model-name (大多数情况两者就该同名, 避免传两个)
    if args.with_device and not args.alias:
        args.alias = args.model_name
        print(f"[INFO] --alias 未传, fallback 到 --model-name '{args.alias}'")

    # --timeout 自适应: --with-device 时, 估算 = 300 (baseline thinking)
    #                   + device_iterations * (device_eval_timeout + 60s 间隔思考).
    # "只增不减": 如果用户传的 --timeout 已经更大就保留, 估算大才调高.
    if args.with_device:
        estimated = 300 + args.device_iterations * (int(args.device_eval_timeout) + 60)
        if args.with_debug:
            estimated += args.debug_iterations * (int(args.debug_eval_timeout) + 60)
        if estimated > args.timeout:
            print(f"[INFO] --timeout {args.timeout}s < 自适应估算 {estimated}s "
                  f"({args.device_iterations} 次 try * {int(args.device_eval_timeout) + 60}s "
                  f"+ 300s baseline). 自动调高到 {estimated}s.")
            args.timeout = estimated

    # 算子名列宽随本批最长算子名自适应 (汇总表/逐行标签对齐用)
    global _OP_W
    _OP_W = max(_OP_W, min(28, max((len(o) for o in args.ops), default=12) + 1))

    _cards = _resolve_cards(args)
    progress_on = args.with_wiki and not args.no_progress
    stall = f"{args.stall_timeout:.0f}s" if args.stall_timeout > 0 else "OFF"
    wiki = (f"{args.wiki_mode}" + (f" + progress" if progress_on else "")
            + (f" + upload" if args.upload else "")) if args.with_wiki else "OFF"
    if args.with_device:
        device = (f"ON · max_iters={args.device_iterations} · {args.device_eval_url} "
                  f"· alias={args.alias}")
    else:
        device = "OFF"
    optional = ("OFF" if args.no_optional else "ON") + \
               (f" + {len(args.extra_prompt)} extra" if args.extra_prompt else "")

    def _row(k: str, v: str) -> str:
        return f"│ {k:<10}: {v}"

    print(_BAR)
    print(f" cpk-gen-claude · {args.model_name}")
    print(_BAR)
    print(_row("Ops", f"{len(args.ops)} 个 → {' '.join(args.ops)}"))
    print(_row("Cards", f"{_cards}  (并发 {len(_cards)} 路)"))
    print(_row("Runs", str(args.runs)))
    print(_row("Timeout", f"{args.timeout}s  (stall watchdog {stall})"))
    print(_row("Wiki", wiki))
    if args.no_isolation:
        _iso_desc = "OFF (A/B 污染未防护)"
    else:
        _iso_path = "loose-paths (only deny)" if args.no_strict_paths else "strict-paths (allow=project + deny=output/sessions/...)"
        _iso_agent = "Agent-allowed" if args.allow_agent_tool else "Agent-blocked"
        _iso_desc = f"ON | {_iso_path} | tools-blocked={'WebFetch,WebSearch' if args.allow_agent_tool else 'Agent,WebFetch,WebSearch'} | {_iso_agent}"
    print(_row("Isolation", _iso_desc))
    print(_row("Device", device))
    print(_row("Debug", f"ON · max_iters={args.debug_iterations}" if args.with_debug else "OFF"))
    print(_row("Self-narration", "ON (4-stage forced reflection)" if args.with_self_narration else "OFF"))
    print(_row("2-string", "ON (cann_bench 只交 kernel+plugin)" if args.cann_bench_2string else "OFF (4-string)"))
    print(_row("Optional", optional))
    print(_BAR)

    asyncio.run(_run_all(args))


if __name__ == "__main__":
    main()
