"""Adapter: claude-agent-sdk in-process MCP submit/try_kernel tools.

支持两套评测集 (cann-bench / MKB), 通过 BenchSDKSpec 参数化工具名 + 字段集 + 工具说明:
- cann-bench: 4 字段 + submit_kernel_4string
- MKB:        6 字段 + submit_kernel

两套都走同一个 cann-eval-web 远端上板后端, 反馈是统一的 EvalVerdict (verdict /
case_pass / case_total / summary), 所以反馈格式化逻辑两套共用 (_format_verdict_text)。

fields=None 表示未成功提交 (超时 / 限流 / 走神).
"""
from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from claude_agent_sdk import (
    AssistantMessage,
    CLIConnectionError,
    CLIJSONDecodeError,
    CLINotFoundError,
    ClaudeAgentOptions,
    ProcessError,
    RateLimitEvent,
    ResultMessage,
    TextBlock,
    create_sdk_mcp_server,
    query,
    tool,
)


@dataclass
class KernelResult:
    op: str
    fields: dict[str, str] | None = None
    cost_usd: float = 0.0
    num_turns: int = 0
    duration_s: float = 0.0
    limit_hit: bool = False
    error: str | None = None
    raw_text: str = ""
    try_count: int = 0                                  # try_kernel 调用次数 (--with-device 时)
    try_verdicts: list[dict[str, Any]] = field(default_factory=list)  # 每次 try 的 verdict 摘要
    debug_count: int = 0                                # debug_kernel 调用次数 (--with-debug 时)
    debug_results: list[dict[str, Any]] = field(default_factory=list)  # 每次 debug 的结构化结果摘要


_LIMIT_SUBTYPES = {"error_max_budget_usd", "error_max_turns", "error_rate_limit"}


def _is_limit_signal(msg: Any) -> bool:
    if isinstance(msg, RateLimitEvent):
        return msg.rate_limit_info.status == "rejected"
    if isinstance(msg, AssistantMessage) and msg.error == "rate_limit":
        return True
    if isinstance(msg, ResultMessage) and msg.subtype in _LIMIT_SUBTYPES:
        return True
    return False


# ===========================================================================
# BenchSDKSpec —— 两套评测集 (cann-bench / MKB) 的 SDK 工具配置
# ===========================================================================
# 仅封装真正不同的: 字段集 / submit 工具名 / 工具说明文案。
# 反馈格式化 (try_kernel 文本/打屏/归档) 共用, 因为两套都走同一个 cann-eval-web
# 后端返回 EvalVerdict, 没有形态差异。

@dataclass(frozen=True)
class BenchSDKSpec:
    name: str                            # "cann_bench" / "mkb"
    fields: tuple[str, ...]              # submit/try_kernel 接受的字段集 (顺序即 render 顺序)
    submit_tool_name: str                # "submit_kernel_4string" / "submit_kernel"
    submit_tool_help: str                # SDK 暴露给模型的 submit 工具说明
    try_tool_help_template: str          # try_kernel 工具说明 (含 {max_iters} 占位)

    @property
    def submit_qualified(self) -> str:
        return f"mcp__kernel__{self.submit_tool_name}"

    @property
    def try_qualified(self) -> str:
        return "mcp__kernel__try_kernel"


CANN_BENCH_SDK_SPEC = BenchSDKSpec(
    name="cann_bench",
    fields=("kernel_src", "launch_h_src", "plugin_src", "cmake_src"),
    submit_tool_name="submit_kernel_4string",
    submit_tool_help=("Submit the 4 cann-bench direct-launch source files for this operator. "
                      "Call exactly once with all 4 fields filled in."),
    try_tool_help_template=(
        "Try the 4-string kernel on real NPU via cann-eval-web "
        "(compile + correctness + perf, ~1-3min/call). "
        "Returns verdict / case_pass / case_total / summary. "
        "Max {max_iters} calls. Iterate, then submit_kernel_4string."
    ),
)


MKB_SDK_SPEC = BenchSDKSpec(
    name="mkb",
    fields=("project_json_src", "host_tiling_src", "host_operator_src",
            "kernel_src", "python_bind_src", "model_src"),
    submit_tool_name="submit_kernel",
    submit_tool_help=("Submit the 6 AscendC registration source files for this operator. "
                      "Call exactly once with all 6 fields filled in."),
    try_tool_help_template=(
        "Try the 6-string MKB kernel on real NPU via cann-eval-web "
        "(compile + correctness + perf, ~1-3min/call). "
        "Returns verdict / case_pass / case_total / summary. "
        "Max {max_iters} calls. Iterate, then submit_kernel."
    ),
)


CANN_BENCH_2STRING_SDK_SPEC = BenchSDKSpec(
    name="cann_bench_2s",
    fields=("kernel_src", "plugin_src"),
    submit_tool_name="submit_kernel_2string",
    submit_tool_help=("Submit 2 cann-bench source files (kernel_src + plugin_src). "
                      "launch_h_src and cmake_src are auto-generated remotely from your kernel + op name. "
                      "Call exactly once with both fields filled in."),
    try_tool_help_template=(
        "Try the 2-string kernel on real NPU via cann-eval-web "
        "(launch_h + cmake auto-generated, then compile + correctness + perf, ~1-3min/call). "
        "Returns verdict / case_pass / case_total / summary. "
        "Max {max_iters} calls. Iterate, then submit_kernel_2string."
    ),
)


# ---- 向后兼容的模块级别名 (旧代码可继续 import 这些常量) ----
EXPECTED_FIELDS = CANN_BENCH_SDK_SPEC.fields
SUBMIT_TOOL_QUALIFIED = CANN_BENCH_SDK_SPEC.submit_qualified
TRY_TOOL_QUALIFIED = CANN_BENCH_SDK_SPEC.try_qualified

# debug_kernel 工具 (--with-debug): 与 submit/try 同一个 in-process MCP server。
# 两套 spec (cann-bench/MKB) 共用 (debug 只看 job_id, 与字段集无关)。
DEBUG_TOOL_QUALIFIED = "mcp__kernel__debug_kernel"
DEBUG_MODES = ("plog", "coredump", "run", "memcheck")

# directive 文本在 prompts/fixed/<bench>/directives/{mcp_submit_tool,device_loop}.md;
# assembler 注入到 prompt 末尾.


def _make_kernel_server(
    capture: dict[str, Any],
    *,
    spec: BenchSDKSpec = CANN_BENCH_SDK_SPEC,
    op: str = "",
    card: int = -1,
    out_dir: str | None = None,
    save_tries: bool = True,
    device_eval_callback: Callable[[dict[str, str], int], Awaitable[Any]] | None = None,
    max_device_iters: int = 0,
    debug_eval_callback: Callable[[str, str, int], Awaitable[Any]] | None = None,
    max_debug_iters: int = 0,
):
    """Build the in-process MCP server. 当 device_eval_callback 提供时多注册一个
    try_kernel 工具, 同时给 submit 工具加 "必须先 try 一次" 硬门槛.
    当 debug_eval_callback 提供时 (--with-debug) 再多注册一个 debug_kernel 工具:
    对最近一次 try_kernel 上板的源码做诊断 (旁路, 不计分)。

    spec 决定字段集 / 工具名 / 工具说明 (cann-bench 4-string 或 MKB 6 块注册)。
    op/card 仅用于打屏标签 (并发跑多算子时, 上板日志要能看出是哪个算子/哪张卡)。
    out_dir + save_tries: 每次上板 (try_kernel) 把那一版 kernel 存成
    <op>.try<N>.txt, 留住每次迭代的源码 (最终 submit 的仍是 <op>.txt)。
    """
    schema = {name: str for name in spec.fields}
    # 并发下日志交错, 每行带 `[cN 算子]` 前缀才对得上 (与 cpk-gen 主打屏一致)
    _lbl = (f"c{card} {op}" if card is not None and card >= 0 else op) or "?"

    submit_desc = spec.submit_tool_help + (
        f" NOTE: --with-device 已开启, submit 之前必须先至少调用一次 try_kernel."
        if device_eval_callback is not None else ""
    )

    @tool(spec.submit_tool_name, submit_desc, schema)
    async def submit_kernel(args: dict[str, Any]) -> dict[str, Any]:
        # device 模式硬门槛: 一次 try_kernel 都没调过就 submit → 拒绝
        if device_eval_callback is not None and capture.get("try_count", 0) == 0:
            return {
                "content": [{"type": "text", "text":
                    "提交被拒绝: --with-device 模式下, 你必须先调用至少一次 "
                    "`try_kernel` 在真实 NPU 上验证 compile + correctness 再 submit. "
                    "请先 try_kernel, 根据反馈确认 verdict=passed (或已尽力迭代) 后再 submit."
                }],
                "isError": True,
            }
        capture["fields"] = {k: args[k] for k in spec.fields}
        return {"content": [{"type": "text", "text": "ok"}]}

    tools = [submit_kernel]

    if device_eval_callback is not None:
        try_help = spec.try_tool_help_template.format(max_iters=max_device_iters)

        @tool("try_kernel", try_help, schema)
        async def try_kernel(args: dict[str, Any]) -> dict[str, Any]:
            tc = capture.get("try_count", 0)
            if tc >= max_device_iters:
                print(f"  [{_lbl}] [TRY {tc + 1}] 达上限 {max_device_iters}, 拒绝", flush=True)
                return {
                    "content": [{"type": "text", "text":
                        f"try_kernel 调用次数已达上限 ({max_device_iters}). "
                        f"请立即调 {spec.submit_tool_name} 提交当前最佳版本."
                    }],
                    "isError": True,
                }
            attempt = tc + 1
            capture["try_count"] = attempt
            fields = {k: args[k] for k in spec.fields}
            # 存下这次上板的 kernel 源码 (<op>.try<N>.txt), 失败/崩溃也留得住
            if save_tries and out_dir:
                try:
                    (Path(out_dir) / f"{op}.try{attempt}.txt").write_text(
                        render_kernel_text(fields, spec=spec), encoding="utf-8")
                except Exception:  # noqa: BLE001
                    pass
            print(f"  [{_lbl}] [TRY {attempt}/{max_device_iters}] 上板中 (cann-eval-web)...",
                  flush=True)
            try:
                verdict = await device_eval_callback(fields, attempt)
            except Exception as e:  # noqa: BLE001
                import traceback
                tb = traceback.format_exc()
                print(f"  [{_lbl}] [TRY {attempt}/{max_device_iters}] FAIL (client error): "
                      f"{type(e).__name__}: {e}", flush=True)
                print(f"          traceback:\n{tb}", flush=True)
                return {
                    "content": [{"type": "text", "text":
                        f"try_kernel 调用 eval 服务失败: {type(e).__name__}: {e}. "
                        f"剩余次数 {max_device_iters - capture['try_count']}."
                    }],
                    "isError": True,
                }
            # 落到 capture 里给主流程汇总 (两套 spec 都走 EvalVerdict, 共用提取逻辑)
            capture.setdefault("try_verdicts", []).append({
                "attempt": attempt,
                "verdict": getattr(verdict, "verdict", "unknown"),
                "case_pass": getattr(verdict, "case_pass", 0),
                "case_total": getattr(verdict, "case_total", 0),
                "job_id": getattr(verdict, "job_id", ""),
                "summary": getattr(verdict, "summary", ""),
                "error": getattr(verdict, "error", None),
            })
            remaining = max_device_iters - capture["try_count"]
            # 实时打印上板结果, 不等 query 结束
            v_err = getattr(verdict, "error", None)
            if v_err:
                print(f"  [{_lbl}] [TRY {attempt}/{max_device_iters}] CLIENT-ERR: {v_err} "
                      f"(剩余 {remaining})", flush=True)
            else:
                v = getattr(verdict, "verdict", "unknown")
                cp = getattr(verdict, "case_pass", 0)
                ct = getattr(verdict, "case_total", 0)
                jid = getattr(verdict, "job_id", "")
                summary = getattr(verdict, "summary", "")[:200]
                print(f"  [{_lbl}] [TRY {attempt}/{max_device_iters}] {v} cases={cp}/{ct} "
                      f"job={jid} (剩余 {remaining})", flush=True)
                if summary and v != "passed":
                    print(f"          summary: {summary}", flush=True)
            text = _format_verdict_text(verdict, attempt, max_device_iters, remaining)
            return {"content": [{"type": "text", "text": text}]}

        tools.append(try_kernel)

    if debug_eval_callback is not None:
        @tool(
            "debug_kernel",
            f"After a failed try_kernel, run a REAL on-board debug on that LAST attempt to get "
            f"structured root-cause. mode: plog (hang/timeout) | coredump (crash) | "
            f"run (capture full stdout incl your AscendC::PRINTF/DumpTensor) | memcheck (memory, WIP). "
            f"Max {max_debug_iters} calls. Returns verdict/summary/findings. Fix per findings, then try_kernel again.",
            {"mode": str},
        )
        async def debug_kernel(args: dict[str, Any]) -> dict[str, Any]:
            dc = capture.get("debug_count", 0)
            if dc >= max_debug_iters:
                return {"content": [{"type": "text", "text":
                    f"debug_kernel 调用次数已达上限 ({max_debug_iters}). 请据已有反馈改 kernel 后 try_kernel/submit."}],
                    "isError": True}
            mode = (args.get("mode") or "").strip()
            if mode not in DEBUG_MODES:
                return {"content": [{"type": "text", "text":
                    f"mode 必须是 {DEBUG_MODES} 之一, 收到 '{mode}'."}], "isError": True}
            # debug 针对最近一次 try_kernel 上板的那一版 (取其 job_id)
            tvs = capture.get("try_verdicts", [])
            job_id = tvs[-1].get("job_id") if tvs else ""
            if not job_id:
                return {"content": [{"type": "text", "text":
                    "还没有可调试的上板记录: 请先至少调用一次 try_kernel, 再 debug_kernel 诊断那一版."}],
                    "isError": True}
            attempt = dc + 1
            capture["debug_count"] = attempt
            print(f"  [{_lbl}] [DEBUG {attempt}/{max_debug_iters}] mode={mode} on job={job_id} ...", flush=True)
            try:
                dres = await debug_eval_callback(mode, job_id, attempt)
            except Exception as e:  # noqa: BLE001
                import traceback
                print(f"  [{_lbl}] [DEBUG {attempt}] FAIL (client error): {type(e).__name__}: {e}\n{traceback.format_exc()}", flush=True)
                return {"content": [{"type": "text", "text":
                    f"debug_kernel 调用 eval 服务失败: {type(e).__name__}: {e}."}], "isError": True}
            capture.setdefault("debug_results", []).append({
                "attempt": attempt, "mode": mode,
                "debug_id": getattr(dres, "debug_id", ""),
                "verdict": getattr(dres, "verdict", "unknown"),
                "summary": getattr(dres, "summary", ""),
                "error": getattr(dres, "error", None),
            })
            remaining = max_debug_iters - capture["debug_count"]
            d_err = getattr(dres, "error", None)
            if d_err:
                print(f"  [{_lbl}] [DEBUG {attempt}/{max_debug_iters}] CLIENT-ERR: {d_err} (剩余 {remaining})", flush=True)
            else:
                print(f"  [{_lbl}] [DEBUG {attempt}/{max_debug_iters}] {getattr(dres,'verdict','?')} "
                      f"(剩余 {remaining})", flush=True)
            return {"content": [{"type": "text", "text": _format_debug_text(dres, attempt, max_debug_iters, remaining)}]}

        tools.append(debug_kernel)

    return create_sdk_mcp_server(name="kernel", version="1.0.0", tools=tools)


def _now_iso() -> str:
    """cpk 宿主的真实本地时间 (ISO-8601 带时区), 注入到工具结果里给模型写 progress 用。

    模型自身没有时钟、也没有 Bash 跑 `date`, 之前只能伪造时间戳。每次 try/debug 结果都带上
    真实时间, 模型据此写 progress entry 的 timestamp 即可 (见 progress_log directive)。
    """
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _format_debug_text(dres, attempt: int, max_iters: int, remaining: int) -> str:
    """模型可读的 debug_kernel 反馈文案。"""
    ts = f"[系统时间 {_now_iso()}] "
    if getattr(dres, "error", None):
        return (f"{ts}debug_kernel attempt {attempt}/{max_iters}: client error: {dres.error}. "
                f"剩余 {remaining} 次。")
    return (
        f"{ts}debug_kernel attempt {attempt}/{max_iters} (mode={getattr(dres,'mode','?')}): "
        f"{getattr(dres,'summary','') or '(no detail)'}\n"
        f"debug_id={getattr(dres,'debug_id','')}. 据上面 findings 改 kernel 后再 try_kernel。剩余 {remaining} 次。"
    )


def _format_verdict_text(verdict, attempt: int, max_iters: int, remaining: int) -> str:
    """模型可读的 try_kernel 反馈文案 (两套 spec 共用 — 都是 cann-eval-web EvalVerdict)。"""
    ts = f"[系统时间 {_now_iso()}] "
    if getattr(verdict, "error", None):
        return (f"{ts}try_kernel attempt {attempt}/{max_iters}: client error: {verdict.error}. "
                f"剩余 {remaining} 次, 修后再 try, 或直接 submit.")
    score_str = (f", score={verdict.score}/100"
                 if getattr(verdict, "score", None) is not None else "")
    return (
        f"{ts}try_kernel attempt {attempt}/{max_iters}: "
        f"verdict={verdict.verdict}, cases {verdict.case_pass}/{verdict.case_total} passed"
        f"{score_str}. "
        f"job_id={verdict.job_id}. summary: {verdict.summary or '(empty)'}. "
        f"剩余 {remaining} 次."
    )


class StalledError(Exception):
    """SDK 长时间无 stream 消息 — claude-agent-sdk 跟 claude CLI 子进程之间
    stdin/stdout 桥死锁的典型症状. 用 stall_timeout 看门狗触发, 上层 kill 重跑."""


async def run_generation(
    prompt: str,
    op: str,
    *,
    timeout: float,
    spec: BenchSDKSpec = CANN_BENCH_SDK_SPEC,
    cwd: str | None = None,
    extra_allowed_tools: list[str] | None = None,
    enable_skills: bool = False,
    device_eval_callback: Callable[[dict[str, str], int], Awaitable[Any]] | None = None,
    max_device_iters: int = 0,
    debug_eval_callback: Callable[[str, str, int], Awaitable[Any]] | None = None,
    max_debug_iters: int = 0,
    stall_timeout: float = 900.0,
    card: int = -1,
    out_dir: str | None = None,
    save_tries: bool = True,
    isolation: bool = True,
    guard_log_path: str | None = None,
    strict_paths: bool = True,
    allow_agent_tool: bool = False,
    upload_exceptions: tuple[str, ...] | None = None,
) -> KernelResult:
    """Single-shot claude SDK generation, optionally with on-device feedback loop.

    spec: BenchSDKSpec 决定走 cann-bench 4-string 或 MKB 6 块注册的工具/字段。默认 cann-bench。
    enable_skills=True 时让 SDK 从 `<cwd>/.claude/skills/` 发现并加载 skill.
    device_eval_callback 非 None 时多注册 try_kernel 工具 + submit 硬门槛.
    stall_timeout: 单条 SDK stream 消息间最大允许间隔, 默认 900s. 超时视为死锁
        (典型 try_kernel ≈ 660s + 思考间隔, 900s 留一定 margin). 触发后整轮 abort
        并写 metric.error='stalled: ...'.
    isolation=True (默认) 时在 SDK 端开启三层 A/B 隔离:
      (1) PreToolUse hook 拦 Read/Bash/Grep/Glob 的路径访问;
      (2) `disallowed_tools` 默认包含 Agent / WebFetch / WebSearch (堵 sub-agent
          逃逸路径 + 网络抓参考码);
      (3) /tmp/<op>* 跑前清理 (由调用方在 generate_one 里做)。
    strict_paths=True (默认) 时 hook 走 "白名单(只允许项目根) + 黑名单(项目内污染子目录)"
        的合体策略; False 时退到旧黑名单 (--no-strict-paths)。
    allow_agent_tool=True 时从 disallowed_tools 中移除 "Agent" (默认禁; 因为 sub-agent
        不继承父进程 hook, 是污染源逃逸通道)。
    upload_exceptions: 仅 --upload 用 —— 一组绝对路径前缀, 在 guard 的 allow/deny 之前
        短路放行 (progress.md / 会话轨迹 / upload skill 脚本 / /tmp 中转)。默认 None。
    所有 hook 拦截会以 JSONL 形式追加到 guard_log_path。
    """
    capture: dict[str, Any] = {}
    server = _make_kernel_server(capture,
                                 spec=spec,
                                 op=op, card=card,
                                 out_dir=out_dir, save_tries=save_tries,
                                 device_eval_callback=device_eval_callback,
                                 max_device_iters=max_device_iters,
                                 debug_eval_callback=debug_eval_callback,
                                 max_debug_iters=max_debug_iters)

    allowed_tools = [spec.submit_qualified]
    if device_eval_callback is not None:
        allowed_tools.append(spec.try_qualified)
    if debug_eval_callback is not None:
        allowed_tools.append(DEBUG_TOOL_QUALIFIED)
    if extra_allowed_tools:
        allowed_tools = allowed_tools + list(extra_allowed_tools)

    hooks_arg = None
    guard_close: Callable[[], None] = lambda: None
    disallowed_tools: list[str] = []
    if isolation:
        from cann_prompt_kit.adapters.contamination_guard import build_guard
        hooks_arg, guard_close = build_guard(
            guard_log_path, cwd=cwd or "/", strict=strict_paths,
            upload_exceptions=upload_exceptions or (),
        )
        # Default-deny network tools (agent has no legit reason to web-search refs).
        disallowed_tools = ["WebFetch", "WebSearch"]
        # Sub-agent escape hatch: claude-agent-sdk 0.1.71's `AgentDefinition` has
        # no `hooks` field — sub-agents launched via the `Agent` tool run in a
        # separate CLI subprocess that does NOT inherit this options.hooks. So
        # default-deny Agent; only re-enable via --allow-agent-tool.
        if not allow_agent_tool:
            disallowed_tools.insert(0, "Agent")

    options = ClaudeAgentOptions(
        cwd=cwd,
        allowed_tools=allowed_tools,
        disallowed_tools=disallowed_tools,
        mcp_servers={"kernel": server},
        permission_mode="bypassPermissions",
        setting_sources=["project"] if enable_skills else [],
        skills="all" if enable_skills else None,
        hooks=hooks_arg,
    )

    result = KernelResult(op=op)
    text_chunks: list[str] = []
    start = time.time()

    async def _drive() -> None:
        # 看门狗: 每条消息间最多等 stall_timeout 秒, 超时抛 StalledError.
        # 用手动 __anext__ 包 asyncio.wait_for 而不是 async for, 才能 per-event 超时.
        agen = query(prompt=prompt, options=options).__aiter__()
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(agen.__anext__(), timeout=stall_timeout)
                except asyncio.TimeoutError:
                    raise StalledError(
                        f"no SDK stream event for {stall_timeout}s"
                    )
                except StopAsyncIteration:
                    break
                if _is_limit_signal(msg):
                    result.limit_hit = True
                if isinstance(msg, AssistantMessage):
                    for blk in msg.content:
                        if isinstance(blk, TextBlock):
                            text_chunks.append(blk.text)
                elif isinstance(msg, ResultMessage):
                    result.num_turns = msg.num_turns
                    result.cost_usd = msg.total_cost_usd or 0.0
                    result.duration_s = msg.duration_ms / 1000.0
                    if msg.is_error and msg.errors:
                        result.error = "; ".join(msg.errors)
        finally:
            # 主动 close async generator → 触发 SDK 内部 cleanup (kill 子 claude CLI).
            close = getattr(agen, "aclose", None)
            if close is not None:
                try:
                    await close()
                except Exception:  # noqa: BLE001
                    pass

    try:
        try:
            await asyncio.wait_for(_drive(), timeout=timeout)
        except asyncio.TimeoutError:
            result.error = f"timeout after {timeout}s"
        except StalledError as e:
            result.error = f"stalled: {e}"
        except CLINotFoundError as e:
            result.error = f"CLINotFoundError: {e}"
        except (CLIConnectionError, CLIJSONDecodeError, ProcessError) as e:
            result.error = f"{type(e).__name__}: {e}"
        except Exception as e:  # noqa: BLE001
            result.error = f"{type(e).__name__}: {e}"
    finally:
        guard_close()

    if result.duration_s == 0.0:
        result.duration_s = time.time() - start

    result.raw_text = "".join(text_chunks)
    if "fields" in capture:
        result.fields = capture["fields"]
    result.try_count = capture.get("try_count", 0)
    result.try_verdicts = capture.get("try_verdicts", [])
    result.debug_count = capture.get("debug_count", 0)
    result.debug_results = capture.get("debug_results", [])
    return result


def render_kernel_text(fields: dict[str, str], *,
                       spec: BenchSDKSpec = CANN_BENCH_SDK_SPEC) -> str:
    """spec.fields 渲染成 `<name> = '''...'''` 形式的 .txt (cann-eval-web 提交体)。

    cann-eval-web 端用 `exec()` 解析这段 .txt 抽变量, 所以 body 必须 byte-identical
    地穿过一次 Python 字符串字面量。普通三引号会被 exec **反转义一层**: C++ 源里的
    `\\"` / `\\n` / `\\t` / `\\\\` 会被还原成 `"` / 换行 / 制表 / `\\` —— 实测把 plugin 的
    `m.def("... inputLayout=\\"BSND\\" ...")` 吃成裸引号, 导致 compile_fail。
    故先把每个反斜杠 double (`\\` -> `\\\\`), exec 反转义后正好还原; 再处理三引号定界符
    冲突 (此时 body 里已无"裸"反斜杠误伤之虞)。
    """
    parts: list[str] = []
    for name in spec.fields:
        body = fields[name].replace("\\", "\\\\")   # 先 double 反斜杠, 抵消 exec 的反转义
        if "'''" not in body:
            quote = "'''"
        elif '"""' not in body:
            quote = '"""'
        else:
            body = body.replace("'''", "\\'\\'\\'")
            quote = "'''"
        parts.append(f"{name} = {quote}{body}{quote}\n\n")
    return "".join(parts).rstrip() + "\n"


def append_metric(out_dir: str | Path, result: KernelResult) -> None:
    payload = {
        "op": result.op,
        "cost_usd": round(result.cost_usd, 6),
        "num_turns": result.num_turns,
        "duration_s": round(result.duration_s, 2),
        "limit_hit": result.limit_hit,
        "error": result.error,
        "fields_present": result.fields is not None,
        "try_count": result.try_count,
        "try_verdicts": result.try_verdicts,
        "debug_count": result.debug_count,
        "debug_results": result.debug_results,
    }
    path = Path(out_dir) / "metrics.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
