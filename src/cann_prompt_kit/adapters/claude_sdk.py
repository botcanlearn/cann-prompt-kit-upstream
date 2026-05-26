"""Adapter: claude-agent-sdk in-process MCP submit_kernel_4string tool.

输出契约: 模型必须经 MCP 工具 `submit_kernel_4string` 一次性提交 4 字段;
fields=None 表示未成功提交 (超时 / 限流 / 走神).
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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


EXPECTED_FIELDS = ("kernel_src", "launch_h_src", "plugin_src", "cmake_src")
SUBMIT_TOOL_QUALIFIED = "mcp__kernel__submit_kernel_4string"

# SUBMIT_TOOL_DIRECTIVE 文本在 prompts/fixed/directives/mcp_submit_tool.md;
# assembler 在 directive='mcp_submit_tool' 时自动注入到 prompt 末尾.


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


_LIMIT_SUBTYPES = {"error_max_budget_usd", "error_max_turns", "error_rate_limit"}


def _is_limit_signal(msg: Any) -> bool:
    if isinstance(msg, RateLimitEvent):
        return msg.rate_limit_info.status == "rejected"
    if isinstance(msg, AssistantMessage) and msg.error == "rate_limit":
        return True
    if isinstance(msg, ResultMessage) and msg.subtype in _LIMIT_SUBTYPES:
        return True
    return False


def _make_kernel_server(capture: dict[str, Any]):
    schema = {name: str for name in EXPECTED_FIELDS}

    @tool(
        "submit_kernel_4string",
        "Submit the 4 cann-bench direct-launch source files for this operator. "
        "Call exactly once with all 4 fields filled in.",
        schema,
    )
    async def submit_kernel_4string(args: dict[str, Any]) -> dict[str, Any]:
        capture["fields"] = {k: args[k] for k in EXPECTED_FIELDS}
        return {"content": [{"type": "text", "text": "ok"}]}

    return create_sdk_mcp_server(name="kernel", version="1.0.0", tools=[submit_kernel_4string])


async def run_generation(
    prompt: str,
    op: str,
    *,
    timeout: float,
    cwd: str | None = None,
    extra_allowed_tools: list[str] | None = None,
    enable_skills: bool = False,
) -> KernelResult:
    """Single-shot claude SDK generation (no on-device loop).

    enable_skills=True 时让 SDK 从 `<cwd>/.claude/skills/` 发现并加载 skill.
    """
    capture: dict[str, Any] = {}
    server = _make_kernel_server(capture)

    allowed_tools = [SUBMIT_TOOL_QUALIFIED]
    if extra_allowed_tools:
        allowed_tools = allowed_tools + list(extra_allowed_tools)

    options = ClaudeAgentOptions(
        cwd=cwd,
        allowed_tools=allowed_tools,
        mcp_servers={"kernel": server},
        permission_mode="bypassPermissions",
        setting_sources=["project"] if enable_skills else [],
        skills="all" if enable_skills else None,
    )

    result = KernelResult(op=op)
    text_chunks: list[str] = []
    start = time.time()

    async def _drive() -> None:
        async for msg in query(prompt=prompt, options=options):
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

    try:
        await asyncio.wait_for(_drive(), timeout=timeout)
    except asyncio.TimeoutError:
        result.error = f"timeout after {timeout}s"
    except CLINotFoundError as e:
        result.error = f"CLINotFoundError: {e}"
    except (CLIConnectionError, CLIJSONDecodeError, ProcessError) as e:
        result.error = f"{type(e).__name__}: {e}"
    except Exception as e:  # noqa: BLE001
        result.error = f"{type(e).__name__}: {e}"

    if result.duration_s == 0.0:
        result.duration_s = time.time() - start

    result.raw_text = "".join(text_chunks)
    if "fields" in capture:
        result.fields = capture["fields"]
    return result


def render_kernel_text(fields: dict[str, str]) -> str:
    """4 字段渲染成 `<name> = '''...'''` 形式的 .txt."""
    parts: list[str] = []
    for name in EXPECTED_FIELDS:
        body = fields[name]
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
    }
    path = Path(out_dir) / "metrics.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
