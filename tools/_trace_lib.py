"""
Shared library for trace visualization scripts (compare_trace.py, view_trace.py).

Parses agent trajectory markdown files, groups events into timeline nodes,
computes per-file unified_diff between try_kernels, and provides HTML rendering
primitives (CSS, JS, per-node renderer).

Pure standard-library Python. Content is preserved byte-for-byte in details;
JSON pretty-printing is purely for display.
"""

from __future__ import annotations

import difflib
import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


# ============================================================
# 1. MARKDOWN PARSER
# ============================================================

_SECTION_SPLIT_RE = re.compile(r"(?m)^---\s*$")
_HEADER_RE = re.compile(r"^##\s+(User|Assistant)\b(?:\s*\((?P<meta>[^)]*)\))?\s*$", re.M)
_TOOL_RE = re.compile(r"^\*\*Tool:\s*(?P<name>[^\*\n]+?)\*\*\s*$", re.M)
_INPUT_FENCE_OPEN_RE = re.compile(
    r"^\*\*Input:\*\*\s*\n```(?P<lang>[a-zA-Z0-9_-]*)\s*\n", re.M
)
_TOOL_RESULT_FENCE_OPEN_RE = re.compile(
    r"^\*\*Tool Result:\*\*\s*\n```(?P<lang>[a-zA-Z0-9_-]*)\s*\n", re.M
)


@dataclass
class RawEvent:
    """One markdown section, parsed."""

    role: str  # 'user' | 'assistant' | 'meta'
    meta: str = ""
    kind: str = "text"  # 'text' | 'tool_call' | 'tool_result' | 'doc_header'
    text: str = ""
    tool: str = ""
    input_raw: str = ""
    input_json: Optional[Any] = None
    result_raw: str = ""
    src_offset: int = 0


def _extract_fenced_block(text: str, open_match: re.Match) -> tuple[str, int]:
    start = open_match.end()
    close_re = re.compile(r"(?m)^```\s*$")
    m = close_re.search(text, pos=start)
    if not m:
        return text[start:].rstrip(), len(text)
    content = text[start : m.start()]
    if content.endswith("\n"):
        content = content[:-1]
    return content, m.end()


def parse_trajectory(path: Path) -> list[RawEvent]:
    """Parse a trajectory markdown file into a list of RawEvent."""
    src = path.read_text(encoding="utf-8")
    first_header = _HEADER_RE.search(src)
    if first_header is None:
        return []
    doc_header_text = src[: first_header.start()].strip()
    body = src[first_header.start() :]
    parts = _SECTION_SPLIT_RE.split(body)

    events: list[RawEvent] = []
    if doc_header_text:
        events.append(
            RawEvent(role="meta", kind="doc_header", text=doc_header_text, src_offset=0)
        )

    cursor = first_header.start()
    for part in parts:
        stripped = part.strip()
        if not stripped:
            cursor += len(part) + 3
            continue
        header = _HEADER_RE.search(part)
        if header is None:
            cursor += len(part) + 3
            continue

        role_str = header.group(1).lower()
        meta_str = header.group("meta") or ""
        after_header = part[header.end() :].lstrip("\n")

        tool_match = _TOOL_RE.search(after_header)
        result_match = _TOOL_RESULT_FENCE_OPEN_RE.search(after_header)

        if role_str == "assistant" and tool_match:
            tool_name = tool_match.group("name").strip()
            input_match = _INPUT_FENCE_OPEN_RE.search(after_header, pos=tool_match.end())
            input_raw = ""
            input_json: Optional[Any] = None
            if input_match:
                input_raw, _ = _extract_fenced_block(after_header, input_match)
                stripped_in = input_raw.lstrip()
                if stripped_in.startswith("{") or stripped_in.startswith("["):
                    try:
                        input_json = json.loads(input_raw)
                    except json.JSONDecodeError:
                        input_json = None
            prose_before = after_header[: tool_match.start()].strip()
            if prose_before:
                events.append(
                    RawEvent(
                        role="assistant", meta=meta_str, kind="text",
                        text=prose_before, src_offset=cursor,
                    )
                )
            events.append(
                RawEvent(
                    role="assistant", meta=meta_str, kind="tool_call",
                    tool=tool_name, input_raw=input_raw, input_json=input_json,
                    src_offset=cursor,
                )
            )
        elif role_str == "user" and result_match:
            result_raw, _ = _extract_fenced_block(after_header, result_match)
            events.append(
                RawEvent(
                    role="user", meta=meta_str, kind="tool_result",
                    result_raw=result_raw, src_offset=cursor,
                )
            )
        else:
            events.append(
                RawEvent(
                    role=role_str, meta=meta_str, kind="text",
                    text=after_header.strip(), src_offset=cursor,
                )
            )
        cursor += len(part) + 3

    return events


# ============================================================
# 2. EVENT → TIMELINE NODE GROUPING
# ============================================================

_WIKI_SEARCH = "mcp__cann-wiki__wiki_search"
_WIKI_GET_PAGE = "mcp__cann-wiki__wiki_get_page"
_TRY_KERNEL = "mcp__kernel__try_kernel"
_SUBMIT_KERNEL = "mcp__kernel__submit_kernel_4string"
_SUBMIT_KERNEL_ALT = "mcp__kernel__submit_kernel"  # MKB 6-string variant
_SUBMIT_KERNEL_2 = "mcp__kernel__submit_kernel_2string"  # 2-string variant

# Tools that get their own rich rendering (specific kinds).
_RICH_TOOLS = {
    _WIKI_SEARCH, _WIKI_GET_PAGE,
    _TRY_KERNEL, _SUBMIT_KERNEL, _SUBMIT_KERNEL_ALT, _SUBMIT_KERNEL_2,
    "Write", "Edit",
}

# Recognize the agent's structured self-narration blocks emitted when
# `--with-self-narration` is on. `re.M` so the `^`-anchored header also matches
# mid-message (the agent often writes a lead-in sentence like "我先查询知识库…"
# BEFORE the `### Agent 自述 [...]` header in the same assistant message); the
# captured `stage` becomes part of the node title.
_SELF_NARRATION_RE = re.compile(
    r"^###\s+Agent\s+自述\s+\[(pre_query|post_search|post_pages|post_try)\]",
    re.M,
)


def _segment_self_narration(text: str) -> list[tuple[str, Optional[str]]]:
    """Split one assistant text block into ordered segments around self-narration
    headers. Returns [(segment_text, stage_or_None), ...]: stage=None marks ordinary
    prose, a non-None stage marks a `### Agent 自述 [stage]` block (header through to
    the next header / end). Leading prose before the first header (the common
    "我先查询知识库…" lead-in) is kept as its own prose segment, so the self-narration
    still renders as an INDEPENDENT node instead of being swallowed by the prose."""
    matches = list(_SELF_NARRATION_RE.finditer(text))
    if not matches:
        return [(text, None)]
    segs: list[tuple[str, Optional[str]]] = []
    pre = text[: matches[0].start()]
    if pre.strip():
        segs.append((pre, None))
    for idx, m in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        segs.append((text[m.start():end], m.group(1)))
    return segs


@dataclass
class Node:
    """A timeline display node."""

    kind: str
    title: str
    summary: str
    details: dict
    sync_idx: int = -1
    is_sync: bool = False


def build_nodes(events: list[RawEvent]) -> list[Node]:
    """Convert raw events into a list of display nodes.

    Every assistant tool call becomes a node (no omissions). The wiki_search /
    wiki_get_page / try_kernel / submit_kernel nodes also absorb the immediately
    following tool_result (and, for try_kernel, the next assistant text as
    "reaction"). Unknown tools fall back to a compact "generic_tool" node.
    """
    nodes: list[Node] = []
    seen_initial_task = False
    i = 0
    while i < len(events):
        ev = events[i]

        if ev.kind == "doc_header":
            i += 1
            continue

        if ev.role == "user" and ev.kind == "text":
            # First user-text section in the trace is the task description.
            # Any later user-text section is a system message (e.g. system-reminder
            # injected mid-conversation) — render as its own dim kind.
            if not seen_initial_task:
                seen_initial_task = True
                nodes.append(
                    Node(
                        kind="initial_task",
                        title="Task",
                        summary=_first_line(ev.text, 100),
                        details={"text": ev.text},
                    )
                )
            else:
                nodes.append(
                    Node(
                        kind="user_text",
                        title="User",
                        summary=_first_line(ev.text, 140),
                        details={"text": ev.text},
                    )
                )
            i += 1
            continue

        if ev.kind == "tool_call":
            tool = ev.tool

            if tool == _WIKI_SEARCH:
                result_raw, i = _consume_result(events, i)
                query = _safe_get(ev.input_json, "query", "")
                phase = _safe_get(ev.input_json, "phase", "")
                nodes.append(
                    Node(
                        kind="wiki_search", title="wiki_search",
                        summary=(f"[{phase}] " if phase else "") + _first_line(query, 140),
                        details={
                            "input_raw": ev.input_raw,
                            "input_json": ev.input_json,
                            "result_raw": result_raw,
                        },
                    )
                )
                continue

            if tool == _WIKI_GET_PAGE:
                result_raw, i = _consume_result(events, i)
                ids = _safe_get(ev.input_json, "ids", [])
                ids_str = ", ".join(ids) if isinstance(ids, list) else str(ids)
                nodes.append(
                    Node(
                        kind="wiki_get_page", title="wiki_get_page",
                        summary=_first_line(ids_str, 140),
                        details={
                            "input_raw": ev.input_raw,
                            "input_json": ev.input_json,
                            "result_raw": result_raw,
                        },
                    )
                )
                continue

            if tool in (_TRY_KERNEL, _SUBMIT_KERNEL, _SUBMIT_KERNEL_ALT, _SUBMIT_KERNEL_2):
                result_raw, i = _consume_result(events, i)
                # absorb following assistant text as reaction — but STOP at a
                # `### Agent 自述 [post_try]` header so the structured self-narration
                # gets its own node (it's the most important attribution signal).
                reaction = ""
                while i < len(events) and events[i].role == "assistant" and events[i].kind == "text":
                    # Stop before a message that contains a self-narration block
                    # (even after a lead-in sentence) so post_try renders standalone.
                    if _SELF_NARRATION_RE.search(events[i].text):
                        break
                    if reaction:
                        reaction += "\n\n"
                    reaction += events[i].text
                    i += 1
                code = {
                    "kernel_src": _safe_get(ev.input_json, "kernel_src", ""),
                    "launch_h_src": _safe_get(ev.input_json, "launch_h_src", ""),
                    "plugin_src": _safe_get(ev.input_json, "plugin_src", ""),
                    "cmake_src": _safe_get(ev.input_json, "cmake_src", ""),
                }
                verdict, score, summary_line = _parse_try_kernel_result(result_raw)
                kind = "try_kernel" if tool == _TRY_KERNEL else "submit_kernel"
                title = "try_kernel" if tool == _TRY_KERNEL else tool.split("__")[-1]
                nodes.append(
                    Node(
                        kind=kind, title=title, summary=summary_line,
                        details={
                            "input_raw": ev.input_raw, "code": code,
                            "result_raw": result_raw, "reaction": reaction,
                            "verdict": verdict, "score": score,
                        },
                        is_sync=True,
                    )
                )
                continue

            if tool == "Write":
                result_raw, i = _consume_result(events, i)
                fp = _safe_get(ev.input_json, "file_path", "")
                content = _safe_get(ev.input_json, "content", "")
                nodes.append(
                    Node(
                        kind="write", title="Write", summary=fp,
                        details={
                            "file_path": fp, "content": content,
                            "input_raw": ev.input_raw, "result_raw": result_raw,
                        },
                    )
                )
                continue

            if tool == "Edit":
                result_raw, i = _consume_result(events, i)
                fp = _safe_get(ev.input_json, "file_path", "")
                old_s = _safe_get(ev.input_json, "old_string", "")
                new_s = _safe_get(ev.input_json, "new_string", "")
                nodes.append(
                    Node(
                        kind="edit", title="Edit",
                        summary=f"{fp}  —  {_first_line(old_s, 80)}",
                        details={
                            "file_path": fp, "old_string": old_s, "new_string": new_s,
                            "input_raw": ev.input_raw, "result_raw": result_raw,
                        },
                    )
                )
                continue

            # GENERIC TOOL FALLBACK (Bash / Read / Grep / Glob / TodoWrite / Skill /
            # Agent / ToolSearch / WebFetch / WebSearch / NotebookEdit / etc.)
            result_raw, i = _consume_result(events, i)
            summary = _generic_tool_summary(tool, ev.input_json, ev.input_raw)
            nodes.append(
                Node(
                    kind="generic_tool", title=tool, summary=summary,
                    details={
                        "tool_name": tool,
                        "input_raw": ev.input_raw, "input_json": ev.input_json,
                        "result_raw": result_raw,
                    },
                )
            )
            continue

        if ev.role == "assistant" and ev.kind == "text":
            if ev.text.strip():
                # One assistant message may hold a lead-in sentence + a
                # `### Agent 自述 [...]` block; split so the self-narration renders
                # as its own node instead of being wrapped inside the prose.
                for seg_text, stage in _segment_self_narration(ev.text):
                    seg_stripped = seg_text.strip()
                    if not seg_stripped:
                        continue
                    if stage is not None:
                        nodes.append(
                            Node(
                                kind="self_narration",
                                title=f"🤖 Agent 自述 [{stage}]",
                                summary=_first_line(seg_stripped, 140),
                                details={"text": seg_text, "stage": stage},
                            )
                        )
                    else:
                        nodes.append(
                            Node(
                                kind="assistant_text", title="Agent",
                                summary=_first_line(seg_stripped, 140),
                                details={"text": seg_text},
                            )
                        )
            i += 1
            continue

        # Stray tool_result without a call etc.
        i += 1

    sync_idx = 0
    for n in nodes:
        n.sync_idx = sync_idx
        if n.is_sync:
            sync_idx += 1
    return nodes


def _consume_result(events: list[RawEvent], i: int) -> tuple[str, int]:
    """If the next event is a tool_result, return its raw text and advance i past
    BOTH events. Otherwise just advance past the current call."""
    if i + 1 < len(events) and events[i + 1].kind == "tool_result":
        return events[i + 1].result_raw, i + 2
    return "", i + 1


def _generic_tool_summary(tool: str, input_json: Any, input_raw: str) -> str:
    """One-line headline for a generic tool. Per-tool best-effort field extraction."""
    if not isinstance(input_json, dict):
        return _first_line(input_raw, 140)
    if tool == "Bash":
        cmd = input_json.get("command", "")
        desc = input_json.get("description", "")
        return _first_line(cmd, 140) + (f"   ({desc})" if desc else "")
    if tool == "Read":
        fp = input_json.get("file_path", "")
        bits = [fp]
        if "offset" in input_json:
            bits.append(f"offset={input_json['offset']}")
        if "limit" in input_json:
            bits.append(f"limit={input_json['limit']}")
        return "  ".join(str(x) for x in bits if x)
    if tool == "Grep":
        pat = input_json.get("pattern", "")
        path = input_json.get("path", "")
        glob = input_json.get("glob", "")
        bits = [f"/{pat}/" if pat else ""]
        if path:
            bits.append(f"in {path}")
        if glob:
            bits.append(f"glob={glob}")
        return "  ".join(b for b in bits if b)
    if tool == "Glob":
        return input_json.get("pattern", "")
    if tool == "TodoWrite":
        todos = input_json.get("todos", [])
        if isinstance(todos, list):
            return f"{len(todos)} todos: " + _first_line(
                "; ".join(str(t.get("content") or t.get("activeForm") or "") for t in todos[:3]),
                120,
            )
        return _first_line(input_raw, 140)
    if tool == "Skill":
        return input_json.get("skill", "")
    if tool == "Agent":
        st = input_json.get("subagent_type", "")
        desc = input_json.get("description", "")
        return (f"[{st}] " if st else "") + desc
    if tool == "ToolSearch":
        return input_json.get("query", "")
    if tool in ("WebFetch", "WebSearch"):
        return input_json.get("url", "") or input_json.get("query", "")
    if tool == "NotebookEdit":
        return input_json.get("notebook_path", "")
    # Fallback: first-line of the raw JSON.
    return _first_line(input_raw, 140)


# ============================================================
# 3. ALIGNMENT (used by compare_trace.py)
# ============================================================

@dataclass
class Phase:
    pre_left: list[Node] = field(default_factory=list)
    pre_right: list[Node] = field(default_factory=list)
    sync_left: Optional[Node] = None
    sync_right: Optional[Node] = None


def align_traces(nodes_left: list[Node], nodes_right: list[Node]) -> list[Phase]:
    pl = _split_into_phases(nodes_left)
    pr = _split_into_phases(nodes_right)
    out: list[Phase] = []
    for i in range(max(len(pl), len(pr))):
        l_pre, l_sync = pl[i] if i < len(pl) else ([], None)
        r_pre, r_sync = pr[i] if i < len(pr) else ([], None)
        out.append(Phase(pre_left=l_pre, pre_right=r_pre, sync_left=l_sync, sync_right=r_sync))
    return out


def _split_into_phases(nodes: list[Node]) -> list[tuple[list[Node], Optional[Node]]]:
    phases: list[tuple[list[Node], Optional[Node]]] = []
    cur: list[Node] = []
    for n in nodes:
        if n.is_sync:
            phases.append((cur, n))
            cur = []
        else:
            cur.append(n)
    if cur:
        phases.append((cur, None))
    return phases


# ============================================================
# 4. DIFF
# ============================================================

FILE_KEYS = ["kernel_src", "launch_h_src", "plugin_src", "cmake_src"]
FILE_LABELS = {
    "kernel_src": "kernel.cpp",
    "launch_h_src": "launch.h",
    "plugin_src": "plugin.cpp",
    "cmake_src": "CMakeLists.txt",
}


def compute_diffs(nodes: list[Node]) -> None:
    prev_code: dict[str, str] = {k: "" for k in FILE_KEYS}
    for n in nodes:
        if n.kind not in ("try_kernel", "submit_kernel"):
            continue
        code = n.details.get("code") or {}
        diffs: dict[str, str] = {}
        for k in FILE_KEYS:
            a = (prev_code.get(k) or "").splitlines(keepends=True)
            b = (code.get(k) or "").splitlines(keepends=True)
            diff_iter = difflib.unified_diff(
                a, b,
                fromfile=f"prev/{FILE_LABELS[k]}",
                tofile=f"this/{FILE_LABELS[k]}",
                n=3,
            )
            diffs[k] = "".join(diff_iter)
        n.details["diffs"] = diffs
        prev_code = {k: (code.get(k) or "") for k in FILE_KEYS}


# ============================================================
# 5. HTML RENDERING (shared CSS/JS + per-node renderer)
# ============================================================

CSS_BASE = r"""
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif; background: #f6f7f9; color: #222; }
.topbar { position: sticky; top: 0; z-index: 100; background: #1f2937; color: #fff; padding: 10px 18px; display: flex; justify-content: space-between; align-items: center; box-shadow: 0 1px 4px rgba(0,0,0,.15); }
.topbar h1 { margin: 0; font-size: 16px; font-weight: 600; }
.topbar .controls button { background: #374151; color: #fff; border: 1px solid #4b5563; border-radius: 4px; padding: 4px 10px; margin-left: 8px; cursor: pointer; font-size: 12px; }
.topbar .controls button:hover { background: #4b5563; }
.legend { background: #fff; padding: 8px 18px; border-bottom: 1px solid #e5e7eb; font-size: 12px; color: #6b7280; position: sticky; top: 42px; z-index: 60; white-space: nowrap; overflow-x: auto; }
.legend span { display: inline-block; margin-right: 14px; }
.legend .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
.legend .kind-filter label.all-toggle { font-weight: 600; color: #1f2937; margin-right: 12px; padding-right: 10px; border-right: 1px solid #e5e7eb; }
.col-header { background: #fff; padding: 10px 14px; font-weight: 600; border-bottom: 2px solid #d1d5db; position: sticky; top: 78px; z-index: 50; min-width: 0; }
.col-header .ch-label { font-weight: 600; font-size: 14px; }
/* KB funnel — non-sticky panel in its own cell below the col-header; scrolls
   away with the timeline. Only rendered for KB-loaded trajectories. */
.kbf-cell { padding: 10px 8px; background: #fff; }
.kb-funnel { margin: 0; border: 1px solid #c7d2fe; background: #eef2ff; border-radius: 6px; padding: 7px 9px; font-weight: 400; }
.kbf-head { font-size: 12px; font-weight: 700; color: #3730a3; margin-bottom: 6px; display: flex; align-items: center; gap: 8px; }
.kbf-sub { font-size: 10px; font-weight: 600; color: #4338ca; background: #e0e7ff; border-radius: 8px; padding: 1px 7px; }
.kbf-metrics { display: flex; flex-wrap: wrap; gap: 8px; }
.kbf-chip { display: flex; flex-direction: column; min-width: 104px; border-radius: 5px; padding: 4px 9px; border-left: 4px solid #9ca3af; background: #fff; }
.kbf-chip .kbf-label { font-size: 10px; text-transform: uppercase; letter-spacing: .04em; color: #6b7280; }
.kbf-chip .kbf-num { font-size: 17px; font-weight: 700; line-height: 1.15; color: #1f2937; }
.kbf-chip .kbf-pct { font-size: 11px; font-weight: 600; color: #9ca3af; }
.kbf-chip .kbf-desc { font-size: 10px; color: #9ca3af; }
.kbf-good { border-left-color: #16a34a; background: #f0fdf4; }
.kbf-good .kbf-num { color: #15803d; }
.kbf-warn { border-left-color: #f59e0b; background: #fffbeb; }
.kbf-warn .kbf-num { color: #b45309; }
.kbf-bad  { border-left-color: #ef4444; background: #fef2f2; }
.kbf-bad .kbf-num { color: #b91c1c; }
.kbf-na   { border-left-color: #cbd5e1; }
.kbf-na .kbf-num { color: #94a3b8; }
.kbf-raw { font-size: 11px; color: #4b5563; margin-top: 6px; }
.kbf-note { font-size: 11px; color: #92400e; background: #fef3c7; border-radius: 4px; padding: 3px 7px; margin-top: 5px; }
.kbf-defs { font-size: 10px; color: #9ca3af; margin-top: 5px; line-height: 1.4; }
.cell { background: #fff; padding: 0; border-bottom: 1px solid #e5e7eb; min-width: 0; overflow: hidden; }
.cell.empty { background: #fafafa; padding: 8px; font-style: italic; color: #9ca3af; font-size: 12px; text-align: center; }
.sync-row .cell { background: #fff7ed; border-top: 2px solid #fb923c; border-bottom: 2px solid #fb923c; padding: 0; }
.node { border-left: 3px solid #e5e7eb; padding: 8px 12px; margin: 6px 8px; background: #fff; border-radius: 0 4px 4px 0; min-width: 0; max-width: calc(100% - 16px); }
.node-wiki_search { border-left-color: #3b82f6; }
.node-wiki_get_page { border-left-color: #6366f1; }
.node-write { border-left-color: #14b8a6; }
.node-edit { border-left-color: #0ea5e9; }
.node-assistant_text { border-left-color: #f59e0b; background: #fefce8; }
.node-assistant_text .node-title { color: #92400e; }
.node-self_narration { border-left-color: #0284c7; background: #e0f2fe; }
.node-self_narration .node-title { color: #075985; }
.node-self_narration .node-summary { color: #0c4a6e; }
.self-narration-footer { font-size: 11px; color: #6b7280; margin-top: 8px; padding-top: 6px; border-top: 1px dashed #bae6fd; }
.md-body { font-size: 13px; line-height: 1.6; color: #0c4a6e; }
.md-body .md-h { font-weight: 700; color: #075985; margin: 8px 0 4px; }
.md-body .md-h1, .md-body .md-h2, .md-body .md-h3 { font-size: 14px; }
.md-body .md-li { margin: 3px 0; word-break: break-word; overflow-wrap: anywhere; }
.md-body .md-bullet { color: #0284c7; font-weight: 700; }
.md-body p { margin: 5px 0; word-break: break-word; overflow-wrap: anywhere; }
.md-body strong { color: #075985; font-weight: 700; }
.md-body code { background: #cfe9fd; color: #0c4a6e; padding: 0 4px; border-radius: 3px; font-family: 'SFMono-Regular','Consolas','Menlo',monospace; font-size: 12px; }
.md-body .md-bq { border-left: 3px solid #7dd3fc; margin: 6px 0; padding: 2px 10px; background: rgba(255,255,255,.45); color: #075985; }
.node-try_kernel { border-left-color: #f97316; background: #fffbeb; }
.node-submit_kernel { border-left-color: #ef4444; background: #fef2f2; }
.node-initial_task { border-left-color: #8b5cf6; }
.node-user_text { border-left-color: #a78bfa; opacity: 0.9; }
.node-user_text .node-summary { color: #5b21b6; }
.node-generic_tool { border-left-color: #cbd5e1; }
.node-generic_tool .node-title { color: #475569; }
.node-header { display: flex; justify-content: space-between; cursor: pointer; user-select: none; align-items: baseline; gap: 8px; }
.node-title { font-weight: 600; font-size: 13px; color: #1f2937; }
.node-kind { font-size: 11px; color: #9ca3af; text-transform: uppercase; letter-spacing: .04em; margin-left: 6px; }
.node-summary { font-size: 13px; color: #4b5563; margin-top: 3px; word-break: break-word; overflow-wrap: anywhere; white-space: pre-wrap; }
.node-toggle { color: #6b7280; font-size: 11px; padding: 1px 6px; border: 1px solid #d1d5db; border-radius: 3px; flex-shrink: 0; cursor: pointer; background: #f9fafb; }
.node-toggle:hover { background: #e5e7eb; color: #1f2937; border-color: #9ca3af; }
.node-details { display: none; margin-top: 8px; padding-top: 8px; border-top: 1px dashed #e5e7eb; min-width: 0; max-width: 100%; }
.node.expanded .node-details { display: block; }
.node-details .label { font-size: 11px; color: #6b7280; text-transform: uppercase; letter-spacing: .04em; margin: 8px 0 4px; }
pre.code { background: #0f172a; color: #e2e8f0; padding: 10px 12px; border-radius: 4px; overflow-x: auto; overflow-y: auto; font-family: 'SFMono-Regular','Consolas','Liberation Mono','Menlo',monospace; font-size: 12px; line-height: 1.4; white-space: pre; max-height: 500px; max-width: 100%; }
pre.code.json { background: #0b1220; }
pre.text { background: #f3f4f6; padding: 10px 12px; border-radius: 4px; white-space: pre-wrap; word-break: break-word; overflow-wrap: anywhere; font-size: 13px; line-height: 1.5; max-height: 480px; overflow-y: auto; max-width: 100%; }
.diff-buttons { display: flex; flex-wrap: wrap; gap: 6px; margin: 4px 0 8px; max-width: 100%; }
.diff-buttons button { background: #f3f4f6; border: 1px solid #d1d5db; padding: 3px 10px; border-radius: 3px; font-size: 12px; cursor: pointer; }
.diff-buttons button:hover { background: #e5e7eb; }
.diff-buttons button.active { background: #fb923c; color: #fff; border-color: #fb923c; }
.diff-pane { display: none; min-width: 0; max-width: 100%; }
.diff-pane.active { display: block; }
.diff { background: #0f172a; color: #e2e8f0; padding: 10px 12px; border-radius: 4px; overflow-x: auto; overflow-y: auto; font-family: 'SFMono-Regular','Consolas','Liberation Mono','Menlo',monospace; font-size: 12px; line-height: 1.4; max-height: 500px; max-width: 100%; white-space: pre; }
.diff .d-add { color: #86efac; background: rgba(34,197,94,.10); display: block; }
.diff .d-del { color: #fca5a5; background: rgba(239,68,68,.10); display: block; }
.diff .d-hunk { color: #c4b5fd; background: rgba(139,92,246,.12); display: block; }
.diff .d-file { color: #fcd34d; display: block; }
.diff .d-ctx { display: block; color: #94a3b8; }
.try-kernel-diffs { min-width: 0; max-width: 100%; }
.score-pill { display: inline-block; background: #fed7aa; color: #9a3412; font-weight: 600; padding: 1px 8px; border-radius: 10px; font-size: 11px; margin-left: 6px; }
.score-pill.fail { background: #fecaca; color: #991b1b; }
.score-pill.full { background: #bbf7d0; color: #14532d; }
.muted { color: #6b7280; font-size: 12px; }
.sync-marker { font-size: 11px; color: #c2410c; font-weight: 600; padding: 4px 10px; background: #ffedd5; border-bottom: 1px solid #fdba74; }
/* JSON-tree renderer: structured browsable view for parsed JSON, with inline
   details drawers for long string values. */
.json-tree { background: #0b1220; color: #e2e8f0; padding: 10px 12px; border-radius: 4px; font-family: 'SFMono-Regular','Consolas','Liberation Mono','Menlo',monospace; font-size: 12px; line-height: 1.6; max-height: 600px; overflow: auto; max-width: 100%; min-width: 0; white-space: normal; word-break: normal; }
.json-tree .json-key    { color: #93c5fd; }
.json-tree .json-str    { color: #fde68a; }
.json-tree .json-num    { color: #c4b5fd; }
.json-tree .json-bool   { color: #f0abfc; }
.json-tree .json-null   { color: #94a3b8; }
.json-tree .json-bracket{ color: #f9a8d4; }
.json-tree .json-meta   { color: #94a3b8; font-size: 11px; font-style: italic; }
.json-tree details.long-str { display: inline; }
.json-tree details.long-str > summary { display: inline; cursor: pointer; list-style: none; }
.json-tree details.long-str > summary::-webkit-details-marker { display: none; }
.json-tree details.long-str > summary::before { content: '▶ '; color: #94a3b8; font-size: 10px; }
.json-tree details.long-str[open] > summary::before { content: '▼ '; }
.json-tree details.long-str > .long-str-body { display: block; white-space: pre-wrap; word-break: break-word; overflow-wrap: anywhere; margin: 6px 0 6px 1.5em; padding: 8px 12px; background: #1e293b; color: #e2e8f0; border-left: 2px solid #fb923c; border-radius: 0 4px 4px 0; max-height: 400px; overflow-y: auto; font-size: 12px; line-height: 1.5; }
"""

CSS_TWO_COLUMN = r"""
.grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 0; padding: 12px; }
.col-left .col-header { border-right: 1px solid #e5e7eb; }
.phase { display: contents; }
.cell.left { border-right: 1px solid #e5e7eb; }
.sync-row { display: contents; }
"""

CSS_ONE_COLUMN = r"""
.grid { display: grid; grid-template-columns: minmax(0, 1fr); gap: 0; padding: 12px; }
.cell { border-right: none; }
.sync-row .cell { border-left: none; border-right: none; }
"""

JS_INTERACT = r"""
function toggleNode(el) {
  el.classList.toggle('expanded');
  var btn = el.querySelector('.node-toggle');
  if (btn) btn.textContent = el.classList.contains('expanded') ? '−' : '+';
}
function showDiff(btn, paneId) {
  var parent = btn.closest('.try-kernel-diffs');
  parent.querySelectorAll('.diff-buttons button').forEach(function(b){b.classList.remove('active');});
  parent.querySelectorAll('.diff-pane').forEach(function(p){p.classList.remove('active');});
  btn.classList.add('active');
  var pane = document.getElementById(paneId);
  if (pane) pane.classList.add('active');
}
function expandAll() { document.querySelectorAll('.node').forEach(function(n){ n.classList.add('expanded'); var b=n.querySelector('.node-toggle'); if(b)b.textContent='−'; }); }
function collapseAll() { document.querySelectorAll('.node').forEach(function(n){ n.classList.remove('expanded'); var b=n.querySelector('.node-toggle'); if(b)b.textContent='+'; }); }
function filterKinds() {
  var checks = document.querySelectorAll('.kind-filter input[type=checkbox][data-kind]');
  var hidden = new Set();
  checks.forEach(function(c){ if(!c.checked) hidden.add(c.dataset.kind); });
  document.querySelectorAll('.node').forEach(function(n){
    var k = (n.className.match(/node-([a-z_]+)/) || [])[1];
    n.style.display = hidden.has(k) ? 'none' : '';
  });
  // sync the all-toggle to reflect actual state (all on → all checked; otherwise unchecked)
  var allBox = document.querySelector('.kind-filter input[type=checkbox][data-all]');
  if (allBox) {
    var allChecked = Array.prototype.every.call(checks, function(c){ return c.checked; });
    allBox.checked = allChecked;
  }
}
function toggleAllKinds(allCheckbox) {
  document.querySelectorAll('.kind-filter input[type=checkbox][data-kind]').forEach(function(c){
    c.checked = allCheckbox.checked;
  });
  filterKinds();
}
document.addEventListener('click', function(e){
  var hdr = e.target.closest('.node-header');
  if (!hdr) return;
  // Whole header — including the +/- toggle button — expands/collapses. The
  // toggle is the only interactive element inside .node-header; diff buttons and
  // legend checkboxes live OUTSIDE it (in .node-details / .legend), so they are
  // unaffected by removing the old BUTTON/INPUT bail-out.
  toggleNode(hdr.parentElement);
});
"""


def esc(s: str) -> str:
    return html.escape(s or "", quote=True)


# ---- minimal markdown renderer (pure stdlib; scoped to the subset that appears
# in Agent self-narration: headings / unordered lists with indent nesting /
# **bold** / `inline code` / > blockquote). NOT a general markdown engine. ----
_MD_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_MD_CODE_RE = re.compile(r"`([^`]+?)`")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_MD_LIST_RE = re.compile(r"^(\s*)[-*]\s+(.*)$")
_MD_BQ_RE = re.compile(r"^>\s?(.*)$")


def _md_inline(s: str) -> str:
    """Escape, then apply inline **bold** + `code`. `**`/backtick survive esc()
    (it only touches & < > " '), so the regexes still fire on escaped text."""
    out = esc(s)
    out = _MD_CODE_RE.sub(r"<code>\1</code>", out)
    out = _MD_BOLD_RE.sub(r"<strong>\1</strong>", out)
    return out


def _md_to_html(text: str) -> str:
    """Render the self-narration markdown subset to HTML. List nesting is done by
    indent → left-margin (no real <ul> nesting) to stay robust + valid."""
    parts: list[str] = []
    para: list[str] = []

    def flush_para() -> None:
        if para:
            parts.append(f'<p>{_md_inline(" ".join(para))}</p>')
            para.clear()

    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            flush_para()
            continue
        m = _MD_HEADING_RE.match(line)
        if m:
            flush_para()
            lvl = min(len(m.group(1)), 6)
            parts.append(f'<div class="md-h md-h{lvl}">{_md_inline(m.group(2))}</div>')
            continue
        m = _MD_LIST_RE.match(line)
        if m:
            flush_para()
            depth = len(m.group(1).replace("\t", "  ")) // 2
            margin = 0.2 + depth * 1.3
            parts.append(
                f'<div class="md-li" style="margin-left:{margin:.1f}em">'
                f'<span class="md-bullet">•</span> {_md_inline(m.group(2))}</div>'
            )
            continue
        m = _MD_BQ_RE.match(line)
        if m:
            flush_para()
            parts.append(f'<div class="md-bq">{_md_inline(m.group(1))}</div>')
            continue
        para.append(line.strip())
    flush_para()
    return "\n".join(parts)


def _pretty_json(value: Any, raw_fallback: str) -> str:
    if value is None:
        return raw_fallback
    try:
        return json.dumps(value, indent=2, ensure_ascii=False)
    except (TypeError, ValueError):
        return raw_fallback


def _pretty_maybe_json(raw: str) -> tuple[str, bool]:
    if not raw:
        return raw, False
    stripped = raw.lstrip()
    if not (stripped.startswith("{") or stripped.startswith("[")):
        return raw, False
    try:
        return json.dumps(json.loads(raw), indent=2, ensure_ascii=False), True
    except (json.JSONDecodeError, ValueError):
        return raw, False


# ============================================================
# JSON-tree HTML renderer (replaces <pre class="code json"> for parsed JSON).
#
# Walks the parsed value recursively and emits HTML. Long strings
# (> long_threshold chars OR containing newlines) become inline <details>
# whose body is wrapped with white-space:pre-wrap so embedded \n render as
# real line breaks — vastly more readable for wiki content (summary,
# ai_suggestion, etc.).
# ============================================================

_JSON_LONG_THRESHOLD = 30  # chars; strings longer than this OR with '\n' collapse


def _render_json_html(obj: Any, *, indent: int = 0,
                      long_threshold: int = _JSON_LONG_THRESHOLD) -> str:
    """Render a parsed JSON value as HTML with inline <details> for long strings.

    Container should be `<div class="json-tree">…</div>`. The JSON structure
    (indent, keys, brackets) is preserved; only long strings get a click-to-
    expand drawer. All user content goes through esc().
    """
    # bool BEFORE int — bool is a subclass of int in Python.
    if obj is None:
        return '<span class="json-null">null</span>'
    if isinstance(obj, bool):
        return f'<span class="json-bool">{"true" if obj else "false"}</span>'
    if isinstance(obj, (int, float)):
        return f'<span class="json-num">{esc(json.dumps(obj))}</span>'
    if isinstance(obj, str):
        return _render_json_string(obj, long_threshold)
    if isinstance(obj, list):
        return _render_json_list(obj, indent, long_threshold)
    if isinstance(obj, dict):
        return _render_json_dict(obj, indent, long_threshold)
    # Unknown type: best-effort stringification.
    return f'<span class="json-other">{esc(repr(obj))}</span>'


def _render_json_string(s: str, long_threshold: int) -> str:
    is_long = len(s) > long_threshold or "\n" in s
    if not is_long:
        return f'<span class="json-str">"{esc(s)}"</span>'
    preview = _first_line(s, 60) or "(empty / whitespace)"
    return (
        '<details class="long-str">'
        f'<summary><span class="json-str">"{esc(preview)}"</span>'
        f'<span class="json-meta"> ({len(s)} chars)</span></summary>'
        f'<div class="long-str-body">{esc(s)}</div>'
        '</details>'
    )


def _render_json_list(lst: list, indent: int, long_threshold: int) -> str:
    if not lst:
        return '<span class="json-bracket">[]</span>'
    inner_sp = "&nbsp;" * ((indent + 1) * 2)
    outer_sp = "&nbsp;" * (indent * 2)
    items = []
    for v in lst:
        items.append(
            f'{inner_sp}'
            f'{_render_json_html(v, indent=indent + 1, long_threshold=long_threshold)}'
        )
    return (
        '<span class="json-bracket">[</span><br>'
        + ',<br>'.join(items)
        + f'<br>{outer_sp}<span class="json-bracket">]</span>'
    )


def _render_json_dict(d: dict, indent: int, long_threshold: int) -> str:
    if not d:
        return '<span class="json-bracket">{}</span>'
    inner_sp = "&nbsp;" * ((indent + 1) * 2)
    outer_sp = "&nbsp;" * (indent * 2)
    items = []
    for k, v in d.items():
        key_html = f'<span class="json-key">"{esc(str(k))}"</span>'
        val_html = _render_json_html(v, indent=indent + 1, long_threshold=long_threshold)
        items.append(f'{inner_sp}{key_html}: {val_html}')
    return (
        '<span class="json-bracket">{</span><br>'
        + ',<br>'.join(items)
        + f'<br>{outer_sp}<span class="json-bracket">}}</span>'
    )


def _render_json_or_text_block(parsed: Any, raw: str) -> str:
    """Render either a JSON tree (if `parsed` is non-None, OR `raw` parses as
    JSON) or a plain-text <pre>. The single entry point used by _render_node_details
    for any tool input/result that might-or-might-not be JSON.

    Replaces the old _pretty_json + _pretty_maybe_json + <pre> pipeline:
    that one stringified JSON via json.dumps and stuffed it in <pre>, hiding
    long string values behind 5000-char unbroken lines. This one walks the
    parsed value and emits structured HTML with inline <details> for long
    strings (see _render_json_html).
    """
    if parsed is not None:
        return f'<div class="json-tree">{_render_json_html(parsed)}</div>'
    if raw:
        stripped = raw.lstrip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                return f'<div class="json-tree">{_render_json_html(json.loads(raw))}</div>'
            except (json.JSONDecodeError, ValueError):
                pass
    return f'<pre class="text">{esc(raw)}</pre>'


def _render_diff(diff_text: str) -> str:
    if not diff_text:
        return '<pre class="diff"><span class="d-ctx">(no changes)</span></pre>'
    lines = diff_text.splitlines()
    out = ['<pre class="diff">']
    for line in lines:
        cls = "d-ctx"
        if line.startswith("+++") or line.startswith("---"):
            cls = "d-file"
        elif line.startswith("@@"):
            cls = "d-hunk"
        elif line.startswith("+"):
            cls = "d-add"
        elif line.startswith("-"):
            cls = "d-del"
        out.append(f'<span class="{cls}">{esc(line) or "&nbsp;"}</span>')
    out.append("</pre>")
    return "".join(out)


def render_node(node: Node, side: str, idx: int) -> str:
    kind = node.kind
    title = node.title
    summary = node.summary or ""
    cls = f"node node-{kind}"

    score_html = ""
    if kind in ("try_kernel", "submit_kernel"):
        score = node.details.get("score")
        verdict = node.details.get("verdict", "")
        if score is not None:
            pill_cls = ""
            if isinstance(score, (int, float)):
                if score >= 95:
                    pill_cls = "full"
                elif score < 30:
                    pill_cls = "fail"
            score_html = f'<span class="score-pill {pill_cls}">{esc(str(score))} {esc(verdict)}</span>'

    parts: list[str] = []
    parts.append(f'<div class="{cls}" data-side="{side}" data-idx="{idx}">')
    parts.append('  <div class="node-header">')
    parts.append(
        f'    <span><span class="node-title">{esc(title)}</span>'
        f'<span class="node-kind">{esc(kind)}</span>{score_html}</span>'
        f'    <button class="node-toggle">+</button>'
    )
    parts.append("  </div>")
    parts.append(f'  <div class="node-summary">{esc(summary)}</div>')
    parts.append('  <div class="node-details">')
    parts.append(_render_node_details(node, side, idx))
    parts.append("  </div>")
    parts.append("</div>")
    return "\n".join(parts)


def _render_node_details(node: Node, side: str, idx: int) -> str:
    kind = node.kind
    d = node.details
    out: list[str] = []

    if kind == "initial_task":
        out.append('<div class="label">Task description</div>')
        out.append(f'<pre class="text">{esc(d.get("text", ""))}</pre>')

    elif kind == "user_text":
        out.append('<div class="label">User-role text (system-reminder or mid-conversation injection)</div>')
        out.append(f'<pre class="text">{esc(d.get("text", ""))}</pre>')

    elif kind == "assistant_text":
        out.append(f'<pre class="text">{esc(d.get("text", ""))}</pre>')

    elif kind == "self_narration":
        # Drop the leading "### Agent 自述 [stage]" line — already shown in the node
        # title — then render the body markdown (bold fields / lists / inline code).
        body = _SELF_NARRATION_RE.sub("", d.get("text", ""), count=1).lstrip("\n")
        out.append('<div class="label">🤖 Agent 自述</div>')
        out.append(f'<div class="md-body">{_md_to_html(body)}</div>')
        out.append(
            '<div class="self-narration-footer">'
            '⚠️ AI 自述 — 模型自我叙述，未经客观验证，请谨慎参考。'
            '标 ⚠️ 低可靠度 的字段尤其慎用。'
            '</div>'
        )

    elif kind in ("wiki_search", "wiki_get_page"):
        out.append('<div class="label">Input</div>')
        out.append(_render_json_or_text_block(d.get("input_json"), d.get("input_raw", "")))
        out.append('<div class="label">Result</div>')
        out.append(_render_json_or_text_block(None, d.get("result_raw", "")))

    elif kind == "write":
        out.append('<div class="label">File</div>')
        out.append(f'<pre class="text">{esc(d.get("file_path", ""))}</pre>')
        out.append('<div class="label">Content</div>')
        out.append(f'<pre class="code">{esc(d.get("content", ""))}</pre>')
        out.append('<div class="label">Tool Result</div>')
        out.append(f'<pre class="text">{esc(d.get("result_raw", ""))}</pre>')

    elif kind == "edit":
        out.append('<div class="label">File</div>')
        out.append(f'<pre class="text">{esc(d.get("file_path", ""))}</pre>')
        out.append('<div class="label">old_string</div>')
        out.append(f'<pre class="code">{esc(d.get("old_string", ""))}</pre>')
        out.append('<div class="label">new_string</div>')
        out.append(f'<pre class="code">{esc(d.get("new_string", ""))}</pre>')
        out.append('<div class="label">Tool Result</div>')
        out.append(f'<pre class="text">{esc(d.get("result_raw", ""))}</pre>')

    elif kind == "generic_tool":
        out.append(f'<div class="label">Tool: {esc(d.get("tool_name", ""))}</div>')
        out.append('<div class="label">Input</div>')
        out.append(_render_json_or_text_block(d.get("input_json"), d.get("input_raw", "")))
        out.append('<div class="label">Tool Result</div>')
        out.append(_render_json_or_text_block(None, d.get("result_raw", "")))

    elif kind in ("try_kernel", "submit_kernel"):
        code = d.get("code") or {}
        diffs = d.get("diffs") or {}
        prefix = f"diff-{side}-{idx}"
        out.append('<div class="try-kernel-diffs">')
        out.append('<div class="label">Per-file diff vs previous try_kernel</div>')
        out.append('<div class="diff-buttons">')
        for k in FILE_KEYS:
            label = FILE_LABELS[k]
            unchanged = "" if (diffs.get(k) or "").strip() else " (unchanged)"
            out.append(
                f'<button onclick="showDiff(this, \'{prefix}-{k}\')">'
                f'diff {esc(label)}{esc(unchanged)}</button>'
            )
        for k in FILE_KEYS:
            label = FILE_LABELS[k]
            out.append(
                f'<button onclick="showDiff(this, \'{prefix}-{k}-raw\')">'
                f'raw {esc(label)}</button>'
            )
        out.append("</div>")
        for k in FILE_KEYS:
            out.append(f'<div class="diff-pane" id="{prefix}-{k}">')
            out.append(_render_diff(diffs.get(k, "")))
            out.append("</div>")
        for k in FILE_KEYS:
            content = code.get(k) or ""
            out.append(f'<div class="diff-pane" id="{prefix}-{k}-raw">')
            out.append(f'<pre class="code">{esc(content)}</pre>')
            out.append("</div>")
        out.append("</div>")

        out.append('<div class="label">Tool Result</div>')
        out.append(f'<pre class="text">{esc(d.get("result_raw", ""))}</pre>')

        reaction = d.get("reaction") or ""
        if reaction:
            out.append('<div class="label">Agent reaction (next assistant message)</div>')
            out.append(f'<pre class="text">{esc(reaction)}</pre>')

        out.append('<div class="label">Raw input JSON</div>')
        out.append(_render_json_or_text_block(None, d.get("input_raw", "")))

    return "\n".join(out)


# ============================================================
# 6. LEGEND HELPER (filter checkboxes used by both renderers)
# ============================================================

# All node kinds that may appear; used for the legend / filter UI.
KIND_DOTS = [
    ("try_kernel", "#f97316", "try_kernel (sync)"),
    ("submit_kernel", "#ef4444", "submit_kernel"),
    ("wiki_search", "#3b82f6", "wiki_search"),
    ("wiki_get_page", "#6366f1", "wiki_get_page"),
    ("write", "#14b8a6", "Write"),
    ("edit", "#0ea5e9", "Edit"),
    ("assistant_text", "#f59e0b", "Agent text"),
    ("self_narration", "#0284c7", "Agent 自述 (self-report)"),
    ("generic_tool", "#cbd5e1", "Bash/Read/Grep/..."),
    ("initial_task", "#8b5cf6", "Task"),
    ("user_text", "#a78bfa", "User-role text"),
]


def render_legend_and_filter(nodes_groups: list[tuple[str, list[Node]]]) -> str:
    """Build the legend + per-kind filter checkboxes. nodes_groups is a list of
    (label, nodes) — for compare we pass [(LEFT, l), (RIGHT, r)]; for view a
    single [(label, n)]."""
    sync_counts = []
    for label, nodes in nodes_groups:
        n_sync = sum(1 for n in nodes if n.is_sync)
        n_try = sum(1 for n in nodes if n.kind == "try_kernel")
        sync_counts.append(f"<span><b>{esc(label)}</b> — {n_sync} sync points "
                           f"({n_try} try_kernel)</span>")
    out = ['<div class="legend">']
    out.extend(sync_counts)
    out.append('<span class="kind-filter" style="margin-left:14px">filter:')
    out.append(
        '<label class="all-toggle" style="margin-left:10px;cursor:pointer">'
        '<input type="checkbox" data-all checked onchange="toggleAllKinds(this)"> all'
        '</label>'
    )
    for k, color, label in KIND_DOTS:
        out.append(
            f'<label style="margin-left:10px;cursor:pointer">'
            f'<input type="checkbox" data-kind="{k}" checked onchange="filterKinds()"> '
            f'<span class="dot" style="background:{color}"></span>{esc(label)}'
            f'</label>'
        )
    out.append("</span>")
    out.append("</div>")
    return "".join(out)


# ============================================================
# 6.5 KB FUNNEL — per-trajectory knowledge-base consumption metrics
#
# Answers the question "药喂进去没有": for a trajectory that loaded the
# cann-ask skill, did the agent actually QUERY the KB before each try_kernel,
# READ the content it pulled, and CITE it afterwards. Three ratios, each with a
# mechanically-checkable definition (no subjective judgement of trajectory
# quality required):
#   查询率  try_with_query / n_try   — try_kernel iterations preceded by a fresh
#                                       wiki query (search/get_page). The KEY
#                                       signal: a "query once then debug blind"
#                                       run shows e.g. 1/6.
#   读完率  delivered / n_get_page   — get_page results delivered inline, OR
#                                       truncated-then-Read from the dump txt.
#                                       Drops below 100% only when content hit
#                                       the MCP token limit and was abandoned.
#   引用率  cited / fetched          — fetched page-ids later named in the
#                                       agent's own narration/text (heuristic,
#                                       conservative lower bound).
# ============================================================

# Claude Code dumps over-large MCP results to <session>/tool-results/mcp-*.txt
# and tells the agent to Read it in chunks. These markers identify a wiki result
# that was truncated this way (so it was NOT delivered into context inline).
_DUMP_MARKER_RE = re.compile(
    r"exceeds maximum allowed tokens|MAX_MCP_OUTPUT_TOKENS|tool-results/mcp-cann-wiki",
    re.I,
)
# A Read whose file_path points at such a wiki dump txt = agent went back for it.
_DUMP_READ_RE = re.compile(r"mcp-cann-wiki-[^\s\"']*\.txt")


@dataclass
class KBFunnel:
    active: bool = False          # cann-ask skill loaded / any wiki tool used
    n_search: int = 0
    n_get_page: int = 0
    n_try: int = 0
    n_submit: int = 0
    try_with_query: int = 0       # try_kernel preceded by a fresh wiki query
    pages_inline: int = 0         # get_page results delivered inline
    pages_truncated: int = 0      # get_page results dumped to txt (over limit)
    pages_truncated_read: int = 0 # ...of those, how many the agent Read back
    fetched_ids: list = field(default_factory=list)
    cited_ids: list = field(default_factory=list)
    note: str = ""

    @property
    def n_fetched(self) -> int:
        return len(self.fetched_ids)

    @property
    def n_cited(self) -> int:
        return len(self.cited_ids)

    @property
    def delivered(self) -> int:
        return self.pages_inline + self.pages_truncated_read


def _get_page_ids(node: Node) -> list[str]:
    """Distinct page ids requested by one wiki_get_page call (supports both the
    single-`id` and the list-`ids` input shapes)."""
    ij = node.details.get("input_json")
    ids: list[str] = []
    if isinstance(ij, dict):
        if isinstance(ij.get("id"), str) and ij["id"]:
            ids.append(ij["id"])
        if isinstance(ij.get("ids"), list):
            ids.extend(str(x) for x in ij["ids"] if x)
    return ids


def compute_kb_funnel(nodes: list[Node]) -> KBFunnel:
    """Compute KB consumption metrics for one trajectory. Returns a KBFunnel with
    active=False (and zero metrics) when the trajectory did not load cann-ask /
    never touched the wiki — callers should render nothing in that case."""
    f = KBFunnel()
    f.n_search = sum(1 for n in nodes if n.kind == "wiki_search")
    f.n_get_page = sum(1 for n in nodes if n.kind == "wiki_get_page")
    f.n_try = sum(1 for n in nodes if n.kind == "try_kernel")
    f.n_submit = sum(1 for n in nodes if n.kind == "submit_kernel")

    skill_loaded = any(
        n.kind == "generic_tool"
        and n.details.get("tool_name") == "Skill"
        and "cann-ask" in str((n.details.get("input_json") or {}).get("skill", ""))
        for n in nodes
    )
    f.active = skill_loaded or f.n_search > 0 or f.n_get_page > 0
    if not f.active:
        return f

    # 查询率 — walk in order; a try_kernel "has a fresh query" if at least one
    # wiki node appeared since the previous try_kernel (or the start).
    pending = False
    for n in nodes:
        if n.kind in ("wiki_search", "wiki_get_page"):
            pending = True
        elif n.kind == "try_kernel":
            if pending:
                f.try_with_query += 1
            pending = False

    # 读完率 — split get_page results into inline vs truncated; for truncated
    # ones, credit delivery only if the agent later Read a wiki dump txt.
    dump_reads = sum(
        1 for n in nodes
        if n.kind == "generic_tool"
        and n.details.get("tool_name") == "Read"
        and _DUMP_READ_RE.search(
            str((n.details.get("input_json") or {}).get("file_path", ""))
        )
    )
    for n in nodes:
        if n.kind != "wiki_get_page":
            continue
        if _DUMP_MARKER_RE.search(n.details.get("result_raw") or ""):
            f.pages_truncated += 1
        else:
            f.pages_inline += 1
    f.pages_truncated_read = min(f.pages_truncated, dump_reads)

    # 引用率 (heuristic) — distinct fetched page-ids, then check whether each id
    # is named verbatim in the agent's OWN later text (self-narration / prose /
    # try_kernel reaction) AFTER the first get_page. Kernel code is excluded so an
    # operator-name that merely appears in the op's source doesn't count. Matching
    # the full prefixed id (e.g. "operator:apply_rotary_pos_emb") keeps this a
    # conservative lower bound rather than an inflated keyword hit.
    for n in nodes:
        if n.kind == "wiki_get_page":
            for pid in _get_page_ids(n):
                if pid not in f.fetched_ids:
                    f.fetched_ids.append(pid)
    corpus_parts: list[str] = []
    seen_first_page = False
    for n in nodes:
        if n.kind == "wiki_get_page":
            seen_first_page = True
            continue
        if not seen_first_page:
            continue
        if n.kind in ("self_narration", "assistant_text"):
            corpus_parts.append(n.details.get("text", "") or "")
        elif n.kind in ("try_kernel", "submit_kernel"):
            corpus_parts.append(n.details.get("reaction", "") or "")
    corpus = "\n".join(corpus_parts)
    f.cited_ids = [pid for pid in f.fetched_ids if pid and pid in corpus]

    # Auto-surfaced one-line finding.
    if (f.n_search + f.n_get_page) == 0:
        f.note = "cann-ask 已加载，但整条轨迹 0 次知识库查询"
    elif f.n_try > 1 and f.try_with_query <= 1:
        f.note = (
            f"KB 查询集中在前 {f.try_with_query} 次 try_kernel；"
            f"其余 {f.n_try - f.try_with_query} 次调试迭代期间 0 次查询"
        )
    return f


def _kbf_ratio_class(num: int, den: int) -> str:
    if den == 0:
        return "na"
    r = num / den
    if r >= 0.8:
        return "good"
    if r >= 0.34:
        return "warn"
    return "bad"


def render_kb_funnel(f: KBFunnel) -> str:
    """Render the sticky KB-funnel panel for one trajectory (placed inside its
    col-header so it floats above that trajectory's timeline). Empty string when
    the trajectory had no KB — callers concatenate this after the column label."""
    if not f.active:
        return ""

    def chip(label: str, num: int, den: int, val: str, desc: str, tip: str) -> str:
        cls = _kbf_ratio_class(num, den)
        pct = f"{(100 * num / den):.0f}%" if den else "—"
        return (
            f'<span class="kbf-chip kbf-{cls}" title="{esc(tip)}">'
            f'<span class="kbf-label">{esc(label)}</span>'
            f'<span class="kbf-num">{esc(val)}<span class="kbf-pct"> {esc(pct)}</span></span>'
            f'<span class="kbf-desc">{esc(desc)}</span>'
            f'</span>'
        )

    q_val = f"{f.try_with_query}/{f.n_try}" if f.n_try else "—"
    r_val = f"{f.delivered}/{f.n_get_page}" if f.n_get_page else "—"
    c_val = f"{f.n_cited}/{f.n_fetched}" if f.n_fetched else "—"

    out = ['<div class="kb-funnel">']
    out.append(
        '<div class="kbf-head">📚 知识库查询漏斗'
        '<span class="kbf-sub">cann-ask 已加载</span></div>'
    )
    out.append('<div class="kbf-metrics">')
    out.append(chip(
        "查询率", f.try_with_query, f.n_try, q_val, "try_kernel 前有新查询",
        "有 ≥1 次新 wiki 查询(search/get_page)的 try_kernel 次数 / 全部 try_kernel 次数。"
        "衡量是否“每次 try_kernel 前先查 KB”。",
    ))
    out.append(chip(
        "读完率", f.delivered, f.n_get_page, r_val, "get_page 内容已送达",
        "get_page 结果内联送达(未超 MCP token 限制) + 被截断转存后又被 Read 回来的页数 / "
        "全部 get_page 次数。低于 100% = 有 KB 内容因过大被截断且未读取。",
    ))
    out.append(chip(
        "引用率", f.n_cited, f.n_fetched, c_val, "抓取页被后续点名",
        "抓取的 page-id 在抓取之后的 agent 自述/文本中被点名的比例(启发式·保守下界，"
        "按完整带前缀 id 匹配，不含 kernel 代码)。",
    ))
    out.append('</div>')
    out.append(
        '<div class="kbf-raw">原始计数 · '
        f'wiki_search {f.n_search} · wiki_get_page {f.n_get_page}(页 {f.n_fetched})'
        f' · try_kernel {f.n_try} · submit {f.n_submit}'
        + (f' · 截断转存 {f.pages_truncated}(读回 {f.pages_truncated_read})'
           if f.pages_truncated else '')
        + '</div>'
    )
    if f.note:
        out.append(f'<div class="kbf-note">⚠ {esc(f.note)}</div>')
    out.append(
        '<div class="kbf-defs">查询率=有新 KB 查询的 try_kernel 占比 · '
        '读完率=get_page 内联送达或截断后被读取占比 · '
        '引用率(启发式)=抓取页在后续自述/文本中被点名(保守下界)</div>'
    )
    out.append('</div>')
    return "".join(out)


# ============================================================
# 7. HELPERS
# ============================================================

def _first_line(s: str, max_chars: int = 100) -> str:
    s = (s or "").strip()
    if not s:
        return ""
    nl = s.find("\n")
    if nl != -1:
        s = s[:nl]
    if len(s) > max_chars:
        return s[: max_chars - 1] + "…"
    return s


def _safe_get(obj: Any, key: str, default: Any) -> Any:
    if isinstance(obj, dict):
        v = obj.get(key, default)
        return v if v is not None else default
    return default


_TRY_KERNEL_VERDICT_RE = re.compile(
    r"try_kernel attempt\s+(?P<a>\d+)/(?P<t>\d+)?[^,]*,?\s*verdict=(?P<verdict>[a-z_]+)"
)
_TRY_KERNEL_SCORE_RE = re.compile(r"score=(?P<s>[\d.]+)/100")
_TRY_KERNEL_PASS_RE = re.compile(r"cases\s+(?P<p>\d+)/(?P<n>\d+)\s+passed")


def _parse_try_kernel_result(text: str) -> tuple[str, Optional[float], str]:
    if not text:
        return "", None, ""
    verdict = ""
    score: Optional[float] = None
    cases = ""
    m = _TRY_KERNEL_VERDICT_RE.search(text)
    if m:
        verdict = m.group("verdict")
    m = _TRY_KERNEL_SCORE_RE.search(text)
    if m:
        try:
            score = round(float(m.group("s")), 2)
        except ValueError:
            score = None
    m = _TRY_KERNEL_PASS_RE.search(text)
    if m:
        cases = f"{m.group('p')}/{m.group('n')}"
    bits: list[str] = []
    if verdict:
        bits.append(verdict)
    if cases:
        bits.append(f"cases {cases}")
    if score is not None:
        bits.append(f"score {score}")
    if not bits:
        return "", None, _first_line(text, 140)
    return verdict, score, " · ".join(bits)
