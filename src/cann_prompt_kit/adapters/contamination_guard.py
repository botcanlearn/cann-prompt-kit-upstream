"""Per-call SDK PreToolUse guard against A/B-test contamination.

Pure local effect: this module is only ever invoked when its hook dict is
explicitly passed to a ClaudeAgentOptions instance constructed inside
adapters.claude_sdk.run_generation(). It does NOT touch any global Claude
Code config (~/.claude/settings.json, .claude/settings.local.json, etc.) —
a human running `claude` CLI directly in this project is unaffected.

What it blocks: agent attempts to Read/Bash/Grep/Glob paths that would let
it see prior-run artifacts (sessions-*, output/, analysis/, .git, prompts/,
src/, scripts/, tools/, *.progress.md, *.try<N>.txt, prompt_test*, plus the
user-level Claude project state under /root/.claude/projects/).

What it does NOT block: Write/Edit (so agent can still write scratch files
in /tmp), and any path not matching the substr/regex list above.

Audit: every blocked call is appended as a JSON line to guard_log_path,
making it easy to see post-hoc which sensitive paths the agent tried to
reach.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from claude_agent_sdk import HookMatcher


# ----------------------------------------------------------------------------
# Deny rules — all regex. Each pattern is left-anchored either at the start of
# the inspected string OR after a non-identifier char (so e.g. `output/x`,
# `cat output/x`, `/proj/output/x` all match while `myoutput/x` does NOT).
# This is the cheapest way to cover BOTH absolute and relative path forms that
# the agent uses in Bash commands.
# ----------------------------------------------------------------------------

# Word-boundary that allows path separators (/) and shell whitespace as left edge
# but rejects identifier chars. Tighter than \b because \b would also fire
# inside e.g. `transcripts/` (n→s) which we don't want.
_LB = r"(?:^|[^A-Za-z0-9_])"
_RB_FILE = r"(?:$|[^A-Za-z0-9])"

_DENY_PATTERNS: tuple[re.Pattern[str], ...] = (
    # project-root `sessions-*/` dumps (Claude Code session落盘)
    re.compile(rf"{_LB}sessions-"),
    # Claude Code 用户级项目状态 (auto-memory / session jsonl) — 永远是绝对路径
    re.compile(r"/root/\.claude/projects/"),
    # 用户手工存的轨迹 dump
    re.compile(rf"{_LB}analysis/"),
    # git 历史 (.git 目录或 .gitignore 等). 要求 `.git` 作为一个完整 token
    re.compile(rf"{_LB}\.git{_RB_FILE}"),
    # 上次跑的 kernel / metrics
    re.compile(rf"{_LB}output/"),
    # prompt 装配源
    re.compile(rf"{_LB}prompts/"),
    # 项目 Python 源码
    re.compile(rf"{_LB}src/"),
    # 项目 scripts
    re.compile(rf"{_LB}scripts/"),
    # 项目 tools (dump_prompt / compare_trace / view_trace / _trace_lib)
    re.compile(rf"{_LB}tools/"),
    # dump_prompt 产物 prompt_test.md / prompt_test.openai.md
    re.compile(rf"{_LB}prompt_test"),
    # `.progress.md` 后缀 (filename-anchored)
    re.compile(rf"\.progress\.md{_RB_FILE}"),
    # `.tryN.txt` N>=1 位数字, try-kernel artifact
    re.compile(rf"\.try\d+\.txt{_RB_FILE}"),
)


def _hits(s: str) -> str | None:
    """Return the offending fragment if `s` matches any deny rule, else None."""
    if not s:
        return None
    for pat in _DENY_PATTERNS:
        m = pat.search(s)
        if m:
            return m.group(0)
    return None


def _candidate_strings(tool_name: str, tool_input: dict[str, Any]) -> list[str]:
    """Extract every argument field that may contain a path-like string.

    Only covers the four read-class tools we hook (Bash/Read/Grep/Glob);
    Write/Edit are intentionally NOT inspected — agent is free to write
    scratch files anywhere.
    """
    if tool_name == "Bash":
        # Whole command — substring match will catch e.g. `cat sessions-x/y.md`.
        return [tool_input.get("command", "")]
    if tool_name == "Read":
        return [tool_input.get("file_path", "")]
    if tool_name in ("Grep", "Glob"):
        return [
            tool_input.get("pattern", ""),
            tool_input.get("path", ""),
            tool_input.get("glob", ""),
        ]
    return []


def build_guard(log_path: str | None = None):
    """Return ``(hooks_dict, close_fn)``.

    Pass ``hooks_dict`` to ``ClaudeAgentOptions(hooks=...)``. Call ``close_fn``
    (typically in the run's ``finally`` block) to flush + close the audit log.

    Args:
        log_path: file to append JSON-lines audit entries to. None disables logging.
    """
    log_f = open(log_path, "a", encoding="utf-8") if log_path else None

    async def _guard(input_, tool_use_id, ctx):
        # input_ is a PreToolUseHookInput TypedDict per claude_agent_sdk.types.
        name = input_["tool_name"]
        args = input_.get("tool_input") or {}
        for s in _candidate_strings(name, args):
            hit = _hits(str(s))
            if not hit:
                continue
            if log_f is not None:
                log_f.write(
                    json.dumps(
                        {
                            "ts": time.time(),
                            "tool": name,
                            "hit": hit,
                            "arg_preview": str(s)[:300],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                log_f.flush()
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": (
                        f"contamination guard: '{hit}' detected in {name} arg "
                        f"(A/B-test isolation; see <op>.guard.log)"
                    ),
                }
            }
        return {}

    hooks = {
        "PreToolUse": [
            HookMatcher(
                matcher="Bash|Read|Grep|Glob",
                hooks=[_guard],
            ),
        ],
    }

    def close() -> None:
        if log_f is not None and not log_f.closed:
            log_f.close()

    return hooks, close
