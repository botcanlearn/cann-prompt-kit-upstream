"""Per-call SDK PreToolUse guard against A/B-test contamination.

Pure local effect: this module is only ever invoked when its hook dict is
explicitly passed to a ClaudeAgentOptions instance constructed inside
adapters.claude_sdk.run_generation(). It does NOT touch any global Claude
Code config (~/.claude/settings.json, .claude/settings.local.json, etc.) —
a human running `claude` CLI directly in this project is unaffected.

Two modes (controlled by `strict` param to `build_guard`):

- **strict=True (default, recommended for A/B runs)**: combined allow+deny.
  - Allow: only paths under the project root (= `cwd` passed in).
  - Deny: within the allow scope, still block contamination subdirs and
    file patterns (sessions-*, output/, analysis/, .git, prompts/, src/,
    scripts/, tools/, prompt_test*, *.progress.md, *.try<N>.txt, and the
    Claude Code user-level state under /root/.claude/projects/).
  - Anything outside the project root → blocked (so /tmp/, /usr/, /proc/,
    /dev/null, sibling projects, /etc/, all denied).
  - Bash commands: scan the command string for path tokens (both absolute
    and `./xxx`/`../xxx`/`xxx/yyy` relative forms with a `/` separator);
    resolve relative paths against cwd; check each against allow+deny.

- **strict=False (--no-strict-paths fallback)**: legacy deny-only mode.
  Same as the prior shipped version: only the deny patterns are applied,
  paths outside the project root are NOT blocked. Reserved for debugging
  hook false positives.

What it does NOT block in either mode: Write/Edit (so agent can still
write scratch files anywhere it wants — the Read side is what governs
contamination ingress).

Upload exceptions: `build_guard(..., upload_exceptions=(...))` opts a set of
absolute path prefixes OUT of the allow/deny check (short-circuit allow). This
is used only by `--upload`, to let the upload skills reach the run's
progress.md, the session trajectory under ~/.claude/projects/, the skills'
own scripts, and the /tmp staging file — paths the default rules block. Empty
by default; checked per path-token so the rest of a Bash command still applies.

Audit log: every blocked call is appended as a JSON line to guard_log_path
with fields {ts, tool, raw_path, resolved, stage, reason, mode}, so you
can post-hoc see exactly which paths the agent tried to reach.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from claude_agent_sdk import HookMatcher


# ----------------------------------------------------------------------------
# Deny rules — all regex with non-identifier left boundary so `transcripts/`
# does NOT match `scripts/`, `mathanalysis/` does NOT match `analysis/`, etc.
# Applied AFTER relative-path resolution in strict mode, raw arg in loose mode.
# ----------------------------------------------------------------------------

_LB = r"(?:^|[^A-Za-z0-9_])"
_RB_FILE = r"(?:$|[^A-Za-z0-9])"

_DENY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"{_LB}sessions-"),
    re.compile(r"/root/\.claude/projects/"),
    re.compile(rf"{_LB}analysis/"),
    re.compile(rf"{_LB}\.git{_RB_FILE}"),
    re.compile(rf"{_LB}output/"),
    re.compile(rf"{_LB}prompts/"),
    re.compile(rf"{_LB}src/"),
    re.compile(rf"{_LB}scripts/"),
    re.compile(rf"{_LB}tools/"),
    re.compile(rf"{_LB}prompt_test"),
    re.compile(rf"\.progress\.md{_RB_FILE}"),
    re.compile(rf"\.try\d+\.txt{_RB_FILE}"),
)


def _hits(s: str) -> str | None:
    if not s:
        return None
    for pat in _DENY_PATTERNS:
        m = pat.search(s)
        if m:
            return m.group(0)
    return None


# 放行例外: cann-ask 的 wiki 工具 (wiki_get_page / wiki_search) 返回过大时,
# Claude Code 会把全文转存到 <session>/tool-results/mcp-cann-wiki-*.txt 并让
# agent 自己分块读。这是 agent 本次对话自己产生的 KB 内容 (合法, 非跨 run 污染),
# 但路径在 /root/.claude/projects/ 下会被 allowlist + denylist 双重拦死。
# 这条例外只放行这种 wiki 转存文件, 其它 tool-results / projects 内容仍全拦。
# 信号键: 路径尾部 `/tool-results/mcp-cann-wiki-<...>.txt` —— 项目内/兄弟项目
# 不可能出现这个组合, 不会误放。
_ALLOW_EXCEPTION_RE = re.compile(r"/tool-results/mcp-cann-wiki-[^/]*\.txt$")


# ----------------------------------------------------------------------------
# Path token extraction & resolution
# ----------------------------------------------------------------------------

# Absolute path: `/...` until whitespace or a common shell metachar boundary.
_ABS_PATH_RE = re.compile(r"""(?:^|[\s'"=\(])(/[^\s'"\(\)<>|;&]+)""")

# Relative path with explicit ./ or ../ prefix, OR any token containing `/`
# (assumed to denote a path; bare `foo.cpp` is NOT caught — it's ambiguous with
# command/flag names). The bare-name case is a known limitation documented in
# the plan; agent can read REPO_ROOT/foo.cpp via Bash without us catching it,
# but those top-level files aren't contamination sources.
_REL_PATH_RE = re.compile(
    r"""(?:^|[\s'"=\(])(\.{1,2}/[^\s'"\(\)<>|;&]*|[A-Za-z0-9_][^\s'"\(\)<>|;&/]*/[^\s'"\(\)<>|;&]+)"""
)


def _extract_path_tokens(tool_name: str, tool_input: dict[str, Any]) -> list[str]:
    """Extract every path-like token from a tool call's args."""
    if tool_name == "Read":
        v = tool_input.get("file_path") or ""
        return [v] if v else []
    if tool_name == "Glob":
        out = []
        for k in ("path", "pattern"):
            v = tool_input.get(k) or ""
            if v:
                out.append(v)
        return out
    if tool_name == "Grep":
        out = []
        for k in ("path", "glob"):
            v = tool_input.get(k) or ""
            if v:
                out.append(v)
        # Only treat pattern as a path if it contains '/' (else it's a regex).
        pat = tool_input.get("pattern") or ""
        if pat and "/" in pat:
            out.append(pat)
        return out
    if tool_name == "Bash":
        cmd = tool_input.get("command") or ""
        if not cmd:
            return []
        toks: list[str] = []
        for m in _ABS_PATH_RE.finditer(cmd):
            toks.append(m.group(1))
        seen_abs = set(toks)
        for m in _REL_PATH_RE.finditer(cmd):
            tok = m.group(1)
            if tok.startswith("/"):
                # Already caught by abs regex; skip dedup
                continue
            if tok in seen_abs:
                continue
            toks.append(tok)
        return toks
    return []


def _resolve_path(p: str, cwd: str) -> str:
    """Normalize p to an absolute path; relatives are joined against cwd."""
    if p.startswith("/"):
        return os.path.normpath(p)
    return os.path.normpath(os.path.join(cwd, p))


def _under_allowed(absp: str, allow_prefixes: tuple[str, ...]) -> bool:
    """True if absp is under one of the allow prefixes (each prefix ends with /)."""
    return any(absp == pre.rstrip("/") or absp.startswith(pre) for pre in allow_prefixes)


def _is_upload_exception(absp: str, except_prefixes: tuple[str, ...]) -> bool:
    """True if absp equals or sits under one of the upload-exception prefixes.

    Prefixes are pre-normalized (no trailing slash). A dir prefix `/a/b` matches
    `/a/b` itself and anything under `/a/b/`; a file prefix matches exactly.
    """
    for pre in except_prefixes:
        if absp == pre or absp.startswith(pre + "/"):
            return True
    return False


# ----------------------------------------------------------------------------
# Hook factory
# ----------------------------------------------------------------------------

def _deny_response(tool: str, raw: str, reason: str) -> dict:
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": (
                f"contamination guard: {reason} ({tool} arg '{raw[:120]}')"
            ),
        }
    }


def build_guard(
    log_path: str | None = None,
    *,
    cwd: str,
    strict: bool = True,
    upload_exceptions: tuple[str, ...] = (),
):
    """Build the PreToolUse hook for `Read|Bash|Grep|Glob` and an audit-log closer.

    Args:
        log_path: append JSONL audit entries here. None disables logging.
        cwd: the project root path passed to ClaudeAgentOptions.cwd. Required
             for relative-path resolution and (in strict mode) the allow list.
        strict: True (default) = combined allow (cwd only) + deny.
                False = legacy deny-only mode (sessions-/output/etc).
        upload_exceptions: absolute path prefixes (dirs or files) that are
            short-circuit-ALLOWED before allow/deny — used only by `--upload`
            to let the upload skills reach progress.md / the session trajectory
            / their own scripts / the /tmp staging file. Empty (default) =
            zero behavior change. Checked per-token, so other path tokens in
            the same Bash command are still scrutinized.

    Returns (hooks_dict, close_fn).
    """
    log_f = open(log_path, "a", encoding="utf-8") if log_path else None
    repo_root = str(Path(cwd).resolve())
    allow_prefixes = (repo_root + "/",) if strict else ()
    except_prefixes = tuple(os.path.normpath(p) for p in upload_exceptions)
    mode_tag = "strict" if strict else "loose"

    def _audit(rec: dict) -> None:
        if log_f is not None and not log_f.closed:
            log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_f.flush()

    async def _guard(input_, tool_use_id, ctx):
        name = input_["tool_name"]
        args = input_.get("tool_input") or {}
        for raw in _extract_path_tokens(name, args):
            if not raw:
                continue
            resolved = _resolve_path(raw, repo_root)
            # 放行例外优先于一切检查: cann-ask wiki 转存文件直接允许 (strict/loose 共享)
            if _ALLOW_EXCEPTION_RE.search(resolved):
                _audit({
                    "ts": time.time(), "tool": name, "mode": mode_tag,
                    "raw_path": raw, "resolved": resolved,
                    "stage": "allow-exception",
                    "reason": "cann-ask wiki tool-results dump",
                })
                continue
            # upload 定点放行 (仅 --upload 时 except_prefixes 非空; strict/loose 共享)。
            # 逐 token continue, 同一条 Bash 命令里其它 token 仍照常检查。
            if except_prefixes and _is_upload_exception(resolved, except_prefixes):
                _audit({
                    "ts": time.time(), "tool": name, "mode": mode_tag,
                    "raw_path": raw, "resolved": resolved,
                    "stage": "upload-exception",
                    "reason": "allowed upload path",
                })
                continue
            if strict:
                # Step 1: allowlist
                if not _under_allowed(resolved, allow_prefixes):
                    _audit({
                        "ts": time.time(), "tool": name, "mode": mode_tag,
                        "raw_path": raw, "resolved": resolved,
                        "stage": "allowlist",
                        "reason": "not under project root",
                    })
                    return _deny_response(name, raw, "path outside project root")
                # Step 2: denylist (within allowed scope)
                hit = _hits(resolved)
                if hit:
                    _audit({
                        "ts": time.time(), "tool": name, "mode": mode_tag,
                        "raw_path": raw, "resolved": resolved,
                        "stage": "denylist",
                        "reason": f"matched: {hit}",
                    })
                    return _deny_response(name, raw, f"matches deny pattern '{hit}'")
            else:
                # legacy deny-only on raw string (no path resolution)
                hit = _hits(str(raw))
                if hit:
                    _audit({
                        "ts": time.time(), "tool": name, "mode": mode_tag,
                        "raw_path": raw, "resolved": raw,
                        "stage": "denylist",
                        "reason": f"matched: {hit}",
                    })
                    return _deny_response(name, raw, f"matches deny pattern '{hit}'")
        return {}

    hooks = {
        "PreToolUse": [
            HookMatcher(matcher="Bash|Read|Grep|Glob", hooks=[_guard]),
        ],
    }

    def close() -> None:
        if log_f is not None and not log_f.closed:
            log_f.close()

    return hooks, close
