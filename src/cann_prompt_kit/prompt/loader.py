"""Load + render prompt fragments.

`load_md(name)`         读 prompts/<name>.md (name 形如 'fixed/rules/anti_hack')
`render_template(t,**)` 替换 {{key}} placeholder (双花括号, 避开 C++/cmake 单花括号)
`scan_optional()`       扫 prompts/optional/*.md, 按文件名排序 concat (排除 README*)
`load_extra(paths)`     读 cli --extra-prompt 显式指定的 md 文件路径
"""
from __future__ import annotations

import re
from pathlib import Path

from cann_prompt_kit import PROMPTS_DIR

_TEMPLATE_RE = re.compile(r"\{\{(\w+)\}\}")


def load_md(name: str) -> str:
    """读 prompts/<name>.md. name 不含 .md 后缀."""
    path = PROMPTS_DIR / f"{name}.md"
    with path.open("r", encoding="utf-8") as f:
        return f.read()


def render_template(text: str, **mapping) -> str:
    """替换 `{{key}}` 占位符. 未匹配的占位符原样保留 (方便链式渲染)."""
    return _TEMPLATE_RE.sub(
        lambda m: str(mapping.get(m.group(1), m.group(0))),
        text,
    )


def scan_optional(optional_dir: Path | None = None) -> str:
    """扫描 prompts/optional/*.md 按文件名排序 concat. 排除 README*.md (说明性文件).

    返回 concat 后的字符串 (含两条分隔线); 没有任何文件则返回空串.
    """
    d = optional_dir or (PROMPTS_DIR / "optional")
    if not d.is_dir():
        return ""
    files = sorted(p for p in d.glob("*.md") if not p.name.lower().startswith("readme"))
    if not files:
        return ""
    parts = []
    for p in files:
        body = p.read_text(encoding="utf-8").rstrip()
        if body:
            parts.append(f"--- optional: {p.stem} ---\n{body}")
    return "\n\n".join(parts) if parts else ""


def load_extra(paths: list[str]) -> str:
    """读 --extra-prompt 显式指定的 md 文件(列表), concat 返回. 路径可绝对或相对 cwd."""
    if not paths:
        return ""
    parts = []
    for p_str in paths:
        p = Path(p_str)
        body = p.read_text(encoding="utf-8").rstrip()
        if body:
            parts.append(f"--- extra: {p.stem} ---\n{body}")
    return "\n\n".join(parts) if parts else ""
