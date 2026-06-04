#!/usr/bin/env python3
"""CLI: 一键 setup cann-wiki skills + .mcp.json 指向 wiki MCP server.

`cpk-gen-claude --with-wiki` (及 --upload) 依赖两件事 (都在仓根, 都不入 git):
  1. `<repo>/.claude/skills/<name>/` 软链 → cann-wiki-skills 仓的 skill 目录
     (cann-ask / setup-cann-wiki 给检索; progress-upload / session-upload 给 --upload)
  2. `<repo>/.mcp.json` 写 wiki MCP server URL

本脚本把这两件一次做了, 跑完即可 `cpk-gen-claude --with-wiki [--upload]`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from cann_prompt_kit import REPO_ROOT


SKILL_NAMES = ("cann-ask", "setup-cann-wiki", "progress-upload", "session-upload")
DEFAULT_SKILLS_DIR = REPO_ROOT.parent / "cann-wiki-skills" / "skills" / "wiki"
DEFAULT_MCP_URL = "http://localhost:3000/mcp"


def _link_skill(skills_src_dir: Path, skill_name: str, force: bool) -> str:
    src = (skills_src_dir / skill_name).resolve()
    if not src.is_dir():
        raise SystemExit(f"[ERROR] skill 源目录不存在: {src}")
    dst_parent = REPO_ROOT / ".claude" / "skills"
    dst_parent.mkdir(parents=True, exist_ok=True)
    dst = dst_parent / skill_name
    if dst.is_symlink() or dst.exists():
        if not force:
            return f"[SKIP] {dst} 已存在 (用 --force 覆盖)"
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            import shutil
            shutil.rmtree(dst)
    dst.symlink_to(src)
    return f"[OK]   {dst} → {src}"


def _write_mcp_json(mcp_url: str, force: bool) -> str:
    path = REPO_ROOT / ".mcp.json"
    body = {
        "mcpServers": {
            "cann-wiki": {
                "type": "http",
                "url": mcp_url,
            }
        }
    }
    if path.exists() and not force:
        return f"[SKIP] {path} 已存在 (用 --force 覆盖)"
    path.write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return f"[OK]   {path} (cann-wiki → {mcp_url})"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Setup .claude/skills/cann-ask + .mcp.json for cpk-gen-claude --with-wiki"
    )
    parser.add_argument("--skills-dir", default=str(DEFAULT_SKILLS_DIR),
                        help=f"cann-wiki-skills/skills/wiki/ 路径; 默认 {DEFAULT_SKILLS_DIR}")
    parser.add_argument("--mcp-url",
                        default=os.environ.get("CANN_WIKI_MCP_URL", DEFAULT_MCP_URL),
                        help=f"wiki MCP server URL; 默认 env CANN_WIKI_MCP_URL 或 {DEFAULT_MCP_URL}")
    parser.add_argument("--force", action="store_true",
                        help="覆盖已存在的 .claude/skills/<skill> 软链 和 .mcp.json")
    parser.add_argument("--skip-skills", action="store_true",
                        help="只写 .mcp.json, 不动 .claude/skills/")
    parser.add_argument("--skip-mcp", action="store_true",
                        help="只配 .claude/skills/, 不动 .mcp.json")
    args = parser.parse_args()

    skills_src = Path(args.skills_dir).resolve()
    print(f"Repo root  : {REPO_ROOT}")
    print(f"Skills src : {skills_src}")
    print(f"MCP url    : {args.mcp_url}")
    print()

    if not args.skip_skills:
        for name in SKILL_NAMES:
            print(_link_skill(skills_src, name, args.force))
    if not args.skip_mcp:
        print(_write_mcp_json(args.mcp_url, args.force))

    print()
    print("Done. 跑生成: cpk-gen-claude --ops sigmoid --with-wiki")


if __name__ == "__main__":
    main()
