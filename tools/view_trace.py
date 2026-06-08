#!/usr/bin/env python3
"""
view_trace.py — Render a single agent trajectory MD file as a readable HTML.

Single-column vertical timeline. Every agent operation is shown
(wiki / try_kernel / Write / Edit / Bash / Read / Grep / etc.). try_kernel
rows include per-file unified_diff vs the previous try_kernel.

Shares parsing / node-building / diff / CSS / per-node rendering with
compare_trace.py via _trace_lib.

Usage:
    python tools/view_trace.py TRACE.md [-o OUTPUT.html] [--label "noWiki"]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _trace_lib import (  # noqa: E402
    Node,
    build_nodes,
    compute_diffs,
    compute_kb_funnel,
    parse_trajectory,
    render_node,
    render_kb_funnel,
    render_legend_and_filter,
    esc,
    CSS_BASE,
    CSS_ONE_COLUMN,
    JS_INTERACT,
)


def render_single_html(nodes: list[Node], label: str, file_name: str) -> str:
    parts: list[str] = []
    parts.append("<!doctype html>")
    parts.append('<html lang="en"><head><meta charset="utf-8">')
    parts.append(f"<title>view_trace: {esc(file_name)}</title>")
    parts.append(f"<style>{CSS_BASE}{CSS_ONE_COLUMN}</style>")
    parts.append("</head><body>")

    parts.append('<div class="topbar">')
    parts.append(f'<h1>view_trace: <span style="color:#fcd34d">{esc(file_name)}</span></h1>')
    parts.append(
        '<div class="controls">'
        '<button onclick="expandAll()">Expand all</button>'
        '<button onclick="collapseAll()">Collapse all</button>'
        '</div>'
    )
    parts.append("</div>")

    parts.append(render_legend_and_filter([(label, nodes)]))

    parts.append('<div class="grid">')
    parts.append(f'<div class="col-header"><div class="ch-label">{esc(label)}</div></div>')
    # KB-funnel — non-sticky, below the (sticky) col-header, scrolls with content.
    funnel = render_kb_funnel(compute_kb_funnel(nodes))
    if funnel:
        parts.append(f'<div class="cell kbf-cell">{funnel}</div>')

    # Render nodes in a single column. Group by sync points so we still see the
    # "▶ Sync point #N" headers as the agent's iteration milestones.
    sync_counter = 0
    pending: list[Node] = []

    def _emit_block(block_nodes: list[Node], sync_node: Node | None) -> None:
        nonlocal sync_counter
        for j, n in enumerate(block_nodes):
            parts.append('<div class="cell">')
            parts.append(render_node(n, side="V", idx=sync_counter * 1000 + j))
            parts.append("</div>")
        if sync_node is not None:
            sync_counter += 1
            parts.append('<div class="cell sync-row">')
            parts.append(f'<div class="sync-marker">▶ Sync point #{sync_counter}</div>')
            parts.append(render_node(sync_node, side="V", idx=sync_counter * 1000 + 999))
            parts.append("</div>")

    for n in nodes:
        if n.is_sync:
            _emit_block(pending, n)
            pending = []
        else:
            pending.append(n)
    if pending:
        _emit_block(pending, None)

    parts.append("</div>")
    parts.append(f"<script>{JS_INTERACT}</script>")
    parts.append("</body></html>")
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", type=Path, help="Trajectory markdown file.")
    ap.add_argument("-o", "--output", type=Path, default=None,
                    help="Output HTML path. Default: <trace>.view.html alongside the input.")
    ap.add_argument("--label", default=None, help="Display label (default: file stem).")
    args = ap.parse_args()

    if not args.trace.exists():
        print(f"error: {args.trace} not found", file=sys.stderr)
        return 2

    output = args.output or args.trace.with_suffix(".view.html")
    label = args.label or args.trace.stem

    print(f"[1/4] parsing {args.trace.name}...", file=sys.stderr)
    events = parse_trajectory(args.trace)
    print(f"      {len(events)} raw events", file=sys.stderr)

    print("[2/4] building timeline nodes...", file=sys.stderr)
    nodes = build_nodes(events)
    n_sync = sum(1 for n in nodes if n.is_sync)
    print(f"      {len(nodes)} nodes ({n_sync} sync)", file=sys.stderr)

    print("[3/4] computing diffs...", file=sys.stderr)
    compute_diffs(nodes)

    print("[4/4] rendering HTML...", file=sys.stderr)
    html_out = render_single_html(nodes, label=label, file_name=args.trace.name)
    output.write_text(html_out, encoding="utf-8")
    print(f"done: {output} ({len(html_out)/1024:.1f} KB)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
