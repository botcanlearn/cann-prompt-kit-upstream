#!/usr/bin/env python3
"""
compare_trace.py — Side-by-side HTML comparison of two agent dev trajectories.

Aligns two trajectory markdown files by try_kernel submissions, renders a
collapsible vertical timeline of ALL agent operations (wiki / try_kernel /
Write / Edit / Bash / Read / Grep / Glob / Skill / Agent / TodoWrite / etc.).

try_kernel rows show per-file unified_diff vs the previous try_kernel.

Pure Python (stdlib only). Parses markdown by structural anchors; content is
preserved byte-for-byte. JSON is pretty-printed only for display.

Usage:
    python tools/compare_trace.py LEFT.md RIGHT.md [-o OUTPUT.html]
                                  [--label-left "noWiki"] [--label-right "withWiki"]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make sibling-module import work when invoked as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _trace_lib import (  # noqa: E402
    Node,
    Phase,
    align_traces,
    build_nodes,
    compute_diffs,
    compute_kb_funnel,
    parse_trajectory,
    render_node,
    render_kb_funnel,
    render_legend_and_filter,
    esc,
    CSS_BASE,
    CSS_TWO_COLUMN,
    JS_INTERACT,
)


def render_compare_html(
    phases: list[Phase],
    label_left: str,
    label_right: str,
    file_left: str,
    file_right: str,
    nodes_left: list[Node],
    nodes_right: list[Node],
) -> str:
    parts: list[str] = []
    parts.append("<!doctype html>")
    parts.append('<html lang="en"><head><meta charset="utf-8">')
    parts.append(f"<title>compare_trace: {esc(file_left)} vs {esc(file_right)}</title>")
    parts.append(f"<style>{CSS_BASE}{CSS_TWO_COLUMN}</style>")
    parts.append("</head><body>")

    parts.append('<div class="topbar">')
    parts.append(
        f'<h1>compare_trace: <span style="color:#fcd34d">{esc(file_left)}</span>'
        f' vs <span style="color:#a7f3d0">{esc(file_right)}</span></h1>'
    )
    parts.append(
        '<div class="controls">'
        '<button onclick="expandAll()">Expand all</button>'
        '<button onclick="collapseAll()">Collapse all</button>'
        '</div>'
    )
    parts.append("</div>")

    parts.append(render_legend_and_filter([
        (f"LEFT {label_left}", nodes_left),
        (f"RIGHT {label_right}", nodes_right),
    ]))

    parts.append('<div class="grid">')
    parts.append(f'<div class="col-header col-left"><div class="ch-label">LEFT — {esc(label_left)}</div></div>')
    parts.append(f'<div class="col-header col-right"><div class="ch-label">RIGHT — {esc(label_right)}</div></div>')

    # KB-funnel row — non-sticky, sits below the (sticky) col-headers and scrolls
    # away with the timeline. Both cells are emitted (one may be empty) so the two
    # columns stay aligned even when only one trajectory loaded the KB.
    funnel_left = render_kb_funnel(compute_kb_funnel(nodes_left))
    funnel_right = render_kb_funnel(compute_kb_funnel(nodes_right))
    if funnel_left or funnel_right:
        parts.append('<div class="phase">')
        parts.append(f'<div class="cell left kbf-cell">{funnel_left}</div>')
        parts.append(f'<div class="cell right kbf-cell">{funnel_right}</div>')
        parts.append("</div>")

    for ph_i, ph in enumerate(phases):
        left_html: list[str] = []
        right_html: list[str] = []
        for j, n in enumerate(ph.pre_left):
            left_html.append(render_node(n, side="L", idx=ph_i * 1000 + j))
        for j, n in enumerate(ph.pre_right):
            right_html.append(render_node(n, side="R", idx=ph_i * 1000 + j))

        parts.append('<div class="phase">')
        parts.append('<div class="cell left">' + ("".join(left_html) or '<div class="cell empty">(no events)</div>') + "</div>")
        parts.append('<div class="cell right">' + ("".join(right_html) or '<div class="cell empty">(no events)</div>') + "</div>")
        parts.append("</div>")

        if ph.sync_left is not None or ph.sync_right is not None:
            parts.append('<div class="sync-row">')
            for side, sn in (("L", ph.sync_left), ("R", ph.sync_right)):
                parts.append(f'<div class="cell {"left" if side=="L" else "right"}">')
                parts.append(f'<div class="sync-marker">▶ Sync point #{ph_i + 1}</div>')
                if sn is not None:
                    parts.append(render_node(sn, side=side, idx=ph_i * 1000 + 999))
                else:
                    parts.append('<div class="cell empty">(no corresponding try_kernel on this side)</div>')
                parts.append("</div>")
            parts.append("</div>")

    parts.append("</div>")
    parts.append(f"<script>{JS_INTERACT}</script>")
    parts.append("</body></html>")
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("left", type=Path, help="Left trajectory markdown file.")
    ap.add_argument("right", type=Path, help="Right trajectory markdown file.")
    ap.add_argument("-o", "--output", type=Path, default=Path("compare_trace.html"),
                    help="Output HTML file path (default: compare_trace.html).")
    ap.add_argument("--label-left", default=None, help="Display label for the left trace.")
    ap.add_argument("--label-right", default=None, help="Display label for the right trace.")
    args = ap.parse_args()

    if not args.left.exists():
        print(f"error: {args.left} not found", file=sys.stderr)
        return 2
    if not args.right.exists():
        print(f"error: {args.right} not found", file=sys.stderr)
        return 2

    label_left = args.label_left or args.left.stem
    label_right = args.label_right or args.right.stem

    print(f"[1/4] parsing {args.left.name}...", file=sys.stderr)
    events_left = parse_trajectory(args.left)
    print(f"      {len(events_left)} raw events", file=sys.stderr)
    print(f"[1/4] parsing {args.right.name}...", file=sys.stderr)
    events_right = parse_trajectory(args.right)
    print(f"      {len(events_right)} raw events", file=sys.stderr)

    print("[2/4] building timeline nodes...", file=sys.stderr)
    nodes_left = build_nodes(events_left)
    nodes_right = build_nodes(events_right)
    print(f"      LEFT: {len(nodes_left)} nodes ({sum(1 for n in nodes_left if n.is_sync)} sync)", file=sys.stderr)
    print(f"      RIGHT: {len(nodes_right)} nodes ({sum(1 for n in nodes_right if n.is_sync)} sync)", file=sys.stderr)

    print("[3/4] computing diffs...", file=sys.stderr)
    compute_diffs(nodes_left)
    compute_diffs(nodes_right)

    print("[4/4] rendering HTML...", file=sys.stderr)
    phases = align_traces(nodes_left, nodes_right)
    html_out = render_compare_html(
        phases,
        label_left=label_left, label_right=label_right,
        file_left=args.left.name, file_right=args.right.name,
        nodes_left=nodes_left, nodes_right=nodes_right,
    )
    args.output.write_text(html_out, encoding="utf-8")
    print(f"done: {args.output} ({len(html_out)/1024:.1f} KB)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
