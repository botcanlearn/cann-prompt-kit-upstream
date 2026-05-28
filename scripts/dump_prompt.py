#!/usr/bin/env python3
"""调测脚本: 给定 cpk-gen-claude 风格的启动命令, 构造并 dump 出最终 prompt, 不执行 agent.

把目标启动命令里**与 prompt 构造相关**的参数照抄过来即可 (其余 cpk-gen-claude
参数如 --model-name / --alias / --device-eval-url 等会被自动忽略, 不影响 prompt 文本)。

示例 (对应 README 的标准启动命令):
    python scripts/dump_prompt.py --ops sigmoid --with-wiki --with-device \\
        --model-name cc-wiki-device --device-iterations 10
    # → 把构造出的 prompt 写到仓根 prompt_test.md

注意: 本脚本只调用 build_prompt 拼 prompt 文本, **不导入 claude SDK、不连评测服务、不跑 agent**。
progress 复盘默认随 --with-wiki 开启 (与 cpk-gen-claude 一致), 可用 --no-progress 关闭;
dump 时用一个示意性的 progress_path 占位 (真实运行时是 <out_dir>/<op>.progress.md)。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 允许不装包直接跑
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cann_prompt_kit import DEFAULT_EXAMPLE  # noqa: E402
from cann_prompt_kit.prompt import build_prompt, list_examples  # noqa: E402


def _simulated_cmd(args: argparse.Namespace) -> str:
    parts = ["cpk-gen-claude", "--ops", *args.ops]
    if args.example != DEFAULT_EXAMPLE:
        parts += ["--example", args.example]
    if args.with_wiki:
        parts += ["--with-wiki", "--wiki-mode", args.wiki_mode]
    if args.no_progress:
        parts.append("--no-progress")
    if args.with_device:
        parts += ["--with-device", "--device-iterations", str(args.device_iterations)]
    if args.no_optional:
        parts.append("--no-optional")
    if args.extra_prompt:
        parts += ["--extra-prompt", *args.extra_prompt]
    return " ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="构造并 dump prompt 到 markdown, 不执行 agent (调测用)。"
                    "只识别与 prompt 构造相关的参数, 其余参数忽略。"
    )
    parser.add_argument("--ops", nargs="+", required=True,
                        help="算子名 (在 prompts/ops/level*/<op>/ 下), 可多个")
    parser.add_argument("--example", default=DEFAULT_EXAMPLE,
                        help=f"# 示例代码 用哪个 one-shot 示例 (prompts/examples/<name>/), 默认 {DEFAULT_EXAMPLE}")
    parser.add_argument("--with-wiki", action="store_true",
                        help="启用知识库 → 注入 WORKFLOW 的『知识库使用的注意事项』, 并默认开 progress")
    parser.add_argument("--wiki-mode", choices=("skill", "local"), default="skill")
    parser.add_argument("--no-progress", action="store_true",
                        help="关闭 wiki 反馈复盘 (progress_log); 默认随 --with-wiki 开")
    parser.add_argument("--with-device", action="store_true",
                        help="启用上板 → 注入 WORKFLOW 的『Device测试代码的注意事项』")
    parser.add_argument("--device-iterations", type=int, default=5,
                        help="try_kernel 上限次数 (写进 device 段), 默认 5")
    parser.add_argument("--no-optional", action="store_true",
                        help="跳过 prompts/optional/*.md (# 附加任务的用户自定义块) 注入")
    parser.add_argument("--extra-prompt", nargs="*", default=None,
                        help="临时追加 md 文件路径 (可多个)")
    parser.add_argument("--out", default="prompt_test.md",
                        help="输出文件, 相对路径写到仓根, 默认 prompt_test.md")

    args, ignored = parser.parse_known_args()
    if ignored:
        print(f"[INFO] 忽略与 prompt 构造无关的参数: {ignored}")

    avail_examples = list_examples()
    if args.example not in avail_examples:
        parser.error(f"--example '{args.example}' 不存在; 可用 example: {avail_examples or '(空)'}")

    # 与 cpk-gen-claude 一致: progress 默认随 --with-wiki 开, --no-progress 可关
    progress_on = args.with_wiki and not args.no_progress

    cmd = _simulated_cmd(args)
    sections: list[str] = []
    for op in args.ops:
        progress_path = f"<out_dir>/{op}.progress.md" if progress_on else None
        prompt = build_prompt(
            op,
            directive="mcp_submit_tool",          # claude 路径
            include_optional=not args.no_optional,
            extra_prompts=args.extra_prompt or [],
            with_wiki=args.with_wiki,
            wiki_mode=args.wiki_mode,
            with_device=args.with_device,
            max_device_iters=args.device_iterations,
            with_progress=progress_on,
            progress_path=progress_path,
            example=args.example,
        )
        sections.append(
            f"<!-- ===== op: {op} | prompt_len={len(prompt)} chars | progress={progress_on} ===== -->\n"
            f"<!-- simulated cmd: {cmd} -->\n\n{prompt}"
        )
        print(f"[OK] {op}: prompt_len={len(prompt)} chars (progress={progress_on})")

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path(__file__).resolve().parents[1] / out_path
    out_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print(f"[DONE] 写入 {out_path}")


if __name__ == "__main__":
    main()
