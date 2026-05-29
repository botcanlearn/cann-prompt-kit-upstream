#!/usr/bin/env python3
"""调测脚本: 给定启动命令, 构造并 dump 出最终 prompt, 不执行 agent。

支持两个 backend (与 scripts/run_eval.sh 的 BACKEND=cc|openai 默认行为一致):
  - cc     : cpk-gen-claude  —— **默认带 wiki + device + progress 复盘附加任务**
             (directive=mcp_submit_tool). 可分别用 --no-wiki / --no-device / --no-progress 关掉。
  - openai : cpk-gen-openai  —— **默认不带 wiki / device / progress** (单轮 plain_stdout)。

把目标启动命令里**与 prompt 构造相关**的参数照抄过来即可 (其余如 --model-name / --alias /
--device-eval-url / --model 等不影响 prompt 文本的参数会被自动忽略)。

示例:
    # cc backend (默认): 等价 run_eval.sh 的 BACKEND=cc (wiki+device+progress 全开)
    python scripts/dump_prompt.py --ops sigmoid
    python scripts/dump_prompt.py --ops sigmoid --device-iterations 10   # 调上板次数
    python scripts/dump_prompt.py --ops sigmoid --no-device              # 只看 wiki, 不要 device 段
    # openai backend: 等价 run_eval.sh 的 BACKEND=openai (单轮, 啥都不带)
    python scripts/dump_prompt.py --backend openai --ops sigmoid

默认输出: cc → prompt_test.md ; openai → prompt_test.openai.md (避免互相覆盖; 可 --out 覆盖)。
本脚本只调 build_prompt 拼文本, **不导入 SDK / 不连服务 / 不跑 agent**。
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
    """回显等价的真实启动命令 (按 backend 区分 cpk-gen-claude / cpk-gen-openai)。"""
    if args.backend == "openai":
        parts = ["cpk-gen-openai", "--ops", *args.ops, "--model", "<your-model>"]
        if args.no_optional:
            parts.append("--no-optional")
        if args.example != DEFAULT_EXAMPLE:
            parts += ["--example", args.example]
        if args.extra_prompt:
            parts += ["--extra-prompt", *args.extra_prompt]
        return " ".join(parts)
    # cc: wiki/device/progress 默认开, 这里按 --no-* 反推真实命令
    parts = ["cpk-gen-claude", "--ops", *args.ops]
    if args.example != DEFAULT_EXAMPLE:
        parts += ["--example", args.example]
    if not args.no_wiki:
        parts += ["--with-wiki", "--wiki-mode", args.wiki_mode]
    if args.no_progress:
        parts.append("--no-progress")
    if not args.no_device:
        parts += ["--with-device", "--device-iterations", str(args.device_iterations)]
    if args.no_optional:
        parts.append("--no-optional")
    if args.extra_prompt:
        parts += ["--extra-prompt", *args.extra_prompt]
    return " ".join(parts)


def _build_one(args: argparse.Namespace, op: str) -> tuple[str, bool]:
    """按 backend 拼一个 op 的 prompt, 返回 (prompt, progress_on)。"""
    common = dict(
        include_optional=not args.no_optional,
        extra_prompts=args.extra_prompt or [],
        example=args.example,
    )
    if args.backend == "openai":
        # 与 cpk-gen-openai 完全一致: 单轮 plain_stdout, 无 wiki/device/progress
        return build_prompt(op, directive="plain_stdout", **common), False

    # cc: 与 cpk-gen-claude 一致, 默认 wiki+device+progress 全开, 用 --no-* 关掉
    with_wiki = not args.no_wiki
    with_device = not args.no_device
    # progress 跟 cpk-gen-claude 一样随 wiki 开 (progress_on = with_wiki and not --no-progress)
    progress_on = with_wiki and not args.no_progress
    progress_path = f"<out_dir>/{op}.progress.md" if progress_on else None
    prompt = build_prompt(
        op,
        directive="mcp_submit_tool",
        with_wiki=with_wiki,
        wiki_mode=args.wiki_mode,
        with_device=with_device,
        max_device_iters=args.device_iterations,
        with_progress=progress_on,
        progress_path=progress_path,
        **common,
    )
    return prompt, progress_on


def main() -> None:
    parser = argparse.ArgumentParser(
        description="构造并 dump prompt 到 markdown, 不执行 agent (调测用)。"
                    "只识别与 prompt 构造相关的参数, 其余参数忽略。"
    )
    parser.add_argument("--backend", choices=("cc", "openai"), default="cc",
                        help="cc=cpk-gen-claude (默认 wiki+device+progress 全开); "
                             "openai=cpk-gen-openai (单轮, 都不带). 默认 cc")
    parser.add_argument("--ops", nargs="+", required=True,
                        help="算子名 (在 prompts/ops/level*/<op>/ 下), 可多个")
    parser.add_argument("--example", default=DEFAULT_EXAMPLE,
                        help=f"# 示例代码 用哪个 one-shot 示例 (prompts/examples/<name>/), 默认 {DEFAULT_EXAMPLE}")
    # ---- cc 专属: 默认全开, 用 --no-* 关掉 (openai 忽略) ----
    parser.add_argument("--no-wiki", action="store_true",
                        help="[cc] 关闭知识库 (默认开; 关掉同时也关 progress)")
    parser.add_argument("--no-device", action="store_true",
                        help="[cc] 关闭上板 Device 段 (默认开)")
    parser.add_argument("--no-progress", action="store_true",
                        help="[cc] 关闭 wiki 反馈复盘附加任务 (默认随 wiki 开)")
    parser.add_argument("--wiki-mode", choices=("skill", "local"), default="skill",
                        help="[cc] 知识库模式, 默认 skill")
    parser.add_argument("--device-iterations", type=int, default=10,
                        help="[cc] try_kernel 上限次数 (写进 device 段), 默认 10 (与 run_eval.sh cc 一致)")
    # ---- 通用 ----
    parser.add_argument("--no-optional", action="store_true",
                        help="跳过 prompts/optional/*.md (# 附加任务的用户自定义块) 注入")
    parser.add_argument("--extra-prompt", nargs="*", default=None,
                        help="临时追加 md 文件路径 (可多个)")
    parser.add_argument("--out", default=None,
                        help="输出文件 (相对路径写到仓根). 默认 cc→prompt_test.md, openai→prompt_test.openai.md")

    args, ignored = parser.parse_known_args()
    if ignored:
        print(f"[INFO] 忽略与 prompt 构造无关的参数: {ignored}")

    avail_examples = list_examples()
    if args.example not in avail_examples:
        parser.error(f"--example '{args.example}' 不存在; 可用 example: {avail_examples or '(空)'}")

    # openai 单轮模式不吃 cc 专属参数, 误传给个提示 (不报错)
    if args.backend == "openai":
        cc_only = [f for f, on in (("--no-wiki", args.no_wiki),
                                   ("--no-device", args.no_device),
                                   ("--no-progress", args.no_progress)) if on]
        if cc_only:
            print(f"[INFO] backend=openai 单轮模式本就不带 wiki/device/progress, 以下参数无意义已忽略: {cc_only}")

    cmd = _simulated_cmd(args)
    sections: list[str] = []
    for op in args.ops:
        prompt, progress_on = _build_one(args, op)
        sections.append(
            f"<!-- ===== backend={args.backend} | op: {op} | prompt_len={len(prompt)} chars "
            f"| progress={progress_on} ===== -->\n"
            f"<!-- simulated cmd: {cmd} -->\n\n{prompt}"
        )
        print(f"[OK] [{args.backend}] {op}: prompt_len={len(prompt)} chars (progress={progress_on})")

    out_name = args.out or ("prompt_test.md" if args.backend == "cc" else f"prompt_test.{args.backend}.md")
    out_path = Path(out_name)
    if not out_path.is_absolute():
        out_path = Path(__file__).resolve().parents[1] / out_path
    out_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print(f"[DONE] 写入 {out_path}")


if __name__ == "__main__":
    main()
