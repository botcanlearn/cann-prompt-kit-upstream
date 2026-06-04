#!/usr/bin/env python3
"""调测脚本: 给定启动命令, 构造并 dump 出最终 prompt, 不执行 agent。

支持两个 backend (与 scripts/run_eval.sh 的 BACKEND=cc|openai 默认行为一致):
  - cc     : cpk-gen-claude  —— **默认带 wiki + device + progress 复盘附加任务**
             (directive=mcp_submit_tool). 可分别用 --no-wiki / --no-device / --no-progress 关掉。
  - openai : cpk-gen-openai  —— **默认不带 wiki / device / progress** (单轮 plain_stdout)。

把目标启动命令里**与 prompt 构造相关**的参数照抄过来即可 (其余如 --model-name / --alias /
--device-eval-url / --model 等不影响 prompt 文本的参数会被自动忽略)。

算子名自动路由评测集: cann-bench (4-string 直调) 或 MultiKernelBench (6-string 注册)。
两套同名时 cann-bench 优先, MKB 同名版本用别名 '<op>_mkb' 路由。MKB 走独立的壳, 无
上板/复盘设施 (device/progress 段对 MKB 不生效)。

示例:
    # cc backend (默认): 等价 run_eval.sh 的 BACKEND=cc (wiki+device+progress 全开)
    python tools/dump_prompt.py --ops sigmoid
    python tools/dump_prompt.py --ops sigmoid --device-iterations 10   # 调上板次数
    python tools/dump_prompt.py --ops sigmoid --no-device              # 只看 wiki, 不要 device 段
    python tools/dump_prompt.py --ops sigmoid --with-self-narration    # 验证强制 Agent 自述段
    # openai backend: 等价 run_eval.sh 的 BACKEND=openai (单轮, 啥都不带)
    python tools/dump_prompt.py --backend openai --ops sigmoid
    # MultiKernelBench: 验证 6 块注册算子 prompt
    python tools/dump_prompt.py --ops matmul_with_transposed_b        # MKB 算子
    python tools/dump_prompt.py --ops sigmoid_mkb                      # MKB 同名算子 (别名)
    python tools/dump_prompt.py --mkb-category fuse                    # 整个 category
    python tools/dump_prompt.py --ops-yaml prompts/ops/multikernelbench/selected_ops.yaml

默认输出: cc → prompt_test.md ; openai → prompt_test.openai.md (避免互相覆盖; 可 --out 覆盖)。
本脚本只调 build_prompt 拼文本, **不导入 SDK / 不连服务 / 不跑 agent**。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

# 允许不装包直接跑
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cann_prompt_kit import DEFAULT_EXAMPLE  # noqa: E402
from cann_prompt_kit.prompt import build_prompt, list_examples  # noqa: E402


def _load_ops_yaml(path: str) -> list[str]:
    """从选择清单 yaml (如 selected_ops.yaml) 读出算子名列表 (顶层 `ops:` 下每项的 name)。"""
    obj = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    items = obj.get("ops", []) if isinstance(obj, dict) else (obj or [])
    names: list[str] = []
    for it in items:
        if isinstance(it, dict) and it.get("name"):
            names.append(it["name"])
        elif isinstance(it, str):
            names.append(it)
    return names


def _expand_ops(args: argparse.Namespace) -> list[str]:
    """汇总待 dump 的算子名: --ops + --ops-yaml + --mkb-category, 去重保序。

    --ops-yaml / --mkb-category 是 **MKB 专用** 选择来源 (selected/smoke 清单、按 category 展开),
    其中与 cann-bench 同名的算子 (gru / lstm / rms_norm 等) 会自动改用别名 '<op>_mkb', 确保路由到
    MKB 而非被 cann-bench 优先级抢走。--ops (手动) 保持字面, 由用户自行决定是否带 _mkb 后缀。
    """
    from cann_prompt_kit.prompt.op_spec import list_ops
    from cann_prompt_kit.prompt.mkb_spec import list_mkb_ops, list_mkb_ops_in_category

    cb = set(list_ops())
    mkb = set(list_mkb_ops())

    def _mkb_token(name: str) -> str:
        return f"{name}_mkb" if (name in cb and name in mkb) else name

    ops: list[str] = list(args.ops or [])
    if args.ops_yaml:
        for y in args.ops_yaml:
            ops += [_mkb_token(n) for n in _load_ops_yaml(y)]
    if args.mkb_category:
        for cat in args.mkb_category:
            ops += [_mkb_token(n) for n in list_mkb_ops_in_category(cat)]
    seen: set[str] = set()
    out: list[str] = []
    for o in ops:
        if o not in seen:
            seen.add(o)
            out.append(o)
    return out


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
    if args.with_self_narration:
        parts.append("--with-self-narration")
    if args.no_optional:
        parts.append("--no-optional")
    if args.extra_prompt:
        parts += ["--extra-prompt", *args.extra_prompt]
    return " ".join(parts)


def _build_one(args: argparse.Namespace, op: str) -> tuple[str, bool, str]:
    """按 backend 拼一个 op 的 prompt, 返回 (prompt, progress_on, eval_set)。

    eval_set 由算子名自动路由 (cann_bench / mkb)。两套评测集的 WORKFLOW (wiki + device)
    与 # 附加任务 (progress_log) 行为完全一致, 故这里不按 eval_set 区别对待。
    """
    from cann_prompt_kit.prompt.op_spec import resolve_eval_set
    eval_set, _real = resolve_eval_set(op)

    common = dict(
        include_optional=not args.no_optional,
        extra_prompts=args.extra_prompt or [],
        example=args.example,
    )
    if args.backend == "openai":
        # 与 cpk-gen-openai 完全一致: 单轮 plain_stdout, 无 wiki/device/progress
        return build_prompt(op, directive="plain_stdout", **common), False, eval_set

    # cc: 与 cpk-gen-claude 一致, 默认 wiki+device+progress 全开, 用 --no-* 关掉 (两套一致)
    with_wiki = not args.no_wiki
    with_device = not args.no_device
    progress_on = with_wiki and not args.no_progress
    progress_path = f"<out_dir>/{op}.progress.md" if progress_on else None
    prompt = build_prompt(
        op,
        directive="mcp_submit_tool",
        with_wiki=with_wiki,
        wiki_mode=args.wiki_mode,
        with_device=with_device,
        max_device_iters=args.device_iterations,
        with_self_narration=args.with_self_narration,
        with_progress=progress_on,
        progress_path=progress_path,
        **common,
    )
    return prompt, progress_on, eval_set


def main() -> None:
    parser = argparse.ArgumentParser(
        description="构造并 dump prompt 到 markdown, 不执行 agent (调测用)。"
                    "只识别与 prompt 构造相关的参数, 其余参数忽略。"
    )
    parser.add_argument("--backend", choices=("cc", "openai"), default="cc",
                        help="cc=cpk-gen-claude (默认 wiki+device+progress 全开); "
                             "openai=cpk-gen-openai (单轮, 都不带). 默认 cc")
    parser.add_argument("--ops", nargs="*", default=None,
                        help="算子名, 可多个。按名自动路由评测集: cann-bench "
                             "(prompts/ops/cann_bench/level*/<op>/) 或 MultiKernelBench "
                             "(prompts/ops/multikernelbench/<category>/<op>.py)。两套同名时 cann-bench "
                             "优先, MKB 同名版本用别名 '<op>_mkb' 路由。")
    parser.add_argument("--ops-yaml", nargs="*", default=None,
                        help="从选择清单 yaml 读算子名 (顶层 ops: 下每项 name), 可多个文件。"
                             "例: prompts/ops/multikernelbench/selected_ops.yaml")
    parser.add_argument("--mkb-category", nargs="*", default=None,
                        help="展开某 MKB category 下全部算子 (如 fuse / attention / matmul), 可多个。")
    parser.add_argument("--example", default=DEFAULT_EXAMPLE,
                        help=f"[仅 cann-bench] # 示例代码 用哪个 one-shot 示例 "
                             f"(prompts/examples/cann_bench/<name>/), 默认 {DEFAULT_EXAMPLE}。"
                             f"MKB 的 one-shot 按 category 自动选取, 忽略本参数。")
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
    parser.add_argument("--with-self-narration", action="store_true",
                        help="[cc] 注入 '## 强制 Agent 自述' 段 (4 时间点结构化反思)。"
                             "默认关 (与真实 cpk-gen-claude 一致, 该开关默认 OFF)")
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

    ops = _expand_ops(args)
    if not ops:
        parser.error("需要至少一个算子: 用 --ops / --ops-yaml / --mkb-category 指定")
    args.ops = ops

    avail_examples = list_examples()
    if args.example not in avail_examples:
        parser.error(f"--example '{args.example}' 不存在; 可用 example: {avail_examples or '(空)'}")

    # openai 单轮模式不吃 cc 专属参数, 误传给个提示 (不报错)
    if args.backend == "openai":
        cc_only = [f for f, on in (("--no-wiki", args.no_wiki),
                                   ("--no-device", args.no_device),
                                   ("--no-progress", args.no_progress),
                                   ("--with-self-narration", args.with_self_narration)) if on]
        if cc_only:
            print(f"[INFO] backend=openai 单轮模式本就不带 wiki/device/progress, 以下参数无意义已忽略: {cc_only}")

    cmd = _simulated_cmd(args)
    sections: list[str] = []
    for op in args.ops:
        prompt, progress_on, eval_set = _build_one(args, op)
        sections.append(
            f"<!-- ===== backend={args.backend} | eval_set={eval_set} | op: {op} "
            f"| prompt_len={len(prompt)} chars | progress={progress_on} ===== -->\n"
            f"<!-- simulated cmd: {cmd} -->\n\n{prompt}"
        )
        print(f"[OK] [{args.backend}/{eval_set}] {op}: prompt_len={len(prompt)} chars (progress={progress_on})")

    out_name = args.out or ("prompt_test.md" if args.backend == "cc" else f"prompt_test.{args.backend}.md")
    out_path = Path(out_name)
    if not out_path.is_absolute():
        out_path = Path(__file__).resolve().parents[1] / out_path
    out_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print(f"[DONE] 写入 {out_path}")


if __name__ == "__main__":
    main()
