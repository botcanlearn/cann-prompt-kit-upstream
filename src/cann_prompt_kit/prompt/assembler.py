"""Assemble the full prompt from fixed + optional + extra blocks.

main_assembly.md 是壳, 用 {{BLOCK_NAME}} 占位拼各固定块 + 可选的 WORKFLOW 章节 + 附加任务.

文档骨架 (见 prompts/fixed/main_assembly.md):
    # 任务  (## TASK / ## ALGORITHM SPEC / ## OUTPUT CONTRACT[含提交方式])
    # WORKFLOW 工作流  (仅 with_wiki 或 with_device 时出现; 含知识库/Device 注意事项)
    # 红线  (ANTI_HACK + COUNTER_EXAMPLES)
    # 示例代码  (ONE_SHOT, add 骨架)
    # 附加任务  (progress_log 复盘 + prompts/optional/*.md 用户自定义块)
提交指令 (mcp_submit_tool / plain_stdout) 已并入 OUTPUT CONTRACT 尾部 ({{SUBMIT_DIRECTIVE}}).
"""
from __future__ import annotations

from cann_prompt_kit.prompt.loader import (
    load_md,
    load_extra,
    render_template,
    scan_optional,
)
from cann_prompt_kit import DEFAULT_EXAMPLE
from cann_prompt_kit.prompt.op_spec import (
    dtype_suffix,
    load_one_shot_example,
    load_op_spec,
    resolve_eval_set,
)
from cann_prompt_kit.wiki import wiki_prompt_parts


def _render_4string_contract(spec: dict, directive: str) -> str:
    # 提交方式 (mcp_submit_tool / plain_stdout) 渲染到契约尾部的 {{SUBMIT_DIRECTIVE}}
    return render_template(
        load_md("fixed/cann_bench/contracts/4string_direct_launch"),
        func_name=spec["func_name"],
        FUNC_UPPER=spec["func_name"].upper(),
        schema_str=spec["schema_str"],
        dtype_suffix=", ".join(dtype_suffix(d) for d in spec["supported_dtypes"]) or "float, half",
        SUBMIT_DIRECTIVE=load_md(f"fixed/cann_bench/directives/{directive}").rstrip("\n"),
    )


def _render_2string_contract(spec: dict, directive: str) -> str:
    """cann-bench 2-string 契约: 模型只交 kernel_src + plugin_src, launch_h/cmake 评测端自动生成。"""
    # 4-string 的 directive (mcp_submit_tool) 自动映射到 2-string 版 (submit_kernel_2string)
    dir2 = "mcp_submit_tool_2string" if directive == "mcp_submit_tool" else directive
    return render_template(
        load_md("fixed/cann_bench/contracts/2string_direct_launch"),
        func_name=spec["func_name"],
        FUNC_UPPER=spec["func_name"].upper(),
        schema_str=spec["schema_str"],
        dtype_suffix=", ".join(dtype_suffix(d) for d in spec["supported_dtypes"]) or "float, half",
        SUBMIT_DIRECTIVE=load_md(f"fixed/cann_bench/directives/{dir2}").rstrip("\n"),
    )


_CMAKE_ANTI_HACK_RULE = (
    "F. cmake_src 必须用 register_direct_launch_op\n"
    "   - 不允许 register_aclnn_op\n"
    "   - 必须包含 --npu-arch=dav-2201 编译选项"
)


def _render_anti_hack(two_string: bool) -> str:
    """ANTI-HACK 规则。2-string 模式模型不写 cmake_src, 去掉只和 cmake 相关的规则 F
    (它是最后一条, 去掉不影响其余编号)。4-string 保持原文逐字不变。"""
    return render_template(
        load_md("fixed/cann_bench/rules/anti_hack"),
        CMAKE_ANTI_HACK_RULE="" if two_string else _CMAKE_ANTI_HACK_RULE,
    ).rstrip("\n")


def _render_task_outputs(spec: dict, two_string: bool) -> str:
    """TASK 概览里"产出几个源码字符串 + 落盘文件"那段, 按模式选 2-string / 4-string 版。

    2-string 模式下模型只交 kernel+plugin, 所以这段绝不能再提 4 个字符串 / launch_h /
    CMakeLists / FUNC_UPPER —— 否则模型会把"4 个源码字符串"抄进 task_description 与 wiki
    query, 与 2-string 契约自相矛盾。
    """
    name = "task_outputs_2string" if two_string else "task_outputs_4string"
    return render_template(
        load_md(f"fixed/cann_bench/sections/{name}"),
        func_name=spec["func_name"],
        FUNC_UPPER=spec["func_name"].upper(),
        schema_str=spec["schema_str"],
        supported_dtypes=", ".join(spec["supported_dtypes"]),
    )


def _render_one_shot(example: str = DEFAULT_EXAMPLE) -> str:
    return render_template(
        load_md("fixed/cann_bench/sections/one_shot"),
        example_name=example,
        **load_one_shot_example(example),
    )


def _render_one_shot_2string(example: str = DEFAULT_EXAMPLE) -> str:
    return render_template(
        load_md("fixed/cann_bench/sections/one_shot_2string"),
        example_name=example,
        **load_one_shot_example(example),
    )


def _render_algorithm_spec(spec: dict) -> str:
    # 只嵌入 desc.md (proto/golden/cases 不再展示); 模板用代码块包裹避免扰乱层级.
    return render_template(
        load_md("fixed/cann_bench/sections/algorithm_spec"),
        desc_md=spec["desc_md"],
    )


def _render_progress(op_name: str, progress_path: str,
                     fixed_prefix: str = "fixed/cann_bench") -> str:
    """渲染 wiki 反馈复盘 directive (progress_log). 去掉其自带的首尾 `---` 分隔线,
    因为本结构下它放进 `# 附加任务` 章节, 不需要旧 flat 布局的分隔线.

    fixed_prefix: 评测集固定块前缀 (cann-bench / MKB 各有一份内容一致的副本)。"""
    pl = render_template(
        load_md(f"{fixed_prefix}/directives/progress_log"),
        progress_path=progress_path,
        op=op_name,
    ).strip()
    if pl.startswith("---"):
        pl = pl[3:].lstrip("\n")
    if pl.endswith("---"):
        pl = pl[:-3].rstrip("\n")
    return pl


def _render_upload(op_name: str, progress_path: str,
                   fixed_prefix: str = "fixed/cann_bench") -> str:
    """渲染 --upload directive (upload_log): 放进 `# 附加任务` 末尾, 引导模型在
    submit 后最后一步经 Skill(progress-upload) + Skill(session-upload) 上传。

    fixed_prefix: 评测集固定块前缀 (cann-bench / MKB 各有一份内容一致的副本)。"""
    return render_template(
        load_md(f"{fixed_prefix}/directives/upload_log"),
        progress_path=progress_path,
        op=op_name,
    ).strip()


def build_workflow_chapter(
    *,
    with_wiki: bool,
    wiki_mode: str = "skill",
    with_device: bool,
    max_device_iters: int = 0,
    with_debug: bool = False,
    max_debug_iters: int = 0,
    two_string: bool = False,
    with_self_narration: bool = False,
    fixed_prefix: str = "fixed/cann_bench",
) -> str:
    """组装 `# WORKFLOW 工作流` 章节. 仅当 with_wiki 或 with_device 时非空.

    结构:
        # WORKFLOW 工作流
        你要严格遵循的算子开发工作流为：<按 with_device/with_wiki 组合而定的一句话>
        ## 知识库使用的注意事项        (with_wiki 时, 合并 wiki preamble + suffix)
        ## Device测试代码的注意事项      (with_device 时, device_loop 段)
    """
    if not (with_wiki or with_device or with_debug or with_self_narration):
        return ""

    if with_device and with_wiki:
        flow = ("以 **（查询知识库 → 设计/修改代码 → try_kernel 提交评测）** 为一轮迭代，"
                "如此循环往复，解决报错或持续优化性能，直至 try_kernel 机会用尽，最终提交代码")
    elif with_device:
        flow = ("设计开发 → try_kernel 提交评测 → "
                "迭代前述过程，解决报错或持续优化性能直至 try_kernel 机会用尽 → 最终提交代码")
    elif with_wiki:  # with_wiki only
        flow = "查询知识库 → 设计开发 → 最终提交代码"

    parts = ["# WORKFLOW 工作流", "",
             f"**你要严格遵循的算子开发工作流为**：{flow}"]

    if with_wiki and with_device:
        parts += [
            "",
            "**关键约束（务必遵守）**：括号里的三步是一个**完整循环**，每一轮都要从第一步重新走起。"
            "尤其是——**每次动手写代码或修改代码之前，都必须先查一次知识库**。",
        ]
    elif with_wiki:  # with_wiki only
        parts += [
            "",
            "**关键约束**：动手写代码之前先用 `Skill(cann-ask)` 查知识库；"
            "若中途要调整实现思路，**修改前再查一次**，不要凭记忆硬写。",
        ]

    if with_wiki:
        preamble, suffix, _ = wiki_prompt_parts(wiki_mode)
        suffix_body = suffix.strip()
        if suffix_body.startswith("---"):              # 去掉 suffix 自带的分隔线
            suffix_body = suffix_body[3:].lstrip("\n")
        kb = preamble.strip() + "\n\n" + suffix_body
        parts += ["", "## 知识库使用的注意事项", "", kb]

    if with_device:
        # 第 6 点 (Wiki 反馈循环) 仅在 with_wiki 时出现; 否则该位置为空 (避免无 wiki 时
        # 仍提示模型去调 cann-ask)。
        wiki_feedback = (
            "\n6. **Wiki 反馈循环 (每轮必查)**: 把「查知识库」并入循环——**每次准备动手写或改"
            "代码之前都先调一次 `Skill(cann-ask)`** (尤其 `try_kernel` 失败后, 把失败片段附在"
            "查询里), 凡涉及 AscendC 知识盲区 (API 签名 / 编程范式 / 已知坑 / 工具链) 都先查再改, "
            "不要只在第一轮查一次之后凭记忆硬写。"
        ) if with_wiki else ""
        # 2-string 模式 try_kernel 只收 kernel+plugin、提交走 submit_kernel_2string;
        # 4-string 收全 4 段、提交走 submit_kernel_4string。
        try_fields = ("2 个字段 (kernel_src / plugin_src)" if two_string
                      else "4 个字段 (kernel_src / launch_h_src / plugin_src / cmake_src)")
        submit_tool = "submit_kernel_2string" if two_string else "submit_kernel_4string"
        device_md = render_template(
            load_md(f"{fixed_prefix}/directives/device_loop"),
            max_iters=str(max_device_iters),
            TRY_FIELDS=try_fields,
            SUBMIT_TOOL=submit_tool,
            WIKI_FEEDBACK=wiki_feedback,
        ).strip()
        parts += ["", "## Device测试代码的注意事项", "", device_md]

    if with_debug:
        # debug_loop directive 目前只有 cann_bench 版 (Phase 1 仅 cann_bench 支持上板 debug);
        # mkb prefix 没这文件就跳过, 不报错。
        try:
            debug_md = render_template(
                load_md(f"{fixed_prefix}/directives/debug_loop"),
                max_iters=str(max_debug_iters),
                SUBMIT_TOOL="submit_kernel_2string" if two_string else "submit_kernel_4string",
            ).strip()
            parts += ["", "## Debug 调试的注意事项", "", debug_md]
        except (FileNotFoundError, OSError):
            pass

    if with_self_narration:
        sn_md = load_md(f"{fixed_prefix}/directives/self_narration").strip()
        parts += ["", "## 强制 Agent 自述", "", sn_md]

    return "\n".join(parts)


def build_prompt(
    op_name: str,
    *,
    directive: str = "plain_stdout",
    include_optional: bool = True,
    extra_prompts: list[str] | None = None,
    with_wiki: bool = False,
    wiki_mode: str = "skill",
    with_device: bool = False,
    max_device_iters: int = 0,
    with_debug: bool = False,
    max_debug_iters: int = 0,
    with_self_narration: bool = False,
    with_progress: bool = False,
    progress_path: str | None = None,
    upload: bool = False,
    example: str = DEFAULT_EXAMPLE,
    two_string: bool = False,
) -> str:
    """Build the full prompt for one op.

    directive:        'plain_stdout' (qwen / openai-compat) 或 'mcp_submit_tool' (claude SDK).
                      该指令渲染到 OUTPUT CONTRACT 尾部.
    include_optional: 默认扫 prompts/optional/*.md 注入 (# 附加任务); False 跳过.
    extra_prompts:    cli --extra-prompt 显式追加的 md 路径列表.
    example:          # 示例代码 用哪个 one-shot 示例 (prompts/examples/<example>/), 默认 sqrt;
                      不存在则 load_one_shot_example 报错 (含可用列表).
    with_wiki/with_device/wiki_mode/max_device_iters:
                      控制 `# WORKFLOW 工作流` 章节是否出现及其内容 (知识库 / Device 注意事项).
                      两者都为 False 时无 WORKFLOW 章节 (如 openai-compat 路径).
    with_progress/progress_path:
                      控制 `# 附加任务` 是否注入 wiki 反馈复盘 (progress_log) directive.
                      with_progress=True 时 progress_path 必填 (复盘日志落盘绝对路径).

    按算子名路由评测集: MKB 算子走 _build_prompt_mkb (6-string 注册模式, 独立的壳),
    cann-bench 算子走下面的现有路径 (4-string 直调模式, 文本逐字节不变)。
    """
    eval_set, real_op = resolve_eval_set(op_name)
    if eval_set == "mkb":
        # MKB 与 cann-bench 共享同一套 WORKFLOW (wiki + device) 与 # 附加任务 (progress_log),
        # 行为完全一致; 仅 TASK 概述 / 契约 / 算法规格 / 红线 / 示例代码 这些块按评测集不同。
        return _build_prompt_mkb(
            real_op,
            directive=directive,
            include_optional=include_optional,
            extra_prompts=extra_prompts,
            with_wiki=with_wiki,
            wiki_mode=wiki_mode,
            with_device=with_device,
            max_device_iters=max_device_iters,
            with_debug=with_debug,
            max_debug_iters=max_debug_iters,
            with_self_narration=with_self_narration,
            with_progress=with_progress,
            progress_path=progress_path,
            upload=upload,
        )

    spec = load_op_spec(op_name)

    optional_block = ""
    if include_optional:
        optional_block = scan_optional()
    if extra_prompts:
        extra_block = load_extra(extra_prompts)
        if extra_block:
            optional_block = (optional_block + "\n\n" + extra_block).strip() if optional_block else extra_block

    workflow_block = build_workflow_chapter(
        with_wiki=with_wiki,
        wiki_mode=wiki_mode,
        with_device=with_device,
        max_device_iters=max_device_iters,
        with_debug=with_debug,
        max_debug_iters=max_debug_iters,
        two_string=two_string,
        with_self_narration=with_self_narration,
    )

    # # 附加任务 = wiki 复盘 (progress_log) + 用户自定义 optional 块; 任一非空才出现.
    addon_parts: list[str] = []
    if with_progress:
        if not progress_path:
            raise ValueError("with_progress=True 时必须传 progress_path")
        addon_parts.append(_render_progress(op_name, progress_path))
    if optional_block:
        addon_parts.append(optional_block.rstrip("\n"))
    if upload:
        # 上传 directive 放最后, 让它是模型读到的最后一段 (强化 "最后一步" 语义)。
        if not progress_path:
            raise ValueError("upload=True 时必须传 progress_path")
        addon_parts.append(_render_upload(op_name, progress_path))
    optional_final = ("# 附加任务\n\n" + "\n\n".join(addon_parts)) if addon_parts else ""

    contract = (_render_2string_contract(spec, directive) if two_string
                else _render_4string_contract(spec, directive))
    one_shot = (_render_one_shot_2string(example) if two_string
                else _render_one_shot(example))
    blocks = {
        "TASK_OUTPUTS": _render_task_outputs(spec, two_string).rstrip("\n"),
        "ALGORITHM_SPEC": _render_algorithm_spec(spec).rstrip("\n"),
        "OUTPUT_CONTRACT": contract.rstrip("\n"),
        # WORKFLOW 非空时自带尾部空行, 让 main_assembly.md 里 `{{WORKFLOW}}# 红线` 贴合;
        # 为空时整章消失 (紧跟 # 红线).
        "WORKFLOW": (workflow_block.rstrip("\n") + "\n\n") if workflow_block else "",
        "ANTI_HACK_RULES": _render_anti_hack(two_string),
        "COUNTER_EXAMPLES": load_md("fixed/cann_bench/rules/counter_examples").rstrip("\n"),
        "ONE_SHOT": one_shot.rstrip("\n"),
        "OPTIONAL_BLOCKS": optional_final,
    }
    return render_template(
        load_md("fixed/cann_bench/main_assembly"),
        func_name=spec["func_name"],
        FUNC_UPPER=spec["func_name"].upper(),
        schema_str=spec["schema_str"],
        supported_dtypes=", ".join(spec["supported_dtypes"]),
        **blocks,
    )


# ===========================================================================
# MultiKernelBench (MKB) 路径 —— 6-string 注册模式, 独立的壳。
# 块文本逐字搬自 AKB (fixed/multikernelbench/*), 仅按本仓壳结构/顺序重排。
# ===========================================================================

def _render_mkb_algorithm_spec(spec: dict) -> str:
    # 嵌入 reference Model 源码 + (可选) 自动抽取的 schema 块 + task 行。
    return render_template(
        load_md("fixed/multikernelbench/sections/algorithm_spec"),
        arc_src=spec["arc_src"],
        schema_block=spec["schema_block"],
        op_custom=spec["op_custom"],
        pascal=spec["pascal"],
    )


def _render_mkb_contract(directive: str) -> str:
    return render_template(
        load_md("fixed/multikernelbench/contracts/6block_registration"),
        SUBMIT_DIRECTIVE=load_md(f"fixed/multikernelbench/directives/{directive}").rstrip("\n"),
    )


def _render_mkb_one_shot(spec: dict) -> str:
    """有同类别 few-shot 示例才出 one-shot 段 (带 # 示例代码 标题); 否则空串。"""
    if not spec.get("example_new_arch_src"):
        return ""
    body = render_template(
        load_md("fixed/multikernelbench/sections/one_shot"),
        example_op_custom=spec["example_op_custom"],
        example_new_arch_src=spec["example_new_arch_src"],
    ).rstrip("\n")
    return "# 示例代码（仅作格式模板，不是你的算子）\n\n" + body


def _build_prompt_mkb(
    op_name: str,
    *,
    directive: str = "plain_stdout",
    include_optional: bool = True,
    extra_prompts: list[str] | None = None,
    with_wiki: bool = False,
    wiki_mode: str = "skill",
    with_device: bool = False,
    max_device_iters: int = 0,
    with_debug: bool = False,
    max_debug_iters: int = 0,
    with_self_narration: bool = False,
    with_progress: bool = False,
    progress_path: str | None = None,
    upload: bool = False,
) -> str:
    """构建一个 MKB 算子的完整 prompt (注册算子开发模式, 6 个源码字符串)。

    壳结构与 cann-bench 一致 (# 任务 / ## ALGORITHM SPEC / ## OUTPUT CONTRACT /
    # WORKFLOW / # 红线 / # 示例代码 / # 附加任务)。其中 WORKFLOW (wiki + device) 与
    # 附加任务 (progress_log) 与 cann-bench 行为完全一致 (固定块在 fixed/multikernelbench/
    下有一份内容一致的副本); 仅 TASK 概述 / 契约 / 算法规格 / 红线 / 示例代码 按评测集不同。
    """
    from cann_prompt_kit.prompt.mkb_spec import load_mkb_op_spec

    spec = load_mkb_op_spec(op_name)
    fixed_prefix = "fixed/multikernelbench"

    optional_block = ""
    if include_optional:
        optional_block = scan_optional()
    if extra_prompts:
        extra_block = load_extra(extra_prompts)
        if extra_block:
            optional_block = (optional_block + "\n\n" + extra_block).strip() if optional_block else extra_block

    workflow_block = build_workflow_chapter(
        with_wiki=with_wiki,
        wiki_mode=wiki_mode,
        with_device=with_device,
        max_device_iters=max_device_iters,
        with_debug=with_debug,
        max_debug_iters=max_debug_iters,
        with_self_narration=with_self_narration,
        fixed_prefix=fixed_prefix,
    )

    # # 附加任务 = wiki 复盘 (progress_log) + 用户自定义 optional 块; 与 cann-bench 一致。
    addon_parts: list[str] = []
    if with_progress:
        if not progress_path:
            raise ValueError("with_progress=True 时必须传 progress_path")
        addon_parts.append(_render_progress(op_name, progress_path, fixed_prefix=fixed_prefix))
    if optional_block:
        addon_parts.append(optional_block.rstrip("\n"))
    if upload:
        if not progress_path:
            raise ValueError("upload=True 时必须传 progress_path")
        addon_parts.append(_render_upload(op_name, progress_path, fixed_prefix=fixed_prefix))
    optional_final = ("# 附加任务\n\n" + "\n\n".join(addon_parts)) if addon_parts else ""

    one_shot = _render_mkb_one_shot(spec)

    blocks = {
        "TASK_PREAMBLE": load_md(f"{fixed_prefix}/task_preamble").rstrip("\n"),
        "ALGORITHM_SPEC": _render_mkb_algorithm_spec(spec).rstrip("\n"),
        "OUTPUT_CONTRACT": _render_mkb_contract(directive).rstrip("\n"),
        "WORKFLOW": (workflow_block.rstrip("\n") + "\n\n") if workflow_block else "",
        "ANTI_HACK_RULES": load_md(f"{fixed_prefix}/rules/anti_hack").rstrip("\n"),
        "COUNTER_EXAMPLES": load_md(f"{fixed_prefix}/rules/counter_examples").rstrip("\n"),
        "ONE_SHOT": (one_shot + "\n\n") if one_shot else "",
        "OPTIONAL_BLOCKS": optional_final,
    }
    out = render_template(load_md(f"{fixed_prefix}/main_assembly"), **blocks)
    return out.rstrip("\n") + "\n"
