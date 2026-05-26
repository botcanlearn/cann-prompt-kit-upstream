"""Assemble the full prompt from fixed + optional + extra blocks.

main_assembly.md 是壳, 用 {{BLOCK_NAME}} 占位拼 7 个固定块 + 1 个可选块 + 1 个 directive.
"""
from __future__ import annotations

from cann_prompt_kit.prompt.loader import (
    load_md,
    load_extra,
    render_template,
    scan_optional,
)
from cann_prompt_kit.prompt.op_spec import (
    dtype_suffix,
    load_one_shot_example,
    load_op_spec,
)


def _render_4string_contract(spec: dict) -> str:
    return render_template(
        load_md("fixed/contracts/4string_direct_launch"),
        func_name=spec["func_name"],
        FUNC_UPPER=spec["func_name"].upper(),
        schema_str=spec["schema_str"],
        dtype_suffix=", ".join(dtype_suffix(d) for d in spec["supported_dtypes"]) or "float, half",
    )


def _render_one_shot() -> str:
    return render_template(load_md("fixed/sections/one_shot"), **load_one_shot_example())


def _render_algorithm_spec(spec: dict) -> str:
    return render_template(
        load_md("fixed/sections/algorithm_spec"),
        level=spec["level"],
        op_name=spec["op_name"],
        proto_yaml=spec["proto_yaml"],
        golden_py=spec["golden_py"],
        cases_excerpt=spec["cases_excerpt"],
        desc_md=spec["desc_md"],
    )


def build_prompt(
    op_name: str,
    *,
    directive: str = "plain_stdout",
    include_optional: bool = True,
    extra_prompts: list[str] | None = None,
) -> str:
    """Build the full prompt for one op.

    directive: 'plain_stdout' (qwen / openai-compat) or 'mcp_submit_tool' (claude SDK).
    include_optional: 默认扫 prompts/optional/*.md 注入; False 跳过.
    extra_prompts: cli --extra-prompt 显式追加的 md 路径列表.
    """
    spec = load_op_spec(op_name)

    optional_block = ""
    if include_optional:
        optional_block = scan_optional()
    if extra_prompts:
        extra_block = load_extra(extra_prompts)
        if extra_block:
            optional_block = (optional_block + "\n\n" + extra_block).strip() if optional_block else extra_block

    blocks = {
        "OUTPUT_CONTRACT": _render_4string_contract(spec).rstrip("\n"),
        "ANTI_HACK_RULES": load_md("fixed/rules/anti_hack").rstrip("\n"),
        "ALGORITHM_SPEC": _render_algorithm_spec(spec).rstrip("\n"),
        "ONE_SHOT": _render_one_shot().rstrip("\n"),
        "COUNTER_EXAMPLES": load_md("fixed/rules/counter_examples").rstrip("\n"),
        "ASCENDC_PITFALLS": load_md("fixed/rules/ascendc_pitfalls").rstrip("\n"),
        # 自带尾部分隔, 让 main_assembly.md 里 `{{OPTIONAL_BLOCKS}}---` 占位
        # 在空时贴近上面分隔线 (无内容则只一条 ---), 非空时形成完整段落
        "OPTIONAL_BLOCKS": (optional_block + "\n\n") if optional_block else "",
        "OUTPUT_DIRECTIVE": load_md(f"fixed/directives/{directive}").rstrip("\n"),
    }
    return render_template(
        load_md("fixed/main_assembly"),
        func_name=spec["func_name"],
        FUNC_UPPER=spec["func_name"].upper(),
        schema_str=spec["schema_str"],
        supported_dtypes=", ".join(spec["supported_dtypes"]),
        **blocks,
    )
