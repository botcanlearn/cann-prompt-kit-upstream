"""Load per-op spec for the MultiKernelBench (MKB) eval set.

跟 cann-bench 的 op_spec 平行: cann-bench 每算子是 proto.yaml + desc.md;
MKB 每算子是单个 PyTorch 参考文件 prompts/ops/multikernelbench/<category>/<op>.py
(一个 `class Model` + get_inputs/get_init_inputs)。该参考源码本身就是算子规格。

本模块只负责 **prompt 构建** 所需的数据: 定位/枚举算子、读参考源码、(可选) 用
schema_extractor 自动抽取签名、挑同类别 few-shot 示例。不含任何编译/上板/评测逻辑。
"""
from __future__ import annotations

from pathlib import Path

from cann_prompt_kit import MKB_OPS_ROOT, MKB_EXAMPLES_DIR


# category -> 该类别用作 few-shot one-shot 的示例算子 (迁自 AKB dataset.py)。
# 没列到的 category 不出 one-shot 段 (优雅降级)。
category2exampleop = {
    "matmul": "matmul_add",
    "activation": "leaky_relu",
    "loss": "mse_loss",
    "normalization": "layer_norm",
    "reduce": "reduce_sum",
}


def underscore_to_pascalcase(underscore_str: str) -> str:
    """'vector_add' -> 'VectorAdd' (迁自 AKB utils.utils)。"""
    if not underscore_str:
        return ""
    parts = underscore_str.split("_")
    return "".join(word.capitalize() for word in parts if word)


def list_mkb_categories(ops_root: Path | None = None) -> list[str]:
    root = ops_root or MKB_OPS_ROOT
    if not root.is_dir():
        return []
    return sorted(c.name for c in root.iterdir() if c.is_dir())


def locate_mkb_op(op_name: str, ops_root: Path | None = None) -> tuple[Path, str]:
    """定位 MKB 算子参考文件 multikernelbench/<category>/<op>.py。

    返回 (ref_path, category)。找不到则 FileNotFoundError。
    """
    root = ops_root or MKB_OPS_ROOT
    for cat in list_mkb_categories(root):
        cand = root / cat / f"{op_name}.py"
        if cand.is_file():
            return cand, cat
    raise FileNotFoundError(
        f"MKB op '{op_name}' not found under {root}/<category>/{op_name}.py"
    )


def list_mkb_ops(ops_root: Path | None = None) -> list[str]:
    """列出全部 MKB 算子名 (各 category 下 .py 文件名去后缀), 排序去重。"""
    root = ops_root or MKB_OPS_ROOT
    names: set[str] = set()
    for cat in list_mkb_categories(root):
        for p in (root / cat).glob("*.py"):
            names.add(p.stem)
    return sorted(names)


def list_mkb_ops_in_category(category: str, ops_root: Path | None = None) -> list[str]:
    root = ops_root or MKB_OPS_ROOT
    d = root / category
    if not d.is_dir():
        raise FileNotFoundError(
            f"MKB category '{category}' not found under {root}/. "
            f"可用 category: {list_mkb_categories(root) or '(空)'}"
        )
    return sorted(p.stem for p in d.glob("*.py"))


def _build_schema_block(ref_path: str, op_name: str) -> str:
    """用 schema_extractor 自动抽取 reference Model 的签名/参数, 渲染成 prompt 文本块。

    迁自 AKB prompt_utils._build_schema_block: 传 op+'_custom' 让签名函数名跟 task 行一致。
    schema_extractor 依赖 torch (本仓 torch 为可选依赖); 任何失败都不致命, 退回一行说明
    —— reference Model 源码本身已经承载完整规格。
    """
    op_custom = op_name + "_custom"
    try:
        from cann_prompt_kit.prompt.schema_extractor import extract_schema

        schema = extract_schema(ref_path, op_custom, "")

        lines = [
            "[ALGORITHM SCHEMA — auto-extracted from reference Model]",
            f"Operator: {op_custom}",
            f"Signature: {schema.call_signature}",
            "",
            "Learnable parameters in the reference Model — your ModelNew.__init__ "
            "must produce attributes with the SAME shapes via the same statements "
            "as the reference (copy them verbatim):",
        ]
        if schema.parameters:
            for p in schema.parameters:
                lines.append(f"  - {p.raw_name}: {p.dtype}{list(p.shape)}")
        else:
            lines.append("  (no learnable parameters)")

        if schema.buffers:
            lines.append("")
            lines.append("Required buffers (declare via `register_buffer`):")
            for p in schema.buffers:
                lines.append(f"  - {p.name}: {p.dtype}{list(p.shape)}  "
                             f"(reference internal name: {p.raw_name})")

        lines.append("")
        lines.append("Forward inputs:")
        for p in schema.inputs:
            if p.shape is not None:
                lines.append(f"  - {p.name}: {p.dtype}{list(p.shape)}")
            else:
                lines.append(f"  - {p.name}: {p.py_type or '?'}")

        if schema.outputs:
            lines.append("")
            lines.append("Output:")
            for p in schema.outputs:
                lines.append(f"  - {p.name}: {p.dtype}{list(p.shape)}")
        return "\n".join(lines)
    except Exception as e:  # noqa: BLE001 — 抽取失败永不阻塞 prompt 构建
        return f"[ALGORITHM SCHEMA — auto-extraction failed: {type(e).__name__}: {e}]"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_mkb_op_spec(op_name: str, *, ops_root: Path | None = None,
                     examples_dir: Path | None = None) -> dict:
    """读取一个 MKB 算子 prompt 构建所需的全部数据。

    Returns dict with: op_name / category / op_custom / pascal / arc_src /
    schema_block / example_op / example_op_custom / example_new_arch_src。
    example_* 在该 category 无 few-shot 示例 (或示例文件缺失) 时为空字符串 → 不出 one-shot 段。
    """
    ref_path, category = locate_mkb_op(op_name, ops_root)
    arc_src = _read(ref_path)
    op_custom = op_name + "_custom"
    pascal = underscore_to_pascalcase(op_custom)
    schema_block = _build_schema_block(str(ref_path), op_name)

    ex_dir = examples_dir or MKB_EXAMPLES_DIR
    example_op = category2exampleop.get(category)
    example_op_custom = ""
    example_new_arch_src = ""
    if example_op:
        ex_new = ex_dir / f"ascendc_new_model_{example_op}.py"
        if ex_new.is_file():
            example_new_arch_src = _read(ex_new)
            example_op_custom = example_op + "_custom"

    return {
        "op_name": op_name,
        "category": category,
        "op_dir": str(ref_path),
        "op_custom": op_custom,
        "pascal": pascal,
        "arc_src": arc_src,
        "schema_block": schema_block,
        "example_op": example_op or "",
        "example_op_custom": example_op_custom,
        "example_new_arch_src": example_new_arch_src,
    }
