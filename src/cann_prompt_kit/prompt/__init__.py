"""Prompt 拼装层. 改 prompt 内容只改 prompts/*.md, 不动 Python."""
from cann_prompt_kit.prompt.loader import load_md, render_template, scan_optional, load_extra
from cann_prompt_kit.prompt.op_spec import load_op_spec, list_ops, list_examples
from cann_prompt_kit.prompt.assembler import build_prompt

__all__ = [
    "load_md", "render_template", "scan_optional", "load_extra",
    "load_op_spec", "list_ops", "list_examples",
    "build_prompt",
]
