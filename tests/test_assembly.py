"""Smoke tests for prompt assembly — no LLM calls."""
import sys
from pathlib import Path

# 允许直接 python -m pytest 不装包就跑
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cann_prompt_kit.prompt import build_prompt, list_ops, load_op_spec
from cann_prompt_kit.prompt.loader import load_md, render_template, scan_optional


def test_list_ops():
    ops = list_ops()
    assert len(ops) >= 1, "应至少有一个 op"
    assert "sigmoid" in ops


def test_load_op_spec():
    spec = load_op_spec("sigmoid")
    assert spec["func_name"] == "sigmoid"
    assert spec["level"] == "level1"
    assert "Tensor x" in spec["schema_str"]


def test_render_template_basic():
    out = render_template("hello {{name}}, {{n}} items", name="world", n=3)
    assert out == "hello world, 3 items"


def test_render_template_preserves_unknown():
    out = render_template("{{known}} but {{unknown}} stays", known="X")
    assert out == "X but {{unknown}} stays"


def test_render_template_doesnt_touch_single_braces():
    """C++/cmake 风格的单花括号必须原样保留."""
    code = "void f() { int x = 1; }"
    assert render_template(code, x="should not match") == code


def test_load_md_fixed():
    md = load_md("fixed/cann_bench/rules/anti_hack")
    assert "ANTI-HACK RULES" in md


def test_build_prompt_qwen_path():
    """默认 directive=plain_stdout (qwen)."""
    p = build_prompt("sigmoid")
    assert "kernel_src" in p
    assert "sigmoid" in p
    assert "ANTI-HACK" in p
    assert "FINAL INSTRUCTION" in p
    assert "submit_kernel_4string" not in p


def test_build_prompt_claude_path():
    """directive=mcp_submit_tool 用 claude SDK."""
    p = build_prompt("sigmoid", directive="mcp_submit_tool")
    assert "submit_kernel_4string" in p
    assert "FINAL INSTRUCTION" not in p


def test_build_prompt_no_optional():
    """include_optional=False 跳过 optional/."""
    p = build_prompt("sigmoid", include_optional=False)
    # 没有 optional 注入分隔标记
    assert "--- optional:" not in p


def test_scan_optional_empty():
    """optional 默认只有 README, scan 返回空串."""
    assert scan_optional() == ""


def test_build_prompt_includes_extra(tmp_path):
    """--extra-prompt 临时追加."""
    f = tmp_path / "hint.md"
    f.write_text("CUSTOM HINT BLOCK xyz", encoding="utf-8")
    p = build_prompt("sigmoid", extra_prompts=[str(f)])
    assert "CUSTOM HINT BLOCK xyz" in p


if __name__ == "__main__":
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pytest", __file__, "-v"])
