"""MultiKernelBench (MKB) prompt 构建 + 按名路由 冒烟测试 (无 LLM / 无 torch 依赖)。

注: MKB 的 schema 自动抽取需要 torch (可选依赖); 不装 torch 时 schema 块降级为一行说明,
build_prompt 仍成功。本文件的断言均不依赖 torch。
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cann_prompt_kit.prompt import build_prompt  # noqa: E402
from cann_prompt_kit.prompt.op_spec import resolve_eval_set, list_ops  # noqa: E402
from cann_prompt_kit.prompt.mkb_spec import (  # noqa: E402
    list_mkb_ops,
    list_mkb_ops_in_category,
    underscore_to_pascalcase,
    load_mkb_op_spec,
)

SIX_FIELDS = ("project_json_src", "host_tiling_src", "host_operator_src",
              "kernel_src", "python_bind_src", "model_src")

# 与用户确认的 10 个 cann-bench / MKB 完全同名算子
COLLISIONS = ["sigmoid", "softmax", "gelu", "gather", "scatter",
              "group_norm", "rms_norm", "cross_entropy_loss", "gru", "lstm"]


def test_mkb_inventory():
    ops = list_mkb_ops()
    assert len(ops) == 300
    assert "matmul_with_transposed_b" in ops
    assert "gemm_add_relu" in ops


def test_underscore_to_pascalcase():
    assert underscore_to_pascalcase("gemm_add_relu_custom") == "GemmAddReluCustom"
    assert underscore_to_pascalcase("") == ""


def test_routing_cann_bench_precedence():
    """裸名命中 cann-bench 即走 cann-bench (含 10 个同名算子)。"""
    cb = set(list_ops())
    for op in COLLISIONS:
        assert op in cb, f"{op} 应在 cann-bench 里"
        assert resolve_eval_set(op) == ("cann_bench", op)


def test_routing_mkb_alias_for_collisions():
    """同名算子的 MKB 版本通过 '<op>_mkb' 别名路由, 真实算子名仍是原名。"""
    for op in COLLISIONS:
        assert resolve_eval_set(f"{op}_mkb") == ("mkb", op)


def test_routing_mkb_bare_name():
    """MKB 独有算子直接用裸名路由。"""
    assert resolve_eval_set("matmul_with_transposed_b") == ("mkb", "matmul_with_transposed_b")
    assert resolve_eval_set("gemm_add_relu") == ("mkb", "gemm_add_relu")


def test_routing_unknown_raises():
    with pytest.raises(FileNotFoundError):
        resolve_eval_set("definitely_not_an_op_xyz")


@pytest.mark.parametrize("op", ["matmul_with_transposed_b", "gemm_add_relu", "layer_norm"])
def test_build_mkb_prompt(op):
    p = build_prompt(op, directive="mcp_submit_tool")
    for f in SIX_FIELDS:
        assert f in p, f"{op} prompt 缺字段 {f}"
    assert "MUST mirror the reference" in p          # anti-hack 规则 A
    assert "class Model" in p                         # reference Model 源码
    assert f"{op}_custom" in p                        # _custom 命名 verbatim
    assert "submit_kernel" in p                       # 提交指令 (6 字段)
    assert "submit_kernel_4string" not in p           # 不是 cann-bench 的 4 字段工具


def test_build_mkb_alias_uses_real_name():
    """sigmoid_mkb 路由到 MKB sigmoid, prompt 内算子名是 sigmoid_custom (不带 _mkb)。"""
    p = build_prompt("sigmoid_mkb", directive="mcp_submit_tool")
    assert "sigmoid_custom" in p
    assert "sigmoid_mkb_custom" not in p


def test_mkb_one_shot_present_and_absent():
    # matmul 类有 few-shot 示例 (matmul_add) -> 出 # 示例代码
    assert "# 示例代码" in build_prompt("matmul_with_transposed_b", directive="mcp_submit_tool")
    # fuse 类无 few-shot 示例 -> 不出 # 示例代码 (无悬挂标题)
    assert "# 示例代码" not in build_prompt("gemm_add_relu", directive="mcp_submit_tool")


def test_mkb_plain_stdout_directive():
    p = build_prompt("gemm_add_relu", directive="plain_stdout")
    assert "FINAL INSTRUCTION" in p
    for f in SIX_FIELDS:
        assert f in p


def test_list_mkb_ops_in_category():
    fuse = list_mkb_ops_in_category("fuse")
    assert len(fuse) == 100
    assert "gemm_add_relu" in fuse


def test_load_mkb_op_spec_fields():
    spec = load_mkb_op_spec("matmul_with_transposed_b")
    assert spec["category"] == "matmul"
    assert spec["op_custom"] == "matmul_with_transposed_b_custom"
    assert spec["pascal"] == "MatmulWithTransposedBCustom"
    assert "class Model" in spec["arc_src"]


def test_mkb_workflow_device_progress_parity():
    """MKB 与 cann-bench 一样支持 WORKFLOW (device) 与 # 附加任务 (progress_log)。"""
    p = build_prompt("matmul_with_transposed_b", directive="mcp_submit_tool",
                     with_wiki=False, with_device=True, max_device_iters=7,
                     with_progress=True, progress_path="/tmp/x.progress.md")
    assert "# WORKFLOW" in p
    assert "Device测试代码的注意事项" in p
    assert "# 附加任务" in p


def test_mkb_task_has_shared_perf_and_hardware():
    """TASK 概述按评测集不同, 但 高性能算子要求 + 硬件平台说明 两套一致。"""
    p = build_prompt("gemm_add_relu", directive="plain_stdout")
    assert "6 个源码字符串" in p          # AKB 专属任务概述
    assert "### 高性能算子要求" in p       # 共享
    assert "### 硬件平台说明" in p         # 共享
    assert "Ascend 910C" in p


if __name__ == "__main__":
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pytest", __file__, "-v"])
