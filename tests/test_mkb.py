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


# ===========================================================================
# SDK 工具/字段 — 两套 spec 隔离
# ===========================================================================

def test_sdk_specs_isolated():
    """BenchSDKSpec: cann-bench (4 字段 + submit_kernel_4string) vs MKB (6 字段 + submit_kernel)。"""
    from cann_prompt_kit.adapters.claude_sdk import (
        BenchSDKSpec, CANN_BENCH_SDK_SPEC, MKB_SDK_SPEC,
        EXPECTED_FIELDS, SUBMIT_TOOL_QUALIFIED,
    )
    assert isinstance(CANN_BENCH_SDK_SPEC, BenchSDKSpec)
    assert isinstance(MKB_SDK_SPEC, BenchSDKSpec)
    # cann-bench
    assert CANN_BENCH_SDK_SPEC.fields == ("kernel_src", "launch_h_src", "plugin_src", "cmake_src")
    assert CANN_BENCH_SDK_SPEC.submit_tool_name == "submit_kernel_4string"
    assert CANN_BENCH_SDK_SPEC.submit_qualified == "mcp__kernel__submit_kernel_4string"
    # MKB
    assert MKB_SDK_SPEC.fields == ("project_json_src", "host_tiling_src", "host_operator_src",
                                    "kernel_src", "python_bind_src", "model_src")
    assert MKB_SDK_SPEC.submit_tool_name == "submit_kernel"
    assert MKB_SDK_SPEC.submit_qualified == "mcp__kernel__submit_kernel"
    # try_kernel 在两套里同名 (字段集不同, schema 不同)
    assert CANN_BENCH_SDK_SPEC.try_qualified == "mcp__kernel__try_kernel" == MKB_SDK_SPEC.try_qualified
    # 向后兼容别名指向 cann-bench
    assert EXPECTED_FIELDS == CANN_BENCH_SDK_SPEC.fields
    assert SUBMIT_TOOL_QUALIFIED == CANN_BENCH_SDK_SPEC.submit_qualified


def test_sdk_render_kernel_text_both_specs():
    """render_kernel_text 按 spec 决定字段顺序 / 数量。"""
    from cann_prompt_kit.adapters.claude_sdk import (
        render_kernel_text, CANN_BENCH_SDK_SPEC, MKB_SDK_SPEC,
    )
    cb_fields = {f: f"// {f}" for f in CANN_BENCH_SDK_SPEC.fields}
    mkb_fields = {f: f"// {f}" for f in MKB_SDK_SPEC.fields}
    cb_txt = render_kernel_text(cb_fields)                  # 默认 spec = cann_bench
    mkb_txt = render_kernel_text(mkb_fields, spec=MKB_SDK_SPEC)
    # cann-bench: 4 个赋值
    assert cb_txt.count("= '''") == 4
    assert "kernel_src = " in cb_txt
    assert "project_json_src" not in cb_txt
    # MKB: 6 个赋值
    assert mkb_txt.count("= '''") == 6
    assert "project_json_src = " in mkb_txt
    assert "model_src = " in mkb_txt


def test_sdk_render_kernel_text_exec_roundtrip_byte_identical():
    """eval-web 端用 exec() 抽变量, 渲染的 .txt 必须让源码 byte-identical 还原。

    回归: plugin 的 m.def 里 `inputLayout=\\"BSND\\"` (C++ 源含反斜杠) 曾被普通三引号 +
    exec 反转义成裸引号 → compile_fail。这里覆盖各类会被 exec 误伤的转义序列。
    """
    from cann_prompt_kit.adapters.claude_sdk import (
        render_kernel_text, CANN_BENCH_SDK_SPEC,
    )
    # 真实踩雷的那行 + 其它易被反转义的序列: \" \n \t \\ \0, 以及定界符 ''' """
    nasty = {
        "kernel_src": 'printf("a\\tb\\n");\nint x = 1; // back\\\\slash',
        "launch_h_src": '#define Q "a\\"b"\nchar c = \'\\0\';',
        "plugin_src": (
            'm.def("sparse_flash_attention(... str inputLayout=\\"BSND\\", '
            'bool is_causal=False) -> Tensor y");'
        ),
        "cmake_src": "set(X '''triple''' \"\"\"double\"\"\")",
    }
    txt = render_kernel_text(nasty, spec=CANN_BENCH_SDK_SPEC)
    ns: dict = {}
    exec(compile(txt, "<rendered.txt>", "exec"), ns, ns)   # 复刻 eval-web parse_txt
    for name, original in nasty.items():
        assert ns[name] == original, (
            f"{name} 经 exec 往返后被改写:\n  期望 {original!r}\n  实得 {ns[name]!r}"
        )


def test_mkb_directives_no_cann_bench_tool_leak():
    """MKB device_loop / progress_log directive 不能再提 submit_kernel_4string 或 '4 个字段'。"""
    from cann_prompt_kit.prompt.loader import load_md
    for path in (
        "fixed/multikernelbench/directives/device_loop",
        "fixed/multikernelbench/directives/progress_log",
        "fixed/multikernelbench/directives/mcp_submit_tool",
    ):
        body = load_md(path)
        assert "submit_kernel_4string" not in body, f"{path} 残留了 submit_kernel_4string"
    # device_loop 的字段列表必须是 MKB 6 字段, 不再是 cann-bench 的 4 字段
    dl = load_md("fixed/multikernelbench/directives/device_loop")
    assert "6 个字段" in dl
    assert "project_json_src" in dl
    assert "launch_h_src" not in dl


def test_mkb_full_prompt_uses_mkb_tool_names():
    """构出 MKB 全量 prompt (含 device + progress) 时, 通篇只有 submit_kernel, 没有 _4string。"""
    p = build_prompt("matmul_with_transposed_b", directive="mcp_submit_tool",
                     with_wiki=False, with_device=True, max_device_iters=5,
                     with_progress=True, progress_path="/tmp/x.progress.md")
    assert "submit_kernel_4string" not in p
    assert "submit_kernel" in p   # MKB 的 6-字段提交工具名


def test_make_device_callback_routes_spec_to_render():
    """make_device_callback 按 spec 渲染 .txt: cann-bench 出 4 个赋值, MKB 出 6 个。

    通过 monkeypatch submit_and_wait 截获 txt 而不真访问 cann-eval-web。
    """
    import asyncio
    from cann_prompt_kit.cli import gen_claude as gc
    from cann_prompt_kit.adapters.claude_sdk import CANN_BENCH_SDK_SPEC, MKB_SDK_SPEC

    captured: dict[str, str] = {}

    async def fake_submit(url, op, txt, **kw):
        captured[op] = txt
        # mimic EvalVerdict 最小返回 (callback 调用方不在本测试断言)
        class _V: error=None; verdict="passed"; case_pass=1; case_total=1; score=None; job_id="j"; summary=""
        return _V()

    orig = gc.submit_and_wait
    gc.submit_and_wait = fake_submit
    try:
        cb_cb = gc.make_device_callback("http://x", "sigmoid", "a", 0, 0.1, 60.0,
                                        spec=CANN_BENCH_SDK_SPEC)
        cb_mkb = gc.make_device_callback("http://x", "matmul_with_transposed_b", "a", 0, 0.1,
                                          60.0, spec=MKB_SDK_SPEC)
        cb_fields = {f: f"// {f}" for f in CANN_BENCH_SDK_SPEC.fields}
        mkb_fields = {f: f"// {f}" for f in MKB_SDK_SPEC.fields}
        asyncio.run(cb_cb(cb_fields, 1))
        asyncio.run(cb_mkb(mkb_fields, 1))
    finally:
        gc.submit_and_wait = orig

    assert captured["sigmoid"].count("= '''") == 4
    assert "kernel_src = " in captured["sigmoid"]
    assert "project_json_src" not in captured["sigmoid"]
    assert captured["matmul_with_transposed_b"].count("= '''") == 6
    assert "project_json_src = " in captured["matmul_with_transposed_b"]
    assert "model_src = " in captured["matmul_with_transposed_b"]


if __name__ == "__main__":
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pytest", __file__, "-v"])
