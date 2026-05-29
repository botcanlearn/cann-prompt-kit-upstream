"""cann-bench prompt 不变性守护。

三目录拆分 (ops/examples/fixed -> cann_bench/ + multikernelbench/) + MKB 路径接入后,
cann-bench 算子的 prompt 文本必须逐字节不变。golden 在改造前用当时的 build_prompt 落盘
(tests/golden/cann_bench/<op>.{A,B}.txt), 这里重建并比对。

  A 配置: directive=mcp_submit_tool + device(10) + progress, 不带 wiki (避免环境相关文本)
  B 配置: directive=plain_stdout 单轮
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cann_prompt_kit.prompt import build_prompt  # noqa: E402

GOLD = Path(__file__).resolve().parent / "golden" / "cann_bench"
OPS = ["sigmoid", "rms_norm", "grouped_matmul", "mha"]


def _build_A(op: str) -> str:
    return build_prompt(op, directive="mcp_submit_tool", with_device=True,
                        max_device_iters=10, with_progress=True,
                        progress_path=f"<out_dir>/{op}.progress.md", with_wiki=False)


def _build_B(op: str) -> str:
    return build_prompt(op, directive="plain_stdout")


@pytest.mark.parametrize("op", OPS)
def test_cann_bench_prompt_unchanged_A(op):
    expected = (GOLD / f"{op}.A.txt").read_text(encoding="utf-8")
    assert _build_A(op) == expected, f"{op} A 配置 prompt 相对 golden 发生变化"


@pytest.mark.parametrize("op", OPS)
def test_cann_bench_prompt_unchanged_B(op):
    expected = (GOLD / f"{op}.B.txt").read_text(encoding="utf-8")
    assert _build_B(op) == expected, f"{op} B 配置 prompt 相对 golden 发生变化"


if __name__ == "__main__":
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pytest", __file__, "-v"])
