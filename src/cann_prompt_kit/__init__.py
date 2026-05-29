"""cann-prompt-kit — 让任意 LLM 生成 cann-bench 可评测的 4-string 算子源码 .txt."""
import os
from pathlib import Path

__version__ = "0.1.0"


def _find_repo_root() -> Path:
    """优先用 env CANN_PROMPT_KIT_DIR; 否则按包文件位置往上推 3 级 (src/cann_prompt_kit/__init__.py → 仓根)."""
    env = os.environ.get("CANN_PROMPT_KIT_DIR")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[2]


REPO_ROOT = _find_repo_root()
PROMPTS_DIR = REPO_ROOT / "prompts"

# prompts/{ops,examples,fixed} 各自再按评测集分 cann_bench / multikernelbench 两个子目录。
OPS_ROOT = PROMPTS_DIR / "ops"
EXAMPLES_DIR = PROMPTS_DIR / "examples"
FIXED_DIR = PROMPTS_DIR / "fixed"

# cann-bench (direct-launch / 4-string) 评测集
CANN_BENCH_OPS_ROOT = OPS_ROOT / "cann_bench"
CANN_BENCH_EXAMPLES_DIR = EXAMPLES_DIR / "cann_bench"   # one-shot 示例根目录 (子目录 = 一个 example)
DEFAULT_EXAMPLE = "sqrt"                                # 默认 one-shot 示例 (可被 --example 覆盖)

# MultiKernelBench (registration / 6-string) 评测集
MKB_OPS_ROOT = OPS_ROOT / "multikernelbench"
MKB_EXAMPLES_DIR = EXAMPLES_DIR / "multikernelbench"
