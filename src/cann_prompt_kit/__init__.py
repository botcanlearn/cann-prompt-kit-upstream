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
OPS_ROOT = PROMPTS_DIR / "ops"
ONE_SHOT_DIR = PROMPTS_DIR / "examples" / "add"
