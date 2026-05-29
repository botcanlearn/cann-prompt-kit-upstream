"""Load per-op spec from prompts/ops/<level>/<op>/.

每算子目录含 4 文件: proto.yaml / golden.py / cases.yaml / desc.md.
跟 cann-bench tasks/ 同构 — 加新算子: 把 cann-bench tasks/<lv>/<op>/ copy 到
prompts/ops/<lv>/<op>/ 即可.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import yaml

from cann_prompt_kit import CANN_BENCH_OPS_ROOT, CANN_BENCH_EXAMPLES_DIR, DEFAULT_EXAMPLE

_FUNC_NAME_RE = re.compile(r"^\s*(\w+)\s*\(")
LEVELS = ("level1", "level2", "level3", "level4")

_DTYPE_SUFFIX = {
    "float32": "float", "float": "float",
    "float16": "half", "half": "half",
    "bfloat16": "bfloat16", "bf16": "bfloat16",
    "int32": "int32", "int64": "int64",
    "int8": "int8", "uint8": "uint8",
    "bool": "bool",
}


def dtype_suffix(dtype: str) -> str:
    return _DTYPE_SUFFIX.get(dtype, dtype)


def _extract_func_name(schema_str: str) -> str:
    if not schema_str:
        return ""
    m = _FUNC_NAME_RE.match(schema_str.strip())
    return m.group(1) if m else ""


def locate_op_dir(op_name: str, ops_root: Path | None = None) -> Path:
    root = ops_root or CANN_BENCH_OPS_ROOT
    for lvl in LEVELS:
        cand = root / lvl / op_name
        if cand.is_dir():
            return cand
    raise FileNotFoundError(
        f"Op '{op_name}' not found under {root}/level{{1..4}}/"
    )


def list_ops(ops_root: Path | None = None) -> list[str]:
    """列出 prompts/ops/cann_bench/level*/ 下所有算子名."""
    root = ops_root or CANN_BENCH_OPS_ROOT
    names = []
    for lvl in LEVELS:
        d = root / lvl
        if d.is_dir():
            for child in sorted(d.iterdir()):
                if child.is_dir():
                    names.append(child.name)
    return names


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _maybe_read(path: Path) -> Optional[str]:
    return _read(path) if path.exists() else None


def _excerpt_cases(cases_raw: str, max_cases: int) -> str:
    if not cases_raw:
        return "(no cases.yaml)"
    try:
        obj = yaml.safe_load(cases_raw) or {}
        cases = obj.get("cases", []) or []
        excerpt = {"cases": cases[:max_cases]}
        return yaml.safe_dump(excerpt, sort_keys=False, allow_unicode=True)
    except yaml.YAMLError:
        return cases_raw[:2000]


def load_op_spec(op_name: str, *, ops_root: Path | None = None, max_cases: int = 3) -> dict:
    """Load proto.yaml (required) + desc.md for one op; golden.py / cases.yaml optional.

    Returns dict with: op_name / level / op_dir / proto_yaml / golden_py /
    cases_excerpt / desc_md / schema_str / func_name / supported_dtypes.

    proto.yaml 是唯一必需文件 (解析出 schema_str / func_name / supported_dtypes, 用于
    TASK 头 / 契约 / m.def)。desc.md 是唯一进 prompt 的算子规格。golden.py / cases.yaml
    已不再注入 prompt, 仓里通常已删除; 这里按可选读取, 缺失则为 None / 空 (golden_py /
    cases_excerpt 字段保留只为兼容, 当前 assembler 不再使用)。
    """
    op_dir = locate_op_dir(op_name, ops_root)
    level = op_dir.parent.name

    proto_yaml = _read(op_dir / "proto.yaml")
    proto_obj = yaml.safe_load(proto_yaml) or {}
    operator = proto_obj.get("operator", {}) if isinstance(proto_obj, dict) else {}
    schema_str = operator.get("schema", "")
    inputs = operator.get("inputs", []) or []
    outputs = operator.get("outputs", []) or []
    dtypes = sorted({d for io in list(inputs) + list(outputs)
                     for d in (io.get("dtype", []) or [])})

    golden_py = _maybe_read(op_dir / "golden.py")          # 已不进 prompt, 缺失即 None
    desc_md = _maybe_read(op_dir / "desc.md") or "(no desc.md)"
    cases_raw = _maybe_read(op_dir / "cases.yaml") or ""    # 已不进 prompt
    cases_excerpt = _excerpt_cases(cases_raw, max_cases)

    func_name = _extract_func_name(schema_str)
    if not func_name:
        raise ValueError(
            f"proto.yaml at {op_dir / 'proto.yaml'} has no parseable schema function name "
            f"(schema={schema_str!r})"
        )

    return {
        "op_name": op_name,
        "level": level,
        "op_dir": str(op_dir),
        "proto_yaml": proto_yaml,
        "golden_py": golden_py,
        "cases_excerpt": cases_excerpt,
        "desc_md": desc_md,
        "schema_str": schema_str,
        "func_name": func_name,
        "supported_dtypes": dtypes,
    }


def list_examples(examples_dir: Path | None = None) -> list[str]:
    """列出 prompts/examples/cann_bench/ 下所有 one-shot 示例名 (子目录名)."""
    d = examples_dir or CANN_BENCH_EXAMPLES_DIR
    if not d.is_dir():
        return []
    return sorted(c.name for c in d.iterdir() if c.is_dir())


def locate_example_dir(example: str, examples_dir: Path | None = None) -> Path:
    """定位 one-shot 示例目录 prompts/examples/cann_bench/<example>/; 不存在则报错 (含可用列表)."""
    root = examples_dir or CANN_BENCH_EXAMPLES_DIR
    d = root / example
    if not d.is_dir():
        avail = list_examples(examples_dir)
        raise FileNotFoundError(
            f"one-shot 示例 '{example}' 不存在 (期望目录 {d}). "
            f"可用 example: {avail or '(空)'}. "
            f"新增示例: 在 {root}/<name>/ 放 op_kernel/<name>_kernel.cpp, "
            f"op_kernel/<name>_launch.h, op_plugin/<name>_plugin.cpp, CMakeLists.txt"
        )
    return d


def load_one_shot_example(example: str = DEFAULT_EXAMPLE, *, examples_dir: Path | None = None) -> dict:
    """读取某个 one-shot 示例的 4 个交付件源码 (文件名按 `<example>_*` 约定派生).

    example 目录需含: op_kernel/<example>_kernel.cpp, op_kernel/<example>_launch.h,
    op_plugin/<example>_plugin.cpp, CMakeLists.txt。缺任一文件即报错。
    """
    d = locate_example_dir(example, examples_dir)

    def _req(rel: str) -> str:
        p = d / rel
        if not p.exists():
            raise FileNotFoundError(
                f"one-shot 示例 '{example}' 缺少文件 {rel} (期望 {p})。"
                f"示例目录需含 op_kernel/{example}_kernel.cpp, op_kernel/{example}_launch.h, "
                f"op_plugin/{example}_plugin.cpp, CMakeLists.txt"
            )
        return _read(p)

    return {
        "kernel_src":   _req(f"op_kernel/{example}_kernel.cpp"),
        "launch_h_src": _req(f"op_kernel/{example}_launch.h"),
        "plugin_src":   _req(f"op_plugin/{example}_plugin.cpp"),
        "cmake_src":    _req("CMakeLists.txt"),
    }


def resolve_eval_set(op_name: str) -> tuple[str, str]:
    """按算子名路由到评测集, 返回 (eval_set, real_op_name)。

    eval_set ∈ {'cann_bench', 'mkb'}。规则 (与用户决策一致):
      1. cann-bench 优先: 裸名命中 cann-bench 即走 cann-bench (10 个同名算子也归此)。
      2. 精确命中 MKB 名 (含极少数字面以 '_mkb' 结尾的算子)。
      3. MKB 别名: 形如 '<op>_mkb' 且 <op> 是 MKB 算子 → 走 MKB 的 <op>
         (供被 cann-bench 同名遮蔽的 MKB 算子路由; prompt 内算子名仍是 <op>, 不带别名后缀)。
    都不命中则 FileNotFoundError。
    """
    from cann_prompt_kit.prompt.mkb_spec import list_mkb_ops

    cb = set(list_ops())
    mkb = set(list_mkb_ops())

    if op_name in cb:
        return ("cann_bench", op_name)
    if op_name in mkb:
        return ("mkb", op_name)
    if op_name.endswith("_mkb"):
        base = op_name[: -len("_mkb")]
        if base in mkb:
            return ("mkb", base)
    raise FileNotFoundError(
        f"算子 '{op_name}' 在 cann-bench (prompts/ops/cann_bench/level*) "
        f"和 MultiKernelBench (prompts/ops/multikernelbench/<category>) 下都未找到。"
        f"提示: MKB 中与 cann-bench 同名的算子用别名 '<op>_mkb' 路由。"
    )
