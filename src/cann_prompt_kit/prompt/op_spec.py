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

from cann_prompt_kit import OPS_ROOT, ONE_SHOT_DIR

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
    root = ops_root or OPS_ROOT
    for lvl in LEVELS:
        cand = root / lvl / op_name
        if cand.is_dir():
            return cand
    raise FileNotFoundError(
        f"Op '{op_name}' not found under {root}/level{{1..4}}/"
    )


def list_ops(ops_root: Path | None = None) -> list[str]:
    """列出 prompts/ops/level*/ 下所有算子名."""
    root = ops_root or OPS_ROOT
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
    """Load proto.yaml + golden.py + cases.yaml (head) + desc.md for one op.

    Returns dict with: op_name / level / op_dir / proto_yaml / golden_py /
    cases_excerpt / desc_md / schema_str / func_name / supported_dtypes.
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

    golden_py = _read(op_dir / "golden.py")
    desc_md = _maybe_read(op_dir / "desc.md") or "(no desc.md)"
    cases_raw = _maybe_read(op_dir / "cases.yaml") or ""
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


def load_one_shot_example(one_shot_dir: Path | None = None) -> dict:
    """Load the canonical add direct-launch reference, returned as 4 strings."""
    d = one_shot_dir or ONE_SHOT_DIR
    return {
        "kernel_src": _read(d / "op_kernel" / "add_kernel.cpp"),
        "launch_h_src": _read(d / "op_kernel" / "add_launch.h"),
        "plugin_src": _read(d / "op_plugin" / "add_plugin.cpp"),
        "cmake_src": _read(d / "CMakeLists.txt"),
    }
