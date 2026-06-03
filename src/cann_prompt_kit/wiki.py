"""Wiki integration helpers — for claude SDK adapter.

Two `--wiki-mode` variants (single-shot):
  - skill : 走 `Skill(cann-ask)` 入口 + 底层 `mcp__cann-wiki__*` MCP 工具
  - local : 让模型用 Read/Glob/Grep 直接读本地 wiki 目录, 不依赖 MCP server

Wiki 目录位置: env `CANN_PROMPT_KIT_WIKI_DIR` 优先,
fallback `<repo>/../AscendC-Kernel-Wiki/wiki`.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

from cann_prompt_kit import REPO_ROOT

_DEFAULT_WIKI_DIR = (REPO_ROOT.parent / "AscendC-Kernel-Wiki" / "wiki").resolve()


def resolve_wiki_dir() -> Path:
    env = os.environ.get("CANN_PROMPT_KIT_WIKI_DIR")
    return Path(env).resolve() if env else _DEFAULT_WIKI_DIR


WIKI_SKILL_TOOLS: List[str] = [
    "Skill(cann-ask)",
    "Skill(setup-cann-wiki)",
    "mcp__cann-wiki__wiki_search",
    "mcp__cann-wiki__wiki_get_page",
    "mcp__cann-wiki__wiki_get_index",
    "mcp__cann-wiki__wiki_submit_trajectory",
]
WIKI_LOCAL_TOOLS: List[str] = ["Read", "Glob", "Grep"]

# 仅 `--upload` 时追加 (与 --with-wiki --wiki-mode skill 同用)。让模型在最后一步经
# Skill(progress-upload) / Skill(session-upload) 上传 progress.md + 会话轨迹。
# 两个 skill 内部用 Bash 跑 python 脚本 HTTP POST 到 MCP, 故需放开 Bash。
# wiki_submit_trajectory 已在 WIKI_SKILL_TOOLS 里, 这里只补 wiki_submit_progress。
WIKI_UPLOAD_TOOLS: List[str] = [
    "Skill(progress-upload)",
    "Skill(session-upload)",
    "Bash",
    "mcp__cann-wiki__wiki_submit_progress",
]


def _preamble_skill() -> str:
    return """**重要提示**:
- AscendC 编程任务中, 垂域知识缺失或困惑会导致失败 (例如某个 AscendC API 不能 100% 写出其签名, 编程范式和设计决策不确定, 工具链使用问题, 算子编译或执行报错不确定原因等), 必须经 `Skill(cann-ask)` 入口查询.
- 至少调用一次 `Skill(cann-ask)`. 即使你认为自己会写, 也必须先经 skill 查一次高价值知识再写.
- **禁止直接调用底层 MCP 工具** `mcp__cann-wiki__wiki_search` / `mcp__cann-wiki__wiki_get_page` / `mcp__cann-wiki__wiki_get_index`. 直调会绕过 skill 的 query 规划, 召回质量显著下降. `mcp__cann-wiki__*` 是 skill 的底层依赖, 不是给模型直调的入口.
- `Skill(cann-ask)` 是 **skill 名** (在 SKILL 工具列表里), 不是 MCP namespace. 只能用前者.
"""


def _preamble_local(wiki_dir: Path) -> str:
    return f"""以下是本地 AscendC Kernel Wiki 知识库, 你可以在生成前通过 Read/Glob/Grep 查阅其中的 API 文档和示例代码.

Wiki 本地路径: {wiki_dir}

Wiki 目录结构:
```
wiki/
├── SCHEMA.md        # 标签体系, 页面类型定义
├── index.md         # 全局索引 - 查询入口
├── guide/
│   ├── concepts/    # 编程模型, 内存层级, 流水线同步...
│   ├── api/         # 向量计算, 数据搬运, 矩阵 API...
│   ├── practice/    # 向量编程, Tiling, 双缓冲, 融合算子编程...
│   ├── engineering/ # 自定义算子工程, 框架适配...
│   └── toolchain/   # msopgen, bisheng, msprof
├── patterns/        # 逐元素, 归约, 矩阵乘, Tiling 等编程模式
├── operators/       # 860+ 算子, 按 nn/math/transformer/cv 分类
└── sources/         # 原始资料摘要
```

Wiki 查询协议 (建议按此步骤检索):
1. 先读 `{wiki_dir}/index.md` 拿全局索引.
2. 按算子涉及的操作类型, 从 index.md 匹配候选页面, 必要时 Grep 关键词.
3. 读 top 3-5 候选页面完整内容, 关注代码示例 / API 约束 / 性能注意事项.
4. 把查阅到的 API 用法和最佳实践融入你的内核生成.

注意: 仅使用 Read/Glob/Grep 工具查阅 wiki 目录中的文件, 不要修改任何文件或执行其他工具操作.
"""


def _suffix_skill() -> str:
    return """
---
**重要约束 (必须严格遵守)**:
1. 若需 AscendC 领域参考资料, **只能经 `Skill(cann-ask)` 查询**. 禁止直接调 `mcp__cann-wiki__*` 底层工具. 查阅可以多轮, 但最终提交方式由 OUTPUT DIRECTIVE 段决定.
2. 必须重视和遵从`Skill(cann-ask)`返回内容中的"phase_rule"或"强制约束"内容.
3. 不要在 wiki 查阅之外保存或写入任何文件 (除了开发任务要求的提交动作、附加任务要求的写文件动作).
4. 你不能进行本地的代码工程上板调测.
"""


def _suffix_local(wiki_dir: Path) -> str:
    return f"""
---
**重要约束 (必须严格遵守)**:
1. 可以使用 Read/Glob/Grep 查阅本地 wiki ({wiki_dir}) 中的参考资料, 不能调用其他工具. 查阅可以多轮, 但最终提交方式由 OUTPUT DIRECTIVE 段决定.
2. 必须重视和遵从本地wiki查阅所得内容中的"phase_rule"或"强制约束"内容.
3. 不要在 wiki 查阅之外保存或写入任何文件 (除了 OUTPUT DIRECTIVE 要求的提交动作).
4. 你不能进行本地的代码工程上板调测.
"""


def wiki_prompt_parts(wiki_mode: str) -> Tuple[str, str, List[str]]:
    """Returns (preamble, constraint_suffix, allowed_tools_list)."""
    wiki_dir = resolve_wiki_dir()
    if wiki_mode == "skill":
        return _preamble_skill(), _suffix_skill(), list(WIKI_SKILL_TOOLS)
    if wiki_mode == "local":
        if not wiki_dir.is_dir():
            raise SystemExit(
                f"[ERROR] --wiki-mode local 找不到 wiki 目录: {wiki_dir}\n"
                f"        设置 CANN_PROMPT_KIT_WIKI_DIR env 或把 AscendC-Kernel-Wiki 放到 "
                f"cann-prompt-kit 的 ../ 同级目录."
            )
        return _preamble_local(wiki_dir), _suffix_local(wiki_dir), list(WIKI_LOCAL_TOOLS)
    raise SystemExit(f"[ERROR] 未知 --wiki-mode '{wiki_mode}', 只支持 'skill' 或 'local'.")
