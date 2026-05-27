# prompts/optional/

用户自定义的 prompt 块, 默认全部按文件名排序注入到 prompt 末尾的 `# 附加任务` 章节
(在 `# 示例代码` 之后). 非空时 assembler 会自动加上 `# 附加任务` 大标题。

注意: wiki 反馈复盘 (retrospective) 现由 `prompts/fixed/directives/progress_log.md` 这个
directive 提供 (claude 路径 `--with-wiki` 时默认注入到同一 `# 附加任务` 章节), **不再**放在
本目录。本目录只放与复盘无关的用户自定义块 (如性能 hint)。

## 用法

在本目录放任意 `.md` 文件 (README.md 自动跳过), 内容会原样 concat 进 prompt.

```bash
# 默认: 自动注入所有 optional/*.md
cpk-gen-openai --ops sigmoid --model qwen3-coder

# 跳过 optional 注入
cpk-gen-openai --ops sigmoid --model qwen3-coder --no-optional

# 临时追加额外 md (不修改 optional/ 目录)
cpk-gen-openai --ops sigmoid --model qwen3-coder \
    --extra-prompt /tmp/my_hint.md /tmp/another.md
```

## 示例

```md
# prompts/optional/01_perf_hint.md

PERFORMANCE HINT (用户自定义):
- 优先用 double buffering 隐藏 DataCopy 延迟
- 涉及矩阵乘类计算时考虑 CUBE 单元而非 VECTOR
```

文件名前缀数字 (01, 02, ...) 控制注入顺序.

## gitignore 约定

`_*.md` 在 `.gitignore` 里跳过 (临时草稿 / 个人偏好). 想要 commit 的 hint
直接用普通文件名 (如 `perf_hint.md`).
