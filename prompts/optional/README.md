# prompts/optional/

用户自定义的 prompt 块, 默认全部按文件名排序注入到 prompt 末尾 (ASCENDC_PITFALLS 之后,
OUTPUT_DIRECTIVE 之前).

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
