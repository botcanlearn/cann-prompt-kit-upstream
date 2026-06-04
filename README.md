# cann-prompt-kit

让任意 LLM 生成可被 [cann-bench](https://gitcode.com/qianbi1999/cann-bench) 评测的
4-string direct-launch 算子源码 `.txt`. 核心是 prompt — 所有 prompt 文本归档在
`prompts/`, Python 只做加载和注入.

## 安装

```bash
pip install -e .             # 核心 (pyyaml)
pip install -e .[claude]     # + claude-agent-sdk
pip install -e .[openai]     # + openai (vllm / qwen / 任意 openai 兼容 endpoint)
pip install -e .[all]
```

## 生成

3 种典型用法 (业务语义). 每条带 `--model-name <experiment-tag>` 让产物落到不同目录, 实验互不覆盖:

| 用法 | 命令 | 落地 |
|---|---|---|
| **CC 单轮** (claude SDK, 直接 prompt → submit, 无迭代) | `cpk-gen-claude --ops sigmoid --model-name cc-baseline` | `output/cc-baseline/claude/run0/sigmoid.txt` |
| **CC 多轮 (带 wiki)** (模型多次查 wiki → 再 submit) | `cpk-gen-claude --ops sigmoid --with-wiki --model-name cc-wiki` | `output/cc-wiki/claude/run0/sigmoid.txt` |
| **CC 多轮 (带 wiki + 上板反馈)** (模型 try_kernel 跑真机 N 次 → 修 → submit) | `cpk-gen-claude --ops sigmoid --with-wiki --with-device --model-name cc-wiki-device` | `output/cc-wiki-device/claude/run0/sigmoid.txt` |
| **API 单轮** (vllm / qwen / 任意 OpenAI 兼容, stdout 直出, 不带多轮) | `cpk-gen-openai --ops sigmoid --model qwen3-coder --model-name qwen3-coder-baseline` | `output/qwen3-coder-baseline/openai/run0/sigmoid.txt` |

> API 路径只做单轮 — qwen 等本地模型主要做一发出全部源码的能力评估; 多轮迭代留给 claude SDK 路径.
> `--model-name` 不传时, cc 路径默认 `claude-code-sdk`, api 路径默认 `<--model>` 值 — 多次跑同实验会撞同一路径, 用 `--force` 覆盖或换个 `--model-name`.

下面分别给前置 setup + 跨机 / 远端的扩展用法.

### CC 多轮 (带 wiki) — 一次性 setup

```bash
# 本地 MCP server 部署见 ../AscendC-Kernel-Wiki/mcp-server/README.md
# 一键配 .claude/skills/cann-ask 软链 + .mcp.json (默认指 localhost:3000)
cpk-setup-wiki

# 远端 wiki server 改 URL:
cpk-setup-wiki --mcp-url http://<wiki-host>:<port>/mcp --force
# 或者 env CANN_WIKI_MCP_URL=http://<wiki-host>:<port>/mcp cpk-setup-wiki

# 验证软链 + .mcp.json
ls .claude/skills/ && cat .mcp.json
```

`.claude/` 和 `.mcp.json` 在 `.gitignore`, 不入仓 — 每个 clone 自己跑一次 `cpk-setup-wiki`.

local 模式 (无外部依赖, 模型用 Read/Glob/Grep 查本地 wiki 目录):
```bash
cpk-gen-claude --ops sigmoid --with-wiki --wiki-mode local --model-name cc-wiki-local
```

### CC 多轮 (带 wiki + 上板反馈) — cann-eval-web 必须在 8765 跑起来

```bash
# cann-eval-web 部署见 ../cann-evel-web/README.md (agent 角色, 端口 8765)
# 模型可调 try_kernel 工具最多 N 次, 拿真实 NPU verdict 后修代码再 try, 最终 submit
cpk-gen-claude --ops sigmoid --with-wiki \
    --with-device --device-iterations 5 \
    --device-id 0 \
    --model-name cc-wiki-device
# 远端 eval URL: --device-eval-url http://<host>:8765 或 env CANN_EVAL_URL
```

`--alias` 是 cann-eval-web 的 group key (`<alias>::<op>` 同 group 自动 v0/v1/v2 递增, web 历史按 alias 筛).
不传则 fallback 到 `--model-name` (大多数情况两者就该同名, 实验追踪一致).
`--device-iterations` 默认 5 (一次 try ≈ 1-3 分钟含 perf).
metrics.jsonl 落每次 try 的 verdict / case_pass / case_total / job_id, 便于事后分析.

### Agent 自述 (可观测性, --with-self-narration)

让 agent 把"为什么这样查 / 看到了什么 / 失败怎么归因"这些原本是黑盒的思考**外化**出来, 便于人类复盘知识库到底有没有生效、以及 agent 的推理是否可靠。开关默认**关**:

```bash
cpk-gen-claude --ops sigmoid --with-wiki --with-device --device-iterations 6 \
    --with-self-narration --model-name cc-wiki-device-sn
```

开启后 prompt 里会注入 `## 强制 Agent 自述` 段 (`prompts/fixed/<bench>/directives/self_narration.md`), 要求 agent 在 4 个时间点输出固定格式的 `### Agent 自述 [<stage>]` 块 (含 verbatim 实证引用):

| stage | 时间点 | 记录什么 |
|---|---|---|
| `pre_query` | wiki_search 前 | 查询 intent + 期望结果 |
| `post_search` | wiki_search 后 | 看到的关键信息 + 想读哪些全文 / 为什么 |
| `post_pages` | wiki_get_page 后 | 是否拿到想要的 + 每页 verbatim 关键片段及其价值 |
| `post_try` | try_kernel 后 | 结果是否符合预期 + 失败归因 (4 类) + diff 逐 hunk 解释 |

复盘时用 `python tools/view_trace.py <轨迹.md>` 生成 HTML, 自述块会以**淡蓝色卡片 + "AI 自述请谨慎参考"** 小字渲染 (`tools/_trace_lib.py` 的 `self_narration` kind), 与客观事实 (tool IO / 代码 diff / 评测分) 视觉区分。

> ⚠️ 自述本身是一种 intervention: 强制反思会改变 agent 行为 (通常变好)。要区分"知识库内容价值"和"反思流程自身价值", 需跑 `(--with-wiki on/off) × (--with-self-narration on/off)` 的 4 条件对照, 而不能只比开关前后。

### API 单轮 — vllm / qwen / 任意 OpenAI 兼容 endpoint

```bash
export OPENAI_BASE_URL=http://<vllm-host>:8000/v1
export OPENAI_API_KEY=EMPTY
cpk-gen-openai --ops sigmoid --model qwen3-coder --model-name qwen3-coder-baseline
```

vllm 部署见 [VLLM.md](VLLM.md).

### 产物

`output/<model-name>/<backend>/run<N>/<op>.txt` + 同目录 `metrics.jsonl`.

### 批量跑多个算子 (`scripts/run_eval.sh`)

一个 shell 脚本统一封装 cc + openai 两个 backend, 算子勾选写在脚本顶部 (注释 / 取消注释行) 或命令行覆盖.

```bash
# CC backend (默认): 走 wiki + 上板反馈 loop
./scripts/run_eval.sh                       # 跑脚本顶部勾选的 OPS
./scripts/run_eval.sh sigmoid gelu mha      # 命令行覆盖 OPS

# OpenAI backend: 单轮, 不走 wiki / 不上板 (api 模式不需要多轮)
BACKEND=openai ./scripts/run_eval.sh
BACKEND=openai ./scripts/run_eval.sh sigmoid

# 自定义 endpoint
BACKEND=openai OPENAI_BASE_URL=http://192.168.1.5:8000/v1 ./scripts/run_eval.sh sigmoid
```

脚本顶部可配置项 (直接改文件):

| 变量 | 适用 backend | 说明 |
|---|---|---|
| `BACKEND` | 共用 | `cc` (默认) / `openai`, 也可 env 覆盖 |
| `MODEL_NAME` | 共用 | 输出子目录 (`output/<MODEL_NAME>/...`) |
| `DEVICE_ID` | cc | 上板占的 NPU 卡号 (0-15) |
| `DEVICE_ITERATIONS` | cc | try_kernel 上限次数 |
| `OPENAI_MODEL` | openai | vllm --served-model-name |
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` | openai | OpenAI 兼容 endpoint, 默认从 env 读 |

单算子出错不影响其它. 已生成的 `<op>.txt` 默认 skip, 重跑加 `--force` 自己拼到 `cpk-gen-*` 调用 (脚本里没透出, 自己改).

## 改 prompt 改哪里

```
prompts/                                    # ops / examples / fixed 均按评测集分两子目录
├── fixed/
│   ├── cann_bench/                         # cann-bench (4-string 直调) 固定核心
│   │   ├── contracts/4string_direct_launch.md
│   │   ├── rules/{anti_hack, counter_examples}.md
│   │   ├── sections/{one_shot, algorithm_spec}.md
│   │   ├── directives/{plain_stdout, mcp_submit_tool, device_loop, progress_log}.md
│   │   └── main_assembly.md                # cann-bench 壳, {{BLOCK}} 占位拼装
│   └── multikernelbench/                   # MKB (6-string 注册) 固定核心 (文本逐字搬自 AKB)
│       ├── contracts/6block_registration.md
│       ├── rules/{anti_hack, counter_examples}.md
│       ├── sections/{algorithm_spec, one_shot}.md
│       ├── directives/{plain_stdout, mcp_submit_tool}.md
│       ├── task_preamble.md
│       └── main_assembly.md                # MKB 壳 (结构对齐 cann-bench)
├── ops/
│   ├── cann_bench/                         # 算子库 (53, 一算子一目录: proto.yaml + desc.md)
│   │   └── level{1..4}/
│   └── multikernelbench/                   # 算子库 (300, <category>/<op>.py PyTorch 参考 Model)
│       ├── <15 个 category>/<op>.py
│       └── selected_ops.yaml / selected_ops_smoke.yaml   # 选择清单
├── examples/
│   ├── cann_bench/{sqrt,add}/              # cann-bench one-shot 示例
│   └── multikernelbench/                   # MKB few-shot 配对 (cuda_model_* + ascendc_new_model_*)
└── optional/                               # 用户自定义, 加 .md 即生效 (两套共享)
    └── README.md
```

**占位符**: `{{key}}` 双花括号 (避开 C++/cmake 单花括号冲突).

**评测集路由**: 启动命令按**算子名**自动判断走哪套。两套同名时 cann-bench 优先;
MKB 同名版本 (sigmoid / softmax / gelu / gather / scatter / group_norm / rms_norm /
cross_entropy_loss / gru / lstm) 用别名 `<op>_mkb` 路由 (prompt 内算子名仍是原名)。

**新增 cann-bench 算子**: 在 `prompts/ops/cann_bench/levelN/<op>/` 放 proto.yaml + desc.md, 立即可用.

**新增 MKB 算子**: 在 `prompts/ops/multikernelbench/<category>/<op>.py` 放 PyTorch 参考 Model, 立即可用.

**从 cann-bench 同步算子库** (当上游 tasks/ 有新增):

```bash
CB=/path/to/cann-bench KIT=/path/to/cann-prompt-kit
for lvl in level1 level2 level3 level4; do
    for op_dir in $CB/tasks/$lvl/*/; do
        op_name=$(basename "$op_dir")
        dst=$KIT/prompts/ops/cann_bench/$lvl/$op_name
        mkdir -p "$dst"
        for f in proto.yaml desc.md; do
            [ -f "$op_dir/$f" ] && cp "$op_dir/$f" "$dst/$f"
        done
    done
done
```

**新增 optional 块**: 在 `prompts/optional/` 放 `.md`, 默认按文件名排序自动注入. `--no-optional` 跳过, `--extra-prompt FILE` 临时追加.

## 跟评测的关系

cann-prompt-kit 只负责**生成 .txt**. 落地评测两条路:

| 路径 | 怎么做 |
|---|---|
| **本机** | 用 cann-bench 仓的 `agent_gen/write_artifacts.py` 拆 .txt 落到 `examples/direct_launch_example/csrc/ops/<op>/` + 自动注入 `cann_bench/__init__.py` wrapper, 然后 `bash scripts/run_evaluation.sh ...` |
| **远端** | POST `.txt` 到 cann-eval-web `/api/v1/submit` (端口由部署决定, 比如 8767), 轮询拿 verdict |

## 参数

### `cpk-gen-claude`

```
--ops          OP_NAME [...]     必填
--model-name   NAME              输出子目录, 默认 claude-code-sdk
--runs         N                 默认 1
--timeout      SEC               默认 1500
--with-wiki                      启用 wiki 检索
--wiki-mode    {skill,local}     默认 skill
--no-optional                    跳过 prompts/optional/*.md 注入
--extra-prompt FILE [...]        临时追加 md 路径 (可多个)
--with-device                    启用上板反馈 loop (经 cann-eval-web)
--device-iterations N            try_kernel 上限, 默认 5
--with-self-narration            启用强制 Agent 自述 (4 时间点结构化反思, 默认关; 见下「可观测性」)
--device-eval-url URL            cann-eval-web base URL, 默认 env CANN_EVAL_URL 或 localhost:8765
--alias NAME                     cann-eval-web alias (--with-device 必填)
--device-id N                    cann-eval-web 占的 NPU 卡号 (0-15), 默认 0
--device-poll-interval SEC       轮询 job status 间隔, 默认 5
--device-eval-timeout SEC        单次 try_kernel 等 eval 完成的超时, 默认 600
```

### `cpk-gen-openai`

```
--ops          OP_NAME [...]     必填
--model        NAME              必填, 对应 vllm --served-model-name
--model-name   NAME              输出子目录, 默认等于 --model
--runs         N                 默认 1
--base-url     URL               默认 env OPENAI_BASE_URL 或 localhost:8000/v1
--api-key      KEY               默认 env OPENAI_API_KEY 或 EMPTY
--temperature  FLOAT             默认 0.0
--top-p        FLOAT             默认 1.0
--max-retries  N                 默认 3 (指数退避)
--no-optional                    同上
--extra-prompt FILE [...]        同上
```

## env

| Env | 作用 | 默认 |
|---|---|---|
| `CANN_PROMPT_KIT_DIR` | 仓根 (用 pip install 真装时需要指源仓位置) | 包安装位置往上 3 级 |
| `CANN_PROMPT_KIT_WIKI_DIR` | local wiki 目录 (--wiki-mode local 用) | `<repo>/../AscendC-Kernel-Wiki/wiki` |
| `CANN_WIKI_MCP_URL` | wiki MCP server URL (cpk-setup-wiki 用) | `http://localhost:3000/mcp` |
| `CANN_EVAL_URL` | cann-eval-web base URL (--with-device 用) | `http://localhost:8765` |
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` | OpenAI 兼容 endpoint | `http://localhost:8000/v1` / `EMPTY` |
| `IS_SANDBOX` | FastMCP / Claude skill 沙箱 (root 用户必需) | 启动自动 set `1` |
