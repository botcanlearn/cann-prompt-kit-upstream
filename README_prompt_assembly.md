# 一个任务的 prompt 是怎么拼出来的 (代码导读)

> 目的: 解释从 `cpk-gen-claude ...` 命令到最终喂给 agent 的那一长串 prompt, 中间经过了哪些代码、各段文本来自哪个文件, 方便你定位和改动。
>
> 贯穿示例命令:
> ```
> cpk-gen-claude --ops sigmoid --with-wiki --with-device --model-name cc-wiki-device --device-iterations 10
> ```
>
> 想**只看 prompt 不跑 agent**: `python tools/dump_prompt.py --ops sigmoid --with-wiki --with-device --device-iterations 10` → 写到仓根 `prompt_test.md` (见第 11 节)。

---

## 0. 一张图看全流程

```
命令行 cpk-gen-claude
   │  (pyproject.toml:[project.scripts] → cann_prompt_kit.cli.gen_claude:main)
   ▼
gen_claude.py:main()          ← 解析参数; 算 progress_on = with_wiki and not --no-progress
   ▼
gen_claude.py:_run_all()      ← 每个 (run, op):
   │   out_dir      = REPO_ROOT/output/<model_name>/claude/run<N>
   │   progress_path= out_dir/<op>.progress.md  (仅 progress_on 时, 绝对路径)
   │
   ├─(1) assemble_full_prompt(op, with_wiki, with_device, with_progress, progress_path, ...)
   │       └─ 只是个**薄包装**, 直接调 build_prompt(directive="mcp_submit_tool", **flags)
   │
   │     build_prompt() (prompt/assembler.py)  ← 【唯一拼装入口】
   │       渲染 prompts/fixed/main_assembly.md 这个壳, 填占位:
   │         # 任务
   │           ## TASK            ← main_assembly.md 顶部 (含 ### 高性能算子要求 / ### 硬件平台说明)
   │           ## ALGORITHM SPEC  ← {{ALGORITHM_SPEC}}  = fixed/sections/algorithm_spec.md (只嵌 desc.md)
   │           ## OUTPUT CONTRACT ← {{OUTPUT_CONTRACT}} = fixed/contracts/4string_direct_launch.md
   │                                  (尾部 {{SUBMIT_DIRECTIVE}} = fixed/directives/<directive>.md)
   │         # WORKFLOW 工作流    ← {{WORKFLOW}} = build_workflow_chapter(...)  [仅 with_wiki 或 with_device]
   │           ## 知识库使用的注意事项   (with_wiki: wiki preamble+suffix 合并)
   │           ## Device测试代码的注意事项 (with_device: fixed/directives/device_loop.md)
   │         # 红线              ← {{ANTI_HACK_RULES}} + {{COUNTER_EXAMPLES}}
   │         # 示例代码           ← {{ONE_SHOT}} = fixed/sections/one_shot.md (add 骨架, 代码块)
   │         # 附加任务           ← {{OPTIONAL_BLOCKS}} = progress_log 复盘 + prompts/optional/*.md
   │
   └─(2) generate_one() → run_generation(prompt, ...)   ← 【送进 agent】adapters/claude_sdk.py
           注册 MCP 工具 submit_kernel_4string (+ try_kernel if --with-device);
           with_progress 时把 Write/Edit 加进工具白名单; 带 stall watchdog。
```

最终 prompt 各段的**先后顺序**就是上图从上到下。`prompt_test.md` 就是这条命令拼出来的文本。

---

## 1. 关键变化: 拼装现在集中在 build_prompt

历史上 `gen_claude.py:assemble_full_prompt` 会在 base prompt 外层手动包 wiki preamble/suffix、device 段、progress 段。**现在不再这样**:

- `assemble_full_prompt` (`gen_claude.py:45`) 退化成**薄包装**, 只把开关透传给 `build_prompt`, directive 固定 `mcp_submit_tool`。
- `build_prompt` (`prompt/assembler.py`) 是**唯一拼装入口**, 它根据 `with_wiki / with_device / with_progress` 等开关, 把所有条件段直接拼进 `main_assembly.md` 的占位里。
- `cpk-gen-openai` 也调同一个 `build_prompt`, 只是 `directive="plain_stdout"` 且不传 wiki/device/progress 开关 → 没有 WORKFLOW / 附加任务章节。

> 所以想理解/改 prompt 结构, **主战场是 `prompts/fixed/main_assembly.md` + `prompt/assembler.py`**。

---

## 2. 文档骨架 (main_assembly.md)

`prompts/fixed/main_assembly.md` 的占位顺序就是成品结构:

```
# 任务
  ## TASK (任务概述)              ← 直接写在 main_assembly.md 顶部 (用 {{func_name}} 等占位)
      ### 高性能算子要求           ← 静态文本 (评分 20/30/50 + 性能强制/真融合/禁退化)
      ### 硬件平台说明             ← 静态文本 (默认 Ascend 910C / ascend910_93)
  ## ALGORITHM SPEC               ← {{ALGORITHM_SPEC}}
  ## OUTPUT CONTRACT              ← {{OUTPUT_CONTRACT}} (尾部已并入提交方式)
{{WORKFLOW}}# 红线（违反任意一条 = 0 分）
  {{ANTI_HACK_RULES}}
  {{COUNTER_EXAMPLES}}
# 示例代码（仅作格式模板，不是你的算子）
  {{ONE_SHOT}}
{{OPTIONAL_BLOCKS}}
```

两个**条件章节**靠占位的"空/非空"控制出现 (见 `assembler.py:build_prompt` 的 blocks 字典):
- `{{WORKFLOW}}`: 非空时 = `<章节>\n\n`, 紧贴下面的 `# 红线`; 为空 (既无 wiki 又无 device) 时整章消失。
- `{{OPTIONAL_BLOCKS}}`: 非空时 = `# 附加任务\n\n<内容>`; 为空时整章消失。

> `### 高性能算子要求` / `### 硬件平台说明` 是**静态文本**, 直接写死在 `main_assembly.md` 的 TASK 段, 对 claude / openai 两条路径都生效。改它们直接编辑该文件即可。

---

## 3. 模板机制: `{{占位符}}`

- 模板用 `{{KEY}}` (双花括号) 占位, 由 `prompt/loader.py:render_template()` 用正则 `\{\{(\w+)\}\}` 单次替换; 未匹配的占位**原样保留**。
- 单次替换意味着: 填进去的值 (如某段 directive 文本) **不会**被再次扫描占位 — 嵌套安全。
- C++/CMake 源码里的单花括号 `{ }` 天然不被当占位。
- ⚠️ 历史坑已消除: 早期 `{progress_path}` 用**单花括号**, 不会被替换。现在的 `fixed/directives/progress_log.md` 用的是**双花括号** `{{progress_path}}` / `{{op}}`, 由 `assembler._render_progress` 正确渲染 (见第 7 节)。

---

## 4. 算子数据从哪来 (op_spec.py)

每个算子一个目录 `prompts/ops/<level>/<op>/`, 含 `proto.yaml / golden.py / cases.yaml / desc.md`。`prompt/op_spec.py:load_op_spec()` 读它们, 提供:

| 占位 / 字段 | 来源 | 备注 |
|---|---|---|
| `{{schema_str}}` | proto.yaml `operator.schema` | 唯一权威, 也是 plugin 里 `m.def("...")` 的 schema 字符串 |
| `{{func_name}}` | schema 里 `(` 前的标识符 | `sigmoid(Tensor x)->...` → `sigmoid` |
| `{{FUNC_UPPER}}` | `func_name.upper()` | 宏 / CMake 前缀 |
| `{{supported_dtypes}}` | 输入+输出 dtype 并集排序 | TASK 段展示 |
| `{{dtype_suffix}}` | dtype → C++ 后缀映射 | 契约里列 launch 入口用 |
| `{{desc_md}}` | `desc.md` 全文 | **现在 ALGORITHM SPEC 只用它** |

> ⚠️ **ALGORITHM SPEC 现在只嵌 `desc.md`**: `fixed/sections/algorithm_spec.md` 把 `{{desc_md}}` 包在一个 **4 反引号 ` ````markdown ` 代码块**里 (避免 desc.md 自带的 `#` 标题扰乱 prompt 层级)。`proto.yaml / golden.py / cases.yaml` **不再展示在 prompt 里** (但 `load_op_spec` 仍会读取, 可随时改回)。改这块: `assembler._render_algorithm_spec` + `algorithm_spec.md`。

> 加新算子: 把 cann-bench `tasks/<lv>/<op>/` 4 个文件 copy 到 `prompts/ops/<lv>/<op>/`, `--ops` 用目录名即可。

---

## 5. 示例代码 (one_shot, add)

- `# 示例代码` 章节来自 `fixed/sections/one_shot.md`, 由 `assembler._render_one_shot()` 渲染。
- 4 个交付件 (kernel/launch_h/plugin/cmake) 各自一个 `##` 子节 + ` ```cpp ` / ` ```CMakeLists.txt ` 代码块; 代码原文由 `op_spec.load_one_shot_example()` 读 `ONE_SHOT_DIR`(`__init__.py` = `prompts/examples/add/`)。
- `{{example_name}}` = `"add"` (在 `_render_one_shot` 写死)。
- 顶部"两点偏离"提示里强调: **plugin 的 `TORCH_LIBRARY_FRAGMENT ... m.def(...)` 必须照抄结构**, 换成本算子 schema (与第 8 节 m.def 要求一致)。
- 换示例算子: 改 `__init__.py` 的 `ONE_SHOT_DIR` + `one_shot.md` 文案。

---

## 6. WORKFLOW 章节 (条件, build_workflow_chapter)

`assembler.py:build_workflow_chapter(with_wiki, wiki_mode, with_device, max_device_iters, with_debug, max_debug_iters, with_self_narration)` 组装 `# WORKFLOW 工作流`, **仅当 `with_wiki or with_device or with_debug or with_self_narration`** 任一为真时非空:

1. **一句话工作流** (按开关组合):
   - device+wiki: `查询知识库 → 设计开发 → try_kernel 提交评测 → 迭代... → 最终提交代码`
   - 仅 device: 去掉"查询知识库"
   - 仅 wiki: `查询知识库 → 设计开发 → 最终提交代码`
2. **`## 知识库使用的注意事项`** (仅 with_wiki): 把 `wiki.py:wiki_prompt_parts(wiki_mode)` 返回的 **preamble + suffix 合并**写进来 (去掉 suffix 自带的 `---`)。`skill` 模式 = cann-ask 规则; `local` 模式 = 本地目录读法。
3. **`## Device测试代码的注意事项`** (仅 with_device): 渲染 `fixed/directives/device_loop.md`, `{{max_iters}}` 填 `--device-iterations`。
4. **`## 强制 Agent 自述`** (仅 with_self_narration, `--with-self-narration`, 默认关): 原样贴 `fixed/<bench>/directives/self_narration.md`, 要求 agent 在 4 个时间点 (`pre_query` / `post_search` / `post_pages` / `post_try`) 输出固定格式的 `### Agent 自述 [<stage>]` 结构化反思块 (含 verbatim 实证引用)。供下游 `tools/view_trace.py` 识别为 `self_narration` 节点 (淡蓝卡片 + "谨慎参考" 提醒) + 未来 analyzer 解析。**与 with_wiki / with_device 正交**, 跑 4 条件对照实验时显式控制 (见 `README.md` → "Agent 自述")。

> 改工作流文案 → `build_workflow_chapter`; 改知识库注意事项 → `wiki.py` 的 `_preamble_skill`/`_suffix_skill`; 改 device 段 → `device_loop.md`; 改自述要求 → `self_narration.md` (cann_bench + multikernelbench 各一份, 内容一致)。

---

## 7. 附加任务 (progress_log 复盘 + optional) 与 progress_path

`# 附加任务` 章节 (`build_prompt` 里拼 `OPTIONAL_BLOCKS`) = 两部分, 任一非空才出现:

1. **wiki 反馈复盘** (仅 `with_progress`): `assembler._render_progress(op, progress_path)` 渲染 `fixed/directives/progress_log.md` ({{progress_path}} / {{op}} 填好, 去掉自带首尾 `---`)。
2. **用户自定义块**: `loader.scan_optional()` 扫 `prompts/optional/*.md` (排除 README) + `--extra-prompt` 追加。

**progress_path 怎么定** (`gen_claude.py:_run_all`):
```
progress_on  = args.with_wiki and not args.no_progress
out_dir      = REPO_ROOT / "output" / <model_name> / "claude" / "run<N>"
progress_path= str((out_dir / f"{op}.progress.md").resolve())   # 仅 progress_on 时, 否则 None
```
即 `<REPO_ROOT>/output/<model_name>/claude/run<N>/<op>.progress.md` (绝对路径), 和该算子的 `<op>.txt`、`metrics.jsonl` 同目录。`--no-progress` 关闭; 不带 `--with-wiki` 时也不开。

> 复盘日志要求模型 **Write 首次 + Edit 追加**, 所以 `generate_one` 在 `with_progress` 时把 `Write`/`Edit` 加进工具白名单, 跑完还检查文件是否真写了。
> 排序保证: 复盘的"例外条款"(可写该文件) 在 WORKFLOW 知识库段的"不要写文件"约束**之后**出现, 自然覆盖。

---

## 8. 提交方式: 并入 OUTPUT CONTRACT 尾部

提交指令不再是独立的顶层段, 而是渲染到**契约尾部的 `{{SUBMIT_DIRECTIVE}}`** (`assembler._render_4string_contract(spec, directive)`):

| directive | 文件 | 谁用 | 含义 |
|---|---|---|---|
| `mcp_submit_tool` | `fixed/directives/mcp_submit_tool.md` | **cpk-gen-claude** | 经 MCP 工具 `submit_kernel_4string` 一次性交付 |
| `plain_stdout` | `fixed/directives/plain_stdout.md` | cpk-gen-openai | 4-string `.txt` 打到 stdout |

契约本体 (`fixed/contracts/4string_direct_launch.md`) 里 plugin_src 段现在**要求写 `m.def`**:
> `**必须**写 TORCH_LIBRARY_FRAGMENT(cann_bench, m) { m.def("{{schema_str}}"); }` — 少了它 m.impl 仍注册、kernel 也能跑, 但 dispatch 不知道返回类型, Python 端拿到 None → "输出类型不支持: NoneType", 全 case 失败。

`# 红线` 里的 `anti_hack.md` 规则 D 同样要求 m.def (schema 注册 + 两段 IMPL 三者缺一不可)。

> ⚠️ `ascendc_pitfalls.md` 已删除, 不再注入。

---

## 9. prompt + 工具怎么送进 agent (claude_sdk.py)

`run_generation()` (`adapters/claude_sdk.py`) 真正调 agent:

1. **建 in-process MCP server** `_make_kernel_server()`, 注册工具:
   - `submit_kernel_4string` (永远): 收 4 字段落盘; `--with-device` 时加硬门槛 (没 try 过就 submit → `isError`)。
   - `try_kernel` (仅 `--with-device`): 上板, 返回 `verdict/case_pass/case_total/summary`, 超 `max_device_iters` 次报错逼 submit。
2. **工具白名单** = `submit` (+ `try` if device) + wiki 的 allowed tools (`extra_allowed_tools`) + (`with_progress` 时) `Write`/`Edit`。
3. **skill 加载**: `wiki_mode=="skill"` 时 `setting_sources=["project"]` + `skills="all"`, 从 `<cwd>/.claude/skills/` 发现 `cann-ask`。
4. **stall watchdog**: `generate_one` 传 `stall_timeout` (默认 900s, `--stall-timeout`, 0=关), 单条 stream 消息间隔超时就 abort 整轮 (防 SDK/CLI 桥死锁)。

> prompt 文本里写"用 try_kernel / submit_kernel_4string / Skill(cann-ask) / Write 复盘"只是告诉模型怎么做; **工具能不能用、上限、硬门槛、Write 权限**是这里用代码强制的, 两边要对齐。

`device_eval_callback` 由 `make_device_callback()` 造, 内部 `eval_client.submit_and_wait` 把 4-string 提交到 cann-eval-web 跑真实评测。

---

## 10. "我想改 X, 该动哪个文件" 速查表

| 想改的东西 | 改哪里 |
|---|---|
| 任务头 / schema 行 / 文件路径措辞 | `prompts/fixed/main_assembly.md` (## TASK 段) |
| **高性能算子要求 / 硬件平台说明** | `prompts/fixed/main_assembly.md` (### 两个子节, 静态文本) |
| **各大段拼接顺序 / 章节标题** | `prompts/fixed/main_assembly.md` 的 `{{占位}}` 排列 |
| ALGORITHM SPEC 展示什么 (现仅 desc.md) | `assembler._render_algorithm_spec` + `fixed/sections/algorithm_spec.md` |
| 输出契约 (4 字符串内容要求, 含 m.def) | `prompts/fixed/contracts/4string_direct_launch.md` |
| 提交方式 (mcp / stdout) | `fixed/directives/mcp_submit_tool.md` / `plain_stdout.md` (渲染到契约尾部 {{SUBMIT_DIRECTIVE}}) |
| 防作弊规则 / 反例 | `fixed/rules/anti_hack.md` / `counter_examples.md` |
| 示例算子骨架文案 | `fixed/sections/one_shot.md`; 换算子改 `__init__.py:ONE_SHOT_DIR` + `prompts/examples/add/` |
| WORKFLOW 一句话工作流 | `assembler.build_workflow_chapter` |
| 知识库注意事项 (preamble/suffix/工具/skill-vs-local) | `src/cann_prompt_kit/wiki.py` |
| Device 注意事项 (try_kernel 用法) | `fixed/directives/device_loop.md`; 次数本身 = `--device-iterations` |
| Agent 自述要求 (4 时间点反思) | `fixed/<bench>/directives/self_narration.md`; 是否注入 = `--with-self-narration` (默认关) |
| wiki 复盘模板 | `fixed/directives/progress_log.md`; 是否注入 = `--with-wiki` 且不带 `--no-progress` |
| 复盘日志落盘路径 | `gen_claude.py:_run_all` (out_dir + `<op>.progress.md`) |
| 用户临时加一段 | `--extra-prompt <md>` (进 # 附加任务) |
| 取几个 case (现 ALGORITHM SPEC 已不展示 cases) | `op_spec.load_op_spec(max_cases=...)` |
| 算子规格数据 | `prompts/ops/<lv>/<op>/{proto,golden,cases,desc}` |
| 工具白名单 / skill / stall / 硬门槛 | `gen_claude.py:generate_one` + `adapters/claude_sdk.py` |

### 新增一个固定大段 (例)

1. 新建 `prompts/fixed/.../xxx.md`。
2. 在 `main_assembly.md` 想要的位置插 `{{XXX}}`。
3. 在 `assembler.py:build_prompt` 的 `blocks` 字典加 `"XXX": load_md("fixed/.../xxx").rstrip("\n")` (若需算子数据填占位, 仿 `_render_algorithm_spec` 写个 `_render_xxx`)。
4. 若该段是**条件出现**, 仿 `WORKFLOW` 的空/非空套路, 并在 `build_prompt` 加开关参数 + `assemble_full_prompt` 透传。

---

## 11. 调测脚本 dump_prompt.py (不跑 agent)

`tools/dump_prompt.py` 给定 cpk-gen-claude 风格命令, **只拼 prompt 文本写到 `prompt_test.md`, 不导入 SDK、不连评测、不跑 agent**:

```bash
python tools/dump_prompt.py --ops sigmoid --with-wiki --with-device --device-iterations 10
# 无关参数 (如 --model-name) 会被自动忽略
```

- 它直接调 `build_prompt(directive="mcp_submit_tool", **flags)`, 与 claude 路径同一入口。
- progress 默认随 `--with-wiki` 开 (与 cpk-gen-claude 一致, `--no-progress` 可关); dump 时 `progress_path` 用占位 `<out_dir>/<op>.progress.md` (真实运行才有具体 run 目录)。
- 多算子各 dump 一份, 带 `<!-- op / prompt_len / progress -->` 注释头。

---

## 附: 当前与历史的差异速记 (便于对照旧文档/旧 prompt)

- 结构从"扁平 7 段 + 外层包 wiki/device/progress"改成"`# 任务/# WORKFLOW/# 红线/# 示例代码/# 附加任务`"。
- 拼装从"`assemble_full_prompt` 手工包"集中到"`build_prompt` 按开关注入"。
- `m.def`: 从**严禁**改成**必须写** (否则全 case 报 NoneType)。
- 复盘从 `prompts/optional/01_progress_template.md` 迁到 `fixed/directives/progress_log.md` (双花括号 + 真实 progress_path), 注入到 `# 附加任务`。
- 删除 `fixed/rules/ascendc_pitfalls.md`。
- 提交指令并入 OUTPUT CONTRACT 尾部 ({{SUBMIT_DIRECTIVE}})。
- 新增 `--stall-timeout` 看门狗、`--no-progress` 开关、统一 `scripts/run_eval.sh`。
```
