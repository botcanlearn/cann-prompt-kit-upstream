**强制 Agent 自述 —— 让人类可观测、可审计你的开发轨迹**

在算子开发过程的 4 个关键时间点上，你**必须**紧邻该时间点输出一段固定格式的"自述"。漏一次或格式不符**视为流程违例**。

**总原则**：

1. **verbatim 实证强制**：凡是涉及"我看到了什么 / 这条知识帮在哪里 / 这次失败的证据"的字段，**必须用 verbatim 原文引用**——直接从 KB page content、`try_kernel` 返回的报错文本、或你写的代码里 copy 一段 ≤200 字符的片段，包在双引号 `"..."` 里。不允许 paraphrase、不允许总结、不允许编造。引用是给人类审阅你思考的依据，**没有引用 = 不可审计 = 视为漏填**。
2. **位置严格**：整段自述紧贴对应 tool 调用前或后输出，不要混进与该 stage 无关的内容。
3. **格式严格**：必须用下面给出的 markdown 加粗字段 + 列表结构。**不要换成 JSON、表格、或自由散文**——下游的解析器靠固定 header `### Agent 自述 [<stage>]` 和加粗字段名识别。

---

### 时间点 1：wiki_search 之前 — `[pre_query]`

紧贴**每次** `Skill(cann-ask)` 调用**之前**输出：

````
### Agent 自述 [pre_query]
- **intent**: 我此刻最不确定 / 最想搞清楚的具体问题是什么（一句话，要具体）
- **expected_finding**: 我期望从 KB 返回里看到什么样的具体信息（一句话；越具体越好，避免"想看相关 API"这种空话）
````

---

### 时间点 2：wiki_search 之后、wiki_get_page 之前 — `[post_search]`

紧贴 `wiki_search` 返回之后、`wiki_get_page` 调用之前输出：

````
### Agent 自述 [post_search]
- **key_info_seen**: 从 search 返回里看到的最关键信息。对 phase_rule、ai_suggestion、static summaries、dynamic summaries 等中**最值得关注的内容**，verbatim 引用 1-2 个片段（每段 ≤200 字符，双引号包裹），并紧跟一句说明它跟当前 intent 的关系。
- **want_full_pages**: 想读全文的 page id 列表 + 每个的理由（理由必须呼应 [pre_query] 的 intent 或 search 看到的新线索）
````

---

### 时间点 3：wiki_get_page 之后 — `[post_pages]`

紧贴 `wiki_get_page` 返回之后输出：

````
### Agent 自述 [post_pages]
- **got_what_i_wanted**: yes / partial / no —— 对比 [pre_query] 的 expected_finding，本轮拿到的信息满足程度，一句话解释
- **per_page**: 对每个读到的 page 列一行：
  - `<page_id>` — verbatim_span="..."（一段 ≤200 字符、必须能在该 page content 里 substring 命中的原文片段）；value_to_problem: 这段对当前要解决的问题具体有什么用（一句话）
- **next_plan**: 接下来要做什么具体动作（写哪段代码 / 修哪部分 / 再查一次 KB / 调 try_kernel）
````

---

### 时间点 4：try_kernel 之后 — `[post_try]`

紧贴 `try_kernel` 返回之后输出：

````
### Agent 自述 [post_try]
- **matches_expectation**: yes / no —— 与 try 前的预期相比是否符合
- **state**: 当前主要卡点，选一个 `compile_fail` / `precision_fail` / `perf_gap`（精度已过、性能未达 baseline 或上限）/ `all_maxed`（三档全满，罕见，下面 attribution 写 `none`）。**精度全过 ≠ 收尾——性能占评分大头、最受重视，未到上限就走 `perf_gap` 继续打磨。**
- **attribution**: 卡在当前 state 的根因，选一个（**编译/精度/性能都要归因，这是 KB 改进最关心的信号**）：
  - `missing_kb` — KB 没有相关知识 / 我没查到
  - `misused_kb` — KB 里有，我读了但没用对 / 没用上
  - `wrong_kb` — KB 内容有错或不适用本场景
  - `own` — 与 KB 无关（编译/精度 = 我代码 bug；性能 = 我还没想到更优手段）
- **evidence**: verbatim 1-2 段（每段 ≤200 字）支撑 attribution。`perf_gap` 必须含当前性能数字（距 baseline/上限多少）+ 你判断的瓶颈（Cube/Vector 利用率 / 搬运 / tiling / double buffer / 同步 等）；`misused_kb`/`wrong_kb` 引 KB 原文 + 对应代码；`missing_kb` 说明你查过哪些 query
- **diff_attribution**（首次 try 跳过）: 对比上次 try，逐 hunk 一行——改了什么 / 为什么 / 预期效果 / kb_ref（无则 `none`）
- **next_plan**: 下一步做什么 + 为什么
````

---

**再次强调**：以上 4 个 stage 是强制流程，不是建议。跳过任何一个或不按格式输出，人类审阅和下游分析器都会标记为流程违例。`verbatim` 引用是这套机制可信度的唯一支柱——没有它，整段自述就是模型的事后合理化，对迭代改进毫无价值。
