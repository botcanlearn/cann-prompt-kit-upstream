---

## 附加任务: Wiki 反馈复盘 (必须完成)

本算子任务除了产出代码, 还需要给 wiki 维护方留下一份反馈日志, 记录你对 Ascend C Kernel Wiki 的使用体验和改进诉求。

**例外条款**: 上文出现的 "不要保存或写入任何文件" 约束**仅限算子代码相关文件**; 本节指定的 `{{progress_path}}` 是**唯一允许写入**的文件, 且**必须写**。

### 写入规则

- **路径**: `{{progress_path}}` (绝对路径, 不要改名, 不要换目录)
- **首次写入**: 用 `Write` 工具创建文件, 内容必须包含文件头 (见下方模板) 和 try #1 的 entry
- **后续追加**: 每次新 entry 用 `Edit` 工具追加到文件末尾 (`old_string` 取上一个 entry 末尾的几行做锚点, `new_string` 在末尾加新 entry)
- **触发时机**: 你每次调用 `try_kernel` 拿到反馈后, **立即**追加一条对应的 `## try #N` entry, N 与 try_kernel 调用次数对应。若没有 `try_kernel` (单轮 wiki 模式), 则在 `submit_kernel_4string` 之前写一条 `## try #1` 总结性 entry
- **收尾**: `submit_kernel_4string` 之后 (或最终放弃前), **必须**用 `Edit` 把文件头的 `状态:` 字段从初始的 `进行中` 改成最终态 (`PASS` / `FAIL` / `未提交` / `异常终止`)

### 文件模板

#### 首次 Write 时写入的初始内容

```markdown
# {{op}} wiki feedback log

- 状态: 进行中
- try_kernel 调用次数: (动态)
- 最终 submit: (动态)
- 首次写入: <ISO-8601 时间戳>

---

## try #1  (timestamp: <ISO-8601>, 结果: <PASS|FAIL|compile_error|precision_error|runtime_error>)

**本轮做了什么**: <1-3 句话: 这次试图改了什么、思路是什么。第一次的话写 "初次尝试, 思路是 ..."。>

**wiki 查询**: 每次 `wiki_search` 调用都 dump 全入参 + 返回 id, **不只记 query**:

- wiki_search #1
  query:            "<原样填, 1-3 token 短稀有标识符>"
  phase:            "correctness" | "precision" | "performance"
  tags:             ["<从 SCHEMA 词表挑的 2-4 个>"]   # 必传; 若漏传记 null, 反思段标注违规
  task_description: "<整段任务描述, 可以截 50-200 字关键段>"
  call_count:       <int>
  seen_ids:         [...]   # 第二轮起累积值
  device_feedback:  "<上一轮上板报错关键 50-200 字片段; 第一轮 null>"
  limit:            <int>
  → tier1 命中 [<id1>, <id2>, ...]; tier2 命中 [<id3>, ...]; 或 "未命中" / "误导"
  → 评价: <这次调用拿到的关键信息是什么, or 为什么没命中>
- wiki_search #2  (若本轮多路 sub-query, 继续追加)
  ...
- wiki_get_page: ids=[<id1>, <id2>, ...]
  → 取到 <N> 页, 有用的内容: <一两句话>
- (若本轮完全没查 wiki, 本段写 "本轮无 wiki 查询")

**反思**: <重点写 "wiki 能做什么改进让我这次更顺", 不要写 "代码层面下次怎么写"。1-3 句话。>

**需求**: <对 wiki 维护方的具体诉求, 要 actionable; 若无, 写 "暂无诉求"。例:
- 补充 `<某个页面>` 中关于 cube-vector PipeBarrier 的范式段落
- 修正 `<某个页面>` 关于 DataCopy 参数顺序的错误
- 在 `<index.md>` 中给关键词 X 加索引>

**证据**: <引用本次具体事实: try_kernel 报错片段、对比官方文档差异、社区帖子链接等。无证据时写 "-"。>
```

#### 后续 Edit 追加格式 (每次 try_kernel 之后)

```markdown

## try #N  (timestamp: <ISO-8601>, 结果: <...>)

**本轮做了什么**: ...

**wiki 查询**:
- wiki_search #1
  query: ... / phase: ... / tags: [...] / task_description: ... / call_count: ... / seen_ids: [...] / device_feedback: ... / limit: ...
  → tier1 [...] / tier2 [...] / 评价 ...
- wiki_get_page: ids=[...]
  → ...

**反思**: ...

**需求**: ...

**证据**: ...
```

### 写作指引 (很重要, 影响这份日志对维护方的价值)

1. **wiki 查询段全入参 dump**: 每次 `wiki_search` 都按上面格式记 8 个字段 + 返回 id, **不允许偷工只写 query**。维护方据此审计: 模型是否按 cann-ask skill 的 schema-driven 流程走 (tags 是否从 SCHEMA 挑、query 是否 1-3 token、device_feedback 是否在第二轮起携带等)。
2. **需求段要 actionable**: ❌ "wiki 的 PipeBarrier 文档不够清楚" → ✅ "补充 `guide/api/PipeBarrier.md` 中 cube-vector 协同算子的代码示例段落, 目前只有 vector 单核范式"
3. **反思段聚焦 wiki, 不要聚焦代码**: ❌ "下次我应该先初始化 ub_buf 再 DataCopy" (这是算子工程, 不是 wiki 诉求) → ✅ "wiki 的 DataCopy API 文档没说明初始化要求, 导致我第一次写错"
4. **证据段要具体**: 引用真实报错文本片段 (截取关键 50-200 字)、引用 wiki 页面路径、引用社区 issue 编号等。**不要写 "经测试发现" 这种空话**
5. **空查询场景 (谨慎使用)**: 整条 try 没查 wiki、没什么诉求, 允许极短 entry, 只写 "本轮做了什么" 和 "反思: 无新增 wiki 诉求" 即可, 其他段省略。**但不允许连续两轮以上都 "本轮无 wiki 查询"** —— 若本轮跳过查询, 必须在 "本轮做了什么" 段写出跳过的原因 (如 "上一轮 compile_error 是变量名 typo, wiki 帮不上"), 让维护方能辨别 "无 wiki 诉求" 是否合理, 而非默认偷懒
6. **不要为了凑字数编需求**: 这个文件给真人 review, 凭空造的 "诉求" 反而是负价值; 诚实就好
7. **timestamp 用工具结果里的系统时间**: 每次 `try_kernel` / `debug_kernel` 的返回都以 `[系统时间 <ISO-8601>]` 开头 —— 写该 try 的 entry 时**直接抄这个时间戳**, **不要自己编/估算**时间 (你没有时钟)。首次写入用第一次 try 结果里的时间。

### 五种 "命中类型" 参考 (写在反思段里的自然语言, 不强制打 tag)

| 类型 | 反思段措辞参考 |
|---|---|
| 一查就中 | "wiki 直接给出了正确范式, 我照搬就过了" |
| 没文档 | "wiki 没有这块内容, 我从 ... 找到答案" |
| 文档过时/错 | "wiki 上写的是 X, 但实测应该是 Y" |
| 文档有但搜不到 | "事后发现 wiki 其实有这页 (`<路径>`), 但 Grep 关键词时没召回" |
| 没查 wiki | "本轮没查 wiki, 直接靠经验改; 事后看本来应该查 ..." |

### 兜底约束

- 文件**不是评分对象** (不影响 `submit_kernel_4string` 的算子成绩), 但对 wiki 改进至关重要, 请认真对待
- 如果你写了但内容是空模板没填, 等同于没写

---
