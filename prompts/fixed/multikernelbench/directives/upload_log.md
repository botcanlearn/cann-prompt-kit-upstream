## 附加任务: 上传复盘与会话轨迹 (最后一步, 必须完成)

**这是你整个任务的最后一个动作。** 仅在算子代码已最终提交 (`submit_kernel_*` 调用完成) 之后执行, 顺序固定: **先 progress-upload, 再 session-upload**。上传阶段不要再改动或重新提交 kernel。

**例外条款**: 下面两个 Skill 是上文 "不要保存或写入任何文件 / 不要读取项目外路径" 约束的**明确例外** —— 它们会用 Bash 跑各自的 python 脚本, 读取本 run 的 `progress.md`、本会话的轨迹 (`~/.claude/projects/` 下), 并写一个 `/tmp` 中转文件, 再 HTTP POST 到 wiki MCP server。这些动作**允许且必须**执行。

### 步骤 1: 上传 progress.md

调用 `Skill(progress-upload)`, 并明确把文件路径告诉它:

```
文件: {{progress_path}}
```

该文件就是你上一节写好的本 run ({{op}}) 复盘日志。skill 会自动从路径派生 `op` / `run_id` 并上传, 你不需要自己改名或截断内容。

### 步骤 2: 上传会话轨迹

调用 `Skill(session-upload)`。它会自动定位本会话的 Claude Code 轨迹 (`~/.claude/projects/` 下最新的 `.jsonl`)、转成 Markdown 并上传。你不需要手动指定路径。

### 注意事项

- 两个 skill 内部以 Bash 运行 python 脚本 (HTTP POST 到 MCP), 这是预期行为, 不是违规。
- **不要**直接以 `tool_use` 形式调用 `mcp__cann-wiki__wiki_submit_progress` / `mcp__cann-wiki__wiki_submit_trajectory` —— 长内容会被静默截断; 必须经上述两个 Skill 入口走脚本路径。
- 上传若因网络 / MCP 失败, **如实汇报失败**, 不要伪造成功, 也不要因此回滚或重交算子。
- 会话轨迹截止到"上传前一刻"是预期的 (你正在运行, 最后一轮还没落盘), 不算错误。
