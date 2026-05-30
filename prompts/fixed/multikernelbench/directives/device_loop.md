**On-device feedback loop 远端上板调测迭代**

你额外拥有一个工具 `try_kernel`, 可以在最终提交前真实在 NPU 上跑 compile + correctness 并拿到结构化反馈:

1. 你**至多调用 `try_kernel` {{max_iters}} 次**。超过后工具会强制返错, 要求立刻 submit。
2. 每次 `try_kernel` 调用要传同样的 6 个字段 (project_json_src / host_tiling_src / host_operator_src / kernel_src / python_bind_src / model_src), 跟最终 submit 一致。
3. `try_kernel` 返回 `verdict / case_pass / case_total / summary`, 失败时 summary 含编译错或精度错的关键信息。
4. **`submit_kernel` 仍是最终交付的唯一出口**, 必须调一次。即便 `try_kernel` 已 verdict=passed, 也必须再 submit 一次相同的最终版本 (submit 是产物落盘的入口)。
5. **submit_kernel 有前置硬门槛**: 你**必须先至少调用一次 `try_kernel`** 在真实 NPU 上验证; 一次都没 try 就 submit 会被工具**直接拒绝 (isError)**。正确流程: try_kernel 看反馈 → 修 → 再 try → verdict=passed (或迭代到满意 / 次数耗尽) → submit_kernel 收口。只 try 不 submit = 本算子无产出。
6. **Wiki 反馈循环 (若启用 wiki)**: 每次 `try_kernel` 拿到失败后, 若失败原因属于 AscendC 知识盲区 (API 签名 / 编程范式 / 已知坑 / 工具链) 而非纯 typo, 应再调一次 `Skill(cann-ask)` 并把失败片段附在查询里。
