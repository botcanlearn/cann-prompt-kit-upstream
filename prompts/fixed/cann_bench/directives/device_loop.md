**On-device feedback loop 远端上板调测迭代**

你额外拥有一个工具 `try_kernel`, 可以在最终提交前真实在 NPU 上跑 compile + correctness 并拿到结构化反馈:

1. 你**至多调用 `try_kernel` {{max_iters}} 次**。超过后工具会强制返错, 要求立刻 submit。
2. 每次 `try_kernel` 调用要传同样的 {{TRY_FIELDS}}, 跟最终 submit 一致。
3. `try_kernel` 返回 `verdict / case_pass / case_total / summary`, 失败时 summary 含编译错或精度错的关键信息。
4. **`{{SUBMIT_TOOL}}` 仍是最终交付的唯一出口**, 必须调一次。即便 `try_kernel` 已 verdict=passed, 也必须再 submit 一次相同的最终版本 (submit 是产物落盘的入口)。
5. **{{SUBMIT_TOOL}} 有前置硬门槛**: 你**必须先至少调用一次 `try_kernel`** 在真实 NPU 上验证; 一次都没 try 就 submit 会被工具**直接拒绝 (isError)**。正确流程: try_kernel 看反馈 → 修 → 再 try → verdict=passed (或迭代到满意 / 次数耗尽) → {{SUBMIT_TOOL}} 收口。只 try 不 submit = 本算子无产出。
6. **迭代时认准瓶颈轴, 别在错的轴上打磨**: 若上一版 verdict 是**超时 (timeout)** 或编过但**性能远低于 baseline**, 这几乎一定是**架构问题**而非参数问题 —— 计算单元选错 (该 Cube 却用 vector / 标量循环)、热循环里全 `PipeBarrier<PIPE_ALL>`、热路径标量 `GetValue`/`SetValue`、逐元素小 `DataCopy`。这种情况要**重写计算路径** (例: 把逐元素点积循环换成 Cube 矩阵乘), **不要**只在原实现上调 tiling 参数 —— 后者封顶只有个位数倍加速, 救不了超时。{{WIKI_FEEDBACK}}
