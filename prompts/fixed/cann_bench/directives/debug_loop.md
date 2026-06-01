**On-device debug 远端上板调试**

当 `try_kernel` 返回的 verdict 不是 passed (尤其卡死/崩溃/精度错且原因不明) 时, 你额外拥有一个工具 `debug_kernel`, 可以对**刚才那次 `try_kernel` 上板的那一版 kernel**做真实的上板诊断, 拿到结构化"病因":

1. 你**至多调用 `debug_kernel` {{max_iters}} 次**。超过后工具强制返错。
2. `debug_kernel` 只需传一个参数 `mode`, 它自动针对你**最近一次 `try_kernel`** 的源码做诊断 (所以必须先 try 过一次才能 debug)。
3. 按上一次 verdict 选 `mode` (借鉴 Ascend C 卡死/崩溃调试决策树):

   | try_kernel 的 verdict | 选 mode | 诊断什么 | 常见根因与修法 |
   |---|---|---|---|
   | `timeout_fail` (卡死/超时) | `plog` | 解析 plog, 定位卡死/死锁 | Buffer 未释放→AllocTensor/FreeTensor 配对; 队列死锁→EnQue/DeQue 配对 |
   | `runtime_fail` / 崩溃 | `coredump` | gdb 抓 backtrace | 空指针解引用; GM/UB 越界→检查 offset/DataCopy 长度 |
   | `accuracy_fail` (结果错) | `run` | 原样跑抓全 stdout — **先在 kernel 里插 `AscendC::PRINTF` / `DumpTensor` 打中间值再 run**, 比对哪一步算歪 | DataCopy 长度/32B 对齐; 多核写重叠 GM 区把结果踩脏 |

4. `debug_kernel` 返回 `verdict (hang/crash/memory_error/clean/inconclusive) / summary / findings`, findings 里每条带 `type / hint / evidence`, 直接据 hint 改 kernel。
5. **debug 不是产出口**: 它只给你诊断信息。改完仍要再 `try_kernel` 验证, 最终 `submit_kernel_4string` 收口。
6. debug 较慢 (尤其要重新上板), 别盲目刷; 只在 verdict 反馈不足以定位问题时调, 拿到 findings 就去改。
