**On-device debug 远端上板调试**

当 `try_kernel` 返回的 verdict 不是 passed 时, 你额外拥有一个工具 `debug_kernel`, 可以对**刚才那次 `try_kernel` 上板的那一版 kernel**做真实上板诊断, 拿到结构化"病因"(含**精确到 kernel 文件:行号**的越界/崩溃位置)。对**崩溃 / 卡死 / 内存踩踏**类问题它通常比反复盲改快得多 —— 但它不是"卡住就按"的万能键, 只在症状对得上时才有用。

1. 你**至多调用 `debug_kernel` {{max_iters}} 次**。超过后工具强制返错。
2. `debug_kernel` 只需传一个参数 `mode`, 它自动针对你**最近一次 `try_kernel`** 的源码做诊断 (所以必须先 try 过一次才能 debug)。
3. **按症状决定调不调 —— 不是"连续没过就必须调"** (盲目硬调最常见的结果是 `inconclusive`, 白烧一次上板):

   | 症状 (上次 verdict) | 调 debug? | mode | 能拿到什么 / 注意 |
   |---|---|---|---|
   | `timeout_fail` 卡死/超时 | **值得** | `plog` | 定位卡死/死锁 (Buffer 未释放→Alloc/Free 配对; 队列死锁→EnQue/DeQue 配对) |
   | `runtime_fail` / 崩溃 / aic error | **值得** | `memcheck`(首选) / `coredump` | memcheck 报非法读写/非对齐到 `kernel.cpp:行:列`; device 端 aicore exception 时 host 不 segfault, coredump 抓不到, 只有 memcheck 能定位; coredump 给 host backtrace |
   | `accuracy_fail` 且疑似**内存类**(多核写重叠 / 越界写把结果踩脏 / 非对齐) | **值得打一发当筛子** | `memcheck` | 命中就直接给踩脏的那一行 |
   | `accuracy_fail` 像**算法 / offset / tiling 算错**(数值系统性偏差, 不是个别元素被踩) | **基本别调 debug** | 改用 `run`+插桩, 或重推地址 | debug 对"地址合法但算偏了"无能为力, 多半回 `inconclusive` |

4. **精度失败要特别清醒, 别误用 debug**:
   - `memcheck` 回 `clean` / `inconclusive` **不代表内存没问题** —— torch 用内存池管 GM, **GM 越界可能漏检**。绝不能据此下"内存 OK"的结论。
   - 真要看中间数值用 `run` 模式, 但**必须先在 kernel 里插 `AscendC::PRINTF` / `DumpTensor` 打中间值** (这会占一次 `try_kernel`), 再调 `run` 看 stdout 自己比对哪一步算歪。对**没插桩**的原代码调 `run` 几乎拿不到新信息, 别浪费。
   - 最常见的精度根因是 offset / tiling 推导错 —— 这种**重读自己的地址/分块推导**通常比调 debug 更快定位。

5. `debug_kernel` 返回 `verdict (hang/crash/memory_error/clean/inconclusive) / summary / findings`, findings 每条带 `type / hint / evidence` (evidence 里就是 `#0 文件:行` 定位帧)。**verdict 是 crash / memory_error 且 findings 给了明确位置时**, 直接据它改 kernel; 回 `inconclusive` 就别在 debug 上继续耗, 换思路 (插桩看数值 / 重推算法)。
6. **debug 不是产出口**: 它只给诊断信息。改完仍要再 `try_kernel` 验证, 最终 `submit_kernel_4string` 收口。
7. debug 要重新上板、略慢: 拿到 findings 就去改、别对同一版重复刷同一个 mode; 症状对得上时它比盲猜快, 症状不对 (算法类精度错) 时继续推导/插桩比空调 debug 划算。
