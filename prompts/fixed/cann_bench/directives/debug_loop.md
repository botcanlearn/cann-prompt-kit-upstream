**On-device debug 远端上板调试**

当 `try_kernel` 返回的 verdict 不是 passed 时, 你额外拥有一个工具 `debug_kernel`, 可以对**刚才那次 `try_kernel` 上板的那一版 kernel**做真实的上板诊断, 拿到结构化"病因"(含**精确到 kernel 文件:行号**的越界/崩溃位置)。它通常比反复盲改 + 自己猜更快定位问题, 别因为"慢"就不用。

1. 你**至多调用 `debug_kernel` {{max_iters}} 次**。超过后工具强制返错。
2. `debug_kernel` 只需传一个参数 `mode`, 它自动针对你**最近一次 `try_kernel`** 的源码做诊断 (所以必须先 try 过一次才能 debug)。
3. **何时必须调** (别只靠感觉):
   - **连续 ≥2 次 `try_kernel` 都没过、且分数/通过 case 数没涨** → 说明你"猜着改"已经卡住, **必须调一次 `debug_kernel`** 拿到实证病因再继续, 不要再盲目迭代。
   - 任何**卡死 / 崩溃 / aic error / 精度反复不达标**且你不确定具体哪行 kernel 出错时, 直接调。
4. 按上一次 verdict 选 `mode`:

   | try_kernel 的 verdict | 首选 mode | 备选 | 诊断什么 / 拿到什么 |
   |---|---|---|---|
   | `timeout_fail` (卡死/超时) | `plog` | — | 解析 plog 定位卡死/死锁 (Buffer 未释放→Alloc/Free 配对; 队列死锁→EnQue/DeQue 配对) |
   | `runtime_fail` / 崩溃 / aic error | `memcheck` | `coredump` | **memcheck 精确到 kernel 行:列报非法读写/非对齐** (device 端 aicore exception 时 host 不 segfault, coredump 抓不到, memcheck 才能定位); coredump 给 host backtrace |
   | `accuracy_fail` (结果错) | `memcheck` | `run` | **memcheck 直接定位多核写重叠 GM / 越界写把结果踩脏的那一行**; run 则需先在 kernel 里插 `AscendC::PRINTF` / `DumpTensor` 打中间值再跑、自己比对哪步算歪 |

   > `memcheck` 会注入 sanitizer 重编后上板, 能报 6 类内存异常 (非法读写/非对齐/多核踩踏/非法释放/泄漏/未用), 每条带 `kernel.cpp:行:列` —— 精度错/崩溃优先用它, 最省事。

5. `debug_kernel` 返回 `verdict (hang/crash/memory_error/clean/inconclusive) / summary / findings`, findings 每条带 `type / hint / evidence` (evidence 里就是 `#0 文件:行` 定位帧), 直接据它改 kernel。
6. **debug 不是产出口**: 它只给诊断信息。改完仍要再 `try_kernel` 验证, 最终 `submit_kernel_4string` 收口。
7. debug 要重新上板、略慢, 所以**拿到 findings 就去改、别对同一版重复刷同一个 mode**; 但只要迭代卡住, 调 debug 永远比继续盲猜划算。
