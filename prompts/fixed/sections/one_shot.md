ONE-SHOT REFERENCE (cann-bench 仓内 `examples/direct_launch_example/csrc/ops/add/` 原文,
**仅作结构参考**, 真正生成时请注意三点偏离 add 的特殊点:
  - kernel 的 AscendC 计算指令要换成本算子语义, 不要照抄 AscendC::Add
  - plugin 里 add 有 `TORCH_LIBRARY_FRAGMENT(...) m.def(...)` 块, 但 add 是 example-only 不在
    cann_bench_golden 里所以才能 def; 本任务算子在 golden 里, **不要**包含 m.def 段
  - 文件名 / 函数名 / 宏名全部替换成 schema 函数名 (见 OUTPUT CONTRACT 命名约束):

# kernel_src (add 的 op_kernel/add_kernel.cpp):
{{kernel_src}}

# launch_h_src (add 的 op_kernel/add_launch.h):
{{launch_h_src}}

# plugin_src (add 的 op_plugin/add_plugin.cpp):
{{plugin_src}}

# cmake_src (add 的 CMakeLists.txt):
{{cmake_src}}
