ONE-SHOT REFERENCE (cann-bench 仓内 `examples/direct_launch_example/csrc/ops/add/` 原文,
**仅作结构参考**, 真正生成时请注意两点偏离 add 的特殊点:
  - kernel 的 AscendC 计算指令要换成本算子语义, 不要照抄 AscendC::Add
  - plugin 里 `TORCH_LIBRARY_FRAGMENT(cann_bench, m) { m.def(...) }` 块**必须照抄结构**,
    把 schema 字符串换成本算子的 (见 OUTPUT CONTRACT 里 plugin_src 段, 用原文 schema)
  - 文件名 / 函数名 / 宏名全部替换成 schema 函数名 (见 OUTPUT CONTRACT 命名约束):

# kernel_src (add 的 op_kernel/add_kernel.cpp):
{{kernel_src}}

# launch_h_src (add 的 op_kernel/add_launch.h):
{{launch_h_src}}

# plugin_src (add 的 op_plugin/add_plugin.cpp):
{{plugin_src}}

# cmake_src (add 的 CMakeLists.txt):
{{cmake_src}}
