样例算子 `{{example_name}}` 代码演示 4 个代码交付件的结构，**看结构、勿抄语义**。真正生成时请注意两点偏离 {{example_name}} 的特殊点：
- kernel 的 AscendC 计算指令要换成本算子语义，不要照抄 AscendC::Add
- plugin 里 `TORCH_LIBRARY_FRAGMENT(cann_bench, m) { m.def(...) }` 块**必须照抄结构**，把 schema 字符串换成本算子的（见 OUTPUT CONTRACT 里 plugin_src 段，用原文 schema）
- 文件名 / 函数名 / 宏名全部替换成 schema 函数名（见 OUTPUT CONTRACT 命名约束）

## kernel_src ({{example_name}} 的 op_kernel/{{example_name}}_kernel.cpp)

```cpp
{{kernel_src}}
```

## launch_h_src ({{example_name}} 的 op_kernel/{{example_name}}_launch.h)

```cpp
{{launch_h_src}}
```

## plugin_src ({{example_name}} 的 op_plugin/{{example_name}}_plugin.cpp)

```cpp
{{plugin_src}}
```

## cmake_src ({{example_name}} 的 CMakeLists.txt)

```CMakeLists.txt
{{cmake_src}}
```
