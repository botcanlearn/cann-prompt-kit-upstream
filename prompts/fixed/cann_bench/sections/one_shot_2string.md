样例算子 `{{example_name}}` 代码演示你要交付的 **2 段** 代码结构，**看结构、勿抄语义**。注意偏离 {{example_name}} 的特殊点：
- kernel 的 AscendC 计算指令要换成本算子语义，不要照抄 AscendC::Add
- plugin 里 `TORCH_LIBRARY_FRAGMENT(cann_bench, m) { m.def(...) }` 块**必须照抄结构**，把 schema 字符串换成本算子的（见 OUTPUT CONTRACT 里 plugin_src 段，用原文 schema）
- 文件名 / 函数名 / 宏名全部替换成 schema 函数名（见 OUTPUT CONTRACT 命名约束）
- **只交 kernel_src + plugin_src**；下面 {{example_name}} 的 launch_h / cmake 仅供你理解结构，**不要写它们**（评测端会从你的 kernel 自动生成等价的 launch_h，并按算子名生成 cmake）

## kernel_src ({{example_name}} 的 op_kernel/{{example_name}}_kernel.cpp)

注意其中 `extern "C" void launch_{{example_name}}_kernel_<dtype>(...)` 和 `calc_{{example_name}}_tiling_params(...)` 都是**字面逐个写**的 —— 你的 kernel 也必须这样（评测端靠抽取它们生成 launch_h）。

```cpp
{{kernel_src}}
```

## plugin_src ({{example_name}} 的 op_plugin/{{example_name}}_plugin.cpp)

```cpp
{{plugin_src}}
```

---
以下两段**仅供理解, 不要输出**（评测端自动生成）：

## (自动生成) launch_h_src — 就是上面 kernel 里 launch/tiling 的声明头

```cpp
{{launch_h_src}}
```

## (自动生成) cmake_src — 算子名套 register_direct_launch_op 样板

```CMakeLists.txt
{{cmake_src}}
```
