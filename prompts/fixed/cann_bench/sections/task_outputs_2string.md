为算子 `{{func_name}}` 生成 cann-bench direct-launch 模式所需的 2 个源码字符串: **kernel_src + plugin_src**。

算子 schema (来自 proto.yaml, 唯一权威): {{schema_str}}
支持的 dtype: {{supported_dtypes}}
你**只产出这 2 段** (kernel_src + plugin_src); `launch_h` 与 `CMakeLists.txt` 由评测端按算子名**自动生成**, 你**无需也不要**编写它们。你的 2 段最终落到 (文件名必须用 schema 函数名 `{{func_name}}`):
    csrc/ops/{{func_name}}/op_kernel/{{func_name}}_kernel.cpp
    csrc/ops/{{func_name}}/op_plugin/{{func_name}}_plugin.cpp
