TASK: 为算子 `{{func_name}}` 生成 cann-bench direct-launch 模式所需的 4 个源码字符串。

算子 schema (来自 proto.yaml, 唯一权威): {{schema_str}}
支持的 dtype: {{supported_dtypes}}
后续 driver 会把你的 4 个字符串拆成下列文件 (文件名必须用 schema 函数名 `{{func_name}}`):
    csrc/ops/{{func_name}}/op_kernel/{{func_name}}_kernel.cpp
    csrc/ops/{{func_name}}/op_kernel/{{func_name}}_launch.h
    csrc/ops/{{func_name}}/op_plugin/{{func_name}}_plugin.cpp
    csrc/ops/{{func_name}}/CMakeLists.txt

cmake 里所有大写宏前缀用 `{{FUNC_UPPER}}`。

---

{{OUTPUT_CONTRACT}}

---

{{ANTI_HACK_RULES}}

---

{{ALGORITHM_SPEC}}

---

{{ONE_SHOT}}

---

{{COUNTER_EXAMPLES}}

---

{{ASCENDC_PITFALLS}}

{{OPTIONAL_BLOCKS}}---

{{OUTPUT_DIRECTIVE}}
