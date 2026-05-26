ALGORITHM SPEC (本任务的算子规格, 取自 cann-bench/tasks/{{level}}/{{op_name}}/):

# proto.yaml (schema + 支持的 dtype + 形状约束):
{{proto_yaml}}

# golden.py (语义参考, 只读, 你的实现必须在数值上等价于此):
{{golden_py}}

# cases.yaml (节选前 3 个 case, 用于理解典型 shape / dtype / value_range, 不要把这些 shape 硬编码到 kernel):
{{cases_excerpt}}

# desc.md (公式 / 边界 / 数值要求):
{{desc_md}}
