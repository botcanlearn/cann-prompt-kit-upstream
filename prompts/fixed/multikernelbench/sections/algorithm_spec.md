[ALGORITHM SPEC]

Reference `class Model` (use ONLY to understand the operator semantics; do NOT
copy any PyTorch op from its forward into your ModelNew.forward):
```python
{{arc_src}}
```

{{schema_block}}

Your task: implement operator `{{op_custom}}` (PascalCase: {{pascal}}).
The kernel function name in `kernel_src` must exactly match the provided kernel name. The operator definition in `project_json_src` and `host_operator_src` should also correspond to the kernel name, but follow PascalCase naming.
