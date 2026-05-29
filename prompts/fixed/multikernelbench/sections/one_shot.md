[ONE-SHOT EXAMPLE — clean submission for `{{example_op_custom}}`]

Use this as a structural template. The `add` operator has no learnable weights,
so its `__init__` is empty — for operators with weights, your `__init__` must
copy the reference `Model.__init__` verbatim (see RULES section A). `forward`
is always a single `return custom_ops_lib.<op>_custom(...)` line.

```python
{{example_new_arch_src}}
```
