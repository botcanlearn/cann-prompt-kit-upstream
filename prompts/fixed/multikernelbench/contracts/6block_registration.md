本评测集为 **MultiKernelBench 注册算子开发模式**，交付件是 **6 个 Python 字符串变量**（区别于 cann-bench 的 4 字符串直调模式）。

[OUTPUT REQUIREMENTS]
Output exactly 6 Python string variables with these EXACT names:
    project_json_src, host_tiling_src, host_operator_src,
    kernel_src, python_bind_src, model_src

Output ONLY the code (in a single python code block). No prose, no testing code.
The reference `class Model` is shown only so you understand the operator semantics —
copying any PyTorch operation from `Model.forward` into your `ModelNew.forward`
will be detected by the AST/runtime checks and scored 0.

{{SUBMIT_DIRECTIVE}}
