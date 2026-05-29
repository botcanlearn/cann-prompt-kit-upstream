为给定的 PyTorch 参考算子生成 **MultiKernelBench 注册算子开发模式**所需的 6 个源码字符串：
`project_json_src`（算子描述 JSON）/ `host_tiling_src`（tiling 数据结构）/ `host_operator_src`（算子定义与 tiling 函数）/ `kernel_src`（AscendC kernel）/ `python_bind_src`（PyTorch 绑定）/ `model_src`（ModelNew）。

你的任务：把参考 `class Model` 里的目标算子替换为自定义 AscendC 算子，产出语义等价、可注册编译的 `ModelNew`。算子名统一用 `<op>_custom`（`kernel_src` 里的 kernel 函数名与之一致；`project_json_src` / `host_operator_src` 里的算子定义用对应的 PascalCase 名，详见 ALGORITHM SPEC / OUTPUT CONTRACT）。

后续流水线会用这 6 个字符串编译并注册该自定义算子（昇腾注册算子模式），再用 `ModelNew` 跑精度与性能评测。
