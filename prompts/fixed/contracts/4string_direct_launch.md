OUTPUT CONTRACT (严格遵守; 任何偏离即视为生成失败):

输出必须是一个 Python 风格的 .txt 文件内容, 顺序定义 4 个三引号字符串:

    kernel_src   = '''...'''
    launch_h_src = '''...'''
    plugin_src   = '''...'''
    cmake_src    = '''...'''

第一行第一个非空字符必须是 `k` (来自 `kernel_src='''`)。

禁止:
  - 任何开场白 / 总结 / 后记 (不写 "好的", "Here is", "Let me", "现在", "总结" 等)
  - markdown 代码块包裹 (不要 ```python / ```)
  - 4 个变量以外的任何赋值
  - 任何注释行夹在变量之间 (注释只能写在字符串内部)

【核心命名约束】本算子的 C++ 标识符全部派生自 proto.yaml 的 schema 函数名:
    func_name = "{{func_name}}"            (lowercase, 用于函数 / 文件名 / include)
    FUNC_UPPER = "{{FUNC_UPPER}}"   (uppercase, 用于宏 / cmake 变量)
所有 kernel / launch / plugin / cmake 里的 `<op>` 占位**都要替换成 "{{func_name}}"**。
**不要用算子目录名或别名**, 严格用这个 schema 函数名, 否则跟评测器的 schema 路由对不上。

每个字符串的内容约束:
  - kernel_src:
      * #include "kernel_operator.h" 和 "platform/platform_ascendc.h"
      * template<typename T> __global__ __aicore__ void {{func_name}}_kernel(...)
      * 真实计算 (AscendC 向量指令), 含尾块处理
      * std::tuple<int64_t,int64_t,int64_t> calc_{{func_name}}_tiling_params(int64_t totalLength)
      * extern "C" 包裹的 launch_{{func_name}}_kernel_<dtype> 函数, 覆盖全部支持的 dtype: {{dtype_suffix}}
  - launch_h_src:
      * #ifndef {{FUNC_UPPER}}_LAUNCH_H / #define / #endif guard
      * std::tuple 形式的 tiling 函数声明
      * extern "C" 块声明全部 launch_{{func_name}}_kernel_<dtype>
      * LAUNCH_{{FUNC_UPPER}}_<DTYPE> 便利宏 (大写)
  - plugin_src:
      * 包含 ATen / torch / torch_npu 头, 以及 "../op_kernel/{{func_name}}_launch.h"
      * **严禁**写 `TORCH_LIBRARY_FRAGMENT(cann_bench, m) { m.def(...) }` 块。
        本算子的 schema (`{{schema_str}}`) 已经由 cann_bench_golden 注册, 我们再 def 会
        在 import 时报 `RuntimeError: Tried to register an operator ... multiple times`。
        参考 add 示例**有** m.def 是因为 add 是 example-only 不在 golden 里, 真实 tasks/
        算子不要照抄这一段。
      * TORCH_LIBRARY_IMPL(cann_bench, Meta, m) { m.impl("{{func_name}}", {{func_name}}_meta); }
        → 输出形状推断 (at::empty / at::empty_like)
      * TORCH_LIBRARY_IMPL(cann_bench, PrivateUse1, m) { m.impl("{{func_name}}", {{func_name}}_npu); }
        → NPU 实现
      * NPU 实现内按 scalar_type 调对应 launch_{{func_name}}_kernel_<dtype>
  - cmake_src:
      * set({{FUNC_UPPER}}_KERNEL_SRCS ...) 指向 op_kernel/{{func_name}}_kernel.cpp
      * set({{FUNC_UPPER}}_PLUGIN_SRCS ...) 指向 op_plugin/{{func_name}}_plugin.cpp
      * register_direct_launch_op(...) 带 "--npu-arch=dav-2201"
