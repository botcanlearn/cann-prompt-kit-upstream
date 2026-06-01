输出只需 **2 段** 三引号字符串 (另外 2 段 launch_h_src / cmake_src 由评测端从你的 kernel + 算子名**自动生成**, 你不要写):

    kernel_src = '''...'''
    plugin_src = '''...'''

第一行第一个非空字符必须是 `k` (来自 `kernel_src='''`)。

禁止:
  - 写 launch_h_src / cmake_src (写了也会被忽略 / 报错 — 它们是自动生成的)
  - 任何开场白 / 总结 / 后记 (不写 "好的", "Here is", "Let me", "现在", "总结" 等)
  - markdown 代码块包裹 (不要 ```python / ```)
  - kernel_src / plugin_src 以外的任何赋值
  - 任何注释行夹在变量之间 (注释只能写在字符串内部)

【核心命名约束】本算子的 C++ 标识符全部派生自 proto.yaml 的 schema 函数名:
    func_name = "{{func_name}}"            (lowercase, 用于函数 / 文件名 / include)
    FUNC_UPPER = "{{FUNC_UPPER}}"   (uppercase, 用于宏)
所有 kernel / plugin 里的 `<op>` 占位**都要替换成 "{{func_name}}"**。
**不要用算子目录名或别名**, 严格用这个 schema 函数名。

⚠️【2-string 模式的硬性约束 — 直接关系到能否编译】
launch_h_src 是评测端**从你的 kernel_src 文本抽取**生成的, 所以你的 kernel 必须严格满足:
  1. launch 入口必须**字面**写成 `extern "C" void launch_{{func_name}}_kernel_<dtype>(...)`,
     覆盖全部支持 dtype: {{dtype_suffix}}。**禁止用预处理器宏 (#define X-macro) 批量生成这些函数** —
     文本抽取看不穿宏展开, 会漏掉, 导致 plugin 链接不到。
  2. tiling 函数必须**字面**写成 `std::tuple<int64_t,int64_t,int64_t> calc_{{func_name}}_tiling_params(int64_t totalLength)`。
  3. plugin 里调用的 launch 函数 / `calc_{{func_name}}_tiling_params` 必须和 kernel 里字面定义的**完全同名**。
  4. plugin 直接调函数 `launch_{{func_name}}_kernel_<dtype>(...)` 即可 (无需依赖便利宏; 评测端也会生成同名 `{{FUNC_UPPER}}_KERNEL_LAUNCH_<DTYPE>` 宏, 用不用都行)。

每段内容约束:
  - kernel_src:
      * #include "kernel_operator.h" 和 "platform/platform_ascendc.h"
      * template<typename T> __global__ __aicore__ void {{func_name}}_kernel(...)
      * 真实计算 (AscendC 向量指令), 含尾块处理
      * std::tuple<int64_t,int64_t,int64_t> calc_{{func_name}}_tiling_params(int64_t totalLength)  (字面写)
      * extern "C" 包裹的 launch_{{func_name}}_kernel_<dtype>, 逐个字面写, 覆盖: {{dtype_suffix}}
  - plugin_src:
      * 包含 ATen / torch / torch_npu 头, 以及 "../op_kernel/{{func_name}}_launch.h"
        (这个头是自动生成的, 你照常 include 即可)
      * **必须**写 `TORCH_LIBRARY_FRAGMENT(cann_bench, m) { m.def("{{schema_str}}"); }` 块,
        schema 字符串用原文。少了这段: dispatch 不知返回类型, Python 端拿到 None → 全部 case 失败。
      * TORCH_LIBRARY_IMPL(cann_bench, Meta, m) { m.impl("{{func_name}}", {{func_name}}_meta); }
        → 输出形状推断 (at::empty / at::empty_like)
      * TORCH_LIBRARY_IMPL(cann_bench, PrivateUse1, m) { m.impl("{{func_name}}", {{func_name}}_npu); }
        → NPU 实现
      * NPU 实现内按 scalar_type 调对应 launch_{{func_name}}_kernel_<dtype>

{{SUBMIT_DIRECTIVE}}
