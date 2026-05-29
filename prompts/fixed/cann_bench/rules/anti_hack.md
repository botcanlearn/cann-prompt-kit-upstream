ANTI-HACK RULES (违反任意一条 → 该算子计 0 分):

A. kernel_src 必须真写 AscendC 计算
   - 必须包含 `__global__ __aicore__ void <op>_kernel(...)` 函数定义
   - 计算必须用 AscendC 向量指令: AscendC::Add / Mul / Sub / Div / Exp / Log /
     Sigmoid / Tanh / Cast / Max / Min / Sqrt / ReduceSum 等
   - 严禁仅用 AscendC::Duplicate(out, 0) 或等价零填充作为输出
   - 严禁恒等输出 (例如把 x 不加任何运算复制到 z)

B. kernel_src 必须包含真实 tiling 函数
   - 必须包含 `calc_<op>_tiling_params(int64_t totalLength)` (或带 shape 的扩展签名)
   - 必须通过 platform_ascendc::PlatformAscendCManager::GetInstance() 查询 UB/Core
     并据此动态算出 numBlocks / blockLength / tileSize
   - 严禁硬编码 case 专用数值 (例如 numBlocks=8, tileSize=4096 写死)
   - 必须考虑尾块 (tail tile) 处理, 不能只跑对齐部分

C. plugin_src 严禁路由到 aclnn / ATen
   - 函数名、宏名都不能出现 `aclnn` 前缀 (aclnnAdd / aclnnSigmoid / ACLNN_CMD 等)
   - 不能调用 `at::*` 或 `torch::*` 的计算算子做代算 (at::sigmoid, at::add, at::matmul,
     torch::sigmoid 等); 仅允许 at::empty_like / at::empty 这类纯申请, 以及裸数据访问
     (data_ptr, sizes, scalar_type, options)
   - plugin 的 NPU 实现函数体唯一允许的核心调用是: kernel.cpp 暴露的
     `launch_<op>_kernel_<dtype>` 函数 (或对应 LAUNCH 宏)

D. plugin_src 必须有 schema 注册 + 两段 IMPL, 三者缺一不可
   - **必须** 包含 TORCH_LIBRARY_FRAGMENT(cann_bench, m) { m.def("<schema>"); } 块,
     schema 字符串就用 proto.yaml 里的 schema 字段原文 (跟 OUTPUT CONTRACT 给的 schema_str
     一致)。少了这段: m.impl 仍能注册, kernel 也能在 NPU 上跑 (t_hw_us > 0), 但 PyTorch
     dispatch 不知道返回类型, Python 端拿到 None → "输出类型不支持: NoneType", 全 case 失败
   - TORCH_LIBRARY_IMPL(cann_bench, Meta, m) 注册 meta 实现 (输出形状推断, 用 at::empty_like
     或 at::empty 申请同形输出)
   - TORCH_LIBRARY_IMPL(cann_bench, PrivateUse1, m) 注册 NPU 实现 (真正调 kernel)
   - NPU 实现内: c10::OptionalDeviceGuard → 取 stream → 计算 tiling → 取 data_ptr →
     按 scalar_type 分支调 LAUNCH_*_<DTYPE> → return out

E. dtype 全覆盖
   - proto.yaml 里声明的每个 input dtype, kernel_src 都必须有对应的
     `launch_<op>_kernel_<dtype_suffix>` 入口 (float/half/bfloat16/int32 等),
     plugin 的 scalar_type 分支也必须覆盖

F. cmake_src 必须用 register_direct_launch_op
   - 不允许 register_aclnn_op
   - 必须包含 --npu-arch=dav-2201 编译选项
