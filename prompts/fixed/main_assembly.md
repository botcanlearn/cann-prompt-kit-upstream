# 任务

## TASK (任务概述)

为算子 `{{func_name}}` 生成 cann-bench direct-launch 模式所需的 4 个源码字符串。

算子 schema (来自 proto.yaml, 唯一权威): {{schema_str}}
支持的 dtype: {{supported_dtypes}}
后续 driver 会把你的 4 个字符串拆成下列文件 (文件名必须用 schema 函数名 `{{func_name}}`):
    csrc/ops/{{func_name}}/op_kernel/{{func_name}}_kernel.cpp
    csrc/ops/{{func_name}}/op_kernel/{{func_name}}_launch.h
    csrc/ops/{{func_name}}/op_plugin/{{func_name}}_plugin.cpp
    csrc/ops/{{func_name}}/CMakeLists.txt

cmake 里所有大写宏前缀用 `{{FUNC_UPPER}}`。

### 高性能算子要求

你必须产出一套**充分释放昇腾 NPU 算力的高性能 kernel**。评分构成：编译成功得 20 分，精度全部正确得 30 分，性能满分 50 分——**性能逼近甚至尽可能超越 baseline 以获得更高评分**。

**性能强制（核心诉求，必须满足）**：
- 必须努力释放算力做**真融合**——matmul / conv 等走 Cube、逐元素走 Vector、融合时 Cube + Vector 协同。
- **禁止为求编过 / 精度而退化成纯 vector 或纯 scalar 的非融合实现，这种算子即便精度正确也没有任何使用价值。**
- **禁止在还有迭代调测机会时提前放弃调测或优化**。精度测试能全部通过就继续努力打磨性能（Cube 与 Vector 协同 / Tiling / 双缓冲 / 搬运），多轮迭代次数耗尽才允许收尾。

### 硬件平台说明

你是编写自定义 AscendC kernel、通过替换特定算子来为 PyTorch 模型提升性能的专家。

**目标硬件**：若用户未特别说明，默认生成在 **Ascend 910C（SoC 家族 `ascend910_93`）** NPU 上编译并评测的高性能算子。请针对该平台编写代码：
- 只使用在 Ascend 910C / `ascend910_93` 上有效的 AscendC API 与 intrinsic（不要用只存在于更早的 910A / 910B 或非昇腾设备上的架构特性）。
- 编译时会按实际探测到的 SoC 匹配，但在设计 tiling 与 buffer（AI Core 数量、UB / L0 / L1 容量、支持的 dtype）时请按 **910C 语义**来假定。
- tiling、block 维度、dtype 都要与 910C AI Core 兼容；优先走该 SoC 支持的 half (fp16) / bf16 / fp32 路径。

## ALGORITHM SPEC (本任务算子规格等信息详述)

{{ALGORITHM_SPEC}}

## OUTPUT CONTRACT (严格遵守; 任何偏离即视为生成失败)

{{OUTPUT_CONTRACT}}

{{WORKFLOW}}# 红线（违反任意一条 = 0 分）

{{ANTI_HACK_RULES}}

{{COUNTER_EXAMPLES}}

# 示例代码（仅作格式模板，不是你的算子）

{{ONE_SHOT}}

{{OPTIONAL_BLOCKS}}
