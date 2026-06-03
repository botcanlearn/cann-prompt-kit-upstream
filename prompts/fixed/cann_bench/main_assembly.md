# 任务

## TASK (任务概述)

{{TASK_OUTPUTS}}

### 高性能算子要求

你要产出一套**充分释放昇腾 NPU 算力**的高性能 kernel。评分构成：编译成功得 20 分，精度全部正确得 30 分，性能满分 50 分——**性能逼近甚至尽可能超越 baseline 以获得更高评分**。**把"选方案"和"做实现"分成两步，各有纪律：**

**① 方案设计（先决策，并写下理由）**——按每个计算核的**计算特征**选计算单元，**优先把算力压到 Cube 上发挥其高吞吐**：
- **大规模矩阵乘 / 卷积（大 M·N·K）**：优先 **Cube**；能与 Vector 协同（双核软件流水）就协同。
- **GEMV / 小规模归约 / 纯逐元素**（decode·增量、稀疏逐行打分、elementwise 等）：用 **Vector** 即可——这些规模下 Cube 的搬运 / 启动开销反而不划算。
- **按计算特征判断，不按算子名一刀切**：有些常被视作 CV 融合的算子，在特定规模 / 形态下纯 Vector 反而更优；也有看似简单的算子其实该上 Cube。把"哪个核用什么单元、为什么"写进 progress / 思考。

**② 实现（锁定方案，做到位）**——严格按 ① 的决策实现：
- **本任务的算子一定可实现**：这里没有传统软件那种"太难就 fallback"的余地——决定用 Cube 就把 Cube 实现交出来，决定用 Vector 就把它写到高效。
- 性能不达标 / 超时，几乎都是**架构问题**：按下面诊断口径**重写计算路径**，而不是降级计算单元、也不是只调 tiling 参数。

**性能诊断口径（慢 / 超时时自查）**：① 计算单元是否与方案一致；② 热循环里是否撒了 `PipeBarrier<PIPE_ALL>`（全流水线串行、零重叠）；③ 热路径上是否有标量 `GetValue` / `SetValue`（vector↔scalar 反复同步）；④ 是否在逐元素地做小块 `DataCopy`（DMA 延迟堆积、未批量化）。命中任一就**重写计算路径**，不要只调 tiling 参数。

**别提前收尾**：精度全部通过后继续打磨性能（Cube / Vector 协同、Tiling、双缓冲、搬运流水），多轮迭代次数耗尽才允许收尾。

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
