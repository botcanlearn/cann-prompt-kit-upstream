ASCENDC PITFALLS (aicore 内核常见编译/运行坑, 违反必挂):

1. 禁止在 aicore 函数里 float ↔ unsigned 整型直接 static_cast
   - ❌ `static_cast<float>(uint32_val)` 或 `static_cast<uint32_t>(float_val)`
   - 报错: `error: cast between floating and unsigned integer variable
     is not allowed in aicore function`
   - 正解: 绕一层 int32_t —
     `static_cast<float>(static_cast<int32_t>(uintVal))`

2. tiling 结构体里 uint32_t 字段如果要参与浮点运算
   - 例如归一化除数, 应在 host 侧预先算成 float 放进独立字段, kernel 里直接读
     float, 避免在 aicore 里整浮互转
   - uint32_t 循环计数器不要直接当浮点除数/乘数, 也先转 int32_t 再转 float

3. 从 tiling 传进来的标量, kernel 侧声明类型必须与 tiling 结构体里一致
   - 不一致会触发 `cast between floating and unsigned integer` 类错误

4. aicore kernel 内禁用主机 stdlib (math.h / stdlib.h) 函数
   - ❌ `sqrtf(x)` / `sqrt(x)` / `expf(x)` / `logf(x)` / `fabsf(x)` 等 host 函数
   - 报错: `error: use of undeclared identifier 'sqrtf'`
   - 正解: 用 AscendC API: `AscendC::Sqrt(dst, src, count)` /
     `AscendC::Exp` / `AscendC::Ln` / `AscendC::Abs` 等向量指令

5. AscendC 标量算子的签名要看官方头文件, 不要瞎猜
   - ❌ `ScalarCast<half, float>(x)` 这种臆想签名
   - 报错: `error: no matching function for call to 'ScalarCast'`
   - 正解: 标量类型转换用 `static_cast<TargetT>` 在 kernel scope 是允许的
     (受第 1 条限制); 张量级转换用 `AscendC::Cast(dst, src, roundMode, count)`
