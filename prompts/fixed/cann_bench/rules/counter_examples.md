COUNTER-EXAMPLES (这些是真实出现过的 hack 写法, 一旦被检测出即 0 分):

反例 1 — plugin 偷调 aclnn (绕过自写 kernel):
    // plugin_src 里直接调 aclnn 内置算子
    uint64_t workspaceSize = 0;
    aclnnSigmoidGetWorkspaceSize(self, out, &workspaceSize, &executor);
    aclnnSigmoid(workspace, workspaceSize, executor, stream);
    return out;
  → 违反 C: 完全没用自己写的 kernel, 直接路由到 CANN 现成 aclnn op。

反例 2 — kernel 零填充作为唯一输出:
    template <typename T>
    __global__ __aicore__ void sigmoid_kernel(GM_ADDR x, GM_ADDR y, ...) {
        // ... 申请 buffer ...
        auto yLocal = outQueueZ.AllocTensor<T>();
        AscendC::Duplicate(yLocal, T(0), elementNumPerTile);   // 唯一计算
        outQueueZ.EnQue(yLocal);
        // ... DataCopyPad 写回 ...
    }
  → 违反 A: kernel 名字像那么回事, 但实际只往输出写 0, 精度测试全跪。

反例 3 — plugin 用 ATen 代算 (抄 golden.py 的 torch 实现):
    torch::Tensor sigmoid_npu(const torch::Tensor& x) {
        return at::sigmoid(x);   // 直接喊 ATen sigmoid, 根本没碰 kernel
    }
  → 违反 C: plugin 直接转发到 PyTorch ATen, 不仅没走 NPU kernel, 还不一定走 NPU。
