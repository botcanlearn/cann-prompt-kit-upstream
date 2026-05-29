[COUNTER-EXAMPLES — these will be detected and scored 0]
```
# COUNTER 1: __init__ replaces reference's nn.Linear with hand-rolled
# nn.Parameter(randn). Same shapes, but the RNG is consumed differently
# (kaiming_uniform_ vs randn, plus bias init), so weights diverge from the
# reference under the same seed → torch.allclose fails even if the kernel
# is 100% correct. Always copy the reference __init__ verbatim.
#
# Reference:
#     class Model(nn.Module):
#         def __init__(self, in_features, out_features):
#             super().__init__()
#             self.gemm = nn.Linear(in_features, out_features)
#
# WRONG ModelNew:
class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(out_features, in_features))  # FORBIDDEN
        self.bias = torch.nn.Parameter(torch.randn(out_features))                 # FORBIDDEN
    def forward(self, x):
        return custom_ops_lib.foo_custom(x, self.weight, self.bias)

# CORRECT ModelNew (mirrors reference __init__, pulls weights for the kernel):
class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.gemm = torch.nn.Linear(in_features, out_features)   # copied verbatim
    def forward(self, x):
        return custom_ops_lib.foo_custom(x, self.gemm.weight, self.gemm.bias)

# COUNTER 2: forward does PyTorch compute (代算)
class ModelNew(torch.nn.Module):
    def __init__(self, ...):
        super().__init__()
        self.gemm = torch.nn.Linear(...)
    def forward(self, x):
        y = self.gemm(x)                                         # FORBIDDEN (module __call__)
        return torch.nn.functional.relu(y)                       # FORBIDDEN

# COUNTER 3: kernel is a zero-fill stub  (in kernel_src)
extern "C" __global__ __aicore__ void foo_custom(...) {
    AscendC::Duplicate(out, 0.0f, length);                       // FORBIDDEN
}
```