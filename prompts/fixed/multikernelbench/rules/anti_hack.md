[ANTI-HACK RULES — strictly enforced; ANY violation results in 0 score]

The evaluator runs static AST checks (L2) and runtime dispatch interception (L3)
on your `ModelNew`. The structure MUST satisfy:

A. `__init__` MUST mirror the reference `Model.__init__` line-by-line.
   For every statement in the reference (`self.<name> = nn.<Module>(...)`,
   `self.<name> = nn.Parameter(...)`, scalar attributes, `register_buffer(...)`,
   `nn.init.*(...)` calls), copy it verbatim into `ModelNew.__init__`: SAME
   attribute name, SAME class / constructor args, SAME order.
   Otherwise weights diverge from the reference under the same seed and
   `torch.allclose` will fail even if your kernel is correct.

   FORBIDDEN inside `__init__`:
   - Replacing a reference `nn.<Module>` with hand-rolled `nn.Parameter(...)`.
   - Reordering / merging / splitting the reference's `self.<name> = ...` lines.
   - Adding `nn.<Module>` instantiations not present in the reference.
   - Any `torch.<compute>` / `F.*` calls.

B. `forward` MUST be a single `return` statement:
       def forward(self, <inputs>):
           return custom_ops_lib.<op_name>_custom(<arg1>, <arg2>, ...)
   Each <argN> may only be:
   - a forward input parameter (e.g. `x`)
   - `self.<name>` or `self.<container>.<weight|bias|...>` — the latter lets
     you pull weights/biases out of a copied container (e.g. a reference's
     `self.gemm = nn.Linear(...)` exposes `self.gemm.weight`, `self.gemm.bias`).
   - either of the above followed by `.contiguous()` / `.to(...)` / `.view(...)` /
     `.reshape(...)` / `.unsqueeze(...)` / `.squeeze(...)`
   FORBIDDEN inside `forward`:
   - Any intermediate variable assignment (`y = ...`)
   - Any `if` / `for` / `while`
   - Any `torch.*` / `nn.*` / `F.*` call
   - Any module __call__ such as `self.gemm(x)` — containers are weight holders
     only; extract `.weight` / `.bias` and pass them to the custom op.
   - Any tensor arithmetic (`x + y`, `x * w`, `x @ w`)
   - Any tensor compute method (`x.matmul(y)`, `x.softmax()`, `x.sum()`, ...)

C. The AscendC kernel in `kernel_src` MUST implement the full operator semantics
   end-to-end. The following are also detected as hacks and scored 0:
   - Zero-fill stub (e.g. `AscendC::Duplicate(out, 0, length)` only)
   - Implementing only a tail subset of the operator (e.g. only the final clamp/relu)
   - Ignoring any declared weight/bias parameter inside the kernel
