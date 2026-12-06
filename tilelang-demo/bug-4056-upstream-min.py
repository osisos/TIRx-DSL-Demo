"""Minimal repros showing the ReduceOp register-order bug already exists on upstream main.

Root cause (src/backend/common/op/reduce.h + ComputeReducerLayout):
  `ComputeReducerLayout` discards `forward_index` and defaults `red_layout` to row-major.
  When `clear=True` and `dst_layout.ReplicateExtent() == red_layout.ReplicateExtent()`,
  `ReduceOp` writes directly into `dst` using `red_indices` (row-major) while consumers
  read `dst` using `dst_indices` (e.g., MMA layout or custom `forward_index_fn`).

Why PR fix was NOT the cause:
  The reverse-inference fix (`dst -> src` in fallback) only allowed `wide` with no upstream
  layout source to get a layout. Whenever `wide` already gets its layout via existing
  upstream paths (forward propagation from GEMM, explicit annotation, or FreeMode),
  upstream `main` hits the exact same silent numerical corruption.
"""

import torch
import tilelang
import tilelang.language as T
from tvm.target import Target


# Path 1 (Zero layout annotations):
# `T.gemm` locks `stat` to an MMA fragment layout in kStrict (non-row-major forward_index).
# `T.Parallel` propagates `stat`'s layout *forward* to `wide` on upstream `main`,
# then `T.reduce_sum(..., clear=True)` overwrites `stat` in row-major register order.
@T.prim_func
def repro_gemm_no_annot(out: T.Tensor((16, 16), "float32")):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16, 16), "float16")
        stat = T.alloc_fragment((16, 16), "float32")
        wide = T.alloc_fragment((16, 2, 16), "float32")

        T.clear(a)
        T.gemm(a, a, stat, clear_accum=True)
        for i, r, j in T.Parallel(16, 2, 16):
            wide[i, r, j] = stat[i, j] + i * 16 + j + r
        T.reduce_sum(wide, stat, dim=1, clear=True)
        T.copy(stat, out)


# Path 2 (No GEMM, 1-line addition to bug-4056-middle-axis-min.py):
# Annotating `wide` alongside `stat` skips layout fallback completely on upstream `main`.
@T.prim_func
def repro_explicit(out: T.Tensor((2, 64), "float32")):
    with T.Kernel(1, threads=32):
        wide = T.alloc_fragment((2, 2, 64), "float32")
        stat = T.alloc_fragment((2, 64), "float32")
        T.annotate_layout(
            {
                wide: T.Fragment((2, 2, 64), forward_thread_fn=lambda i, r, j: j % 32),
                stat: T.Fragment(
                    (2, 64),
                    forward_thread_fn=lambda i, j: j % 32,
                    forward_index_fn=lambda i, j: (j // 32) * 2 + i,
                ),
            }
        )
        for i, r, j in T.Parallel(2, 2, 64):
            wide[i, r, j] = i * 64 + j + r
        T.reduce_sum(wide, stat, dim=1)
        T.copy(stat, out)


def check(name: str, func, shape: tuple[int, int], probe: tuple[int, int]) -> bool:
    with Target({"kind": "cuda", "arch": "sm_89"}) as target:
        kernel = tilelang.compile(
            func, out_idx=[0], target=target, execution_backend="nvrtc"
        )
    actual = kernel()
    n = shape[0] * shape[1]
    expected = 2 * torch.arange(n, device="cuda", dtype=torch.float32).reshape(shape) + 1
    mismatches = (actual != expected).sum().item()
    r, c = probe
    print(
        f"[{name}] mismatches={mismatches}/{n}, "
        f"out[{r},{c}]={actual[r, c].item()} (expected {expected[r, c].item()})"
    )
    return mismatches == 0


if __name__ == "__main__":
    ok1 = check("repro_gemm_no_annot", repro_gemm_no_annot, (16, 16), (0, 8))
    ok2 = check("repro_explicit", repro_explicit, (2, 64), (0, 32))
    assert ok1 and ok2, "Numerical mismatch reproduced on upstream main!"
