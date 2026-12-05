"""Reproduce the wrong result for a middle-axis reduction consumed by a GEMM epilogue."""

import torch
import tilelang
import tilelang.language as T
from tvm.target import Target


@T.prim_func
def repro(out: T.Tensor((16, 16), "float32")):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16, 16), "float16")
        acc = T.alloc_fragment((16, 16), "float32")
        wide = T.alloc_fragment((16, 2, 16), "float32")
        stat = T.alloc_fragment((16, 16), "float32")

        T.clear(a)
        T.gemm(a, a, acc, clear_accum=True)
        for i, r, j in T.Parallel(16, 2, 16):
            wide[i, r, j] = i * 16 + j + r
        T.reduce_sum(wide, stat, dim=1)
        for i, j in T.Parallel(16, 16):
            out[i, j] = stat[i, j] + acc[i, j]


if __name__ == "__main__":
    with Target({"kind": "cuda", "arch": "sm_89"}) as target:
        kernel = tilelang.compile(repro, out_idx=[0], target=target)
    actual = kernel()
    expected = (
        2 * torch.arange(256, device="cuda", dtype=torch.float32).reshape(16, 16) + 1
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


"""
    wide[i, r, j] = i * 16 + j + 0
    wide[i, r+1, j] = i * 16 + j + 1

    stat[i, j] = 2 * i * 16 + 2 * j + 1

"""
