"""Wrong result when a middle-axis reduction writes a fragment with a fixed layout."""

import tilelang
import tilelang.language as T
import torch
from tvm.target import Target


@T.prim_func
def repro(out: T.Tensor((2, 64), "float32")):
    with T.Kernel(1, threads=32):
        wide = T.alloc_fragment((2, 2, 64), "float32")
        stat = T.alloc_fragment((2, 64), "float32")
        T.annotate_layout(
            {
                stat: T.Fragment(
                    (2, 64),
                    forward_thread_fn=lambda i, j: j % 32,
                    forward_index_fn=lambda i, j: (j // 32) * 2 + i,
                )
            }
        )
        for i, r, j in T.Parallel(2, 2, 64):
            wide[i, r, j] = i * 64 + j + r
        T.reduce_sum(wide, stat, dim=1)
        T.copy(stat, out)


if __name__ == "__main__":
    with Target({"kind": "cuda", "arch": "sm_89"}) as target:
        kernel = tilelang.compile(repro, out_idx=[0], target=target)
    actual = kernel()
    expected = (
        2 * torch.arange(128, device="cuda", dtype=torch.float32).reshape(2, 64) + 1
    )
    print(f"out[0,32] = {actual[0, 32].item()}, expected {expected[0, 32].item()}")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

"""


"""
