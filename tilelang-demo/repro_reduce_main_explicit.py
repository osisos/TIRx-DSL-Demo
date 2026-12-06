"""Reproduce a register-order mismatch on TileLang main (197b311a)."""

import os
from contextlib import nullcontext

import torch
import tilelang
import tilelang.language as T
from tvm.target import Target


@T.prim_func
def repro(out: T.Tensor((2, 64), "float32")):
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


if __name__ == "__main__":
    trace_printer = nullcontext()
    if os.environ.get("TL_LOWER_TRACE", "").lower() in {"1", "true", "yes", "on", "both", "html", "terminal"}:
        from trace_fragment_layouts import expand_fragment_layouts

        trace_printer = expand_fragment_layouts()
    with trace_printer, Target({"kind": "cuda", "arch": "sm_89"}) as target:
        kernel = tilelang.compile(
            repro, out_idx=[0], target=target, execution_backend="nvrtc"
        )
    actual = kernel()
    expected = (
        2 * torch.arange(128, device="cuda", dtype=torch.float32).reshape(2, 64) + 1
    )
    print(f"mismatches = {(actual != expected).sum().item()}/{expected.numel()}")
    print(f"out[0,32] = {actual[0, 32].item()}, expected {expected[0, 32].item()}")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
