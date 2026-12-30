# [BUG] T.reduce_sum swaps output elements when the destination fragment uses a different register order

## TileLang version and environment

Affected source revision: `197b311a`. Tested on Linux with an NVIDIA GeForce RTX 4070 Ti SUPER (SM89), Python 3.10.19, and PyTorch 2.6.0+cu124. TileLang was built from source.

## Problem description

A single warp reduces a `(2, 2, 64)` fragment along its middle axis. Both source and destination map column `j` to lane `j % 32`. The destination explicitly orders its four per-lane values by `(j // 32) * 2 + i`. The kernel compiles and runs, but writes some sums to the wrong output coordinates.

The same writeback error also occurs when an MMA GEMM determines the accumulator layout implicitly. Both reproducers and their GPU results are included below.

## Expected and observed output

For each coordinate, the kernel adds two values, `64*i + j` and `64*i + j + 1`. For example, `out[0, 32]` should be `32 + 33 = 65`, while `out[1, 0]` should be `64 + 65 = 129`.

| Output coordinate | Expected | Observed on `197b311a` | Observed with fix `542d00f4` |
| --- | ---: | ---: | ---: |
| `out[0, 0]` | 1 | 1 | 1 |
| `out[0, 32]` | 65 | **129** | 65 |
| `out[1, 0]` | 129 | **65** | 129 |
| `out[1, 32]` | 193 | 193 | 193 |

On the affected build, the last 32 elements of row 0 and the first 32 elements of row 1 trade places. **64/128 elements differ**, with a maximum absolute error of **64**. On the patched build, **0/128 elements differ**. Both revisions completed kernel compilation and execution using the NVRTC backend.

## The same wrong result with an MMA accumulator layout

A second kernel reproduces the register-order mismatch without any layout annotations. A 16 × 16 FP16 GEMM sets the layout of its FP32 accumulator, `stat`. The kernel then builds a `(16, 2, 16)` fragment and reduces its middle axis back into that same accumulator. Both GEMM operands are zero, so the expected output is exactly `out[i, j] = 2 * (16 * i + j) + 1`. [Complete MMA kernel](https://github.com/osisos/TIRx-DSL-Demo/blob/8cbd36183719bd21c7d5f7baa264fdf8628856ae/tilelang-demo/bug-1205.py#L36-L50)

| MMA run on SM89 (NVRTC) | Mismatched elements | Observed `out[8, 0]` | Expected |
| --- | ---: | ---: | ---: |
| Pre-fix direct-write path | 128 / 256 | 17 | 257 |
| Patched lowering | 0 / 256 | 257 | 257 |

For this MMA comparison, both runs used build `542d00f4`. In the first run, a debugger forced the new register-index equality check to return true, selecting the old direct-write path. The second run used the same kernel with the check enabled normally.

## Explicit-layout reproducer

```python
import tilelang
import tilelang.language as T
import torch
from tvm.target import Target


@T.prim_func
def bug_kernel(out: T.Tensor((2, 64), "float32")):
    with T.Kernel(1, threads=32):
        wide = T.alloc_fragment((2, 2, 64), "float32")
        stat = T.alloc_fragment((2, 64), "float32")

        T.annotate_layout(
            {
                wide: T.Fragment(
                    (2, 2, 64),
                    forward_thread_fn=lambda i, r, j: j % 32,
                ),
                stat: T.Fragment(
                    (2, 64),
                    forward_thread_fn=lambda i, j: j % 32,
                    forward_index_fn=lambda i, j: (j // 32) * 2 + i,
                ),
            }
        )

        for i, r, j in T.Parallel(2, 2, 64):
            wide[i, r, j] = i * 64 + j + r

        T.reduce_sum(wide, stat, dim=1, clear=True)
        T.copy(stat, out)


with Target({"kind": "cuda", "arch": "sm_89"}) as target:
    kernel = tilelang.compile(bug_kernel, out_idx=[0], target=target, execution_backend="nvrtc")

actual = kernel()
expected = 2 * torch.arange(128, device="cuda", dtype=torch.float32).reshape(2, 64) + 1
print(f"mismatches = {(actual != expected).sum().item()}/{expected.numel()}")
for i, j in [(0, 0), (0, 32), (1, 0), (1, 32)]:
    print(f"out[{i}, {j}] = {actual[i, j].item()}, expected {expected[i, j].item()}")
torch.testing.assert_close(actual, expected, rtol=0, atol=0)
```

## MMA reproducer

```python
import tilelang
import tilelang.language as T
import torch
from tvm.target import Target


@T.prim_func
def bug_mma_kernel(out: T.Tensor((16, 16), "float32")):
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

with Target({"kind": "cuda", "arch": "sm_89"}) as target:
    kernel = tilelang.compile(bug_mma_kernel, out_idx=[0], target=target, execution_backend="nvrtc")

actual = kernel()
expected = 2 * torch.arange(256, device="cuda", dtype=torch.float32).reshape(16, 16) + 1
print(f"mismatches = {(actual != expected).sum().item()}/{expected.numel()}")
print(f"out[8, 0] = {actual[8, 0].item()}, expected {expected[8, 0].item()}")
torch.testing.assert_close(actual, expected, rtol=0, atol=0)
```

## Root cause analysis

In the failing explicit-layout trace, the mismatch is visible immediately after pass 23, `LowerTileOp`. Before this pass the IR contains a logical `T.reduce` followed by `T.copy`. The pass expands them into the following two loops:

```python
for i in T.unroll(4):
    stat[i] = T.float32(0.0)
    for rv in T.unroll(2):
        stat[i] = stat[i] + wide[i // 2 * 4 + rv * 2 + i % 2]
for i in T.unroll(4):
    out[i % 2, i // 2 * 32 + tx] = stat[(i // 2 * 32 + tx) // 32 * 2 + i % 2]
```

The layout map in the same IR gives the source slot for `wide[row, rv, col]` as `4 * row + 2 * rv + col // 32`. Comparing this with the reduction's read from `wide[i // 2 * 4 + rv * 2 + i % 2]` identifies the element being summed: `row = i // 2` and `col // 32 = i % 2`. The loop writes that sum to `stat[i]`. However, the declared destination layout assigns that same element to slot `2 * (col // 32) + row`, or `2 * (i % 2) + i // 2`. For loop indices 1 and 2, those slots are reversed.

For lane `tx = 0`, the reduction and copy loops give the following values.

| Local slot | Inputs added by the reduction | Sum and intended output | Where the final store puts it |
| ---: | --- | --- | --- |
| 0 | `wide[0] + wide[2]` | 0 + 1 = **1** for `out[0, 0]` | `out[0, 0]` |
| 1 | `wide[1] + wide[3]` | 32 + 33 = **65** for `out[0, 32]` | `out[1, 0]` |
| 2 | `wide[4] + wide[6]` | 64 + 65 = **129** for `out[1, 0]` | `out[0, 32]` |
| 3 | `wide[5] + wide[7]` | 96 + 97 = **193** for `out[1, 32]` | `out[1, 32]` |

The sums are already correct when the reduction loop finishes. The mismatch occurs when it places 65 in slot 1 and 129 in slot 2: the destination layout assigns those slots to the opposite coordinates. The final store follows that destination layout. The same slot swap occurs in all 32 lanes, which accounts for exactly 64 incorrect output elements.
