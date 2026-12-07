from pathlib import Path

import tilelang
import tilelang.language as T
from tilelang.tools import lower_trace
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


if __name__ == "__main__":
    trace_dir = Path(__file__).resolve().parents[1] / "tmp" / "lower_trace" / "cuda"
    lower_trace.enable(mode="html", trace_dir=str(trace_dir))
    with Target({"kind": "cuda", "arch": "sm_89"}) as target:
        artifact = tilelang.lower(
            bug_mma_kernel,
            target=target,
            enable_host_codegen=False,
            enable_device_compile=False,
        )
    output = trace_dir / Path(__file__).stem / "kernel.cu"
    output.write_text(artifact.kernel_source, encoding="utf-8")
    print(output)

"""

-- stat --

stat[i, j] = i * 128 + j * 2 + 1

[0, 0] = 1
[1, 0] = 129
[0, 32] = 65
[1, 32] = 193


-- wide --

                for i in T.unroll(2):
                    for vec in T.vectorized(4):
                        wide[i * 4 + vec] = T.Cast(
                            "float32", i * 64 + vec % 2 * 32 + vec // 2 + tx
                        )

wide[i, r, j] = i * 64 + j + r

wide[i, 0, j] = i * 64 + j + 0
wide[i, 1, j] = i * 64 + j + 1

stat[i, j] = i * 128 + j * 2 + 1

0,
32,
1,
33,
64,
96,
65,
97,

1,
65,
129,
193,




wide[i // 2 * 4 + rv * 2 + i % 2]

[0] = [0] + [2]
[1] = [1] + [3]
[2] = [4] + [6]
[3] = [5] + [7]

wide[x] = x // 4 * 64 + (x % 2 * 32 + tx) + x % 4 // 2


[i, r, j] =

"""
