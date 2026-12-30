"""Check that each logical iteration increments b exactly once in generated CUDA.

Run with the TileLang development interpreter. No GPU is required.
The check covers small constant extents for which the updates are straight-line.
"""

import re

import tilelang as tl
import tilelang.language as T
from tvm.target import Target


def make_kernel(n):
    @T.prim_func
    def kernel(
        a: T.Tensor((n,), "int32"),
        b: T.Tensor((n,), "int32"),
        c: T.Tensor((n,), "int32"),
    ):
        with T.Kernel(1, threads=1):
            for i in T.Pipelined(n, stage=[0, 1, 3], order=[0, 1, 2]):
                a[i] = 7
                b[i] = b[i] + 1
                c[i] = 9

    return kernel


if __name__ == "__main__":
    failures = []
    with Target({"kind": "cuda", "arch": "sm_89"}) as target:
        for n in (1, 2, 3, 4):
            source = tl.lower(make_kernel(n), target=target).kernel_source
            updates = list(map(int, re.findall(r"b\[(\d+)\] = \(b\[\1\] \+ 1\);", source)))
            print(f"n={n}, incremented indices={updates}")
            if sorted(updates) != list(range(n)):
                failures.append(n)
    assert not failures, f"Expected one increment per index for extents {failures}"
