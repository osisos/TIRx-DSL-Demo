"""Two turns, one thread. Use --ir to inspect lowering without launching CUDA."""

import sys

import tilelang as tl
import tilelang.language as T
from tvm.ir.transform import PassContext
from tvm.target import Target


def make_kernel(mode):
    @T.prim_func
    def kernel(X: T.Tensor((2,), "int32"), Y: T.Tensor((2, 2), "int32")):
        with T.Kernel(1, threads=1):
            Q = T.alloc_shared((4,), "int32")
            O = T.alloc_shared((4,), "int32")
            if mode == "before":
                Q[0] = X[0]
            for t in T.serial(2):
                if mode == "each":
                    Q[0] = X[t]
                if mode == "first":
                    if t == 0:
                        Q[0] = X[0]
                Y[t, 0] = Q[0]
                O[0] = X[t] + 100
                Y[t, 1] = O[0]

    return kernel


def main():
    failures = []
    for mode in ("each", "before", "first"):
        for aggressive in (False, True):
            cfg = {"tl.enable_aggressive_shared_memory_merge": aggressive}
            func = make_kernel(mode)
            label = f"{mode} aggressive={aggressive}"
            if "--ir" in sys.argv:
                with Target({"kind": "cuda", "arch": "sm_89"}) as target, PassContext(
                    opt_level=3, config=cfg
                ):
                    mod = tl.lower(func, target=target, target_host="c").device_mod
                print(label, mod.script(), sep="\n")
                continue

            import torch

            kernel = tl.compile(func, target="cuda", target_host="c", pass_configs=cfg)
            x = torch.tensor([7, 9], device="cuda", dtype=torch.int32)
            y = torch.full((2, 2), -1, device="cuda", dtype=torch.int32)
            kernel(x, y)
            expected = [[7, 107], [9 if mode == "each" else 7, 109]]
            actual = y.tolist()
            print(label, actual)
            if actual != expected:
                failures.append(f"{label}: expected {expected}, got {actual}")
    if failures:
        raise AssertionError("\n".join(failures))


if __name__ == "__main__":
    main()
