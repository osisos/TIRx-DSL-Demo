"""Two-turn, single-thread repros for TileLang shared memory reuse (bug-1221).

Cache is unconditionally disabled (both disk and in-memory) so every run enters
TileLang C++ lowering (`tl.MergeSharedMemoryAllocations`) once per selected case.

Examples:
    python tilelang-demo/repros/shared_memory/bug-1221.py                          # uses DEFAULT_MODE / DEFAULT_MERGE below (F5 friendly)
    python tilelang-demo/repros/shared_memory/bug-1221.py -m each --default        # missed reuse: 32 B (Q=16, O=0) instead of 16 B
    python tilelang-demo/repros/shared_memory/bug-1221.py -m before --aggressive   # control case: 32 B (Q=0, O=16), passes
    python tilelang-demo/repros/shared_memory/bug-1221.py -m first --aggressive    # correctness bug: 16 B (Q=0, O=0), clobbers Q[0]
    python tilelang-demo/repros/shared_memory/bug-1221.py -m all -g both           # run full 3x2 matrix
    python tilelang-demo/repros/shared_memory/bug-1221.py -m first --aggressive --ir
"""

import argparse
import enum
import os
import re
import sys
import typing

if sys.version_info < (3, 11):
    typing.Self = getattr(typing, "Self", typing.Any)
    if not hasattr(enum, "StrEnum"):

        class _StrEnum(str, enum.Enum):
            pass

        enum.StrEnum = _StrEnum

# Force-disable TileLang kernel cache (both disk cache and in-memory KernelCache).
os.environ["TILELANG_DISABLE_CACHE"] = "1"

import tilelang as tl
import tilelang.language as T
from tvm.ir.transform import PassContext
from tvm.target import Target

tl.disable_cache()


# ============================================================================
# 1. Three standalone kernels (split from the original `make_kernel(mode)`)
# ============================================================================


@T.prim_func
def kernel_each(X: T.Tensor((2,), "int32"), Y: T.Tensor((2, 2), "int32")):
    """Writes Q[0] on every turn. Q is dead before O[0] is written -> SHOULD reuse 16 B."""
    with T.Kernel(1, threads=1):
        Q = T.alloc_shared((4,), "int32")
        O = T.alloc_shared((4,), "int32")
        for t in T.serial(2):
            Q[0] = X[t]
            Y[t, 0] = Q[0]
            O[0] = X[t] + 100
            Y[t, 1] = O[0]


@T.prim_func
def kernel_before(X: T.Tensor((2,), "int32"), Y: T.Tensor((2, 2), "int32")):
    """Writes Q[0] once before the loop. Q[0] lives across turns -> MUST NOT reuse."""
    with T.Kernel(1, threads=1):
        Q = T.alloc_shared((4,), "int32")
        O = T.alloc_shared((4,), "int32")
        Q[0] = X[0]
        for t in T.serial(2):
            Y[t, 0] = Q[0]
            O[0] = X[t] + 100
            Y[t, 1] = O[0]


@T.prim_func
def kernel_first(X: T.Tensor((2,), "int32"), Y: T.Tensor((2, 2), "int32")):
    """Writes Q[0] only at t == 0. Same semantics as `before` -> MUST NOT reuse."""
    with T.Kernel(1, threads=1):
        Q = T.alloc_shared((4,), "int32")
        O = T.alloc_shared((4,), "int32")
        for t in T.serial(2):
            if t == 0:
                Q[0] = X[0]
            Y[t, 0] = Q[0]
            O[0] = X[t] + 100
            Y[t, 1] = O[0]


KERNELS = {
    "each": (kernel_each, [[7, 107], [9, 109]]),
    "before": (kernel_before, [[7, 107], [7, 109]]),
    "first": (kernel_first, [[7, 107], [7, 109]]),
}

# ============================================================================
# 2. Manual default selection for F5 / GDB direct launch (no CLI args needed)
# ============================================================================
DEFAULT_MODE = "first"  # "each" | "before" | "first" | "all"
DEFAULT_MERGE = "aggressive"  # "default" | "aggressive" | "both"


def extract_smem_plan(dev_mod) -> tuple[int, dict[str, int], str]:
    ir_text = dev_mod.script()
    dev_func = next(iter(dev_mod.functions.values()))
    smem_bytes = int(dev_func.attrs.get("dyn_shared_memory_buf", 0))
    offsets = {
        m.group(1): int(m.group(2))
        for m in re.finditer(
            r"\b([QO])\s*:.*handle_add_byte_offset\(buf_dyn_shmem\.data,\s*(\d+)\)",
            ir_text,
        )
    }
    return smem_bytes, offsets, ir_text


def compile_and_run_one(
    mode: str,
    aggressive: bool,
    *,
    ir_only: bool = False,
    show_cu: bool = False,
) -> str | None:
    assert not tl.is_cache_enabled(), "TileLang cache must stay disabled!"
    func, expected = KERNELS[mode]
    cfg = {tl.PassConfigKey.TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE: aggressive}
    label = f"mode={mode:<6} aggressive={str(aggressive):<5}"

    if ir_only:
        with Target({"kind": "cuda", "arch": "sm_89"}) as target, PassContext(
            opt_level=3, config=cfg
        ):
            artifact = tl.lower(func, target=target, target_host="c")
        smem_bytes, offsets, ir_text = extract_smem_plan(artifact.device_mod)
        print(f"[{label}] dyn_smem={smem_bytes} B, offsets={offsets}")
        print(ir_text)
        if show_cu:
            print(artifact.kernel_source)
        return None

    import torch

    # Single uncached compile call -> hits C++ lowering pass exactly once.
    kernel = tl.compile(func, target="cuda", target_host="c", pass_configs=cfg)
    smem_bytes, offsets, _ = extract_smem_plan(kernel.artifact.device_mod)
    if show_cu:
        print(kernel.get_kernel_source())

    x = torch.tensor([7, 9], device="cuda", dtype=torch.int32)
    y = torch.full((2, 2), -1, device="cuda", dtype=torch.int32)
    kernel(x, y)
    actual = y.tolist()
    status = "OK" if actual == expected else "FAIL"
    print(
        f"[{label}] dyn_smem={smem_bytes:2d} B, offsets={offsets}, "
        f"actual={actual}, expected={expected} -> {status}"
    )
    if actual != expected:
        return f"{label}: expected {expected}, got {actual} (offsets={offsets})"
    return None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-m",
        "--mode",
        choices=("each", "before", "first", "all"),
        default=DEFAULT_MODE,
        help=f"Which kernel to compile (default: {DEFAULT_MODE})",
    )
    merge_group = parser.add_mutually_exclusive_group()
    merge_group.add_argument(
        "-g",
        "--merge",
        choices=("default", "aggressive", "both"),
        default=DEFAULT_MERGE,
        help=f"Shared memory merge policy (default: {DEFAULT_MERGE})",
    )
    merge_group.add_argument(
        "--default",
        dest="merge",
        action="store_const",
        const="default",
        help="Shortcut for --merge default (aggressive=False)",
    )
    merge_group.add_argument(
        "--aggressive",
        dest="merge",
        action="store_const",
        const="aggressive",
        help="Shortcut for --merge aggressive (aggressive=True)",
    )
    parser.add_argument(
        "--ir",
        action="store_true",
        help="Lower only (no NVCC / CUDA execution) and print device TIRx",
    )
    parser.add_argument(
        "--cu",
        action="store_true",
        help="Print generated CUDA device source",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    modes = ("each", "before", "first") if args.mode == "all" else (args.mode,)
    merges = (False, True) if args.merge == "both" else (args.merge == "aggressive",)

    failures = []
    for mode in modes:
        for aggressive in merges:
            err = compile_and_run_one(
                mode,
                aggressive,
                ir_only=args.ir,
                show_cu=args.cu,
            )
            if err is not None:
                failures.append(err)

    if failures:
        raise AssertionError("\n".join(failures))


if __name__ == "__main__":
    main()
