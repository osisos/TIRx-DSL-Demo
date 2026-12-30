"""Minimal tilelang-attn repro: outer persistent `for` loop loses Q/O shared memory reuse.

Compares identical tile body (T.copy Q -> Q_shared, inner loop reading Q_shared into fragment
acc_o, then T.copy acc_o -> O_shared -> O) across three schedules:
  1. no_outer_loop        : 1 CTA per block (attn_v6_tilelang.py)       -> 512 B (reused)
  2. persistent_even      : outer `for turn`, no tail `if`              -> 1024 B (reuse lost!)
  3. persistent_tail_if   : outer `for turn` + `if idx < N` (v6 持久化) -> 1024 B (reuse lost!)

Usage:
    python tilelang-demo/repros/shared_memory/bug-1221-attn-min.py --ir
    python tilelang-demo/repros/shared_memory/bug-1221-attn-min.py
"""

import enum
import re
import sys
import typing

if sys.version_info < (3, 11):
    typing.Self = getattr(typing, "Self", typing.Any)
    if not hasattr(enum, "StrEnum"):
        class _StrEnum(str, enum.Enum):
            pass
        enum.StrEnum = _StrEnum

import tilelang as tl
import tilelang.language as T
from tvm.ir.transform import PassContext
from tvm.target import Target

BLOCK_M = 16
DIM = 16
TILE_BYTES = BLOCK_M * DIM * 2  # 512 B per 16x16 fp16 shared tile


@T.macro
def _emit_tile_body(Q, O, bx):
    Q_shared = T.alloc_shared((BLOCK_M, DIM), "float16")
    O_shared = T.alloc_shared((BLOCK_M, DIM), "float16")
    acc_o = T.alloc_fragment((BLOCK_M, DIM), "float32")

    T.copy(Q[bx * BLOCK_M : (bx + 1) * BLOCK_M, :], Q_shared)
    T.fill(acc_o, 0)
    for k in T.serial(2):
        for i, j in T.Parallel(BLOCK_M, DIM):
            acc_o[i, j] += T.cast(Q_shared[i, j], "float32") + k
    # Q_shared is dead after the `k` loop and rewritten on every turn; O_shared starts here.
    T.copy(acc_o, O_shared)
    T.copy(O_shared, O[bx * BLOCK_M : (bx + 1) * BLOCK_M, :])


def make_no_outer_loop(num_blocks: int = 3):
    """Baseline (matches attn_v6_tilelang.py): 1 CTA per block, no outer `for turn`."""

    @T.prim_func
    def kernel(
        Q: T.Tensor((num_blocks * BLOCK_M, DIM), "float16"),
        O: T.Tensor((num_blocks * BLOCK_M, DIM), "float16"),
    ):
        with T.Kernel(num_blocks, threads=32) as bx:
            _emit_tile_body(Q, O, bx)

    return kernel, num_blocks


def make_persistent(num_blocks: int, grid_ctas: int = 2):
    """Persistent outer `for turn` (matches attn_v6_持久化调度.py when num_blocks % grid_ctas != 0)."""
    num_turns = (num_blocks + grid_ctas - 1) // grid_ctas

    @T.prim_func
    def kernel(
        Q: T.Tensor((num_blocks * BLOCK_M, DIM), "float16"),
        O: T.Tensor((num_blocks * BLOCK_M, DIM), "float16"),
    ):
        with T.Kernel(grid_ctas, threads=32) as cta:
            for turn in T.serial(num_turns):
                idx = turn * grid_ctas + cta
                if idx < num_blocks:
                    bx = num_blocks - 1 - idx
                    _emit_tile_body(Q, O, bx)

    return kernel, num_blocks


def inspect_smem(func, aggressive: bool):
    cfg = {"tl.enable_aggressive_shared_memory_merge": aggressive}
    with Target({"kind": "cuda", "arch": "sm_89"}) as target, PassContext(
        opt_level=3, config=cfg
    ):
        dev_mod = tl.lower(func, target=target, target_host="c").device_mod
    ir_text = dev_mod.script()
    dev_func = next(iter(dev_mod.functions.values()))
    smem_bytes = int(dev_func.attrs["dyn_shared_memory_buf"])
    offsets = {
        m.group(1): int(m.group(2))
        for m in re.finditer(
            r"(\w+_shared)\s*:.*handle_add_byte_offset\(buf_dyn_shmem\.data,\s*(\d+)\)",
            ir_text,
        )
    }
    return smem_bytes, offsets, ir_text


def main():
    cases = [
        ("no_outer_loop", *make_no_outer_loop(num_blocks=3)),
        ("persistent_even", *make_persistent(num_blocks=4, grid_ctas=2)),
        ("persistent_tail_if", *make_persistent(num_blocks=3, grid_ctas=2)),
    ]
    results = {}

    for name, func, _ in cases:
        for aggressive in (False, True):
            smem_bytes, offsets, ir_text = inspect_smem(func, aggressive)
            results[(name, aggressive)] = (smem_bytes, offsets)
            print(
                f"{name:<20} aggressive={str(aggressive):<5} "
                f"-> dyn_smem={smem_bytes:4d} B, offsets={offsets}"
            )
            if "--ir" in sys.argv:
                print(ir_text)

    if "--ir" in sys.argv:
        return

    import torch

    for name, func, num_blocks in cases:
        q = (
            torch.arange(num_blocks * BLOCK_M * DIM, device="cuda", dtype=torch.float16)
            .reshape(num_blocks * BLOCK_M, DIM)
            * 0.01
        )
        expected = (2.0 * q.float() + 1.0).half()
        for aggressive in (False, True):
            cfg = {"tl.enable_aggressive_shared_memory_merge": aggressive}
            kernel = tl.compile(
                func, out_idx=[1], target="cuda", target_host="c", pass_configs=cfg
            )
            actual = kernel(q)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    assert results[("no_outer_loop", False)][0] == TILE_BYTES
    failures = [
        f"{name} aggressive=False: expected {TILE_BYTES} B, got {smem} B (offsets={offs})"
        for name in ("persistent_even", "persistent_tail_if")
        for smem, offs in [results[(name, False)]]
        if smem != TILE_BYTES
    ]
    if failures:
        raise AssertionError("Shared memory reuse lost under outer `for` loop:\n  " + "\n  ".join(failures))


if __name__ == "__main__":
    main()
