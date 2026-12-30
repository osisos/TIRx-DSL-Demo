"""最小复现：ReduceOp 在 dst 寄存器内下标映射 (forward_index) 与归约默认行主序不一致时静默算错。

根因（src/backend/common/op/reduce.h）：
  当 clear=True 且 dst_layout.ReplicateExtent() == red_layout.ReplicateExtent() 时，
  need_duplicate 为 false，clear_buffer 直接复用 dst_buffer；
  但归约循环按 red_indices（行主序）写入 dst_buffer，而后续消费者按 dst_indices 读取，
  跳过重排写回导致同一线程内的寄存器槽位发生错位。

运行：
  /home/kael/miniconda3/envs/tilelang/bin/python tilelang-demo/repros/fragment_reduce/repro-reduce-reg-order.py
"""

import tilelang
import tilelang.language as T
import torch


# ============================================================================
# Case 1: 极简纯算子复现（剥离 GEMM，每个线程仅持 2x2=4 个元素，槽位 1 和 2 精确互换）
#   线程 t 持有 (i, j) in {0, 1} x {t, t + 32}：
#   - red_layout 默认行主序槽位: (0,t)->0, (0,t+32)->1, (1,t)->2, (1,t+32)->3
#   - stat 固定布局列主序槽位:   (0,t)->0, (1,t)->1,   (0,t+32)->2, (1,t+32)->3
# ============================================================================
@T.prim_func
def minimal_explicit(out: T.Tensor((2, 64), "float32")):
    with T.Kernel(1, threads=32):
        wide = T.alloc_fragment((2, 2, 64), "float32")
        stat = T.alloc_fragment((2, 64), "float32")
        T.annotate_layout(
            {
                # 即使同时显式指定 wide 布局（不走 fallback 反推），上游主干同样复现该 bug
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


# ============================================================================
# Case 2: 无注解自然触发复现（16x16 最小 MMA GEMM + 中间轴归约 (16, 2, 16) -> (16, 16)）
#   stat 继承 GEMM acc 的 2D MMA Fragment 布局，经 TryComputeReduceSrcLayout 反推 wide 后触发
# ============================================================================
@T.prim_func
def minimal_gemm_epilogue(out: T.Tensor((16, 16), "float32")):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16, 16), "float16")
        acc = T.alloc_fragment((16, 16), "float32")
        wide = T.alloc_fragment((16, 2, 16), "float32")
        stat = T.alloc_fragment((16, 16), "float32")

        T.clear(a)
        T.gemm(a, a, acc, clear_accum=True)
        for i, r, j in T.Parallel(16, 2, 16):
            wide[i, r, j] = i * 16 + j + r
        T.reduce_sum(wide, stat, dim=1, clear=True)
        for i, j in T.Parallel(16, 16):
            out[i, j] = stat[i, j] + acc[i, j]


def verify_case(
    name: str, func, expected: torch.Tensor, sample_coords: list[tuple[int, int]]
) -> bool:
    print(f"=== {name} ===")
    kernel = tilelang.compile(func, out_idx=[0], target="cuda")
    print("--- Generated CUDA kernel ---")
    for line in kernel.get_kernel_source().strip().splitlines():
        if not line.startswith("#include"):
            print(line)
    print("-----------------------------")

    actual = kernel()
    ok = torch.equal(actual, expected)
    for r, c in sample_coords:
        print(
            f"  out[{r}, {c:2d}]: actual = {actual[r, c].item():6.1f}, expected = {expected[r, c].item():6.1f}"
        )
    if ok:
        print(f"[PASS] {name}\n")
    else:
        mismatch = (actual != expected).sum().item()
        print(f"[FAIL] {name}: {mismatch}/{expected.numel()} elements mismatched!\n")
    return ok


if __name__ == "__main__":
    exp1 = 2 * torch.arange(128, device="cuda", dtype=torch.float32).reshape(2, 64) + 1
    ok1 = verify_case(
        "Case 1: minimal_explicit (2,2,64)->(2,64)",
        minimal_explicit,
        exp1,
        [(0, 0), (0, 32), (1, 0), (1, 32)],
    )

    exp2 = 2 * torch.arange(256, device="cuda", dtype=torch.float32).reshape(16, 16) + 1
    ok2 = verify_case(
        "Case 2: minimal_gemm_epilogue (16,2,16)->(16,16)",
        minimal_gemm_epilogue,
        exp2,
        [(0, 0), (0, 2), (0, 8), (8, 0)],
    )

    if not (ok1 and ok2):
        raise SystemExit(1)
