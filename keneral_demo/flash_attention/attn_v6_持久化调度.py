"""TileLang v6 持久化调度，沿用 attn_v6.py 的 66 SM 蛇形折返策略。

直接运行导出 8192×8192×128 的设备 TIRx。每轮重新加载 Q 和初始化累加器。
可将下方激进复用开关改为 False，对照 Q_shared 和 O_shared 的偏移。
"""

import tilelang
import tilelang.language as T


@tilelang.jit(
    out_idx=[3],
    target="cuda",
    target_host="c",
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE: True,
    },
)
def flash_attn(
    M: int,  # Q
    N: int,  # K, V
    D: int,  # Head dim
    block_M: int = 64,  # Q tile: = 16 x 4, block 级别的分块
    block_N: int = 32,  # K V tile
    out_stage: int = 2,  # pipeline
    threads: int = 128,  # threads per cta
    schedule: str = "auto",
):
    num_blocks = (M + block_M - 1) // block_M
    if schedule == "auto":
        double = D <= 128 and out_stage <= 2 and num_blocks >= 3 * 66
        schedule = "zigzag_132" if double else "zigzag_66"
    if schedule not in ("zigzag_66", "zigzag_132"):
        raise ValueError(f"Unknown persistent schedule: {schedule!r}")
    grid_ctas = 132 if schedule == "zigzag_132" else 66
    num_turns = (num_blocks + grid_ctas - 1) // grid_ctas

    scale = (1.0 / D**0.5) * 1.44269504
    # e^x = (2 ^ log2(e))^x = 2 ^ (log2(e) . x)
    # x = score / sqrt(d)

    dtype = T.float16
    accum_dtype = T.float32

    @T.prim_func
    def kernel(
        Q: T.Tensor((M, D), dtype),
        K: T.Tensor((N, D), dtype),
        V: T.Tensor((N, D), dtype),
        O: T.Tensor((M, D), dtype),
    ):
        with T.Kernel(grid_ctas, threads=threads) as cta:
            for turn in T.serial(num_turns):
                # 偶数轮从最重的块开始，奇数轮反向折返。末轮可能只有部分 CTA 有任务。
                lane = T.if_then_else(turn % 2 == 0, cta, grid_ctas - 1 - cta)
                idx = turn * grid_ctas + lane
                if idx < num_blocks:
                    bx = num_blocks - 1 - idx

                    # Share Mem
                    Q_shared = T.alloc_shared((block_M, D), dtype)
                    K_shared = T.alloc_shared((block_N, D), dtype)
                    V_shared = T.alloc_shared((block_N, D), dtype)
                    O_shared = T.alloc_shared((block_M, D), dtype)

                    # Register Fragments
                    acc_s = T.alloc_fragment(
                        (block_M, block_N), accum_dtype
                    )  # [64, 32] = [16, 32] Per warp

                    acc_s_cast = T.alloc_fragment((block_M, block_N), dtype)

                    acc_o = T.alloc_fragment((block_M, D), accum_dtype)

                    scores_max = T.alloc_fragment((block_M,), accum_dtype)

                    scores_sum = T.alloc_fragment((block_M,), accum_dtype)

                    scores_max_prev = T.alloc_fragment((block_M,), accum_dtype)

                    scores_scale = T.alloc_fragment((block_M,), accum_dtype)

                    logsum = T.alloc_fragment(
                        (block_M,), accum_dtype
                    )  # Online Softmax 的累积分母

                    # load Q
                    T.copy(Q[bx * block_M : (bx + 1) * block_M, :], Q_shared)

                    T.fill(acc_o, 0)
                    T.fill(logsum, 0)
                    T.fill(scores_max, -T.infinity(accum_dtype))

                    # Causal KV Loop
                    loop_range = T.min(
                        T.ceildiv(N, block_N),
                        T.ceildiv((bx + 1) * block_M, block_N),
                    )

                    for k in T.Pipelined(loop_range, num_stages=out_stage):

                        # load K
                        T.copy(
                            K[k * block_N : (k + 1) * block_N, :],
                            K_shared,
                        )

                        for i, j in T.Parallel(block_M, block_N):
                            q_idx = bx * block_M + i
                            k_idx = k * block_N + j

                            acc_s[i, j] = T.if_then_else(
                                (q_idx >= k_idx) & (k_idx < N),
                                0,
                                -T.infinity(accum_dtype),
                            )

                        # S = Q @ K^T
                        T.gemm(
                            Q_shared,
                            K_shared,
                            acc_s,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )

                        # 5. online softmax
                        # T.copy(src, dst)
                        T.copy(scores_max, scores_max_prev)

                        # score max
                        T.reduce_max(
                            acc_s,
                            scores_max,
                            dim=1,
                            clear=False,
                        )

                        # alpha = exp(score_max_old - score_max_new)
                        for i in T.Parallel(block_M):
                            scores_scale[i] = T.exp2(
                                (scores_max_prev[i] - scores_max[i]) * scale
                            )

                        # acc = exp(acc - score_max)
                        for i, j in T.Parallel(block_M, block_N):
                            acc_s[i, j] = T.exp2(
                                acc_s[i, j] * scale - scores_max[i] * scale
                            )
                        # acc_sum = sum(acc_s)
                        T.reduce_sum(acc_s, scores_sum, dim=1)

                        # logsum = logsum * alpha + scores_sum
                        for i in T.Parallel(block_M):
                            logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]

                        # Cast P to FP16 for MMA
                        T.copy(acc_s, acc_s_cast)

                        # Rescale O
                        for i, j in T.Parallel(block_M, D):
                            acc_o[i, j] *= scores_scale[i]

                        # load v
                        T.copy(
                            V[k * block_N : (k + 1) * block_N, :],
                            V_shared,
                        )

                        # O = O + P @ V
                        T.gemm(
                            acc_s_cast,
                            V_shared,
                            acc_o,
                            policy=T.GemmWarpPolicy.FullRow,
                        )

                    # normalization
                    for i, j in T.Parallel(block_M, D):
                        acc_o[i, j] /= logsum[i]

                    T.copy(acc_o, O_shared)
                    T.copy(
                        O_shared,
                        O[bx * block_M : (bx + 1) * block_M, :],
                    )

    return kernel


def lowered_tirx(M=8192, N=8192, D=128, schedule="auto"):
    """Return the device TIRx after TileLang lowering, before CUDA codegen."""
    from tilelang.backend.target import determine_target
    from tvm.ir.transform import PassContext
    from tvm.target import Target

    func = flash_attn.get_tir(M, N, D, schedule=schedule)
    target = determine_target(flash_attn.target or "auto", return_object=True)
    assert isinstance(target, Target)
    with target, PassContext(opt_level=3, config=flash_attn.pass_configs):
        artifact = tilelang.lower(
            func, target=target, target_host=flash_attn.target_host
        )
    return artifact.device_mod.script()


if __name__ == "__main__":
    print(lowered_tirx())
