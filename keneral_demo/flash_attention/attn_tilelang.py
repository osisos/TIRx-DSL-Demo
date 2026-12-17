import torch
import torch.nn.functional as F
import tilelang
import tilelang.language as T


@tilelang.jit(
    out_idx=[3],
    target="cuda",
    target_host="c",
    execution_backend="cython",
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def flash_attention(
    M: int,
    N: int,
    D: int,
    block_M: int = 64,  # Q K^T 中中间规约维度
    block_N: int = 32,  #
    num_stages: int = 2,
    threads: int = 128,
):
    scale = (1.0 / D) ** 0.5 * 1.44269504

    dtype = T.float16
    accum_dtype = T.float32

    @T.prim_func
    def kernel(
        Q: T.Tensor((M, D), dtype),
        K: T.Tensor((N, D), dtype),
        V: T.Tensor((N, D), dtype),
        O: T.Tensor((M, D), dtype),
    ):
        with T.Kernel(T.ceildiv(M, block_M), threads=threads) as bx:

            # 1. Shared Memory
            Q_shared = T.alloc_shared((block_M, D), dtype)
            K_shared = T.alloc_shared((block_N, D), dtype)
            V_shared = T.alloc_shared((block_N, D), dtype)
            O_shared = T.alloc_shared((block_M, D), dtype)

            # 2. Register Fragments
            acc_s = T.alloc_fragment((block_M, block_N), accum_dtype)
            acc_s_cast = T.alloc_fragment((block_M, block_N), dtype)
            acc_o = T.alloc_fragment((block_M, D), accum_dtype)

            scores_max = T.alloc_fragment((block_M,), accum_dtype)
            scores_max_prev = T.alloc_fragment((block_M,), accum_dtype)
            scores_scale = T.alloc_fragment((block_M,), accum_dtype)
            scores_sum = T.alloc_fragment((block_M,), accum_dtype)
            logsum = T.alloc_fragment((block_M,), accum_dtype)

            # 3. Initialization
            T.copy(
                Q[bx * block_M : (bx + 1) * block_M, :],
                Q_shared,
            )

            T.fill(acc_o, 0)
            T.fill(logsum, 0)
            T.fill(scores_max, -T.infinity(accum_dtype))

            # 4. Causal KV Loop
            loop_range = T.min(
                T.ceildiv(N, block_N),
                T.ceildiv((bx + 1) * block_M, block_N),
            )

            for k in T.Pipelined(loop_range, num_stages=num_stages):

                # Load K
                T.copy(
                    K[k * block_N : (k + 1) * block_N, :],
                    K_shared,
                )

                # Causal Mask
                for i, j in T.Parallel(block_M, block_N):
                    q_idx = bx * block_M + i
                    k_idx = k * block_N + j

                    acc_s[i, j] = T.if_then_else(
                        q_idx >= k_idx,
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

                # 5. Online Softmax
                T.copy(scores_max, scores_max_prev)
                T.fill(scores_max, -T.infinity(accum_dtype))

                T.reduce_max(
                    acc_s,
                    scores_max,
                    dim=1,
                    clear=False,
                )

                for i in T.Parallel(block_M):
                    scores_max[i] = T.max(
                        scores_max[i],
                        scores_max_prev[i],
                    )

                # alpha = exp(m_old - m_new)
                for i in T.Parallel(block_M):
                    scores_scale[i] = T.exp2(
                        scores_max_prev[i] * scale - scores_max[i] * scale
                    )

                # P = exp(S - m_new)
                for i, j in T.Parallel(block_M, block_N):
                    acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)

                # Row Sum
                T.reduce_sum(acc_s, scores_sum, dim=1)

                # l_new = l_old * alpha + rowsum(P)
                for i in T.Parallel(block_M):
                    logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]

                # FP32 -> FP16
                T.copy(acc_s, acc_s_cast)

                # Rescale O
                for i, j in T.Parallel(block_M, D):
                    acc_o[i, j] *= scores_scale[i]

                # Load V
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

            # 6. Normalization
            for i, j in T.Parallel(block_M, D):
                acc_o[i, j] /= logsum[i]

            # 7. Write Back
            T.copy(acc_o, O_shared)

            T.copy(
                O_shared,
                O[bx * block_M : (bx + 1) * block_M, :],
            )

    return kernel


def ref_program(Q, K, V):
    D = Q.shape[-1]
    M = Q.shape[0]
    N = K.shape[0]

    scores = Q.float() @ K.float().T
    scores = scores * (D**-0.5)

    mask = torch.tril(torch.ones((M, N), device=Q.device, dtype=torch.bool))

    scores = scores.masked_fill(~mask, float("-inf"))

    P = F.softmax(scores, dim=-1)

    return (P @ V.float()).half()


if __name__ == "__main__":
    M = 8192
    N = 8192
    D = 128

    kernel = flash_attention(
        M,
        N,
        D,
        block_M=64,
        block_N=32,
        num_stages=2,
        threads=128,
    )

    # Print Generated CUDA Code
    print(kernel.get_kernel_source())

    # Correctness
    profiler = kernel.get_profiler()

    profiler.assert_allclose(
        ref_program,
        rtol=1e-2,
        atol=1e-2,
    )

    print("All checks passed.")

    # Benchmark
    latency = profiler.do_bench(warmup=50)

    flops = 4 * M * N * D * 0.5
    tflops = flops / latency * 1e-9

    print(f"Latency: {latency * 1000:.2f} us")
    print(f"TFLOPS: {tflops:.2f}")
