"""
Triton FlashAttention-2 (单 Head、FP16 输入/输出、Causal Mask) 实现与微架构对照验证。

核心设计要点：
1. 两阶段无分支主循环（Two-Stage Split Loop）：
   - Stage 1 (严格下三角区 `0 .. start_m * BLOCK_M`)：主循环内零掩码坐标计算、零分支跳转；
   - Stage 2 (对角线带 `start_m * BLOCK_M .. (start_m + 1) * BLOCK_M`)：仅剥离出末尾 1~2 步施加因果掩码。
2. `tl.make_block_ptr` 2D 块指针 + `K` 逻辑转置视图 (`shape=(D, N), order=(0, 1)`)：
   保持全局内存按 `D` 维连续合并发起 `cp.async.cg 16B`，同时省去显式寄存器转置。
3. 以 2 为底的指数换底 (`qk_scale = D**-0.5 * log2(e)` + `tl.math.exp2`)，直映硬件 `MUFU.EX2`。
4. 下三角块调度模式对比：
   - `"spt"`        : Triton 官方教程默认的 `tl.program_id(0)` 顺序派块（轻块先发、重块垫底拖尾）；
   - `"lpt"`        : 倒序 `num_blocks - 1 - pid` 发射（重块优先，零额外寄存器压力）；
   - `"zigzag_66"`  : 66 个 Persistent CTA 蛇形折返；
   - `"zigzag_132"` : 132 个 Persistent CTA 蛇形折返；
   - `"auto"`       : 按 `(M, D)` 自动选择 SM89 最优分块配置与 LPT 调度。
"""

from __future__ import annotations

import statistics
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

BLOCK_CNT_SM89 = 66


@triton.jit
def _attn_fwd_inner(
    acc,
    l_i,
    m_i,
    q,
    K_block_ptr,
    V_block_ptr,
    start_m,
    qk_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGE: tl.constexpr,
    offs_m: tl.constexpr,
    offs_n: tl.constexpr,
):
    if STAGE == 1:
        lo, hi = 0, start_m * BLOCK_M
    else:
        lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M
        lo = tl.multiple_of(lo, BLOCK_M)

    K_block_ptr = tl.advance(K_block_ptr, (0, lo))
    V_block_ptr = tl.advance(V_block_ptr, (lo, 0))

    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        k = tl.load(K_block_ptr)
        qk = tl.dot(q, k)

        if STAGE == 2:
            mask = offs_m[:, None] >= (start_n + offs_n[None, :])
            qk = qk * qk_scale + tl.where(mask, 0.0, -1.0e6)
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk -= m_ij[:, None]
        else:
            m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
            qk = qk * qk_scale - m_ij[:, None]

        p = tl.math.exp2(qk)
        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]

        v = tl.load(V_block_ptr)
        acc = tl.dot(p.to(tl.float16), v, acc)
        m_i = m_ij

        V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
        K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_N))

    return acc, l_i, m_i


@triton.jit
def _attn_fwd_grid_kernel(
    Q,
    K,
    V,
    Out,
    stride_qm,
    stride_qd,
    stride_kn,
    stride_kd,
    stride_vn,
    stride_vd,
    stride_om,
    stride_od,
    sm_scale,
    M: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    REVERSE_GRID: tl.constexpr,
):
    raw_pid = tl.program_id(0)
    num_blocks = M // BLOCK_M
    start_m = (num_blocks - 1 - raw_pid) if REVERSE_GRID else raw_pid

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    Q_block_ptr = tl.make_block_ptr(
        base=Q,
        shape=(M, HEAD_DIM),
        strides=(stride_qm, stride_qd),
        offsets=(start_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
        base=K,
        shape=(HEAD_DIM, N_CTX),
        strides=(stride_kd, stride_kn),
        offsets=(0, 0),
        block_shape=(HEAD_DIM, BLOCK_N),
        order=(0, 1),
    )
    V_block_ptr = tl.make_block_ptr(
        base=V,
        shape=(N_CTX, HEAD_DIM),
        strides=(stride_vn, stride_vd),
        offsets=(0, 0),
        block_shape=(BLOCK_N, HEAD_DIM),
        order=(1, 0),
    )
    O_block_ptr = tl.make_block_ptr(
        base=Out,
        shape=(M, HEAD_DIM),
        strides=(stride_om, stride_od),
        offsets=(start_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(1, 0),
    )

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    qk_scale = sm_scale * 1.4426950408889634
    q = tl.load(Q_block_ptr)

    acc, l_i, m_i = _attn_fwd_inner(
        acc,
        l_i,
        m_i,
        q,
        K_block_ptr,
        V_block_ptr,
        start_m,
        qk_scale,
        BLOCK_M,
        BLOCK_N,
        1,
        offs_m,
        offs_n,
    )
    acc, l_i, m_i = _attn_fwd_inner(
        acc,
        l_i,
        m_i,
        q,
        K_block_ptr,
        V_block_ptr,
        start_m,
        qk_scale,
        BLOCK_M,
        BLOCK_N,
        2,
        offs_m,
        offs_n,
    )

    acc = acc / l_i[:, None]
    tl.store(O_block_ptr, acc.to(Out.type.element_ty))


@triton.jit
def _attn_fwd_zigzag_kernel(
    Q,
    K,
    V,
    Out,
    stride_qm,
    stride_qd,
    stride_kn,
    stride_kd,
    stride_vn,
    stride_vd,
    stride_om,
    stride_od,
    sm_scale,
    M: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GRID_CTAS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_blocks = M // BLOCK_M
    num_turns = (num_blocks + GRID_CTAS - 1) // GRID_CTAS
    qk_scale = sm_scale * 1.4426950408889634
    offs_n = tl.arange(0, BLOCK_N)

    for turn in range(0, num_turns):
        lane_bx = pid if (turn % 2 == 0) else (GRID_CTAS - 1 - pid)
        idx = turn * GRID_CTAS + lane_bx
        if idx < num_blocks:
            start_m = num_blocks - 1 - idx
            offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)

            Q_block_ptr = tl.make_block_ptr(
                base=Q,
                shape=(M, HEAD_DIM),
                strides=(stride_qm, stride_qd),
                offsets=(start_m * BLOCK_M, 0),
                block_shape=(BLOCK_M, HEAD_DIM),
                order=(1, 0),
            )
            K_block_ptr = tl.make_block_ptr(
                base=K,
                shape=(HEAD_DIM, N_CTX),
                strides=(stride_kd, stride_kn),
                offsets=(0, 0),
                block_shape=(HEAD_DIM, BLOCK_N),
                order=(0, 1),
            )
            V_block_ptr = tl.make_block_ptr(
                base=V,
                shape=(N_CTX, HEAD_DIM),
                strides=(stride_vn, stride_vd),
                offsets=(0, 0),
                block_shape=(BLOCK_N, HEAD_DIM),
                order=(1, 0),
            )
            O_block_ptr = tl.make_block_ptr(
                base=Out,
                shape=(M, HEAD_DIM),
                strides=(stride_om, stride_od),
                offsets=(start_m * BLOCK_M, 0),
                block_shape=(BLOCK_M, HEAD_DIM),
                order=(1, 0),
            )

            m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
            l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
            acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
            q = tl.load(Q_block_ptr)

            acc, l_i, m_i = _attn_fwd_inner(
                acc,
                l_i,
                m_i,
                q,
                K_block_ptr,
                V_block_ptr,
                start_m,
                qk_scale,
                BLOCK_M,
                BLOCK_N,
                1,
                offs_m,
                offs_n,
            )
            acc, l_i, m_i = _attn_fwd_inner(
                acc,
                l_i,
                m_i,
                q,
                K_block_ptr,
                V_block_ptr,
                start_m,
                qk_scale,
                BLOCK_M,
                BLOCK_N,
                2,
                offs_m,
                offs_n,
            )

            acc = acc / l_i[:, None]
            tl.store(O_block_ptr, acc.to(Out.type.element_ty))


def select_triton_config(M: int, D: int) -> tuple[int, int, int, int]:
    """根据 SM89 (100 KiB SMEM, 66 SMs) 与 Triton 3.2 MMA 布局启发式选择最优配置。

    - Triton 仅在 BLOCK_M >= 128 时启用 FlashAttention 链式矩阵乘布局 `warpsPerCTA = [num_warps, 1]`
      (使 P 全程驻留寄存器，零 SMEM 中转)；但 BLOCK_M = 128 要求总块数 M // 128 >= 128 (即 M >= 16384)
      才能在 66 个 SM 上形成 >=2 轮波次掩盖下三角尾波，且仅在 D <= 128 时能装进 99 KiB SMEM。
    - 当 M <= 8192 (D=128) 时，改用 BLOCK_M = 64 切出足够多的 Q 块填满 66 个 SM。
    - 当 D = 256 时，99 KiB SMEM 仅允许 BLOCK_M = 64 配合单级/双级流水。
    """
    if D == 128:
        if M >= 16384:
            return 128, 64, 8, 3
        return 64, 64, 4, 3
    if D == 256:
        return 64, 64, 8, 1
    return 64, 32, 4, 2


def flash_attention_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    schedule: str = "auto",
    block_m: int | None = None,
    block_n: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    return_compiled: bool = False,
):
    if schedule not in ("auto", "lpt", "spt", "zigzag_66", "zigzag_132"):
        raise ValueError(f"Unknown schedule={schedule!r}")

    M, D = q.shape
    N = k.shape[0]
    auto_bm, auto_bn, auto_nw, auto_ns = select_triton_config(M, D)
    bm = auto_bm if block_m is None else block_m
    bn = auto_bn if block_n is None else block_n
    nw = auto_nw if num_warps is None else num_warps
    ns = auto_ns if num_stages is None else num_stages

    if M % bm != 0 or N < M or N % bn != 0:
        raise ValueError(
            f"Expected M ({M}) divisible by block_m ({bm}), and N ({N}) >= M divisible by block_n ({bn})"
        )

    if out is None:
        out = torch.empty_like(q)

    sm_scale = D**-0.5
    eff_sched = "lpt" if schedule == "auto" else schedule

    if eff_sched in ("spt", "lpt"):
        compiled = _attn_fwd_grid_kernel[(M // bm,)](
            q,
            k,
            v,
            out,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            out.stride(0),
            out.stride(1),
            sm_scale,
            M=M,
            N_CTX=N,
            HEAD_DIM=D,
            BLOCK_M=bm,
            BLOCK_N=bn,
            REVERSE_GRID=(eff_sched == "lpt"),
            num_warps=nw,
            num_stages=ns,
        )
    else:
        grid_ctas = BLOCK_CNT_SM89 if eff_sched == "zigzag_66" else BLOCK_CNT_SM89 * 2
        compiled = _attn_fwd_zigzag_kernel[(grid_ctas,)](
            q,
            k,
            v,
            out,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            out.stride(0),
            out.stride(1),
            sm_scale,
            M=M,
            N_CTX=N,
            HEAD_DIM=D,
            BLOCK_M=bm,
            BLOCK_N=bn,
            GRID_CTAS=grid_ctas,
            num_warps=nw,
            num_stages=ns,
        )

    if return_compiled:
        return out, compiled
    return out


def dump_ttgir(
    M: int,
    N: int,
    D: int,
    *,
    schedule: str = "lpt",
    block_m: int = 64,
    block_n: int = 32,
    num_warps: int = 4,
    num_stages: int = 2,
) -> str:
    """编译指定配置的 Triton Kernel 并返回其完整 SM89 TTGIR 文本。"""
    q = torch.empty((M, D), device="cuda", dtype=torch.float16)
    k = torch.empty((N, D), device="cuda", dtype=torch.float16)
    v = torch.empty((N, D), device="cuda", dtype=torch.float16)
    o = torch.empty((M, D), device="cuda", dtype=torch.float16)
    _, compiled = flash_attention_triton(
        q,
        k,
        v,
        o,
        schedule=schedule,
        block_m=block_m,
        block_n=block_n,
        num_warps=num_warps,
        num_stages=num_stages,
        return_compiled=True,
    )
    return compiled.asm["ttgir"]


def _bench_hot(fn, warmup: int = 25, burst: int = 10, rounds: int = 9) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(burst):
            fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / burst)
    return statistics.median(times)


if __name__ == "__main__":
    shapes = [
        (1024, 1024, 128),
        (2048, 2048, 128),
        (4096, 4096, 128),
        (8192, 8192, 128),
        (16384, 16384, 128),
        (4096, 4096, 256),
        (8192, 8192, 256),
    ]

    # GPU Boost 预热
    _w = torch.randn((4096, 4096), device="cuda", dtype=torch.float16)
    for _ in range(50):
        _ = _w @ _w
    torch.cuda.synchronize()
    del _w

    print(
        f"{'Shape':<17} | {'Triton (64x32 spt)':<20} | {'Triton (auto lpt)':<20} | {'PyTorch FA2':<18} | {'max_err':<9} | {'regs/spill/smem'}"
    )
    print("-" * 116)
    for M, N, D in shapes:
        torch.manual_seed(42)
        q = torch.randn((M, D), device="cuda", dtype=torch.float16)
        k = torch.randn((N, D), device="cuda", dtype=torch.float16)
        v = torch.randn((N, D), device="cuda", dtype=torch.float16)
        o = torch.empty((M, D), device="cuda", dtype=torch.float16)

        with torch.inference_mode():
            ref = F.scaled_dot_product_attention(
                q[None, None], k[None, None], v[None, None], is_causal=True
            )[0, 0]
            fa2_ms = _bench_hot(
                lambda: F.scaled_dot_product_attention(
                    q[None, None], k[None, None], v[None, None], is_causal=True
                )
            )

        _, ck_auto = flash_attention_triton(
            q, k, v, o, schedule="auto", return_compiled=True
        )
        torch.cuda.synchronize()
        max_err = (o.float() - ref.float()).abs().max().item()
        if max_err > 1e-2:
            raise AssertionError(f"Shape {(M, N, D)} failed check: max_err={max_err}")

        auto_ms = _bench_hot(lambda: flash_attention_triton(q, k, v, o, schedule="auto"))
        base_ms = _bench_hot(
            lambda: flash_attention_triton(
                q,
                k,
                v,
                o,
                schedule="spt",
                block_m=64,
                block_n=32,
                num_warps=4,
                num_stages=2,
            )
        )

        flops = 2.0 * M * N * D
        base_tf = flops / (base_ms * 1e-3) * 1e-12
        auto_tf = flops / (auto_ms * 1e-3) * 1e-12
        fa2_tf = flops / (fa2_ms * 1e-3) * 1e-12

        print(
            f"{f'({M},{N},{D})':<17} | {base_ms*1e3:6.1f}us ({base_tf:5.2f} TF) "
            f"| {auto_ms*1e3:6.1f}us ({auto_tf:5.2f} TF) "
            f"| {fa2_ms*1e3:6.1f}us ({fa2_tf:5.2f} TF) "
            f"| {max_err:.7f} | {ck_auto.n_regs}r/{ck_auto.n_spills}sp/{ck_auto.metadata.shared//1024}KB"
        )
