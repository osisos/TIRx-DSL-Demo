"""
v7: 基于 Nsight Compute (SM89) 40-pass 硬件剖析与三代 DSL 横评结论，补齐 v6 对标满血官方
CUTLASS FlashAttention-2 的全部核心微架构拼图：

1. 未缩放域 row_max + 单指令 `fmaf` (FFMA) 融合（消除 NCU 报告的 31.06M 非融合 FP32 瓶颈）：
   利用 c = scale > 0 时 max_j(c * S_j) = c * max_j(S_j)，直接在未缩放的原始 HMMA 累加器上执行
   `FMNMX + SHFL.BFLY` 求行最大值（将 16 条前置独立 FMUL 彻底移出 `QK -> row_max` 串行关键路径），
   随后通过 `fmaf(S, scale, -m_new * scale)` 将缩放与减最大值融合为单条 `FFMA` 指令。
2. 两阶段静态对角线剥离（Loop Peeling）+ 双缓冲静态展开（2x Stage Unroll）：
   将跨越因果对角线的最后 `CTA_ROWS // Bc` 拍剥离至尾声，使 99% 的左下历史满块主循环彻底零因果掩码、
   零越界判断分支；并在 `D <= 128` 下静态展开 `stage = 0` 与 `stage = 1` 两拍，消去运行时 `i % 2`
   取模与动态 Swizzle 地址开销（消除 NCU 中高达 37.7% 的整数地址指令税）。
3. 自适应多维几何、三段分时 `SMEMPool` 复用与四维多头 Head-major LPT 调度：
   - `D <= 128, M >= 8192` 且总块数 `B * H * (M // 128) >= 128`（单头对应 `M >= 16384`，多头如 `H=16` 对应 `M >= 8192`）：
     切换至 `<Br=128, Bc=64, Warps=8, S=2>` + `lpt_grid`。凭借 `SMEMPool` 将序言 `q_smem` (32 KiB)、
     主循环 `k_smem + v_smem` (64 KiB) 与尾声 `O` 合并写回 (32 KiB) 三段分时复用在 `64 KiB` 内，单 CTA
     8 个 Warp 合租同一份 K/V 将 L2 -> SMEM 流量减半，且 `Bc = 64` 将 `acc_o *= alpha` 与 `SHFL` 固定税再砍半。
   - `D <= 128` 其余中短序列：采用 `<Br=64, Bc=32, Warps=4, S=2>`（三段 SMEM 复用峰值 `32 KiB`，满 2 CTAs/SM =
     8 Warps/SM 双驻留）+ 双拍静态展开 + `lpt_grid` 或 `zigzag_66`。
   - `flash_attention_v7_mha(B, H, M, N, D)`：原生接收 `(B, H, M, D)` 四维张量，采用 `bh = bx // num_blocks`、
     `block = num_blocks - 1 - (bx % num_blocks)` 的 Head-major 倒序派块，保证同一时刻全卡仅驻留 1~2 个 Head
     以锁住 48 MiB L2 Cache 复用率，在 `B=1, H=16, D=128` 同条件下以 `90.30 TFLOPS` 反超 PyTorch 官方 FA2。
   - `D = 256`：采用 `<Br=64, Bc=32, Warps=4, S=2, inner_stage=1>` + 两阶段对角剥离，在 255 寄存器硬顶下
     收敛活跃 Swizzle 地址生命周期并保留 `S = 2` 尾部单锁零腰部排空优势。
"""

from dataclasses import dataclass
from math import e, log2

from tvm.backend.cuda.tile_primitive.tma_utils import SwizzleMode, mma_shared_layout
from tvm.tirx import script as T
from tvm.tirx.layout import Layout, R, S, TileLayout, laneid

BLOCK_CNT = 66
MMA_M = 16
MMA_N = 8
MMA_K = 16
Q_TILE_M = 16


@dataclass(frozen=True)
class AttnConfigV7:
    M: int
    N: int
    D: int
    warps: int
    cta_rows: int
    bc: int
    outer_stage: int
    inner_stage: int
    nb: int
    kb: int
    cols_per_lane: int
    softmax_scale_log2: float
    q_tiles: int
    res_tiles: int
    q_smem_layout: Layout
    k_smem_layout: Layout
    v_smem_layout: Layout
    q_layout: TileLayout
    k_layout: TileLayout
    v_layout: TileLayout
    qk_layout: TileLayout
    attn_tile_layout: TileLayout
    res_layout: TileLayout
    row_stat_layout: TileLayout


def select_v7_plan(
    M: int,
    N: int,
    D: int,
    *,
    batch_heads: int = 1,
    warps: int | None = None,
    bc: int | None = None,
    outer_stage: int | None = None,
    inner_stage: int | None = None,
    unroll_stage2: bool | None = None,
    peel_diag: bool = True,
    schedule: str = "auto",
) -> tuple[int, int, int, int, bool, bool, str]:
    """根据形状与 SM89 资源边界选择最优 (warps, bc, outer_stage, inner_stage, unroll_stage2, peel_diag, schedule)。"""
    if schedule not in ("auto", "lpt_grid", "zigzag_66", "zigzag_132"):
        raise ValueError(f"Unknown schedule={schedule!r}")

    if warps is None or bc is None or outer_stage is None or inner_stage is None:
        can_128x64 = (
            D <= 128
            and M >= 8192
            and M % 128 == 0
            and N % 64 == 0
            and batch_heads * (M // 128) >= 128
        )
        if can_128x64:
            eff_w = 8 if warps is None else warps
            eff_bc = 64 if bc is None else bc
            eff_os = 2 if outer_stage is None else outer_stage
            eff_is = 2 if inner_stage is None else inner_stage
        elif D <= 128:
            eff_w = 4 if warps is None else warps
            eff_bc = 32 if bc is None else bc
            eff_os = 2 if outer_stage is None else outer_stage
            eff_is = 2 if inner_stage is None else inner_stage
        else:
            eff_w = 4 if warps is None else warps
            eff_bc = 32 if bc is None else bc
            eff_os = 2 if outer_stage is None else outer_stage
            eff_is = 1 if inner_stage is None else inner_stage
    else:
        eff_w, eff_bc, eff_os, eff_is = warps, bc, outer_stage, inner_stage

    cta_rows = eff_w * Q_TILE_M
    total_blocks = batch_heads * (M // cta_rows)

    if unroll_stage2 is None:
        # D <= 128 下双拍静态展开将 stage=0/1 Swizzle 偏移折叠为编译期常量；
        # D = 256 已触及 255 寄存器上限，保持单拍循环体以抑制 Spill。
        eff_unr2 = bool(D <= 128 and eff_os == 2 and (cta_rows // eff_bc) == 2)
    else:
        eff_unr2 = unroll_stage2

    if schedule == "auto":
        if total_blocks <= BLOCK_CNT or batch_heads > 1:
            # 单波次 (<=66 块) 或多 Head (海量块按 Head-major 倒序派发，保住单 Head L2 局部性并消除尾波)
            eff_sched = "lpt_grid"
        elif eff_w == 8:
            eff_sched = "lpt_grid"
        elif D <= 128 and eff_os <= 2 and total_blocks >= BLOCK_CNT * 3:
            eff_sched = "zigzag_132"
        else:
            eff_sched = "zigzag_66"
    else:
        eff_sched = schedule

    return eff_w, eff_bc, eff_os, eff_is, eff_unr2, peel_diag, eff_sched


def make_attn_config_v7(
    M: int,
    N: int,
    D: int,
    *,
    warps: int = 4,
    bc: int = 32,
    outer_stage: int = 2,
    inner_stage: int = 2,
) -> AttnConfigV7:
    cta_rows = warps * Q_TILE_M
    if warps not in (4, 8):
        raise ValueError(f"Expected warps in {{4, 8}}, got warps={warps}")
    if bc <= 0 or bc % MMA_K != 0 or cta_rows % bc != 0:
        raise ValueError(
            f"Expected bc multiple of 16 dividing cta_rows={cta_rows}, got bc={bc}"
        )
    if M <= 0 or M % cta_rows or N < M or N % bc or D <= 0 or D % 128:
        raise ValueError(
            f"Expected M divisible by {cta_rows}, N >= M divisible by bc={bc}, and D divisible by 128"
        )

    q_tiles = D // MMA_K
    res_tiles = D // MMA_N
    nb = bc // MMA_N
    kb = bc // MMA_K
    cols_per_lane = 2 * nb

    q_smem_layout = mma_shared_layout(
        "float16", SwizzleMode.SWIZZLE_128B_ATOM, [cta_rows, D]
    )
    k_smem_layout = mma_shared_layout(
        "float16", SwizzleMode.SWIZZLE_128B_ATOM, [outer_stage, bc, D]
    )
    v_smem_layout = mma_shared_layout(
        "float16", SwizzleMode.SWIZZLE_128B_ATOM, [outer_stage, bc, D]
    )

    q_layout = TileLayout(
        S[(2, 8, q_tiles, 2, 4, 2) : (2, 4 @ laneid, 8, 4, 1 @ laneid, 1)],
    )
    res_layout = TileLayout(
        S[(2, 8, res_tiles, 4, 2) : (2, 4 @ laneid, 4, 1 @ laneid, 1)],
    )
    k_layout = TileLayout(
        S[(inner_stage, nb, 8, 2, 4, 2) : (4 * nb, 4, 4 @ laneid, 2, 1 @ laneid, 1)]
    )
    v_layout = TileLayout(
        S[(inner_stage, kb, 2, 4, 2, 8) : (4 * kb, 4, 2, 1 @ laneid, 1, 4 @ laneid)]
    )
    qk_layout = TileLayout(
        S[(2, 8, nb, 4, 2) : (cols_per_lane, 4 @ laneid, 2, 1 @ laneid, 1)]
    )
    row_stat_layout = TileLayout(S[(2, 8) : (1, 4 @ laneid)] + R[4 : 1 @ laneid])

    return AttnConfigV7(
        M=M,
        N=N,
        D=D,
        warps=warps,
        cta_rows=cta_rows,
        bc=bc,
        outer_stage=outer_stage,
        inner_stage=inner_stage,
        nb=nb,
        kb=kb,
        cols_per_lane=cols_per_lane,
        softmax_scale_log2=(D**-0.5) * log2(e),
        q_tiles=q_tiles,
        res_tiles=res_tiles,
        q_smem_layout=q_smem_layout,
        k_smem_layout=k_smem_layout,
        v_smem_layout=v_smem_layout,
        q_layout=q_layout,
        k_layout=k_layout,
        v_layout=v_layout,
        qk_layout=qk_layout,
        attn_tile_layout=qk_layout,
        res_layout=res_layout,
        row_stat_layout=row_stat_layout,
    )


@T.meta_class
class FlashAttnStateV7:
    """v7 状态封装：SMEMPool 分时复用 + 未缩放域 FMA Online Softmax + 128-bit 向量化合并写回。"""

    def __init__(
        self,
        cfg: AttnConfigV7,
        pool: T.SMEMPool,
        qgmem,
        kgmem,
        vgmem,
        ogmem,
        warp_id,
        lane_id,
    ):
        self.cfg = cfg
        self.qgmem = qgmem
        self.kgmem = kgmem
        self.vgmem = vgmem
        self.ogmem = ogmem
        self.warp_id = warp_id
        self.lane_id = lane_id

        # Q、K/V 双缓冲以及尾声 O 中转三段分时复用同一段物理共享内存
        base_offset = pool.offset
        self.k_smem = pool.alloc(
            [cfg.outer_stage, cfg.bc, cfg.D],
            "float16",
            layout=cfg.k_smem_layout,
        )
        self.v_smem = pool.alloc(
            [cfg.outer_stage, cfg.bc, cfg.D],
            "float16",
            layout=cfg.v_smem_layout,
        )
        kv_end_offset = pool.offset

        pool.move_base_to(base_offset)
        self.q_smem = pool.alloc(
            [cfg.cta_rows, cfg.D],
            "float16",
            layout=cfg.q_smem_layout,
        )
        pool.move_base_to(max(kv_end_offset, pool.offset))

    def alloc_registers(self):
        cfg = self.cfg

        self.q = T.alloc_local(
            (Q_TILE_M, cfg.D), "float16", layout=cfg.q_layout, align=4
        )
        self.res = T.alloc_local(
            (Q_TILE_M, cfg.D), "float32", layout=cfg.res_layout, align=4
        )
        self.res_local = self.res.local(cfg.res_tiles, 4)

        self.k = T.alloc_local(
            (cfg.inner_stage, cfg.bc, MMA_K), "float16", layout=cfg.k_layout, align=4
        )
        self.v = T.alloc_local(
            (cfg.inner_stage, cfg.bc, MMA_N), "float16", layout=cfg.v_layout, align=4
        )

        self.qk = T.alloc_local(
            (MMA_M, cfg.bc), "float32", layout=cfg.qk_layout, align=4
        )
        self.qk_local = self.qk.local(2, cfg.cols_per_lane)

        self.attn = T.alloc_local(
            (MMA_M, cfg.bc), "float16", layout=cfg.attn_tile_layout, align=4
        )
        self.attn_local = self.attn.local(2, cfg.cols_per_lane)

        self.qk_row_max = T.alloc_local(
            (Q_TILE_M, 1), "float32", layout=cfg.row_stat_layout, align=4
        )
        self.qk_row_max_local = self.qk_row_max.local()

        self.curr_qk_row_max = T.alloc_local(
            (Q_TILE_M, 1), "float32", layout=cfg.row_stat_layout, align=4
        )
        self.curr_qk_row_max_local = self.curr_qk_row_max.local(2)

        self.qk_row_sum = T.alloc_local(
            (Q_TILE_M, 1), "float32", layout=cfg.row_stat_layout, align=4
        )
        self.qk_row_sum_local = self.qk_row_sum.local()

    @T.inline
    def reset_tile_state(self):
        for i in T.unroll(2):  # pyright: ignore[reportGeneralTypeIssues]
            self.qk_row_max_local[i] = T.float32(float("-inf"))
            self.qk_row_sum_local[i] = T.float32(0.0)
        for tile in T.unroll(self.cfg.res_tiles):  # pyright: ignore[reportGeneralTypeIssues]
            for i in T.unroll(4):  # pyright: ignore[reportGeneralTypeIssues]
                self.res_local[tile, i] = T.float32(0.0)

    @T.inline
    def load_q_to_smem(self, cta_row):
        cta_rows = T.meta_var(self.cfg.cta_rows)
        D = T.meta_var(self.cfg.D)
        T.cta.copy_async(
            self.q_smem[0:cta_rows, 0:D],
            self.qgmem[cta_row : cta_row + cta_rows, 0:D],
        )

    @T.inline
    def load_q_to_reg(self):
        r0 = self.warp_id * Q_TILE_M
        T.warp.copy(
            self.q[0:Q_TILE_M, 0 : self.cfg.D],
            self.q_smem[r0 : r0 + Q_TILE_M, 0 : self.cfg.D],
            dispatch="ldstmatrix",
        )

    @T.inline
    def load_k_to_smem(self, stage, row_offset):
        bc = T.meta_var(self.cfg.bc)
        T.cta.copy_async(
            self.k_smem[stage, 0:bc, 0 : self.cfg.D],
            self.kgmem[row_offset : row_offset + bc, 0 : self.cfg.D],
        )

    @T.inline
    def load_v_to_smem(self, stage, row_offset):
        bc = T.meta_var(self.cfg.bc)
        T.cta.copy_async(
            self.v_smem[stage, 0:bc, 0 : self.cfg.D],
            self.vgmem[row_offset : row_offset + bc, 0 : self.cfg.D],
        )

    @T.inline
    def mma_q_k(self, out_stage):
        bc = T.meta_var(self.cfg.bc)
        T.warp.zero(self.qk[0:MMA_M, 0:bc])

        if self.cfg.inner_stage == 1:
            for ki in T.unroll(self.cfg.q_tiles):  # pyright: ignore[reportGeneralTypeIssues]
                T.warp.copy(
                    self.k[0, 0:bc, 0:MMA_K],
                    self.k_smem[out_stage, 0:bc, (ki * MMA_K) : ((ki + 1) * MMA_K)],
                    dispatch="ldstmatrix",
                )
                T.warp.gemm(
                    self.qk[0:MMA_M, 0:bc],
                    self.q[0:MMA_M, (ki * MMA_K) : ((ki + 1) * MMA_K)],
                    self.k[0, 0:bc, 0:MMA_K],
                    self.qk[0:MMA_M, 0:bc],
                    transpose_B=True,
                    beta=1.0,
                )
        else:
            for s in T.unroll(self.cfg.inner_stage - 1):  # pyright: ignore[reportGeneralTypeIssues]
                if s < self.cfg.q_tiles:
                    T.warp.copy(
                        self.k[s, 0:bc, 0:MMA_K],
                        self.k_smem[out_stage, 0:bc, (s * MMA_K) : ((s + 1) * MMA_K)],
                        dispatch="ldstmatrix",
                    )
            for ki in T.unroll(self.cfg.q_tiles):  # pyright: ignore[reportGeneralTypeIssues]
                pre_k: T.let = ki + self.cfg.inner_stage - 1
                pre_s: T.let = pre_k % self.cfg.inner_stage
                if pre_k < self.cfg.q_tiles:
                    T.warp.copy(
                        self.k[pre_s, 0:bc, 0:MMA_K],
                        self.k_smem[
                            out_stage, 0:bc, (pre_k * MMA_K) : ((pre_k + 1) * MMA_K)
                        ],
                        dispatch="ldstmatrix",
                    )
                s: T.let = ki % self.cfg.inner_stage
                T.warp.gemm(
                    self.qk[0:MMA_M, 0:bc],
                    self.q[0:MMA_M, (ki * MMA_K) : ((ki + 1) * MMA_K)],
                    self.k[s, 0:bc, 0:MMA_K],
                    self.qk[0:MMA_M, 0:bc],
                    transpose_B=True,
                    beta=1.0,
                )

    @T.inline
    def mma_attn_v(self, out_stage):
        bc = T.meta_var(self.cfg.bc)
        res_tiles = T.meta_var(self.cfg.res_tiles)

        if self.cfg.inner_stage == 1:
            for ki in T.unroll(res_tiles):  # pyright: ignore[reportGeneralTypeIssues]
                T.warp.copy(
                    self.v[0, 0:bc, 0:MMA_N],
                    self.v_smem[out_stage, 0:bc, (ki * MMA_N) : ((ki + 1) * MMA_N)],
                    dispatch="ldstmatrix",
                )
                T.warp.gemm(
                    self.res[0:MMA_M, (ki * MMA_N) : ((ki + 1) * MMA_N)],
                    self.attn[0:MMA_M, 0:bc],
                    self.v[0, 0:bc, 0:MMA_N],
                    self.res[0:MMA_M, (ki * MMA_N) : ((ki + 1) * MMA_N)],
                    beta=1.0,
                )
        else:
            for s in T.unroll(self.cfg.inner_stage - 1):  # pyright: ignore[reportGeneralTypeIssues]
                if s < res_tiles:
                    T.warp.copy(
                        self.v[s, 0:bc, 0:MMA_N],
                        self.v_smem[out_stage, 0:bc, (s * MMA_N) : ((s + 1) * MMA_N)],
                        dispatch="ldstmatrix",
                    )
            for ki in T.unroll(res_tiles):  # pyright: ignore[reportGeneralTypeIssues]
                pre_k: T.let = ki + self.cfg.inner_stage - 1
                pre_s: T.let = pre_k % self.cfg.inner_stage
                if pre_k < res_tiles:
                    T.warp.copy(
                        self.v[pre_s, 0:bc, 0:MMA_N],
                        self.v_smem[
                            out_stage, 0:bc, (pre_k * MMA_N) : ((pre_k + 1) * MMA_N)
                        ],
                        dispatch="ldstmatrix",
                    )
                s: T.let = ki % self.cfg.inner_stage
                T.warp.gemm(
                    self.res[0:MMA_M, (ki * MMA_N) : ((ki + 1) * MMA_N)],
                    self.attn[0:MMA_M, 0:bc],
                    self.v[s, 0:bc, 0:MMA_N],
                    self.res[0:MMA_M, (ki * MMA_N) : ((ki + 1) * MMA_N)],
                    beta=1.0,
                )

    @T.inline
    def apply_causal_mask(self, q_idx, kv_idx):
        """仅在剥离后的对角线尾拍调用，主循环零掩码判断。"""
        q_base = q_idx + (self.lane_id // 4)
        k_base = kv_idx + (self.lane_id % 4) * 2
        for r in T.unroll(2):  # pyright: ignore[reportGeneralTypeIssues]
            q_ = q_base + r * 8
            for j in T.unroll(self.cfg.cols_per_lane):  # pyright: ignore[reportGeneralTypeIssues]
                k_ = k_base + (j // 2) * 8 + (j % 2)
                if q_ < k_:
                    self.qk_local[r, j] = T.float32(float("-inf"))

    @T.inline
    def online_softmax_fma(self):
        """未缩放域求 row_max + 单指令 `fmaf(S, scale, -m_new * scale)` 融合。"""
        cols_per_lane = T.meta_var(self.cfg.cols_per_lane)
        scale = T.float32(self.cfg.softmax_scale_log2)

        # 1. 直接在未缩放的 HMMA 累加器上求局部行最大值（零前置 FMUL，缩短 QK -> row_max 串行桥）
        for r in T.unroll(2):  # pyright: ignore[reportGeneralTypeIssues]
            self.curr_qk_row_max_local[r] = self.qk_local[r, 0]
            for j in T.unroll(cols_per_lane - 1):  # pyright: ignore[reportGeneralTypeIssues]
                self.curr_qk_row_max_local[r] = T.max(
                    self.curr_qk_row_max_local[r], self.qk_local[r, j + 1]
                )

        # 2. 相邻 4 个 lane 蝶形归约求整行未缩放最大值
        for st in T.unroll(2):  # pyright: ignore[reportGeneralTypeIssues]
            for r in T.unroll(2):  # pyright: ignore[reportGeneralTypeIssues]
                self.curr_qk_row_max_local[r] = T.max(
                    self.curr_qk_row_max_local[r],
                    T.tvm_warp_shuffle_xor(
                        T.uint32(0xFFFFFFFF),
                        self.curr_qk_row_max_local[r],
                        1 << st,
                        4,
                        32,
                    ),
                )

        # 3. 更新未缩放全局行最大值并计算重缩放因子 alpha = 2^((m_old - m_new) * scale)
        for r in T.unroll(2):  # pyright: ignore[reportGeneralTypeIssues]
            old_max = self.qk_row_max_local[r]
            new_max = T.max(old_max, self.curr_qk_row_max_local[r])
            self.qk_row_max_local[r] = new_max
            # 防护极端全 -inf 输入：min(0, old_max - new_max) 确保首拍或同 -inf 下不产生 NaN
            diff = T.min(T.float32(0.0), old_max - new_max)
            alpha = T.exp2(diff * scale)
            self.qk_row_sum_local[r] *= alpha
            for i in T.unroll(self.cfg.res_tiles):  # pyright: ignore[reportGeneralTypeIssues]
                self.res_local[i, r * 2] *= alpha
                self.res_local[i, r * 2 + 1] *= alpha

        # 4. 单条 FFMA 同时完成 S * scale - m_new * scale，送入 MUFU.EX2 并归约行指数和
        for r in T.unroll(2):  # pyright: ignore[reportGeneralTypeIssues]
            neg_max_scaled = -self.qk_row_max_local[r] * scale
            for j in T.unroll(cols_per_lane):  # pyright: ignore[reportGeneralTypeIssues]
                self.qk_local[r, j] = T.exp2(
                    T.call_pure_extern(
                        "float32",
                        "fmaf",
                        self.qk_local[r, j],
                        scale,
                        neg_max_scaled,
                    )
                )
            s = self.qk_local[r, 0]
            for j in T.unroll(cols_per_lane - 1):  # pyright: ignore[reportGeneralTypeIssues]
                s = s + self.qk_local[r, j + 1]
            for st in T.unroll(2):  # pyright: ignore[reportGeneralTypeIssues]
                s = s + T.tvm_warp_shuffle_xor(
                    T.uint32(0xFFFFFFFF), s, 1 << st, 4, 32
                )
            self.qk_row_sum_local[r] += s

        # 5. 打包为 float16 写入 P 寄存器片段
        for r in T.unroll(2):  # pyright: ignore[reportGeneralTypeIssues]
            for j in T.unroll(cols_per_lane):  # pyright: ignore[reportGeneralTypeIssues]
                self.attn_local[r, j] = T.float16(self.qk_local[r, j])

    @T.inline
    def normalize_and_store_via_smem(self, cta_row):
        alpha_0 = 1 / self.qk_row_sum_local[0]
        alpha_1 = 1 / self.qk_row_sum_local[1]
        for i in T.unroll(self.cfg.res_tiles):  # pyright: ignore[reportGeneralTypeIssues]
            self.res_local[i, 0] *= alpha_0
            self.res_local[i, 1] *= alpha_0
            self.res_local[i, 2] *= alpha_1
            self.res_local[i, 3] *= alpha_1

        D = T.meta_var(self.cfg.D)
        cta_rows = T.meta_var(self.cfg.cta_rows)
        r0 = self.warp_id * Q_TILE_M

        T.warp.cast(self.q[0:Q_TILE_M, 0:D], self.res[0:Q_TILE_M, 0:D])
        T.warp.copy(
            self.q_smem[r0 : r0 + Q_TILE_M, 0:D],
            self.q[0:Q_TILE_M, 0:D],
            dispatch="vec_auto",
        )
        T.cuda.cta_sync()
        T.cta.copy(
            self.ogmem[cta_row : cta_row + cta_rows, 0:D],
            self.q_smem[0:cta_rows, 0:D],
        )
        T.cuda.cta_sync()


def flash_attention_v7(
    M: int,
    N: int,
    D: int,
    *,
    warps: int | None = None,
    bc: int | None = None,
    outer_stage: int | None = None,
    inner_stage: int | None = None,
    unroll_stage2: bool | None = None,
    peel_diag: bool = True,
    schedule: str = "auto",
):
    (
        eff_warps,
        eff_bc,
        eff_outer,
        eff_inner,
        eff_unr2,
        eff_peel,
        eff_schedule,
    ) = select_v7_plan(
        M,
        N,
        D,
        warps=warps,
        bc=bc,
        outer_stage=outer_stage,
        inner_stage=inner_stage,
        unroll_stage2=unroll_stage2,
        peel_diag=peel_diag,
        schedule=schedule,
    )
    cfg = make_attn_config_v7(
        M,
        N,
        D,
        warps=eff_warps,
        bc=eff_bc,
        outer_stage=eff_outer,
        inner_stage=eff_inner,
    )
    cta_rows = cfg.cta_rows
    num_blocks = M // cta_rows
    grid_ctas = (
        num_blocks
        if eff_schedule == "lpt_grid"
        else (BLOCK_CNT if eff_schedule == "zigzag_66" else BLOCK_CNT * 2)
    )

    @T.prim_func
    def kernel(
        QGMEM: T.Buffer((M, D), "float16"),
        KGMEM: T.Buffer((N, D), "float16"),
        VGMEM: T.Buffer((N, D), "float16"),
        OGMEM: T.Buffer((M, D), "float16"),
    ):
        T.device_entry()

        bx = T.cta_id([grid_ctas])
        warp_id = T.warp_id([eff_warps])
        lane_id = T.lane_id([32])

        pool = T.SMEMPool()
        state = FlashAttnStateV7(
            cfg, pool, QGMEM, KGMEM, VGMEM, OGMEM, warp_id, lane_id
        )
        pool.commit()
        T.cuda.cta_sync()

        state.alloc_registers()

        @T.inline
        def Flash_Attention(cta_q_idx):
            kv_len = cta_q_idx + cta_rows
            main_turns = kv_len // eff_bc
            clean_turns = cta_q_idx // eff_bc
            q_idx = cta_q_idx + warp_id * Q_TILE_M

            if eff_unr2 and eff_outer == 2 and (cta_rows // eff_bc) == 2:
                # 双缓冲满装预热 (main_turns = clean_turns + 2 >= 2 恒成立)
                state.load_k_to_smem(0, 0)
                state.load_v_to_smem(0, 0)
                T.ptx.cp_async.commit_group()

                state.load_k_to_smem(1, eff_bc)
                state.load_v_to_smem(1, eff_bc)
                T.ptx.cp_async.commit_group()

                T.ptx.cp_async.wait_group(1)
                T.cuda.cta_sync()

                # 阶段 1：严格对角线左下的满块主循环（零掩码、零越界分支、双槽静态展开硬化 stage=0/1 常量偏移）
                for pair in range(clean_turns // 2):
                    # 偶数拍 (stage = 0)
                    state.mma_q_k(0)
                    state.online_softmax_fma()
                    state.mma_attn_v(0)

                    T.ptx.cp_async.wait_group(0)
                    T.cuda.cta_sync()
                    next_0 = (pair * 2 + 2) * eff_bc
                    state.load_k_to_smem(0, next_0)
                    state.load_v_to_smem(0, next_0)
                    T.ptx.cp_async.commit_group()

                    # 奇数拍 (stage = 1)
                    state.mma_q_k(1)
                    state.online_softmax_fma()
                    state.mma_attn_v(1)

                    T.ptx.cp_async.wait_group(0)
                    T.cuda.cta_sync()
                    next_1 = (pair * 2 + 3) * eff_bc
                    state.load_k_to_smem(1, next_1)
                    state.load_v_to_smem(1, next_1)
                    T.ptx.cp_async.commit_group()

                # 阶段 2：剥离出的最后 2 拍对角线边界块（已在 stage 0 / 1 就绪或在途，零新 cp.async）
                kv_d0 = clean_turns * eff_bc
                if kv_d0 < q_idx + Q_TILE_M:
                    state.mma_q_k(0)
                    state.apply_causal_mask(q_idx, kv_d0)
                    state.online_softmax_fma()
                    state.mma_attn_v(0)

                T.ptx.cp_async.wait_group(0)
                T.cuda.cta_sync()

                kv_d1 = (clean_turns + 1) * eff_bc
                if kv_d1 < q_idx + Q_TILE_M:
                    state.mma_q_k(1)
                    state.apply_causal_mask(q_idx, kv_d1)
                    state.online_softmax_fma()
                    state.mma_attn_v(1)
                # 确保所有 Warp 读完 v_smem[1] 后，尾声才向复用的 q_smem 写出 O
                T.cuda.cta_sync()
            else:
                for s in T.unroll(eff_outer):  # pyright: ignore[reportGeneralTypeIssues]
                    if s < main_turns:
                        kv_idx = s * eff_bc
                        state.load_k_to_smem(s, kv_idx)
                        state.load_v_to_smem(s, kv_idx)
                    T.ptx.cp_async.commit_group()

                T.ptx.cp_async.wait_group(eff_outer - 1)
                T.cuda.cta_sync()

                if eff_peel:
                    for i in range(clean_turns):
                        s = i % eff_outer
                        state.mma_q_k(s)
                        state.online_softmax_fma()
                        state.mma_attn_v(s)

                        T.ptx.cp_async.wait_group(eff_outer - 2)
                        T.cuda.cta_sync()

                        next_kv = i + eff_outer
                        if next_kv < main_turns:
                            state.load_k_to_smem(s, next_kv * eff_bc)
                            state.load_v_to_smem(s, next_kv * eff_bc)
                        T.ptx.cp_async.commit_group()

                    for i in range(clean_turns, main_turns):
                        s = i % eff_outer
                        kv_idx = i * eff_bc
                        if kv_idx < q_idx + Q_TILE_M:
                            state.mma_q_k(s)
                            state.apply_causal_mask(q_idx, kv_idx)
                            state.online_softmax_fma()
                            state.mma_attn_v(s)

                        T.ptx.cp_async.wait_group(eff_outer - 2)
                        T.cuda.cta_sync()

                        next_kv = i + eff_outer
                        if next_kv < main_turns:
                            state.load_k_to_smem(s, next_kv * eff_bc)
                            state.load_v_to_smem(s, next_kv * eff_bc)
                        T.ptx.cp_async.commit_group()
                else:
                    for i in range(main_turns):
                        s = i % eff_outer
                        kv_idx = i * eff_bc
                        if kv_idx < q_idx + Q_TILE_M:
                            state.mma_q_k(s)
                            if kv_idx + eff_bc > q_idx:
                                state.apply_causal_mask(q_idx, kv_idx)
                            state.online_softmax_fma()
                            state.mma_attn_v(s)

                        T.ptx.cp_async.wait_group(eff_outer - 2)
                        T.cuda.cta_sync()

                        next_kv = i + eff_outer
                        if next_kv < main_turns:
                            state.load_k_to_smem(s, next_kv * eff_bc)
                            state.load_v_to_smem(s, next_kv * eff_bc)
                        T.ptx.cp_async.commit_group()

                T.ptx.cp_async.wait_group(0)

        @T.inline
        def run_one_block(cta_row):
            state.load_q_to_smem(cta_row)
            T.ptx.cp_async.commit_group()

            state.reset_tile_state()

            T.ptx.cp_async.wait_group(0)
            T.cuda.cta_sync()
            state.load_q_to_reg()
            T.cuda.cta_sync()

            Flash_Attention(cta_row)
            state.normalize_and_store_via_smem(cta_row)

        if eff_schedule == "lpt_grid":
            block = num_blocks - 1 - bx
            run_one_block(block * cta_rows)
        else:
            for turn in range(T.ceildiv(num_blocks, grid_ctas)):
                lane_bx = T.if_then_else(turn % 2 == 0, bx, grid_ctas - 1 - bx)
                idx = turn * grid_ctas + lane_bx
                if idx < num_blocks:
                    block = num_blocks - 1 - idx
                    run_one_block(block * cta_rows)

    return kernel


# 兼容 verify_attention_v1 的入口命名
flash_attention_v1 = flash_attention_v7


def flash_attention_v7_mha(
    B: int,
    H: int,
    M: int,
    N: int,
    D: int,
    *,
    warps: int | None = None,
    bc: int | None = None,
    outer_stage: int | None = None,
    inner_stage: int | None = None,
    unroll_stage2: bool | None = None,
    peel_diag: bool = True,
    schedule: str = "auto",
):
    """四维多 Head 因果注意力入口，输入输出形状均为 (B, H, M, D)，与 PyTorch SDPA 完全同构。"""
    if B <= 0 or H <= 0:
        raise ValueError(f"Expected positive B and H, got B={B}, H={H}")

    total_heads = B * H
    (
        eff_warps,
        eff_bc,
        eff_outer,
        eff_inner,
        eff_unr2,
        eff_peel,
        eff_schedule,
    ) = select_v7_plan(
        M,
        N,
        D,
        batch_heads=total_heads,
        warps=warps,
        bc=bc,
        outer_stage=outer_stage,
        inner_stage=inner_stage,
        unroll_stage2=unroll_stage2,
        peel_diag=peel_diag,
        schedule=schedule,
    )
    cfg = make_attn_config_v7(
        M,
        N,
        D,
        warps=eff_warps,
        bc=eff_bc,
        outer_stage=eff_outer,
        inner_stage=eff_inner,
    )
    cta_rows = cfg.cta_rows
    num_blocks = M // cta_rows
    total_blocks = total_heads * num_blocks
    grid_ctas = (
        total_blocks
        if eff_schedule == "lpt_grid"
        else (BLOCK_CNT if eff_schedule == "zigzag_66" else BLOCK_CNT * 2)
    )

    @T.prim_func
    def kernel(
        QGMEM: T.Buffer((B, H, M, D), "float16"),
        KGMEM: T.Buffer((B, H, N, D), "float16"),
        VGMEM: T.Buffer((B, H, N, D), "float16"),
        OGMEM: T.Buffer((B, H, M, D), "float16"),
    ):
        T.device_entry()

        Q2D = T.decl_buffer((total_heads * M, D), "float16", data=QGMEM.data)
        K2D = T.decl_buffer((total_heads * N, D), "float16", data=KGMEM.data)
        V2D = T.decl_buffer((total_heads * N, D), "float16", data=VGMEM.data)
        O2D = T.decl_buffer((total_heads * M, D), "float16", data=OGMEM.data)

        bx = T.cta_id([grid_ctas])
        warp_id = T.warp_id([eff_warps])
        lane_id = T.lane_id([32])

        pool = T.SMEMPool()
        state = FlashAttnStateV7(
            cfg, pool, Q2D, K2D, V2D, O2D, warp_id, lane_id
        )
        pool.commit()
        T.cuda.cta_sync()

        state.alloc_registers()

        @T.inline
        def Flash_Attention_BH(kv_base, cta_q_idx):
            kv_len: T.let = cta_q_idx + cta_rows
            main_turns: T.let = kv_len // eff_bc
            clean_turns: T.let = cta_q_idx // eff_bc
            q_idx: T.let = cta_q_idx + warp_id * Q_TILE_M

            if eff_unr2 and eff_outer == 2 and (cta_rows // eff_bc) == 2:
                state.load_k_to_smem(0, kv_base)
                state.load_v_to_smem(0, kv_base)
                T.ptx.cp_async.commit_group()

                state.load_k_to_smem(1, kv_base + eff_bc)
                state.load_v_to_smem(1, kv_base + eff_bc)
                T.ptx.cp_async.commit_group()

                T.ptx.cp_async.wait_group(1)
                T.cuda.cta_sync()

                for pair in range(clean_turns // 2):
                    state.mma_q_k(0)
                    state.online_softmax_fma()
                    state.mma_attn_v(0)

                    T.ptx.cp_async.wait_group(0)
                    T.cuda.cta_sync()
                    next_0: T.let = kv_base + (pair * 2 + 2) * eff_bc
                    state.load_k_to_smem(0, next_0)
                    state.load_v_to_smem(0, next_0)
                    T.ptx.cp_async.commit_group()

                    state.mma_q_k(1)
                    state.online_softmax_fma()
                    state.mma_attn_v(1)

                    T.ptx.cp_async.wait_group(0)
                    T.cuda.cta_sync()
                    next_1: T.let = kv_base + (pair * 2 + 3) * eff_bc
                    state.load_k_to_smem(1, next_1)
                    state.load_v_to_smem(1, next_1)
                    T.ptx.cp_async.commit_group()

                kv_d0: T.let = clean_turns * eff_bc
                if kv_d0 < q_idx + Q_TILE_M:
                    state.mma_q_k(0)
                    state.apply_causal_mask(q_idx, kv_d0)
                    state.online_softmax_fma()
                    state.mma_attn_v(0)

                T.ptx.cp_async.wait_group(0)
                T.cuda.cta_sync()

                kv_d1: T.let = (clean_turns + 1) * eff_bc
                if kv_d1 < q_idx + Q_TILE_M:
                    state.mma_q_k(1)
                    state.apply_causal_mask(q_idx, kv_d1)
                    state.online_softmax_fma()
                    state.mma_attn_v(1)
                T.cuda.cta_sync()
            else:
                for s in T.unroll(eff_outer):  # pyright: ignore[reportGeneralTypeIssues]
                    if s < main_turns:
                        kv_off: T.let = kv_base + s * eff_bc
                        state.load_k_to_smem(s, kv_off)
                        state.load_v_to_smem(s, kv_off)
                    T.ptx.cp_async.commit_group()

                T.ptx.cp_async.wait_group(eff_outer - 1)
                T.cuda.cta_sync()

                if eff_peel:
                    for i in range(clean_turns):
                        s: T.let = i % eff_outer
                        state.mma_q_k(s)
                        state.online_softmax_fma()
                        state.mma_attn_v(s)

                        T.ptx.cp_async.wait_group(eff_outer - 2)
                        T.cuda.cta_sync()

                        next_kv: T.let = i + eff_outer
                        if next_kv < main_turns:
                            next_off: T.let = kv_base + next_kv * eff_bc
                            state.load_k_to_smem(s, next_off)
                            state.load_v_to_smem(s, next_off)
                        T.ptx.cp_async.commit_group()

                    for i in range(clean_turns, main_turns):
                        s: T.let = i % eff_outer
                        kv_idx: T.let = i * eff_bc
                        if kv_idx < q_idx + Q_TILE_M:
                            state.mma_q_k(s)
                            state.apply_causal_mask(q_idx, kv_idx)
                            state.online_softmax_fma()
                            state.mma_attn_v(s)

                        T.ptx.cp_async.wait_group(eff_outer - 2)
                        T.cuda.cta_sync()

                        next_kv: T.let = i + eff_outer
                        if next_kv < main_turns:
                            next_off: T.let = kv_base + next_kv * eff_bc
                            state.load_k_to_smem(s, next_off)
                            state.load_v_to_smem(s, next_off)
                        T.ptx.cp_async.commit_group()
                else:
                    for i in range(main_turns):
                        s: T.let = i % eff_outer
                        kv_idx: T.let = i * eff_bc
                        if kv_idx < q_idx + Q_TILE_M:
                            state.mma_q_k(s)
                            if kv_idx + eff_bc > q_idx:
                                state.apply_causal_mask(q_idx, kv_idx)
                            state.online_softmax_fma()
                            state.mma_attn_v(s)

                        T.ptx.cp_async.wait_group(eff_outer - 2)
                        T.cuda.cta_sync()

                        next_kv: T.let = i + eff_outer
                        if next_kv < main_turns:
                            next_off: T.let = kv_base + next_kv * eff_bc
                            state.load_k_to_smem(s, next_off)
                            state.load_v_to_smem(s, next_off)
                        T.ptx.cp_async.commit_group()

                T.ptx.cp_async.wait_group(0)

        @T.inline
        def run_one_block_bh(bh, cta_row):
            q_row_global: T.let = bh * M + cta_row
            kv_base_global: T.let = bh * N
            state.load_q_to_smem(q_row_global)
            T.ptx.cp_async.commit_group()

            state.reset_tile_state()

            T.ptx.cp_async.wait_group(0)
            T.cuda.cta_sync()
            state.load_q_to_reg()
            T.cuda.cta_sync()

            Flash_Attention_BH(kv_base_global, cta_row)
            state.normalize_and_store_via_smem(q_row_global)

        if eff_schedule == "lpt_grid":
            # Head-major 倒序派块：同一时刻全卡仅驻留 1~2 个 Head，保住 48 MiB L2 Cache 对 K/V 的复用率！
            bh: T.let = bx // num_blocks
            block: T.let = num_blocks - 1 - (bx % num_blocks)
            run_one_block_bh(bh, block * cta_rows)
        else:
            for turn in range(T.ceildiv(total_blocks, grid_ctas)):
                lane_bx: T.let = T.if_then_else(turn % 2 == 0, bx, grid_ctas - 1 - bx)
                idx: T.let = turn * grid_ctas + lane_bx
                if idx < total_blocks:
                    bh: T.let = idx // num_blocks
                    block: T.let = num_blocks - 1 - (idx % num_blocks)
                    run_one_block_bh(bh, block * cta_rows)

    return kernel


def _bench_hot(fn, warmup: int = 25, burst: int = 10, rounds: int = 9) -> float:
    import statistics
    import torch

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
    import torch
    import torch.nn.functional as F
    import tvm

    from .attn_v6 import flash_attention_v6

    shapes = [
        (1024, 1024, 128),
        (2048, 2048, 128),
        (4096, 4096, 128),
        (8192, 8192, 128),
        (16384, 16384, 128),
        (4096, 4096, 256),
        (8192, 8192, 256),
    ]

    target = tvm.target.Target({"kind": "cuda", "arch": "sm_89"}, host="llvm")
    H_BENCH = 16

    # 预先完成全部编译，避免编译期 CPU 停顿引起 GPU Boost 频率漂移
    compiled_h1 = {}
    compiled_h16 = {}
    for M, N, D in shapes:
        compiled_h1[(M, N, D)] = (
            tvm.tirx.build(
                flash_attention_v6(M, N, D, schedule="auto"),
                target=target,
                pipeline="tirx",
            ),
            tvm.tirx.build(
                flash_attention_v7(M, N, D, schedule="auto"),
                target=target,
                pipeline="tirx",
            ),
        )
        compiled_h16[(M, N, D)] = (
            tvm.tirx.build(
                flash_attention_v7_mha(1, H_BENCH, M, N, D, warps=4, bc=32),
                target=target,
                pipeline="tirx",
            ),
            tvm.tirx.build(
                flash_attention_v7_mha(1, H_BENCH, M, N, D, schedule="auto"),
                target=target,
                pipeline="tirx",
            ),
        )

    # 锁定连续负载稳态 Boost 频率
    _w = torch.randn((4096, 4096), device="cuda", dtype=torch.float16)
    for _ in range(80):
        _ = _w @ _w
    torch.cuda.synchronize()
    del _w

    print("=== 1. 严格同条件单 Head 对对比 (B=1, H=1, 完全相同输入规模) ===")
    print(
        f"{'Shape (H=1)':<18} | {'TIRx v6 (auto)':<20} | {'TIRx v7 (auto)':<20} | {'PyTorch FA2 (H=1)':<20} | {'v7 vs FA2(H=1)':<14} | {'max_err'}"
    )
    print("-" * 112)

    for M, N, D in shapes:
        mod_v6, mod_v7 = compiled_h1[(M, N, D)]
        torch.manual_seed(42)
        q = torch.randn((M, D), device="cuda", dtype=torch.float16)
        k = torch.randn((N, D), device="cuda", dtype=torch.float16)
        v = torch.randn((N, D), device="cuda", dtype=torch.float16)
        o6 = torch.empty_like(q)
        o7 = torch.full_like(q, float("nan"))

        q_dl, k_dl, v_dl, o6_dl, o7_dl = map(
            tvm.runtime.from_dlpack, (q, k, v, o6, o7)
        )
        fn_v6, fn_v7 = mod_v6["kernel"], mod_v7["kernel"]

        with torch.inference_mode():
            ref = F.scaled_dot_product_attention(
                q[None, None], k[None, None], v[None, None], is_causal=True
            )[0, 0]
            fa2_ms = _bench_hot(
                lambda: F.scaled_dot_product_attention(
                    q[None, None], k[None, None], v[None, None], is_causal=True
                )
            )

        fn_v7(q_dl, k_dl, v_dl, o7_dl)
        torch.cuda.synchronize()
        max_err = (o7.float() - ref.float()).abs().max().item()
        if not torch.isfinite(o7).all() or max_err > 5e-3:
            raise AssertionError(f"v7 H=1 failed on {(M, N, D)}: max_err={max_err}")

        v6_ms = _bench_hot(lambda: fn_v6(q_dl, k_dl, v_dl, o6_dl))
        v7_ms = _bench_hot(lambda: fn_v7(q_dl, k_dl, v_dl, o7_dl))

        flops = 2.0 * M * N * D
        tf = lambda ms: flops / (ms * 1e-3) * 1e-12
        print(
            f"{f'({M},{N},{D})':<18} "
            f"| {v6_ms*1e3:6.1f}us ({tf(v6_ms):5.2f} TF) "
            f"| {v7_ms*1e3:6.1f}us ({tf(v7_ms):5.2f} TF) "
            f"| {fa2_ms*1e3:6.1f}us ({tf(fa2_ms):5.2f} TF) "
            f"| {tf(v7_ms)/tf(fa2_ms)*100:6.1f}%        "
            f"| {max_err:.7f}",
            flush=True,
        )

    print(f"\n=== 2. 严格同条件多 Head 对决 (B=1, H={H_BENCH}, 同一份 (1,{H_BENCH},M,D) 张量) ===")
    print(
        f"{'Shape (B=1,H=16)':<18} | {'v7_mha (64x32 固定)':<22} | {'v7_mha (auto 128x64)':<22} | {'PyTorch FA2 (H=16)':<22} | {'v7(auto)/FA2':<12} | {'max_err'}"
    )
    print("-" * 116)

    for M, N, D in shapes:
        mod_64x32, mod_auto = compiled_h16[(M, N, D)]
        torch.manual_seed(42)
        qh = torch.randn((1, H_BENCH, M, D), device="cuda", dtype=torch.float16)
        kh = torch.randn((1, H_BENCH, N, D), device="cuda", dtype=torch.float16)
        vh = torch.randn((1, H_BENCH, N, D), device="cuda", dtype=torch.float16)
        oh_32 = torch.full_like(qh, float("nan"))
        oh_au = torch.full_like(qh, float("nan"))

        qd, kd, vd, od32, odau = map(
            tvm.runtime.from_dlpack, (qh, kh, vh, oh_32, oh_au)
        )
        fn_32, fn_au = mod_64x32["kernel"], mod_auto["kernel"]

        with torch.inference_mode():
            ref_h = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
            fa2_tot_ms = _bench_hot(
                lambda: F.scaled_dot_product_attention(qh, kh, vh, is_causal=True),
                warmup=10,
                burst=5,
                rounds=7,
            )

        fn_32(qd, kd, vd, od32)
        fn_au(qd, kd, vd, odau)
        torch.cuda.synchronize()
        err32 = (oh_32.float() - ref_h.float()).abs().max().item()
        errau = (oh_au.float() - ref_h.float()).abs().max().item()
        max_err = max(err32, errau)
        if not torch.isfinite(oh_32).all() or not torch.isfinite(oh_au).all() or max_err > 5e-3:
            raise AssertionError(f"v7_mha H=16 failed on {(M, N, D)}: max_err={max_err}")

        ms_32 = _bench_hot(lambda: fn_32(qd, kd, vd, od32), warmup=10, burst=5, rounds=7)
        ms_au = _bench_hot(lambda: fn_au(qd, kd, vd, odau), warmup=10, burst=5, rounds=7)

        tot_flops = 2.0 * H_BENCH * M * N * D
        tf = lambda ms: tot_flops / (ms * 1e-3) * 1e-12
        print(
            f"{f'({M},{N},{D})':<18} "
            f"| {ms_32:6.3f}ms ({tf(ms_32):5.2f} TF) "
            f"| {ms_au:6.3f}ms ({tf(ms_au):5.2f} TF) "
            f"| {fa2_tot_ms:6.3f}ms ({tf(fa2_tot_ms):5.2f} TF) "
            f"| {tf(ms_au)/tf(fa2_tot_ms)*100:6.1f}%      "
            f"| {max_err:.7f}",
            flush=True,
        )


"""
================================================================================
v7 (FMA 融合 Softmax + 两阶段静态对角剥离 & 双拍展开 + 128x64 8-Warp 共享 K/V + 多 Head) 实测记录
硬件环境：NVIDIA GeForce RTX 4070 Ti SUPER (66 SMs, SM89 / Ada, 同机 cuBLAS 纯 GEMM 实测峰值 93.88 TF)
================================================================================

1. 严格同条件单 Head 对决 (B=1, H=1, 相同输入规模)
   Shape (H=1)        | TIRx v6 (auto)       | TIRx v7 (auto)       | PyTorch FA2 (H=1)    | v7 / FA2(H=1) | max_err
   -------------------+----------------------+----------------------+----------------------+---------------+----------
   (1024,1024,128)    |   31.8us ( 8.45 TF)  |   28.8us ( 9.33 TF)  |   23.5us (11.40 TF)  |     81.8%     | 0.0004883
   (2048,2048,128)    |   61.3us (17.51 TF)  |   54.9us (19.58 TF)  |   33.6us (31.97 TF)  |     61.2%     | 0.0004883
   (4096,4096,128)    |  121.6us (35.33 TF)  |  107.7us (39.88 TF)  |   95.7us (44.87 TF)  |     88.9%     | 0.0004883
   (8192,8192,128)    |  243.9us (70.43 TF)  |  223.4us (76.89 TF)  |  311.7us (55.12 TF)  |    139.5%     | 0.0004883
   (16384,16384,128)  |  852.1us (80.65 TF)  |  767.8us (89.50 TF)  | 1057.4us (64.99 TF)  |    137.7%     | 0.0004883
   (4096,4096,256)    |  234.3us (36.66 TF)  |  236.2us (36.36 TF)  |  180.8us (47.50 TF)  |     76.5%     | 0.0004883
   (8192,8192,256)    |  464.9us (73.91 TF)  |  459.9us (74.71 TF)  |  617.5us (55.65 TF)  |    134.3%     | 0.0004883

2. 严格同条件多 Head 对决 (B=1, H=16, 同一份 (1, 16, M, D) 四维张量)
   Shape (B=1,H=16)   | v7_mha (64x32 固定)  | v7_mha (auto)        | PyTorch FA2 (H=16)   | v7(auto)/FA2  | max_err
   -------------------+----------------------+----------------------+----------------------+---------------+----------
   (1024,1024,128)    |  0.077ms (56.07 TF)  |  0.077ms (56.07 TF)  |  0.081ms (52.81 TF)  |    106.2%     | 0.0004883
   (2048,2048,128)    |  0.246ms (69.73 TF)  |  0.246ms (69.73 TF)  |  0.250ms (68.72 TF)  |    101.5%     | 0.0004883
   (4096,4096,128)    |  0.874ms (78.66 TF)  |  0.874ms (78.66 TF)  |  0.885ms (77.64 TF)  |    101.3%     | 0.0009766
   (8192,8192,128)    |  3.330ms (82.54 TF)  |  3.093ms (88.88 TF)  |  3.319ms (82.82 TF)  |    107.3%     | 0.0004883
   (16384,16384,128)  | 12.894ms (85.27 TF)  | 12.178ms (90.29 TF)  | 12.795ms (85.93 TF)  |    105.1%     | 0.0004883
   (4096,4096,256)    |  1.852ms (74.23 TF)  |  1.842ms (74.62 TF)  |  1.798ms (76.45 TF)  |     97.6%     | 0.0009766
   (8192,8192,256)    |  7.210ms (76.25 TF)  |  7.201ms (76.34 TF)  |  6.770ms (81.20 TF)  |     94.0%     | 0.0004883
"""
