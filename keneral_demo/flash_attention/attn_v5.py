"""
v5: 扩大 Bc (K/V 分块高度从 8 扩展到 16 / 32 / 64，默认 32)，
采用 T.cta.copy_async + T.warp.copy (ldmatrix / ldmatrix.trans) + T.warp.gemm (全满吞吐 m16n8k16)。
"""

from dataclasses import dataclass

from tvm.backend.cuda.tile_primitive.tma_utils import SwizzleMode, mma_shared_layout
from tvm.tirx import script as T
from tvm.tirx.layout import Layout, R, S, TileLayout, laneid

BLOCK_CNT = 66
WARP_PER_CTA = 4

MMA_M = 16
MMA_N = 8
MMA_K = 16

Q_TILE_M = 16
BC_DEFAULT = 32  # K/V 每次迭代分块行数 (要求为 16 的倍数：16 / 32 / 64)
CTA_ROWS = WARP_PER_CTA * Q_TILE_M

OUTER_STAGE = 2  # Bc=32 时推荐 S=2 (32 KiB, 3 CTA/SM) 或 S=3 (48 KiB, 2 CTA/SM)
INNER_STAGE = 2  # SMEM -> Reg 双缓冲级数


@dataclass(frozen=True)
class AttnConfigV5:
    M: int
    N: int
    D: int
    bc: int
    nb: int  # bc // 8  (QK^T 在 N 维包含的 m16n8 子块数)
    kb: int  # bc // 16 (P@V  在 K 维包含的 k16 归约子块数)
    cols_per_lane: int  # 2 * nb (每个线程在单行上持有的 QK/P 分数个数)
    softmax_scale: float
    q_tiles: int  # D // 16
    res_tiles: int  # D // 8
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


def make_attn_config_v5(
    M: int,
    N: int,
    D: int,
    bc: int = BC_DEFAULT,
    outer_stage: int = OUTER_STAGE,
    inner_stage: int = INNER_STAGE,
) -> AttnConfigV5:
    """校验输入形状并构造参数化 Bc (16 的倍数) 所需的全部 SMEM 与寄存器布局。"""
    if bc <= 0 or bc % MMA_K != 0 or CTA_ROWS % bc != 0:
        raise ValueError(
            f"Expected bc in {{16, 32, 64}} (multiple of 16 dividing 64), got bc={bc}"
        )
    if M <= 0 or M % CTA_ROWS or N < M or N % bc or D <= 0 or D % 128:
        raise ValueError(
            f"Expected M divisible by 64, N >= M divisible by bc={bc}, and D divisible by 128"
        )

    q_tiles = D // MMA_K
    res_tiles = D // MMA_N
    nb = bc // MMA_N
    kb = bc // MMA_K
    cols_per_lane = 2 * nb

    # --- 1. 共享内存 Swizzle 布局 ---
    q_smem_layout = mma_shared_layout(
        "float16", SwizzleMode.SWIZZLE_128B_ATOM, [CTA_ROWS, D]
    )
    k_smem_layout = mma_shared_layout(
        "float16", SwizzleMode.SWIZZLE_128B_ATOM, [outer_stage, bc, D]
    )
    v_smem_layout = mma_shared_layout(
        "float16", SwizzleMode.SWIZZLE_128B_ATOM, [outer_stage, bc, D]
    )

    # --- 2. 寄存器片段布局（均已对齐 T.warp.copy(ldstmatrix) 与 T.warp.gemm(m16n8k16)） ---
    q_layout = TileLayout(
        S[(2, 8, q_tiles, 2, 4, 2) : (2, 4 @ laneid, 8, 4, 1 @ laneid, 1)],
    )
    res_layout = TileLayout(
        S[(2, 8, res_tiles, 4, 2) : (2, 4 @ laneid, 4, 1 @ laneid, 1)],
    )
    # K 单步片段 [inner_stage, bc, 16]：含 nb 个 [8, 16] 子块
    k_layout = TileLayout(
        S[(inner_stage, nb, 8, 2, 4, 2) : (4 * nb, 4, 4 @ laneid, 2, 1 @ laneid, 1)]
    )
    # V 单步片段 [inner_stage, bc, 8]：含 kb 个 [16, 8] 转置子块 (自动生成 ldmatrix.trans)
    v_layout = TileLayout(
        S[(inner_stage, kb, 2, 4, 2, 8) : (4 * kb, 4, 2, 1 @ laneid, 1, 4 @ laneid)]
    )
    # QK (float32) 与 Attn P (float16) 共用同一布局 [16, bc]：
    # 本地视图 .local(2, cols_per_lane) 按行分组：
    #   r in {0, 1}          -> 行偏移 q_row = (lane_id // 4) + r * 8
    #   j in 0..cols_per_lane -> 列偏移 k_col = (j // 2) * 8 + (lane_id % 4) * 2 + (j % 2)
    qk_layout = TileLayout(
        S[(2, 8, nb, 4, 2) : (cols_per_lane, 4 @ laneid, 2, 1 @ laneid, 1)]
    )
    attn_tile_layout = qk_layout

    row_stat_layout = TileLayout(S[(2, 8) : (1, 4 @ laneid)] + R[4 : 1 @ laneid])

    return AttnConfigV5(
        M=M,
        N=N,
        D=D,
        bc=bc,
        nb=nb,
        kb=kb,
        cols_per_lane=cols_per_lane,
        softmax_scale=D**-0.5,
        q_tiles=q_tiles,
        res_tiles=res_tiles,
        q_smem_layout=q_smem_layout,
        k_smem_layout=k_smem_layout,
        v_smem_layout=v_smem_layout,
        q_layout=q_layout,
        k_layout=k_layout,
        v_layout=v_layout,
        qk_layout=qk_layout,
        attn_tile_layout=attn_tile_layout,
        res_layout=res_layout,
        row_stat_layout=row_stat_layout,
    )


@T.meta_class
class FlashAttnState:
    """v5 状态封装：参数化 Bc + Q/KV 共享内存分时复用 + T.warp.gemm 寄存器布局。"""

    def __init__(
        self,
        cfg: AttnConfigV5,
        pool: T.SMEMPool,
        qgmem,
        kgmem,
        vgmem,
        ogmem,
        warp_id,
        lane_id,
        outer_stage: int = OUTER_STAGE,
        inner_stage: int = INNER_STAGE,
    ):
        self.cfg = cfg
        self.qgmem = qgmem
        self.kgmem = kgmem
        self.vgmem = vgmem
        self.ogmem = ogmem
        self.warp_id = warp_id
        self.lane_id = lane_id
        self.outer_stage = outer_stage
        self.inner_stage = inner_stage

        # --- SMEM 分配：k_smem + v_smem 与 q_smem 分时共享同一段物理偏移 ---
        base_offset = pool.offset
        self.k_smem = pool.alloc(
            [outer_stage, cfg.bc, cfg.D],
            "float16",
            layout=cfg.k_smem_layout,
        )
        self.v_smem = pool.alloc(
            [outer_stage, cfg.bc, cfg.D],
            "float16",
            layout=cfg.v_smem_layout,
        )
        kv_end_offset = pool.offset

        pool.move_base_to(base_offset)
        self.q_smem = pool.alloc(
            [CTA_ROWS, cfg.D],
            "float16",
            layout=cfg.q_smem_layout,
        )
        pool.move_base_to(max(kv_end_offset, pool.offset))

    def alloc_registers(self):
        """在 pool.commit() 之后分配全部寄存器片段与本地标量视图（无需 uint32 ptr 视图）。"""
        cfg = self.cfg

        self.q = T.alloc_local(
            (Q_TILE_M, cfg.D), "float16", layout=cfg.q_layout, align=4
        )

        self.res = T.alloc_local(
            (Q_TILE_M, cfg.D), "float32", layout=cfg.res_layout, align=4
        )
        self.res_local = self.res.local(cfg.res_tiles, 4)

        self.k = T.alloc_local(
            (self.inner_stage, cfg.bc, MMA_K), "float16", layout=cfg.k_layout, align=4
        )
        self.v = T.alloc_local(
            (self.inner_stage, cfg.bc, MMA_N), "float16", layout=cfg.v_layout, align=4
        )

        # QK 分数 [16, bc] (float32) 与 Attn P [16, bc] (float16)
        # 本地视图形状均为 (2, cfg.cols_per_lane)：第 0 维是当前线程负责的 2 行，第 1 维是该行的 2*nb 个列元素
        self.qk = T.alloc_local(
            (MMA_M, cfg.bc), "float32", layout=cfg.qk_layout, align=4
        )
        self.qk_local = self.qk.local(2, cfg.cols_per_lane)

        self.attn = T.alloc_local(
            (MMA_M, cfg.bc), "float16", layout=cfg.attn_tile_layout, align=4
        )
        self.attn_local = self.attn.local(2, cfg.cols_per_lane)

        # Online Softmax 行统计量
        self.qk_row_max = T.alloc_local(
            (Q_TILE_M, 1), "float32", layout=cfg.row_stat_layout, align=4
        )
        self.qk_row_max_local = self.qk_row_max.local()

        self.qk_row_max_diff = T.alloc_local(
            (Q_TILE_M, 1), "float32", layout=cfg.row_stat_layout, align=4
        )
        self.qk_row_max_diff_local = self.qk_row_max_diff.local(2)

        self.curr_qk_row_max = T.alloc_local(
            (Q_TILE_M, 1), "float32", layout=cfg.row_stat_layout, align=4
        )
        self.curr_qk_row_max_local = self.curr_qk_row_max.local(2)

        self.qk_row_sum = T.alloc_local(
            (Q_TILE_M, 1), "float32", layout=cfg.row_stat_layout, align=4
        )
        self.qk_row_sum_local = self.qk_row_sum.local()

    # =========================================================================
    # 已就绪的基础搬运与收尾原语
    # =========================================================================

    @T.inline
    def reset_tile_state(self):
        for i in T.unroll(2):  # pyright: ignore[reportGeneralTypeIssues]
            self.qk_row_max_local[i] = T.float32(float("-inf"))
            self.qk_row_sum_local[i] = T.float32(0.0)
        for tile in T.unroll(
            self.cfg.res_tiles
        ):  # pyright: ignore[reportGeneralTypeIssues]
            for i in T.unroll(4):  # pyright: ignore[reportGeneralTypeIssues]
                self.res_local[tile, i] = T.float32(0.0)

    @T.inline
    def load_q_to_smem(self, cta_row):
        T.cta.copy_async(
            self.q_smem[0:CTA_ROWS, 0 : self.cfg.D],
            self.qgmem[cta_row : cta_row + CTA_ROWS, 0 : self.cfg.D],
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
    def normalize_res(self):
        alpha_0 = 1 / self.qk_row_sum_local[0]
        alpha_1 = 1 / self.qk_row_sum_local[1]
        for i in T.unroll(
            self.cfg.res_tiles
        ):  # pyright: ignore[reportGeneralTypeIssues]
            self.res_local[i, 0] *= alpha_0
            self.res_local[i, 1] *= alpha_0
            self.res_local[i, 2] *= alpha_1
            self.res_local[i, 3] *= alpha_1

    @T.inline
    def store_res_to_gmem(self, warp_row):
        for tile in T.unroll(
            self.cfg.res_tiles
        ):  # pyright: ignore[reportGeneralTypeIssues]
            for i in T.unroll(4):  # pyright: ignore[reportGeneralTypeIssues]
                row = warp_row + self.lane_id // 4 + (i // 2) * 8
                col = tile * MMA_N + (self.lane_id % 4) * 2 + i % 2
                self.ogmem[row, col] = T.float16(self.res_local[tile, i])

    # =========================================================================
    # TODO: 待实现的 4 个核心计算原语（扩大 Bc 后升级版）
    # =========================================================================

    @T.inline
    def mma_q_k(self, out_stage):
        """TODO 1: 计算 Q[16, D] @ K[bc, D]^T -> self.qk[16, bc]。"""
        # pass
        bc = T.meta_var(self.cfg.bc)
        T.warp.zero(self.qk[0:MMA_M, 0:bc])

        for s in T.unroll(self.inner_stage - 1):
            if s < self.cfg.q_tiles:
                T.warp.copy(
                    self.k[s, 0:bc, 0:MMA_K],
                    self.k_smem[out_stage, 0:bc, (s * MMA_K) : ((s + 1) * MMA_K)],
                    dispatch="ldstmatrix",
                )
        for ki in T.unroll(self.cfg.q_tiles):
            pre_k: T.let = ki + self.inner_stage - 1
            pre_s: T.let = pre_k % self.inner_stage

            if pre_k < self.cfg.q_tiles:
                T.warp.copy(
                    self.k[pre_s, 0:bc, 0:MMA_K],
                    self.k_smem[
                        out_stage, 0:bc, (pre_k * MMA_K) : ((pre_k + 1) * MMA_K)
                    ],
                    dispatch="ldstmatrix",
                )

            s: T.let = ki % self.inner_stage
            T.warp.gemm(
                self.qk[0:MMA_M, 0:bc],
                self.q[0:MMA_M, (ki * MMA_K) : (ki + 1) * MMA_K],
                self.k[s, 0:bc, 0:MMA_K],
                self.qk[0:MMA_M, 0:bc],
                transpose_B=True,
                beta=1.0,
            )

    @T.inline
    def mma_attn_v(self, out_stage):
        """TODO 4: 计算 RES[16, D] += P[16, bc] @ V[bc, D]（升级为满吞吐 m16n8k16！）。
        提示：
        - 沿 n in T.unroll(self.cfg.res_tiles) 双缓冲预取：
          T.warp.copy(self.v[s, 0:bc, 0:MMA_N], self.v_smem[out_stage, 0:bc, (n*MMA_N):((n+1)*MMA_N)], dispatch="ldstmatrix")
        - 调用 T.warp.gemm(
              self.res[0:MMA_M, (n*MMA_N):((n+1)*MMA_N)],
              self.attn[0:MMA_M, 0:bc],
              self.v[s, 0:bc, 0:MMA_N],
              self.res[0:MMA_M, (n*MMA_N):((n+1)*MMA_N)],
              beta=1.0,
          )
        """
        # pass
        bc = T.meta_var(self.cfg.bc)
        kv_tiles = T.meta_var(bc // MMA_K)

        T.warp.zero(self.cfg.bc)

        for s in T.unroll(self.inner_stage - 1):
            if s < self.cfg.q_tiles:
                T.warp.copy(
                    self.v[s, 0:bc, 0:MMA_K],
                    self.v_smem[out_stage, 0:bc, (s * MMA_K) : ((s + 1) * MMA_K)],
                    dispatch="ldstmatrix",
                )

    @T.inline
    def causal_mask(self, q_idx, kv_idx):
        """TODO 2: 对跨越对角线的块施加 causal mask (q_ < k_ 时置 -inf)。
        提示：self.qk_local 的形状是 (2, self.cfg.cols_per_lane)：
        - r in T.unroll(2):                     q_ = q_idx + (self.lane_id // 4) + r * 8
        - j in T.unroll(self.cfg.cols_per_lane): k_ = kv_idx + (j // 2) * 8 + (self.lane_id % 4) * 2 + (j % 2)
        """
        # pass

    @T.inline
    def online_softmax(self):
        """TODO 3: Online Softmax 更新并写入 self.attn_local[r, j] = T.float16(self.qk_local[r, j])。
        提示：
        - 与 attn_common.py 逻辑完全一致，区别仅在于线程内每行有 cols_per_lane (= 2 * nb) 个元素而非 2 个；
        - 先对每行 r 的 cols_per_lane 个元素乘 softmax_scale 并求线程内局部 max -> 4-lane shuffle_xor 求整行 max；
        - 更新 qk_row_max_local[r]、按 alpha 重缩放 qk_row_sum_local[r] 与 res_local；
        - 对每行 cols_per_lane 个元素算 exp(x - row_max) 并求线程内局部和 -> 4-lane shuffle_xor 累加到 qk_row_sum_local[r]；
        - 最后逐元素转为 float16 存入 self.attn_local[r, j]。
        """
        # pass
