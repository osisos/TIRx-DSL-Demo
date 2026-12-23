"""FlashAttention 通用分块配置、寄存器/共享内存布局与核心计算原语。

将底层 TileLayout、寄存器视图分配、cp.async 搬运、内层 ldmatrix+MMA 流水线与
Online Softmax 封装到 ``FlashAttnState`` (@T.meta_class) 中，使各版本算子文件只需关注
外层流水线调度与同步机制。
"""

from dataclasses import dataclass

from tvm.backend.cuda.tile_primitive.tma_utils import SwizzleMode, mma_shared_layout
from tvm.tirx import script as T
from tvm.tirx.layout import Layout, R, S, TileLayout, laneid

BLOCK_CNT = 66
WARP_PER_CTA = 4

MMA_M = 16
MMA_K = 16
MMA_N = 8

Q_TILE_M = 16
K_TILE_N = 8
V_TILE_N = 8
CTA_ROWS = WARP_PER_CTA * Q_TILE_M

OUTER_STAGE = 2  # K/V 从全局内存到共享内存的缓冲级数
INNER_STAGE = 2  # K/V 从共享内存到寄存器的缓冲级数


@dataclass(frozen=True)
class AttnConfig:
    M: int
    N: int
    D: int
    softmax_scale: float
    q_tiles: int
    res_tiles: int
    q_reg_cp_turns: int
    q_layout: TileLayout
    k_smem_layout: Layout
    v_smem_layout: Layout
    res_layout: TileLayout
    k_layout: TileLayout
    v_layout: TileLayout
    qk_layout: TileLayout
    row_stat_layout: TileLayout
    attn_tile_layout: TileLayout


def make_attn_config(
    M: int,
    N: int,
    D: int,
    outer_stage: int = OUTER_STAGE,
    inner_stage: int = INNER_STAGE,
) -> AttnConfig:
    """校验输入形状并构造 FlashAttention 所需的全部共享内存与寄存器布局。"""
    if M <= 0 or M % CTA_ROWS or N < M or N % K_TILE_N or D <= 0 or D % 128:
        raise ValueError(
            "Expected positive M divisible by 64, N >= M divisible by 8, and positive D divisible by 128"
        )

    q_tiles = D // MMA_K
    res_tiles = D // MMA_N
    q_reg_per_thread = (D * Q_TILE_M * 2) // (32 * 4)
    q_reg_cp_turns = q_reg_per_thread // 4

    q_layout = TileLayout(
        S[(2, 8, q_tiles, 2, 4, 2) : (2, 4 @ laneid, 8, 4, 1 @ laneid, 1)],
    )
    k_smem_layout = mma_shared_layout(
        "float16",
        SwizzleMode.SWIZZLE_128B_ATOM,
        [outer_stage, K_TILE_N, D],
    )
    v_smem_layout = mma_shared_layout(
        "float16",
        SwizzleMode.SWIZZLE_128B_ATOM,
        [outer_stage, V_TILE_N, D],
    )
    res_layout = TileLayout(
        S[(2, 8, res_tiles, 4, 2) : (2, 4 @ laneid, 4, 1 @ laneid, 1)],
    )
    k_layout = TileLayout(
        S[(inner_stage, 8, 2, 4, 2) : (4, 4 @ laneid, 2, 1 @ laneid, 1)]
    )
    v_layout = TileLayout(S[(inner_stage, 4, 2, 8) : (2, 1 @ laneid, 1, 4 @ laneid)])
    qk_layout = TileLayout(S[(2, 8, 4, 2) : (2, 4 @ laneid, 1 @ laneid, 1)])
    # 同一行的元素分布在相邻 4 个 lane，逐行规约结果在组内复制。
    row_stat_layout = TileLayout(S[(2, 8) : (1, 4 @ laneid)] + R[4 : 1 @ laneid])
    attn_tile_layout = TileLayout(S[(2, 8, 4, 2) : (2, 4 @ laneid, 1 @ laneid, 1)])

    return AttnConfig(
        M=M,
        N=N,
        D=D,
        softmax_scale=D**-0.5,
        q_tiles=q_tiles,
        res_tiles=res_tiles,
        q_reg_cp_turns=q_reg_cp_turns,
        q_layout=q_layout,
        k_smem_layout=k_smem_layout,
        v_smem_layout=v_smem_layout,
        res_layout=res_layout,
        k_layout=k_layout,
        v_layout=v_layout,
        qk_layout=qk_layout,
        row_stat_layout=row_stat_layout,
        attn_tile_layout=attn_tile_layout,
    )


@T.inline
def wait_phase(bar, p):
    """自旋等待 mbarrier 完成当前 parity 阶段。"""
    while T.ptx.mbarrier_test_wait_parity(bar, p) == 0:
        T.evaluate(0)


@T.meta_class
class FlashAttnState:
    """封装 K/V 共享内存、线程寄存器片段及单步搬运/MMA/Online Softmax 计算原语。"""

    def __init__(
        self,
        cfg: AttnConfig,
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

        self.k_smem = pool.alloc(
            [outer_stage, K_TILE_N, cfg.D],
            "float16",
            layout=cfg.k_smem_layout,
        )
        self.v_smem = pool.alloc(
            [outer_stage, V_TILE_N, cfg.D],
            "float16",
            layout=cfg.v_smem_layout,
        )

    def alloc_registers(self):
        """在 pool.commit() 之后分配常驻寄存器与中间累加片段。"""
        cfg = self.cfg

        self.q = T.alloc_local(
            (Q_TILE_M, cfg.D), "float16", layout=cfg.q_layout, align=4
        )
        self.q_local = self.q.local(cfg.q_reg_cp_turns, 8)
        self.q_cp_view = self.q_local.view("uint32")

        self.res = T.alloc_local(
            (Q_TILE_M, cfg.D), "float32", layout=cfg.res_layout, align=4
        )
        self.res_local = self.res.local(cfg.res_tiles, 4)

        self.k = T.alloc_local(
            (self.inner_stage, K_TILE_N, MMA_K),
            "float16",
            layout=cfg.k_layout,
            align=4,
        )
        self.k_local = self.k.local(self.inner_stage, 4)
        self.k_b32_view = self.k_local.view("uint32")

        self.v = T.alloc_local(
            (self.inner_stage, V_TILE_N, MMA_N),
            "float16",
            layout=cfg.v_layout,
            align=4,
        )
        self.v_local = self.v.local(self.inner_stage, 2)
        self.v_b32_view = self.v_local.view("uint32")

        self.qk = T.alloc_local(
            (MMA_M, MMA_N), "float32", layout=cfg.qk_layout, align=4
        )
        self.qk_local_view = self.qk.local(4)
        self.qk_acc_view = self.qk.local(4)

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

        self.attn = T.alloc_local(
            (MMA_M, MMA_N), "float16", layout=cfg.attn_tile_layout, align=4
        )
        self.attn_local = self.attn.local(4)
        self.attn_b32_view = self.attn_local.view("uint32")

    @T.inline
    def reset_tile_state(self):
        """重置单个 Q tile 的 online softmax 统计量与输出累加器。"""
        for i in T.unroll(2):  # pyright: ignore[reportGeneralTypeIssues]
            self.qk_row_max_local[i] = T.float32(float("-inf"))
            self.qk_row_sum_local[i] = T.float32(0.0)
        for tile in T.unroll(
            self.cfg.res_tiles
        ):  # pyright: ignore[reportGeneralTypeIssues]
            for i in T.unroll(4):  # pyright: ignore[reportGeneralTypeIssues]
                self.res_local[tile, i] = T.float32(0.0)

    @T.inline
    def load_q_to_reg(self, warp_row):
        """将当前 warp 负责的 Q tile [16, D] 直接加载到常驻寄存器。"""
        for tile in T.unroll(
            self.cfg.q_tiles
        ):  # pyright: ignore[reportGeneralTypeIssues]
            for i in T.unroll(8):  # pyright: ignore[reportGeneralTypeIssues]
                row = warp_row + self.lane_id // 4 + (i // 2 % 2) * 8
                col = tile * MMA_K + (i // 4) * 8 + (self.lane_id % 4) * 2 + i % 2
                self.q_local[tile, i] = self.qgmem[row, col]

    @T.inline
    def store_res_to_gmem(self, warp_row):
        """将归一化后的 FP32 输出累加器转为 FP16 写回全局内存。"""
        for tile in T.unroll(
            self.cfg.res_tiles
        ):  # pyright: ignore[reportGeneralTypeIssues]
            for i in T.unroll(4):  # pyright: ignore[reportGeneralTypeIssues]
                row = warp_row + self.lane_id // 4 + (i // 2) * 8
                col = tile * MMA_N + (self.lane_id % 4) * 2 + i % 2
                self.ogmem[row, col] = T.float16(self.res_local[tile, i])

    @T.inline
    def load_k_to_smem(self, stage, row_offset):
        """CTA 内 4 个 warp 协作通过 cp.async 搬运一个 K tile [8, D] 到共享内存。"""
        turns = T.meta_var((K_TILE_N * self.cfg.D * 2) // (4 * 32 * 16))
        per_turn_elements = (4 * 32 * 16) // 2

        for i in T.unroll(turns):  # pyright: ignore[reportGeneralTypeIssues]
            idx = i * per_turn_elements + (self.warp_id * 32 + self.lane_id) * 8
            row = idx // self.cfg.D
            col = idx % self.cfg.D
            T.ptx.cp_async(
                self.k_smem.ptr_to([stage, row, col]),
                self.kgmem.ptr_to([row_offset + row, col]),
                16,
            )

    @T.inline
    def load_v_to_smem(self, stage, row_offset):
        """CTA 内 4 个 warp 协作通过 cp.async 搬运一个 V tile [8, D] 到共享内存。"""
        turns = T.meta_var((V_TILE_N * self.cfg.D * 2) // (4 * 32 * 16))
        per_turn_elements = (4 * 32 * 16) // 2

        for i in T.unroll(turns):  # pyright: ignore[reportGeneralTypeIssues]
            idx = i * per_turn_elements + (self.warp_id * 32 + self.lane_id) * 8
            row = idx // self.cfg.D
            col = idx % self.cfg.D
            T.ptx.cp_async(
                self.v_smem.ptr_to([stage, row, col]),
                self.vgmem.ptr_to([row_offset + row, col]),
                16,
            )

    @T.inline
    def mma_q_k(self, out_stage):
        """内层双缓冲 ldmatrix + mma.m16n8k16 计算 Q_tile @ K_tile^T ([16, 8])。"""
        for i in T.unroll(4):  # pyright: ignore[reportGeneralTypeIssues]
            self.qk_local_view[i] = T.float32(0.0)

        for s in T.unroll(
            self.inner_stage - 1
        ):  # pyright: ignore[reportGeneralTypeIssues]
            if s < self.cfg.q_tiles:
                T.warp.copy(
                    self.k[s, 0:8, 0:MMA_K],
                    self.k_smem[out_stage, 0:8, (s * MMA_K) : ((s + 1) * MMA_K)],
                    dispatch="ldstmatrix",
                )

        for ki in T.unroll(
            self.cfg.q_tiles
        ):  # pyright: ignore[reportGeneralTypeIssues]
            pre_k: T.let = ki + self.inner_stage - 1
            pre_s: T.let = pre_k % self.inner_stage

            if pre_k < self.cfg.q_tiles:
                T.warp.copy(
                    self.k[pre_s, 0:8, 0:MMA_K],
                    self.k_smem[
                        out_stage, 0:8, (pre_k * MMA_K) : ((pre_k + 1) * MMA_K)
                    ],
                    dispatch="ldstmatrix",
                )

            s: T.let = ki % self.inner_stage
            c_ptrs = [self.qk_acc_view.ptr_to([i]) for i in range(4)]
            q_ptrs = [self.q_cp_view.ptr_to([ki, i]) for i in range(4)]
            k_ptrs = [self.k_b32_view.ptr_to([s, i]) for i in range(2)]

            T.ptx.mma(
                "m16n8k16",
                "row",
                "col",
                "float32",
                "float16",
                "float16",
                "float32",
                c_ptrs,
                q_ptrs,
                k_ptrs,
                c_ptrs,
            )

    @T.inline
    def causal_mask(self, q_idx, kv_idx):
        """对跨越下三角对角线的 QK 分数块逐元素施加 causal mask (k <= q)。"""
        k_base_offset = (self.lane_id % 4) * 2
        q_base = self.lane_id // 4
        for i in T.unroll(4):  # pyright: ignore[reportGeneralTypeIssues]
            q_ = q_idx + q_base + (i // 2) * 8
            k_ = kv_idx + k_base_offset + i % 2
            if q_ < k_:
                self.qk_acc_view[i] = T.float32(float("-inf"))

    @T.inline
    def online_softmax(self):
        """更新逐行 max/sum，按 exp(m_old - m_new) 重缩放已有输出，并生成 FP16 P 片段。"""
        for i in T.unroll(4):  # pyright: ignore[reportGeneralTypeIssues]
            self.qk_acc_view[i] *= T.float32(self.cfg.softmax_scale)

        for i in T.unroll(2):  # pyright: ignore[reportGeneralTypeIssues]
            self.curr_qk_row_max_local[i] = T.max(
                self.qk_acc_view[i * 2], self.qk_acc_view[i * 2 + 1]
            )

        for st in T.unroll(2):  # pyright: ignore[reportGeneralTypeIssues]
            for i in T.unroll(2):  # pyright: ignore[reportGeneralTypeIssues]
                self.curr_qk_row_max_local[i] = T.max(
                    self.curr_qk_row_max_local[i],
                    T.tvm_warp_shuffle_xor(
                        T.uint32(0xFFFFFFFF),
                        self.curr_qk_row_max_local[i],
                        1 << st,
                        4,
                        32,
                    ),
                )

        for i in T.unroll(2):  # pyright: ignore[reportGeneralTypeIssues]
            z = self.curr_qk_row_max_local[i] - self.qk_row_max_local[i]
            self.qk_row_max_diff_local[i] = T.max(T.float32(0.0), z)
            self.qk_row_max_local[i] = T.max(
                self.qk_row_max_local[i], self.curr_qk_row_max_local[i]
            )

        for r in T.unroll(2):  # pyright: ignore[reportGeneralTypeIssues]
            alpha = T.exp(-self.qk_row_max_diff_local[r])
            self.qk_row_sum_local[r] *= alpha
            for i in T.unroll(
                self.cfg.res_tiles
            ):  # pyright: ignore[reportGeneralTypeIssues]
                self.res_local[i, r * 2] *= alpha
                self.res_local[i, r * 2 + 1] *= alpha

        for i in T.unroll(4):  # pyright: ignore[reportGeneralTypeIssues]
            self.qk_acc_view[i] = T.exp(
                self.qk_acc_view[i] - self.qk_row_max_local[i // 2]
            )

        for i in T.unroll(2):  # pyright: ignore[reportGeneralTypeIssues]
            s = self.qk_acc_view[i * 2] + self.qk_acc_view[i * 2 + 1]
            for j in T.unroll(2):  # pyright: ignore[reportGeneralTypeIssues]
                s = s + T.tvm_warp_shuffle_xor(
                    T.uint32(0xFFFFFFFF),
                    s,
                    1 << j,
                    4,
                    32,
                )
            self.qk_row_sum_local[i] += s

        for i in T.unroll(4):  # pyright: ignore[reportGeneralTypeIssues]
            self.attn_local[i] = T.float16(self.qk_acc_view[i])

    @T.inline
    def mma_attn_v(self, out_stage):
        """内层双缓冲 ldmatrix + mma.m16n8k8 计算 RES += P_tile @ V_tile ([16, D])。"""
        for s in T.unroll(
            self.inner_stage - 1
        ):  # pyright: ignore[reportGeneralTypeIssues]
            if s < self.cfg.res_tiles:
                T.warp.copy(
                    self.v[s, 0:8, 0:MMA_N],
                    self.v_smem[out_stage, 0:8, (s * MMA_N) : ((s + 1) * MMA_N)],
                    dispatch="ldstmatrix",
                )

        for n in T.unroll(
            self.cfg.res_tiles
        ):  # pyright: ignore[reportGeneralTypeIssues]
            pre_n: T.let = n + self.inner_stage - 1
            pre_s: T.let = pre_n % self.inner_stage

            if pre_n < self.cfg.res_tiles:
                T.warp.copy(
                    self.v[pre_s, 0:8, 0:MMA_N],
                    self.v_smem[
                        out_stage, 0:8, (pre_n * MMA_N) : ((pre_n + 1) * MMA_N)
                    ],
                    dispatch="ldstmatrix",
                )

            s: T.let = n % self.inner_stage
            attn_ptrs = [self.attn_b32_view.ptr_to([i]) for i in range(2)]
            v_ptrs = [self.v_b32_view.ptr_to([s, 0])]
            res_ptrs = [self.res_local.ptr_to([n, i]) for i in range(4)]

            T.ptx.mma(
                "m16n8k8",
                "row",
                "col",
                "float32",
                "float16",
                "float16",
                "float32",
                res_ptrs,
                attn_ptrs,
                v_ptrs,
                res_ptrs,
            )

    @T.inline
    def normalize_res(self):
        """所有 K/V tile 累加完毕后，按行除以 softmax 指数和完成最终归一化。"""
        alpha_0 = 1 / self.qk_row_sum_local[0]
        alpha_1 = 1 / self.qk_row_sum_local[1]

        for i in T.unroll(
            self.cfg.res_tiles
        ):  # pyright: ignore[reportGeneralTypeIssues]
            self.res_local[i, 0] *= alpha_0
            self.res_local[i, 1] *= alpha_0
            self.res_local[i, 2] *= alpha_1
            self.res_local[i, 3] *= alpha_1
