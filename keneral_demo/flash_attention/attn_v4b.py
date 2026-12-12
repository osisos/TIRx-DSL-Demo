"""
v4: 基于 v3e（尾部单次同步），将 Q 从直接标量加载改为 GMEM -> SMEM (cp.async) -> Reg (ldmatrix) 中转加载。
"""

from tvm.backend.cuda.tile_primitive.tma_utils import SwizzleMode, mma_shared_layout
from tvm.tirx import script as T

from . import attn_common
from .attn_common import (
    BLOCK_CNT,
    CTA_ROWS,
    K_TILE_N,
    MMA_N,
    OUTER_STAGE,
    Q_TILE_M,
    WARP_PER_CTA,
    make_attn_config,
)


class FlashAttnState(attn_common.FlashAttnState):
    def __init__(
        self,
        cfg,
        pool,
        qgmem,
        kgmem,
        vgmem,
        ogmem,
        warp_id,
        lane_id,
        outer_stage=OUTER_STAGE,
        inner_stage=attn_common.INNER_STAGE,
    ):
        base_offset = pool.offset
        super().__init__(
            cfg,
            pool,
            qgmem,
            kgmem,
            vgmem,
            ogmem,
            warp_id,
            lane_id,
            outer_stage=outer_stage,
            inner_stage=inner_stage,
        )
        kv_end_offset = pool.offset

        self.q_smem_layout = mma_shared_layout(
            "float16",
            SwizzleMode.SWIZZLE_128B_ATOM,
            [CTA_ROWS, cfg.D],
        )

        pool.move_base_to(base_offset)
        self.q_smem = pool.alloc(
            [CTA_ROWS, cfg.D],
            "float16",
            layout=self.q_smem_layout,
        )
        pool.move_base_to(max(kv_end_offset, pool.offset))
        # offset

    # Q: Load Gmem -> Smem
    @T.inline
    def Load_q_to_smem(self, cta_row):
        T.cta.copy_async(
            self.q_smem[0:CTA_ROWS, 0 : self.cfg.D],
            self.qgmem[cta_row : cta_row + CTA_ROWS, 0 : self.cfg.D],
        )

    # Q: Load Smem -> Reg
    @T.inline
    def load_q_to_reg(self):
        r0 = self.warp_id * Q_TILE_M
        T.warp.copy(
            self.q[0:Q_TILE_M, 0 : self.cfg.D],
            self.q_smem[r0 : r0 + Q_TILE_M, 0 : self.cfg.D],
            dispatch="ldstmatrix",
        )


def flash_attention_v4(M: int, N: int, D: int, outer_stage: int = OUTER_STAGE):
    cfg = make_attn_config(M, N, D, outer_stage=outer_stage)

    @T.prim_func
    def kernel(
        QGMEM: T.Buffer((M, D), "float16"),
        KGMEM: T.Buffer((N, D), "float16"),
        VGMEM: T.Buffer((N, D), "float16"),
        OGMEM: T.Buffer((M, D), "float16"),
    ):
        T.device_entry()

        bx = T.cta_id([BLOCK_CNT])
        warp_id = T.warp_id([WARP_PER_CTA])
        lane_id = T.lane_id([32])

        # --- 1. 共享内存分配（使用本文件的 FlashAttnState 子类，包含 q_smem） ---
        pool = T.SMEMPool()
        state = FlashAttnState(
            cfg,
            pool,
            QGMEM,
            KGMEM,
            VGMEM,
            OGMEM,
            warp_id,
            lane_id,
            outer_stage=outer_stage,
        )

        pool.commit()

        T.cuda.cta_sync()

        # --- 2. 寄存器片段分配 ---
        state.alloc_registers()

        # --- 3. FlashAttention 主干流水线（基准同 attn_v3e） ---
        @T.inline
        def Flash_Attention(cta_q_idx):
            kv_len = cta_q_idx + CTA_ROWS
            main_turns = kv_len // K_TILE_N
            q_idx = cta_q_idx + warp_id * Q_TILE_M

            # [可选进阶位置 B] 若把 Q 的 cp.async 与预热 K/V 流水交叠，可在此调整预热与 wait_group 深度
            # 预热：发起前 outer_stage 轮 (K, V) 成对异步加载，每对合并为 1 个 commit_group
            for s in T.unroll(outer_stage):
                if s < main_turns:
                    kv_idx = s * K_TILE_N
                    state.load_k_to_smem(s, kv_idx)
                    state.load_v_to_smem(s, kv_idx)
                T.ptx.cp_async.commit_group()

            # 等待第 0 组 (K[0], V[0]) 就绪，保留 outer_stage - 1 组在途
            T.ptx.cp_async.wait_group(outer_stage - 1)
            T.cuda.cta_sync()

            # 主循环：计算全程零打断，尾部单次 cta_sync
            for i in range(main_turns):
                s = i % outer_stage
                kv_idx = i * MMA_N

                if kv_idx < q_idx + Q_TILE_M:
                    state.mma_q_k(s)

                if kv_idx < q_idx + Q_TILE_M:
                    if kv_idx + K_TILE_N > q_idx:
                        state.causal_mask(q_idx, kv_idx)
                    state.online_softmax()

                if kv_idx < q_idx + Q_TILE_M:
                    state.mma_attn_v(s)

                # 等待下一轮 (K[i+1], V[i+1]) 就绪，并确保所有 Warp 用完当前槽位 s 的 (K[i], V[i])
                T.ptx.cp_async.wait_group(outer_stage - 2)
                T.cuda.cta_sync()

                # 尾部成对发起 (K[i + outer_stage], V[i + outer_stage])，原地复用槽位 s
                next_kv = i + outer_stage
                next_row_offset = next_kv * K_TILE_N
                if next_kv < main_turns:
                    state.load_k_to_smem(s, next_row_offset)
                    state.load_v_to_smem(s, next_row_offset)
                T.ptx.cp_async.commit_group()

            # 排空尾部空 commit_group，保持 Persistent 下一轮 turn 队列干净
            T.ptx.cp_async.wait_group(0)

        # --- 4. Persistent CTA 分块调度 ---
        for turn in range(T.ceildiv(M // CTA_ROWS, BLOCK_CNT)):
            block = turn * BLOCK_CNT + bx
            if block < M // CTA_ROWS:
                cta_row = block * CTA_ROWS
                warp_row = cta_row + warp_id * Q_TILE_M

                state.Load_q_to_smem(cta_row)  # 加载到 smem
                T.ptx.cp_async.commit_group()

                # Q在途，清理输出寄存器。
                state.reset_tile_state()

                T.ptx.cp_async.wait_group(0)
                T.cuda.cta_sync()
                state.load_q_to_reg()
                T.cuda.cta_sync()  # <- 所有的 warp 读完了 smem

                # ==============================================================
                # TODO [关键位置 A]：替换原 v3e 的 state.load_q_to_reg(warp_row)
                # 在此编排 Q 的 GMEM -> SMEM (Load_q_to_smem) -> 同步 -> Reg (load_q_to_reg)
                # ==============================================================

                Flash_Attention(cta_row)
                state.normalize_res()
                state.store_res_to_gmem(warp_row)

    return kernel


# 兼容 verify_attention_v1.build_kernel 的入口命名
flash_attention_v1 = flash_attention_v4
