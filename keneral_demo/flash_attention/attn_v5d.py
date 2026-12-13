"""
v5d: 基于 v5c (Bc=32 + m16n8k16 + T.exp2)，将尾声输出写回（Epilogue）从逐元素 float16 标量写 GMEM
升级为 Reg (FP32) -> Reg (FP16, 复用已闲置的 self.q 寄存器) -> SMEM (复用已闲置的 self.q_smem, Swizzled half2 写)
-> GMEM (T.cta.copy 128-bit v4.u32 向量化合并写回)，零额外寄存器与零额外共享内存开销。
"""

from tvm.tirx import script as T

from . import attn_v5
from .attn_v5 import (
    BC_DEFAULT,
    BLOCK_CNT,
    CTA_ROWS,
    INNER_STAGE,
    OUTER_STAGE,
    Q_TILE_M,
    WARP_PER_CTA,
    make_attn_config_v5,
)


class FlashAttnStateV5D(attn_v5.FlashAttnState):
    """在 v5 FlashAttnState 基础上将尾声写回升级为 q_smem 中转 128-bit 向量化合并写。"""

    @T.inline
    def store_res_via_smem(self, cta_row):
        D = T.meta_var(self.cfg.D)
        r0 = self.warp_id * Q_TILE_M

        # 1. FP32 -> FP16 (cvt.rn.f16x2.f32)，原地复用主循环后已闲置的 self.q 寄存器片段
        #    (res_layout 与 q_layout 元素到 lane 的映射完全同构，无需任何 shuffle)
        T.warp.cast(
            self.q[0:Q_TILE_M, 0:D],
            self.res[0:Q_TILE_M, 0:D],
        )

        # 2. Reg -> Swizzled SMEM (st.shared.b32 / half2 无 bank conflict)，复用已闲置的 self.q_smem
        T.warp.copy(
            self.q_smem[r0 : r0 + Q_TILE_M, 0:D],
            self.q[0:Q_TILE_M, 0:D],
            dispatch="vec_auto",
        )
        T.cuda.cta_sync()

        # 3. Swizzled SMEM -> GMEM (ld.shared.v4.b32 + st.global.v4.b32，128-bit 满带宽合并写)
        T.cta.copy(
            self.ogmem[cta_row : cta_row + CTA_ROWS, 0:D],
            self.q_smem[0:CTA_ROWS, 0:D],
        )
        # 确保所有 Warp 读完 q_smem 后，Persistent 下一轮 turn 才向 q_smem 发起 load_q_to_smem
        T.cuda.cta_sync()


def flash_attention_v5d(
    M: int,
    N: int,
    D: int,
    bc: int = BC_DEFAULT,
    outer_stage: int = OUTER_STAGE,
    inner_stage: int = INNER_STAGE,
    *,
    use_exp2: bool = True,
):
    cfg = make_attn_config_v5(
        M, N, D, bc=bc, outer_stage=outer_stage, inner_stage=inner_stage
    )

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

        # --- 1. 共享内存分配（Q、K/V、以及尾声 O 中转三者分时复用同一段物理偏移） ---
        pool = T.SMEMPool()
        state = FlashAttnStateV5D(
            cfg,
            pool,
            QGMEM,
            KGMEM,
            VGMEM,
            OGMEM,
            warp_id,
            lane_id,
            outer_stage=outer_stage,
            inner_stage=inner_stage,
            use_exp2=use_exp2,
        )
        pool.commit()
        T.cuda.cta_sync()

        # --- 2. 寄存器片段分配 ---
        state.alloc_registers()

        # --- 3. FlashAttention 主干流水线（尾部单次 cta_sync） ---
        @T.inline
        def Flash_Attention(cta_q_idx):
            kv_len = cta_q_idx + CTA_ROWS
            main_turns = kv_len // bc
            q_idx = cta_q_idx + warp_id * Q_TILE_M

            for s in T.unroll(outer_stage):
                if s < main_turns:
                    kv_idx = s * bc
                    state.load_k_to_smem(s, kv_idx)
                    state.load_v_to_smem(s, kv_idx)
                T.ptx.cp_async.commit_group()

            T.ptx.cp_async.wait_group(outer_stage - 1)
            T.cuda.cta_sync()

            for i in range(main_turns):
                s = i % outer_stage
                kv_idx = i * bc

                if kv_idx < q_idx + Q_TILE_M:
                    state.mma_q_k(s)
                    state.causal_mask(q_idx, kv_idx)
                    state.online_softmax()
                    state.mma_attn_v(s)

                T.ptx.cp_async.wait_group(outer_stage - 2)
                T.cuda.cta_sync()

                next_kv = i + outer_stage
                next_row_offset = next_kv * bc
                if next_kv < main_turns:
                    state.load_k_to_smem(s, next_row_offset)
                    state.load_v_to_smem(s, next_row_offset)
                T.ptx.cp_async.commit_group()

            T.ptx.cp_async.wait_group(0)

        # --- 4. Persistent CTA 分块调度 ---
        for turn in range(T.ceildiv(M // CTA_ROWS, BLOCK_CNT)):
            block = turn * BLOCK_CNT + bx
            if block < M // CTA_ROWS:
                cta_row = block * CTA_ROWS

                state.load_q_to_smem(cta_row)
                T.ptx.cp_async.commit_group()

                state.reset_tile_state()

                T.ptx.cp_async.wait_group(0)
                T.cuda.cta_sync()
                state.load_q_to_reg()
                T.cuda.cta_sync()

                Flash_Attention(cta_row)
                state.normalize_res()
                state.store_res_via_smem(cta_row)

    return kernel


# 兼容 verify_attention_v1 的入口命名
flash_attention_v1 = flash_attention_v5d


"""
================================================================================
v5d (尾声经 q_smem 中转 128-bit v4.u32 向量化合并写回) 实测记录与结论
================================================================================

1. 实现要点与零资源代价验证
   - 利用 res_layout 与 q_layout 的元素-线程同构性，主循环结束后原地复用已闲置的 self.q 寄存器做
     T.warp.cast (cvt.rn.f16x2.f32)，再经 T.warp.copy(..., dispatch="vec_auto") 以无冲突 half2 (st.shared.b32)
     写入已闲置的 self.q_smem，最后由 T.cta.copy 派发 128-bit (st.global.v4.b32) 向量化合并写回 GMEM。
   - ptxas -v：寄存器与共享内存占用与 v5c 100% 相同（D=128 同为 204 regs, 0 spill），零额外资源开销。

2. 同台交替 A/B 实测：v5c (标量 float16 直写 GMEM) vs v5d (SMEM 中转 128-bit 向量写)
   Shape (M, N, D)   | v5c (标量写回)       | v5d (SMEM v4.u32)   | 绝对节省耗时  | 相对提速
   ------------------+---------------------+---------------------+--------------+---------
   (  256,  256,128) | 0.0117 ms ( 1.44 TF)| 0.0105 ms ( 1.60 TF)|   +1.18 us   | +11.22%
   (  512,  512,128) | 0.0198 ms ( 3.40 TF)| 0.0186 ms ( 3.61 TF)|   +1.16 us   |  +6.23%
   ( 1024, 1024,128) | 0.0358 ms ( 7.51 TF)| 0.0346 ms ( 7.76 TF)|   +1.16 us   |  +3.35%
   ( 2048, 2048,128) | 0.0681 ms (15.77 TF)| 0.0671 ms (16.01 TF)|   +1.02 us   |  +1.53%
   ( 4096, 4096,128) | 0.1329 ms (32.32 TF)| 0.1320 ms (32.54 TF)|   +0.89 us   |  +0.67%
   ( 8192, 8192,128) | 0.3921 ms (43.82 TF)| 0.3910 ms (43.94 TF)|   +1.09 us   |  +0.28%
   (16384,16384,128) | 1.1788 ms (58.31 TF)| 1.1786 ms (58.32 TF)|   +0.20 us   |  +0.02%
   ( 4096, 4096,256) | 0.2579 ms (33.31 TF)| 0.2538 ms (33.85 TF)|   +4.13 us   |  +1.63%
   ( 8192, 8192,256) | 0.7486 ms (45.90 TF)| 0.7454 ms (46.10 TF)|   +3.23 us   |  +0.43%

3. 核心微架构结论（O(M) 尾声 vs O(M^2) 主循环的 Amdahl 定律）
   - SMEM 向量化写回每次稳定节省固定常数时间（D=128 约 1.1 us，D=256 约 3.5~4.1 us）：
     在短序列（M = 256 ~ 1024，主循环仅 8 ~ 32 拍）下尾声占比显著，带来 +3.4% ~ +11.2% 的可观提速；
   - 但在长序列（M = 8192 ~ 16384）下，输出矩阵 O 总大小仅 2~4 MiB（甚至直接命中 RTX 4070 Ti SUPER 的
     48 MiB L2 Cache），O(M*D) 的写回耗时不足总时间 (1.18 ms) 的 0.2%，因此长序列的剩余差距几乎 100% 来自
     Persistent 下三角派块的 SM 负载不均，而非尾声写回。
"""
