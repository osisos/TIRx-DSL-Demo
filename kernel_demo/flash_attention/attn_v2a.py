"""FlashAttention v2a：仅在 wait_phase(K_READY) 之前提前发起当轮 V 的异步加载。

主干流程（与 v1 / v2b 的唯一区别在外层循环的指令顺序）：
  1. 循环顶部：提前发起 LOAD_V(s)，使其与 K_READY 残余等待 + MMA_Q_K + ONLINE_SOFTMAX 重叠；
  2. 等待 K_READY[s] -> MMA_Q_K(s) -> CAUSAL_MASK -> ONLINE_SOFTMAX -> 等待 K_FREE[s]；
  3. 等待 V_READY[s]；
  4. 发起下一轮 LOAD_K(next_s)，再执行 MMA_ATTN_V(s) -> 等待 V_FREE[s]。
"""

from tvm.tirx import script as T

from .attn_common import (
    BLOCK_CNT,
    CTA_ROWS,
    K_TILE_N,
    MMA_N,
    OUTER_STAGE,
    Q_TILE_M,
    WARP_PER_CTA,
    FlashAttnState,
    make_attn_config,
    wait_phase,
)


def flash_attention_v2a(M: int, N: int, D: int):
    cfg = make_attn_config(M, N, D, outer_stage=OUTER_STAGE)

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

        # --- 1. 共享内存与 mbarrier 分配 ---
        pool = T.SMEMPool()
        state = FlashAttnState(cfg, pool, QGMEM, KGMEM, VGMEM, OGMEM, warp_id, lane_id)

        K_SMEM_READY_BAR = pool.alloc((OUTER_STAGE,), "uint64", align=8)
        K_SMEM_FREE_BAR = pool.alloc((OUTER_STAGE,), "uint64", align=8)
        V_SMEM_READY_BAR = pool.alloc((OUTER_STAGE,), "uint64", align=8)
        V_SMEM_FREE_BAR = pool.alloc((OUTER_STAGE,), "uint64", align=8)
        pool.commit()

        if warp_id == 0 and lane_id == 0:
            for i in range(OUTER_STAGE):
                T.ptx.mbarrier.init(K_SMEM_READY_BAR.ptr_to([i]), 128)
                T.ptx.mbarrier.init(V_SMEM_READY_BAR.ptr_to([i]), 128)
                T.ptx.mbarrier.init(K_SMEM_FREE_BAR.ptr_to([i]), 128)
                T.ptx.mbarrier.init(V_SMEM_FREE_BAR.ptr_to([i]), 128)
        T.cuda.cta_sync()

        k_ready_phase = T.alloc_local((OUTER_STAGE,), "uint32")
        k_free_phase = T.alloc_local((OUTER_STAGE,), "uint32")
        v_free_phase = T.alloc_local((OUTER_STAGE,), "uint32")
        v_ready_phase = T.alloc_local((OUTER_STAGE,), "uint32")
        for i in T.unroll(OUTER_STAGE):  # pyright: ignore[reportGeneralTypeIssues]
            k_free_phase[i] = 0
            k_ready_phase[i] = 0
            v_ready_phase[i] = 0
            v_free_phase[i] = 0

        # --- 2. 寄存器片段分配 ---
        state.alloc_registers()

        # --- 3. FlashAttention 主干流水线 ---
        @T.inline
        def Flash_Attention(cta_q_idx):
            kv_len = cta_q_idx + CTA_ROWS
            main_turns = kv_len // K_TILE_N
            q_idx = cta_q_idx + warp_id * Q_TILE_M

            # 预热：发起前 OUTER_STAGE - 1 轮 K 的异步加载
            for s in T.unroll(
                OUTER_STAGE - 1
            ):  # pyright: ignore[reportGeneralTypeIssues]
                if s < main_turns:
                    kv_idx = s * MMA_N
                    state.load_k_to_smem(s, kv_idx)
                    T.ptx.cp_async.mbarrier.arrive(K_SMEM_READY_BAR.ptr_to([s]))
                    T.ptx.mbarrier.arrive(K_SMEM_READY_BAR.ptr_to([s]))

            # 主循环
            for i in range(main_turns):
                s = i % OUTER_STAGE
                kv_idx = i * MMA_N

                # [v2a 改动] 在等待 K_READY 之前提前发起当轮 V 的加载
                state.load_v_to_smem(s, kv_idx)
                T.ptx.cp_async.mbarrier.arrive(V_SMEM_READY_BAR.ptr_to([s]))
                T.ptx.mbarrier.arrive(V_SMEM_READY_BAR.ptr_to([s]))

                wait_phase(K_SMEM_READY_BAR.ptr_to([s]), k_ready_phase[s])
                k_ready_phase[s] = k_ready_phase[s] ^ T.uint32(1)

                if kv_idx < q_idx + Q_TILE_M:
                    state.mma_q_k(s)
                T.ptx.mbarrier.arrive(K_SMEM_FREE_BAR.ptr_to([s]))

                if kv_idx < q_idx + Q_TILE_M:
                    if kv_idx + K_TILE_N > q_idx:
                        state.causal_mask(q_idx, kv_idx)
                    state.online_softmax()

                wait_phase(K_SMEM_FREE_BAR.ptr_to([s]), k_free_phase[s])
                k_free_phase[s] = k_free_phase[s] ^ T.uint32(1)

                # [v2a 保持原位] 先等 V_READY，再发起下一轮 K 的预取
                wait_phase(V_SMEM_READY_BAR.ptr_to([s]), v_ready_phase[s])
                v_ready_phase[s] = v_ready_phase[s] ^ T.uint32(1)

                next_k = i + OUTER_STAGE - 1
                if next_k < main_turns:
                    next_row_offset = next_k * K_TILE_N
                    next_s = next_k % OUTER_STAGE
                    state.load_k_to_smem(next_s, next_row_offset)
                    T.ptx.cp_async.mbarrier.arrive(K_SMEM_READY_BAR.ptr_to([next_s]))
                    T.ptx.mbarrier.arrive(K_SMEM_READY_BAR.ptr_to([next_s]))

                if kv_idx < q_idx + Q_TILE_M:
                    state.mma_attn_v(s)

                T.ptx.mbarrier.arrive(V_SMEM_FREE_BAR.ptr_to([s]))
                wait_phase(V_SMEM_FREE_BAR.ptr_to([s]), v_free_phase[s])
                v_free_phase[s] = v_free_phase[s] ^ T.uint32(1)

        # --- 4. Persistent CTA 分块调度 ---
        for turn in range(T.ceildiv(M // CTA_ROWS, BLOCK_CNT)):
            block = turn * BLOCK_CNT + bx
            if block < M // CTA_ROWS:
                cta_row = block * CTA_ROWS
                warp_row = cta_row + warp_id * Q_TILE_M

                state.reset_tile_state()
                state.load_q_to_reg(warp_row)
                Flash_Attention(cta_row)
                state.normalize_res()
                state.store_res_to_gmem(warp_row)

    return kernel


# 兼容 verify_attention_v1.build_kernel 的入口命名
flash_attention_v1 = flash_attention_v2a
