"""
v2a v2b 不直接解决问题，主要还是 v 的加载没有 二阶段流水线，接下来把 v 接入二级流水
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


def flash_attention_v2c(M: int, N: int, D: int, outer_stage: int = OUTER_STAGE):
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

        # --- 1. 共享内存与 mbarrier 分配 ---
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

        K_SMEM_READY_BAR = pool.alloc((outer_stage,), "uint64", align=8)
        K_SMEM_FREE_BAR = pool.alloc((outer_stage,), "uint64", align=8)
        V_SMEM_READY_BAR = pool.alloc((outer_stage,), "uint64", align=8)
        V_SMEM_FREE_BAR = pool.alloc((outer_stage,), "uint64", align=8)
        pool.commit()

        if warp_id == 0 and lane_id == 0:
            for i in range(outer_stage):
                T.ptx.mbarrier.init(K_SMEM_READY_BAR.ptr_to([i]), 128)
                T.ptx.mbarrier.init(V_SMEM_READY_BAR.ptr_to([i]), 128)
                T.ptx.mbarrier.init(K_SMEM_FREE_BAR.ptr_to([i]), 128)
                T.ptx.mbarrier.init(V_SMEM_FREE_BAR.ptr_to([i]), 128)
        T.cuda.cta_sync()

        k_ready_phase = T.alloc_local((outer_stage,), "uint32")
        k_free_phase = T.alloc_local((outer_stage,), "uint32")
        v_free_phase = T.alloc_local((outer_stage,), "uint32")
        v_ready_phase = T.alloc_local((outer_stage,), "uint32")
        for i in T.unroll(outer_stage):  # pyright: ignore[reportGeneralTypeIssues]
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

            # 预热：发起前 outer_stage - 1 轮 K/V 的异步加载
            for s in T.unroll(
                outer_stage - 1
            ):  # pyright: ignore[reportGeneralTypeIssues]
                if s < main_turns:
                    kv_idx = s * MMA_N
                    # load k
                    state.load_k_to_smem(s, kv_idx)
                    T.ptx.cp_async.mbarrier.arrive(K_SMEM_READY_BAR.ptr_to([s]))
                    T.ptx.mbarrier.arrive(K_SMEM_READY_BAR.ptr_to([s]))

                    # load v
                    state.load_v_to_smem(s, kv_idx)
                    T.ptx.cp_async.mbarrier.arrive(V_SMEM_READY_BAR.ptr_to([s]))
                    T.ptx.mbarrier.arrive(V_SMEM_READY_BAR.ptr_to([s]))

            # 主循环
            for i in range(main_turns):
                s = i % outer_stage
                kv_idx = i * MMA_N

                # 在等待 K_READY 之前提前发起当轮 V 的加载

                wait_phase(K_SMEM_READY_BAR.ptr_to([s]), k_ready_phase[s])
                k_ready_phase[s] = k_ready_phase[s] ^ T.uint32(1)

                if kv_idx < q_idx + Q_TILE_M:
                    state.mma_q_k(s)
                T.ptx.mbarrier.arrive(K_SMEM_FREE_BAR.ptr_to([s]))

                if kv_idx < q_idx + Q_TILE_M:
                    if kv_idx + K_TILE_N > q_idx:
                        state.causal_mask(q_idx, kv_idx)
                    state.online_softmax()

                wait_phase(V_SMEM_READY_BAR.ptr_to([s]), v_ready_phase[s])
                v_ready_phase[s] = v_ready_phase[s] ^ T.uint32(1)

                if kv_idx < q_idx + Q_TILE_M:
                    state.mma_attn_v(s)
                T.ptx.mbarrier.arrive(V_SMEM_FREE_BAR.ptr_to([s]))

                # [v2c] 合并同步释放到循环尾部
                wait_phase(K_SMEM_FREE_BAR.ptr_to([s]), k_free_phase[s])
                k_free_phase[s] = k_free_phase[s] ^ T.uint32(1)

                wait_phase(V_SMEM_FREE_BAR.ptr_to([s]), v_free_phase[s])
                v_free_phase[s] = v_free_phase[s] ^ T.uint32(1)

                next_kv = i + outer_stage - 1
                if next_kv < main_turns:
                    next_row_offset = next_kv * K_TILE_N
                    next_s = next_kv % outer_stage

                    state.load_k_to_smem(next_s, next_row_offset)
                    T.ptx.cp_async.mbarrier.arrive(K_SMEM_READY_BAR.ptr_to([next_s]))
                    T.ptx.mbarrier.arrive(K_SMEM_READY_BAR.ptr_to([next_s]))

                    state.load_v_to_smem(next_s, next_row_offset)
                    T.ptx.cp_async.mbarrier.arrive(V_SMEM_READY_BAR.ptr_to([next_s]))
                    T.ptx.mbarrier.arrive(V_SMEM_READY_BAR.ptr_to([next_s]))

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


def flash_attention_v2d(M: int, N: int, D: int, outer_stage: int = OUTER_STAGE):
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

        # --- 1. 共享内存与 mbarrier 分配 ---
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

        K_SMEM_READY_BAR = pool.alloc((outer_stage,), "uint64", align=8)
        K_SMEM_FREE_BAR = pool.alloc((outer_stage,), "uint64", align=8)
        V_SMEM_READY_BAR = pool.alloc((outer_stage,), "uint64", align=8)
        V_SMEM_FREE_BAR = pool.alloc((outer_stage,), "uint64", align=8)
        pool.commit()

        if warp_id == 0 and lane_id == 0:
            for i in range(outer_stage):
                T.ptx.mbarrier.init(K_SMEM_READY_BAR.ptr_to([i]), 128)
                T.ptx.mbarrier.init(V_SMEM_READY_BAR.ptr_to([i]), 128)
                T.ptx.mbarrier.init(K_SMEM_FREE_BAR.ptr_to([i]), 128)
                T.ptx.mbarrier.init(V_SMEM_FREE_BAR.ptr_to([i]), 128)
        T.cuda.cta_sync()

        k_ready_phase = T.alloc_local((outer_stage,), "uint32")
        k_free_phase = T.alloc_local((outer_stage,), "uint32")
        v_free_phase = T.alloc_local((outer_stage,), "uint32")
        v_ready_phase = T.alloc_local((outer_stage,), "uint32")
        for i in T.unroll(outer_stage):  # pyright: ignore[reportGeneralTypeIssues]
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

            # 预热：发起前 outer_stage - 1 轮 K/V 的异步加载
            for s in T.unroll(
                outer_stage - 1
            ):  # pyright: ignore[reportGeneralTypeIssues]
                if s < main_turns:
                    kv_idx = s * MMA_N
                    # load k
                    state.load_k_to_smem(s, kv_idx)
                    T.ptx.cp_async.mbarrier.arrive(K_SMEM_READY_BAR.ptr_to([s]))
                    T.ptx.mbarrier.arrive(K_SMEM_READY_BAR.ptr_to([s]))

                    # load v
                    state.load_v_to_smem(s, kv_idx)
                    T.ptx.cp_async.mbarrier.arrive(V_SMEM_READY_BAR.ptr_to([s]))
                    T.ptx.mbarrier.arrive(V_SMEM_READY_BAR.ptr_to([s]))

            # 主循环
            for i in range(main_turns):
                s = i % outer_stage
                kv_idx = i * MMA_N
                next_kv = i + outer_stage - 1

                # 在等待 K_READY 之前提前发起当轮 V 的加载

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

                # k 用完之后，立即发起加载。
                if next_kv < main_turns:
                    next_row_offset = next_kv * K_TILE_N
                    next_s = next_kv % outer_stage
                    state.load_k_to_smem(next_s, next_row_offset)
                    T.ptx.cp_async.mbarrier.arrive(K_SMEM_READY_BAR.ptr_to([next_s]))
                    T.ptx.mbarrier.arrive(K_SMEM_READY_BAR.ptr_to([next_s]))

                wait_phase(V_SMEM_READY_BAR.ptr_to([s]), v_ready_phase[s])
                v_ready_phase[s] = v_ready_phase[s] ^ T.uint32(1)

                if kv_idx < q_idx + Q_TILE_M:
                    state.mma_attn_v(s)
                T.ptx.mbarrier.arrive(V_SMEM_FREE_BAR.ptr_to([s]))

                wait_phase(V_SMEM_FREE_BAR.ptr_to([s]), v_free_phase[s])
                v_free_phase[s] = v_free_phase[s] ^ T.uint32(1)

                if next_kv < main_turns:
                    next_row_offset = next_kv * K_TILE_N
                    next_s = next_kv % outer_stage
                    state.load_v_to_smem(next_s, next_row_offset)
                    T.ptx.cp_async.mbarrier.arrive(V_SMEM_READY_BAR.ptr_to([next_s]))
                    T.ptx.mbarrier.arrive(V_SMEM_READY_BAR.ptr_to([next_s]))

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
flash_attention_v1 = flash_attention_v2d
