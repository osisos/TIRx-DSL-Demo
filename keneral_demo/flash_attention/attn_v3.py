"""
v3, 更换同步手段，从 mabrrier 切换到 轻量级的cta sync.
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


def flash_attention_v3a(M: int, N: int, D: int, outer_stage: int = OUTER_STAGE):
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

        pool.commit()

        T.cuda.cta_sync()

        # --- 2. 寄存器片段分配 ---
        state.alloc_registers()

        # --- 3. FlashAttention 主干流水线 ---
        @T.inline
        def Flash_Attention(cta_q_idx):
            kv_len = cta_q_idx + CTA_ROWS
            main_turns = kv_len // K_TILE_N
            q_idx = cta_q_idx + warp_id * Q_TILE_M

            # 预热：发起前 outer_stage - 1 轮 K/V 的异步加载
            for s in T.unroll(outer_stage):
                if s < main_turns:
                    kv_idx = s * MMA_N
                    # load k
                    state.load_k_to_smem(s, kv_idx)
                    T.ptx.cp_async.commit_group()

                    # load v
                    state.load_v_to_smem(s, kv_idx)
                    T.ptx.cp_async.commit_group()

            # 主循环
            for i in range(main_turns):
                s = i % outer_stage
                kv_idx = i * MMA_N

                # 在等待 K_READY 之前提前发起当轮 V 的加载

                # k 加载完成
                T.ptx.cp_async.wait_group(outer_stage * 2 - 1)
                T.cuda.cta_sync()

                if kv_idx < q_idx + Q_TILE_M:
                    state.mma_q_k(s)

                if kv_idx < q_idx + Q_TILE_M:
                    if kv_idx + K_TILE_N > q_idx:
                        state.causal_mask(q_idx, kv_idx)
                    state.online_softmax()

                # 等待v加载完成。
                T.ptx.cp_async.wait_group(outer_stage * 2 - 2)
                T.cuda.cta_sync()

                # v 加载完成，同时意味着 k 用完了，可以发起下一轮加载了。
                next_kv = i + outer_stage
                next_row_offset = next_kv * K_TILE_N
                next_s = next_kv % outer_stage

                if next_kv < main_turns:
                    state.load_k_to_smem(next_s, next_row_offset)
                T.ptx.cp_async.commit_group()

                if kv_idx < q_idx + Q_TILE_M:
                    state.mma_attn_v(s)

                # v 用完了，发起加载
                T.cuda.cta_sync()
                if next_kv < main_turns:
                    state.load_v_to_smem(next_s, next_row_offset)
                T.ptx.cp_async.commit_group()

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


def flash_attention_v3b(M: int, N: int, D: int, outer_stage: int = OUTER_STAGE):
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

        pool.commit()

        T.cuda.cta_sync()

        # --- 2. 寄存器片段分配 ---
        state.alloc_registers()

        # --- 3. FlashAttention 主干流水线 ---
        @T.inline
        def Flash_Attention(cta_q_idx):
            kv_len = cta_q_idx + CTA_ROWS
            main_turns = kv_len // K_TILE_N
            q_idx = cta_q_idx + warp_id * Q_TILE_M

            # 预热：发起前 outer_stage - 1 轮 K/V 的异步加载
            for s in T.unroll(outer_stage):
                if s < main_turns:
                    kv_idx = s * MMA_N
                    # load k
                    state.load_k_to_smem(s, kv_idx)
                    T.ptx.cp_async.commit_group()

                    # load v
                    state.load_v_to_smem(s, kv_idx)
                    T.ptx.cp_async.commit_group()

            # k 加载完成
            T.ptx.cp_async.wait_group(outer_stage * 2 - 1)
            T.cuda.cta_sync()

            # 主循环
            for i in range(main_turns):
                s = i % outer_stage
                kv_idx = i * MMA_N

                # 在等待 K_READY 之前提前发起当轮 V 的加载
                if kv_idx < q_idx + Q_TILE_M:
                    state.mma_q_k(s)

                if kv_idx < q_idx + Q_TILE_M:
                    if kv_idx + K_TILE_N > q_idx:
                        state.causal_mask(q_idx, kv_idx)
                    state.online_softmax()

                # 等待v加载完成。
                T.ptx.cp_async.wait_group(outer_stage * 2 - 2)
                T.cuda.cta_sync()

                # v 加载完成，同时意味着 k 用完了，可以发起下一轮加载了。
                next_kv = i + outer_stage
                next_row_offset = next_kv * K_TILE_N
                next_s = next_kv % outer_stage

                if next_kv < main_turns:
                    state.load_k_to_smem(next_s, next_row_offset)
                T.ptx.cp_async.commit_group()

                if kv_idx < q_idx + Q_TILE_M:
                    state.mma_attn_v(s)

                # K + 1 加载完并且, V 用完了，并且做一个同步，确保可以加载V。
                T.ptx.cp_async.wait_group(outer_stage * 2 - 2)
                T.cuda.cta_sync()

                if next_kv < main_turns:
                    state.load_v_to_smem(next_s, next_row_offset)
                T.ptx.cp_async.commit_group()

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
flash_attention_v1 = flash_attention_v3b
