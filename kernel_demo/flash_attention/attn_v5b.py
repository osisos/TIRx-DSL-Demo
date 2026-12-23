"""
v5b: 基于 v5 (参数化 Bc + 全满吞吐 m16n8k16)，改为官方 FlashAttention-2 风格的
outer_stage = 1 单缓冲 K/V 乒乓错拍流水线（K 与 V 互为对方的掩盖阶段，SMEM 减半）。

流水线时序（单槽位 k_smem[1, Bc, D] + 单槽位 v_smem[1, Bc, D]）：
  预热：发起 load_k(0) -> commit_group
  主循环 i = 0 .. main_turns - 1：
    1. wait_group(0) + cta_sync()   -> K[i] 就绪，且上一拍 V[i-1] 已读完可安全覆写
    2. 发起 load_v(i) + commit_group -> V[i] 在后台飞往 v_smem
    3. 计算 mma_q_k + causal_mask + online_softmax（全程与 V[i] 的 cp.async 重叠）
    4. wait_group(0) + cta_sync()   -> V[i] 就绪，且当前拍 K[i] 已读完可安全覆写
    5. 发起 load_k(i+1) + commit_group -> K[i+1] 在后台飞往 k_smem
    6. 计算 mma_attn_v              （全程与 K[i+1] 的 cp.async 重叠）
  收尾：wait_group(0) + cta_sync()   -> 排空尾拍空 group，并确保下一轮 Persistent turn 写 q_smem 前所有 Warp 已读完 v_smem
"""

from tvm.tirx import script as T

from .attn_v5 import (
    BC_DEFAULT,
    BLOCK_CNT,
    CTA_ROWS,
    INNER_STAGE,
    Q_TILE_M,
    WARP_PER_CTA,
    FlashAttnState,
    make_attn_config_v5,
)

OUTER_STAGE_V5B = 1


def flash_attention_v5b(
    M: int,
    N: int,
    D: int,
    bc: int = BC_DEFAULT,
    inner_stage: int = INNER_STAGE,
):
    cfg = make_attn_config_v5(
        M, N, D, bc=bc, outer_stage=OUTER_STAGE_V5B, inner_stage=inner_stage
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

        # --- 1. 共享内存分配：outer_stage=1，K+V SMEM 减半，仍与 q_smem 分时共享 ---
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
            outer_stage=OUTER_STAGE_V5B,
            inner_stage=inner_stage,
        )
        pool.commit()
        T.cuda.cta_sync()

        # --- 2. 寄存器片段分配 ---
        state.alloc_registers()

        # --- 3. 官方 FA2 风格单阶段 K/V 乒乓流水线 (outer_stage = 1) ---
        @T.inline
        def Flash_Attention(cta_q_idx):
            kv_len = cta_q_idx + CTA_ROWS
            main_turns = kv_len // bc
            q_idx = cta_q_idx + warp_id * Q_TILE_M

            # 预热：仅预取第 0 块 K[0]（main_turns >= 1 恒成立）
            state.load_k_to_smem(0, 0)
            T.ptx.cp_async.commit_group()

            for i in range(main_turns):
                kv_idx = i * bc

                # Sync 1: K[i] 就绪，同时保证上一轮 mma_attn_v 已读完 v_smem
                T.ptx.cp_async.wait_group(0)
                T.cuda.cta_sync()

                # 后台异步搬运 V[i]，与当前拍 QK^T + Online Softmax 重叠
                state.load_v_to_smem(0, kv_idx)
                T.ptx.cp_async.commit_group()

                if kv_idx < q_idx + Q_TILE_M:
                    state.mma_q_k(0)
                    state.causal_mask(q_idx, kv_idx)
                    state.online_softmax()

                # Sync 2: V[i] 就绪，同时保证当前轮 mma_q_k 已读完 k_smem
                T.ptx.cp_async.wait_group(0)
                T.cuda.cta_sync()

                # 后台异步预取下一拍 K[i+1]，与当前拍 P@V 重叠
                next_kv = i + 1
                if next_kv < main_turns:
                    state.load_k_to_smem(0, next_kv * bc)
                T.ptx.cp_async.commit_group()

                if kv_idx < q_idx + Q_TILE_M:
                    state.mma_attn_v(0)

            # 排空尾拍空 commit_group，并同步确保所有 Warp 读完最后一拍 v_smem（防下一轮 turn 写 q_smem 竞态）
            T.ptx.cp_async.wait_group(0)
            T.cuda.cta_sync()

        # --- 4. Persistent CTA 分块调度 ---
        for turn in range(T.ceildiv(M // CTA_ROWS, BLOCK_CNT)):
            block = turn * BLOCK_CNT + bx
            if block < M // CTA_ROWS:
                cta_row = block * CTA_ROWS
                warp_row = cta_row + warp_id * Q_TILE_M

                state.load_q_to_smem(cta_row)
                T.ptx.cp_async.commit_group()

                state.reset_tile_state()

                T.ptx.cp_async.wait_group(0)
                T.cuda.cta_sync()
                state.load_q_to_reg()
                T.cuda.cta_sync()

                Flash_Attention(cta_row)
                state.normalize_res()
                state.store_res_to_gmem(warp_row)

    return kernel


# 兼容 verify_attention_v1 的入口命名
flash_attention_v1 = flash_attention_v5b


"""
================================================================================
v5b (官方 FA2 风格 outer_stage = 1 单缓冲 K/V 乒乓流水) 对照实测结论
================================================================================

1. 正确性与解锁的新分块域
   - bc = 32 与 bc = 64 全系通过数值验证（含跨轮次 4288x4288x128）。
   - 因 SMEM 减半，原先在 v5 (S=2) 下超出 Ada 99 KiB 上限报错的 (bc=64, D=256) 现仅需 64 KiB，成功跑通并通过验证。
   - ptxas -v：D = 128 下 bc = 32 与 bc = 64 均为 186 registers, 0 bytes spill。

2. 同台 A/B 实测对比：v5 (Bc=32, S=2) vs v5b (Bc=32, S=1) vs v5b (Bc=64, S=1)
   Shape (M, N, D)   | v5 (Bc=32, S=2)    | v5b (Bc=32, S=1)   | v5b (Bc=64, S=1)
   ------------------+--------------------+--------------------+--------------------
   ( 4096, 4096,128) | 0.133 ms (32.20 TF)| 0.146 ms (29.34 TF)| 0.133 ms (32.20 TF)
   ( 8192, 8192,128) | 0.394 ms (43.57 TF)| 0.432 ms (39.74 TF)| 0.401 ms (42.83 TF)
   (16384,16384,128) | 1.294 ms (53.12 TF)| 1.421 ms (48.35 TF)| 1.318 ms (52.14 TF)
   ( 8192, 8192,256) | 0.753 ms (45.65 TF)| 0.792 ms (43.40 TF)| 0.743 ms (46.23 TF) [反超!]

3. 核心微架构结论
   - 同为 Bc = 32 时，S = 1 比 S = 2 稳定慢 ~9.5%：完美印证 v3d -> v3e 定律——S = 1 每拍必须在
     Softmax 与 PV 腰部多加一次 cta_sync，切断了 MUFU.EX2/F2FP 与 PV ldmatrix.trans 的跨管线交叠。
   - 官方 FA2 采用 S = 1 的真正价值在于“用一半 SMEM 换取翻倍的 Bc”：
     当把省下的 SMEM 换成 Bc = 64 后，主循环轮数减半，总 cta_sync 次数重新降回与 (Bc=32, S=2) 相等
     （N/64 * 2 == N/32 * 1），同时把 Softmax 归约与 res_local 重缩放开销再砍半，因此在 SMEM 受限的
     D = 256 场景下成功解锁 Bc = 64 并反超 (Bc=32, S=2)。
"""
