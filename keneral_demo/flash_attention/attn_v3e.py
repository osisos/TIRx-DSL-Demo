"""
改成尾部单循环，越过40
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
)


def flash_attention_v3e(M: int, N: int, D: int, outer_stage: int = OUTER_STAGE):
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

            # 主循环：计算全程零打断，尾部单次 cta_sync 同时承载 (K[i],V[i])_FREE 与 (K[i+1],V[i+1])_READY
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

                # 尾部成对发起 (K[i + outer_stage], V[i + outer_stage])，原地复用槽位 s（零额外取模）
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

                state.reset_tile_state()
                state.load_q_to_reg(warp_row)
                Flash_Attention(cta_row)
                state.normalize_res()
                state.store_res_to_gmem(warp_row)

    return kernel


# 兼容 verify_attention_v1.build_kernel 的入口命名
flash_attention_v1 = flash_attention_v3e


"""
================================================================================
v3e (尾部单次 cta_sync / 轮：计算链零打断，双线越过 40 TFLOPS) 性能实测记录与结论
硬件环境：NVIDIA GeForce RTX 4070 Ti SUPER (66 SMs, SM89 / Ada, FP16 TC 峰值 ~88.2 TFLOPS)
================================================================================

1. v3e 核心流水线拓扑（同相预热 S 拍 + 计算链零打断 + 尾部四锁合一）
   - 预热阶段：发起前 outer_stage 轮成对 (K[s], V[s]) 异步拷贝，每对合并为 1 个 commit_group；
     进主循环前执行 wait_group(outer_stage - 1) + cta_sync()，确保第 0 组 (K[0], V[0]) 双双就绪，
     同时保留 outer_stage - 1 组在途。
   - 主循环：
     (1) 连续计算块（零栅栏、零 wait_group）：mma_q_k(s) -> causal_mask -> online_softmax -> mma_attn_v(s)
         一口气跑完全部 24 条 HMMA + 24 条 ldmatrix + 全套 Online Softmax；
     (2) 尾部唯一一次 wait_group(outer_stage - 2) + cta_sync()，一把锁同时兑现 4 个承诺
         （即使在 OUTER_STAGE = 2 下也完全无竞态成立）：
         * K[i]_FREE & V[i]_FREE     ：所有 Warp 已用完当前槽位 s 的 K 与 V，可安全覆写；
         * K[i+1]_READY & V[i+1]_READY：下一拍槽位 (i + 1) % S 的 K 与 V 均已落入 SMEM；
     (3) 尾部成对发射下一拍 (K[i + S], V[i + S]) 并合为 1 次 commit_group()：
         因 K/V 完全同相，目标槽位 (i + outer_stage) % outer_stage 恒等于现成的 s，主循环内
         零额外取模指令，彻底消除了 v3d 在 S = 3 下的第二次 % 3 整数除法税。

2. 编译资源（ptxas -v，全部通过 64x64 / 64x72 / 128x128x256 / 4288x4288 数值校验）
   - OUTER_STAGE = 2, 3, 4 全系达成：0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads。
   - 寄存器占用：D = 128 下 S = 2, 4 仅占 127 registers，S = 3 占 128 registers；1 barrier。

3. 交替 A/B 实测耗时对比表：v3b (2 次同步) vs v3d (腰部 1 次同步) vs v3e (尾部 1 次同步)（单位 ms，5 轮中位数）
   Shape (M, N, D)   | v3b_3 | v3d_2 | v3d_3 | v3e_2 | v3e_3 | v3e_4 | v3e 最优配置 (等效算力 / vs v3b_3)
   ------------------+-------+-------+-------+-------+-------+-------+------------------------------------
   ( 1024, 1024,128) | 0.060 | 0.063 | 0.057 | 0.058 | 0.064 | 0.058 | v3e_2/4 ( 4.90 TF,  +3.9%)
   ( 2048, 2048,128) | 0.117 | 0.123 | 0.110 | 0.112 | 0.124 | 0.112 | v3e_2/4 ( 9.93 TF,  +4.6%)
   ( 4096, 4096,128) | 0.231 | 0.242 | 0.216 | 0.222 | 0.245 | 0.222 | v3e_2/4 (19.69 TF,  +4.4%)
   ( 4224, 4224,128) | 0.238 | 0.250 | 0.222 | 0.227 | 0.252 | 0.227 | v3e_2/4 (20.43 TF,  +4.8%)
   ( 4288, 4288,128) | 0.231 | 0.236 | 0.256 | 0.224 | 0.209 | 0.226 | v3e_3   (22.89 TF, +10.9%)
   ( 8192, 8192,128) | 0.587 | 0.592 | 0.645 | 0.559 | 0.520 | 0.563 | v3e_3   (33.29 TF, +12.8%)
   (16384,16384,128) | 1.940 | 1.959 | 2.141 | 1.853 | 1.712 | 1.862 | v3e_3   (40.30 TF, +13.3%, vs v1 +71.4%!)
   ( 4096, 4096,256) | 0.357 | 0.355 | 0.359 | 0.313 | 0.310 | 0.314 | v3e_3   (28.10 TF, +15.1%)
   ( 8192, 8192,256) | 1.002 | 1.003 | 0.986 | 0.848 | 0.843 | 0.845 | v3e_3   (41.07 TF, +18.8%, e2/3/4 全破 40!)

4. 核心微架构定律：【不仅要减少同步次数，更绝不能让同步劈开连续的计算链】
   v3d 与 v3e 的搬运量、计算量、每轮同步与队列指令数（1 次 wait_group + 1 次 cta_sync + 1 次 commit_group）
   100% 相同，仅将唯一一次 cta_sync 从“腰部（Softmax 与 PV 之间）”移至“尾部”，吞吐便从 35.3 TFLOPS 跃升至
   40.3 ~ 41.1 TFLOPS（+14% ~ +19%）。其底层硬件机理有三层：
   (1) 保住 SM 多执行管线的跨阶段交叠（Cross-Pipe Overlap）：
       SM 子分区内 Tensor Core (HMMA)、FP32 ALU、超越函数单元 SFU (MUFU.EX2) 与共享内存/洗牌管线 MIO
       (ldmatrix / SHFL) 并行工作。计算链不断裂时，Online Softmax 尾部的 MUFU.EX2 / F2FP 可与 PV 头部的
       ldmatrix 预取跨车道重叠，无缝衔接喂入闲置下来的 Tensor Core；而腰部 bar.sync 强迫所有管线彻底排空
       （Pipeline Drain）并等待最慢 Warp 对齐后才能重新填满（Pipeline Fill），每轮白吃一次排空+重填气泡。
   (2) 解放编译器指令重排视野：
       cta_sync 是不可逾越的编译器屏障。移至尾部后，nvcc/ptxas 获得包含全部 24 条 HMMA + 24 条 ldmatrix +
       全套 Softmax 的完整大基本块，得以在更大窗口内穿插掩盖寄存器依赖延迟。
   (3) 拉满 cp.async 掩盖跑道并吸收 Warp 抖动 + 消除额外 % 3 取模：
       尾部 cta_sync 后发射的 (load_k, load_v) 跨过循环回边直接交叠在下一轮完整计算（QK+Softmax+PV）之下，
       掩盖窗口相比 v3d 翻倍；且 K/V 同相复用槽位 s 消除了第二次 % 3 除法税，彻底释放 S = 3 跨栅栏常驻在途
       队列隐藏 DRAM 延迟的威力，在 Bc = 8 的窄分块约束下成功双线冲破 40 TFLOPS 大关。
"""
