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


def flash_attention_v2e(M: int, N: int, D: int, outer_stage: int = OUTER_STAGE):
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

            # 最终版，利用起双缓冲区

            # K 完全加载，V 加载 out stage - 1
            for s in T.unroll(outer_stage):  # pyright: ignore[reportGeneralTypeIssues]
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

                next_kv = i + outer_stage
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


def flash_attention_v2f(M: int, N: int, D: int, outer_stage: int = OUTER_STAGE):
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

            # 最终版，利用起双缓冲区

            # K 完全加载，V 加载 out stage - 1
            for s in T.unroll(outer_stage):  # pyright: ignore[reportGeneralTypeIssues]
                if s < main_turns:
                    k_idx = s * MMA_N
                    # load k
                    state.load_k_to_smem(s, k_idx)
                    T.ptx.cp_async.mbarrier.arrive(K_SMEM_READY_BAR.ptr_to([s]))
                    T.ptx.mbarrier.arrive(K_SMEM_READY_BAR.ptr_to([s]))

            for s in T.unroll(outer_stage - 1):
                if s < main_turns:
                    # load v
                    v_idx = s * MMA_N
                    state.load_v_to_smem(s, v_idx)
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

                wait_phase(K_SMEM_FREE_BAR.ptr_to([s]), k_free_phase[s])
                k_free_phase[s] = k_free_phase[s] ^ T.uint32(1)

                next_k = i + outer_stage
                if next_k < main_turns:
                    next_row_offset = next_k * K_TILE_N
                    next_s = next_k % outer_stage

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
                next_v = i + outer_stage - 1
                if next_v < main_turns:
                    next_v_offset = next_v * K_TILE_N
                    next_v_s = next_v % outer_stage
                    state.load_v_to_smem(next_v_s, next_v_offset)
                    T.ptx.cp_async.mbarrier.arrive(V_SMEM_READY_BAR.ptr_to([next_v_s]))
                    T.ptx.mbarrier.arrive(V_SMEM_READY_BAR.ptr_to([next_v_s]))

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


flash_attention_v1 = flash_attention_v2e


"""
================================================================================
v2e vs v2f (OUTER_STAGE = 2, 3, 4) 性能实测记录与双缓冲满装总结
硬件环境：NVIDIA GeForce RTX 4070 Ti SUPER (66 SMs, SM89 / Ada)
================================================================================

1. 两种满装/半满装流水线拓扑对照
   - v2e（4 块全满在途 + 循环尾单次合并同步）：
     注意到循环末尾在发起预取前已经执行完 wait_phase(K_FREE[s]) 与 wait_phase(V_FREE[s])，当轮槽位 s
     已彻底腾空，因此在预热阶段直接把 outer_stage 个槽位的 K 和 V 全部装满（S=2 时 K0,V0,K1,V1 共
     4 块在途），每轮末尾原位补入 next_kv = i + outer_stage（槽位即 s）。
     跨轮完整计算重叠轮数从 v2c 的 Δ = S - 2 升级为 Δ = S - 1（S=2 即拥有 1 整轮完整重叠！）。
   - v2f（3 块在途 + 腰部/底部双同步错峰）：
     预热装满 S 个 K 槽位与 S-1 个 V 槽位（S=2 时 K0,K1,V0 共 3 块在途）；循环腰部等完 K_FREE[s] 后
     立刻补入 next_k = i + S（获 1.5 轮重叠），循环底部等完 V_FREE[s] 后补入 next_v = i + S - 1
     （获 0.5 轮重叠），每轮包含 2 次全 CTA 同步与 2 处独立 if 分支。

2. 编译资源（ptxas -v，全部通过 4288x4288 跨轮及 D=256 数值校验，均 0 B spill，304 B stack frame）
   - v2e：D=128 占 128(S=2,3,4) regs；D=256 占 254(S=2,4) / 255(S=3) regs。
   - v2f：D=128 占 127(S=2,3) / 128(S=4) regs；D=256 占 255(S=2,3,4) regs。

3. 交替 A/B 实测耗时表 A：v1 vs v2c(2,3,4) vs v2e(2,3,4)（单位 ms，5 轮交替中位数）
   Shape (M, N, D)   |   v1  |   c2  |   c3  |   c4  |   e2  |   e3  |   e4  | 最优配置 (等效 Causal TFLOPS / vs v1)
   ------------------+-------+-------+-------+-------+-------+-------+-------+--------------------------------------
   ( 1024, 1024,128) | 0.099 | 0.085 | 0.081 | 0.080 | 0.080 | 0.080 | 0.080 | e2 / e4  ( 3.37 TF, +23.9%)
   ( 2048, 2048,128) | 0.194 | 0.167 | 0.157 | 0.156 | 0.156 | 0.156 | 0.156 | e2       ( 6.90 TF, +24.5%)
   ( 4096, 4096,128) | 0.384 | 0.327 | 0.311 | 0.308 | 0.308 | 0.309 | 0.308 | e2       (13.94 TF, +24.7%)
   ( 4224, 4224,128) | 0.363 | 0.313 | 0.294 | 0.292 | 0.291 | 0.292 | 0.291 | e2 / e4  (15.70 TF, +24.7%)
   ( 4288, 4288,128) | 0.350 | 0.363 | 0.331 | 0.338 | 0.338 | 0.331 | 0.338 | e3 / c3  (14.22 TF,  +5.7%)
   ( 8192, 8192,128) | 0.966 | 0.997 | 0.913 | 0.929 | 0.934 | 0.913 | 0.930 | c3 / e3  (18.82 TF,  +5.8%)
   (16384,16384,128) | 2.930 | 3.017 | 2.768 | 2.815 | 2.832 | 2.769 | 2.818 | c3 / e3  (24.83 TF,  +5.9%)
   ( 4096, 4096,256) | 0.411 | 0.431 | 0.400 | 0.408 | 0.406 | 0.401 | 0.408 | c3 / e3  (21.50 TF,  +2.8%)
   ( 8192, 8192,256) | 1.236 | 1.309 | 1.212 | 1.204 | 1.197 | 1.210 | 1.200 | e2       (28.70 TF,  +3.3%)

4. 交替 A/B 实测耗时表 B：v1 vs c3 vs d2 vs v2e(2,3) vs v2f(2,3,4)（单位 ms）
   Shape (M, N, D)   |   v1  |   c3  |   d2  |   e2  |   e3  |   f2  |   f3  |   f4  | 胜出阵营
   ------------------+-------+-------+-------+-------+-------+-------+-------+-------+------------------
   ( 1024, 1024,128) | 0.099 | 0.080 | 0.109 | 0.080 | 0.080 | 0.109 | 0.083 | 0.112 | e2 / c3
   ( 2048, 2048,128) | 0.194 | 0.157 | 0.215 | 0.156 | 0.156 | 0.215 | 0.163 | 0.218 | e2 (快于 f2 27%)
   ( 4096, 4096,128) | 0.384 | 0.311 | 0.427 | 0.307 | 0.308 | 0.426 | 0.299 | 0.396 | f3 / e2
   ( 4224, 4224,128) | 0.396 | 0.320 | 0.440 | 0.317 | 0.306 | 0.403 | 0.305 | 0.408 | f3 / e3
   ( 4288, 4288,128) | 0.350 | 0.331 | 0.370 | 0.338 | 0.331 | 0.363 | 0.365 | 0.364 | e3 / c3
   ( 8192, 8192,128) | 0.886 | 0.837 | 0.937 | 0.857 | 0.838 | 0.920 | 0.924 | 0.917 | c3 / e3
   (16384,16384,128) | 2.930 | 2.768 | 3.098 | 2.833 | 2.770 | 3.040 | 3.056 | 3.030 | c3 / e3 (e2 快于 f2 7.3%)
   ( 4096, 4096,256) | 0.413 | 0.400 | 0.429 | 0.406 | 0.401 | 0.423 | 0.427 | 0.427 | c3 / e3
   ( 8192, 8192,256) | 1.237 | 1.215 | 1.277 | 1.200 | 1.213 | 1.259 | 1.261 | 1.274 | e2 (28.63~28.70 TF)

5. 核心结论（v2 系列完整收官）
   (1) Δ = S - 1 满装双缓冲定理：
       v2c 因只预装 S - 1 个槽位（Δ = S - 2），必须靠 S=3 才能激活跨轮流水；而 v2e 把全部 S 个槽位装满
       （Δ = S - 1），仅用 OUTER_STAGE = 2（8 KiB SMEM、& 1 单周期位运算、最少屏障数）就一步到位追平了
       v2c 的 3/4 级流水，并在 8192x256 下以 1.197 ms (28.70 TFLOPS) 创下整个 v2 系列最高算力纪录；
       同时 e2 ≈ e3 ≈ e4 证明 1 整轮计算重叠已足以掩盖近 100% 的访存搬运延迟。
   (2) 为什么 4 块在途的 v2e 完胜 3 块在途的 v2f：
       v2f 为了给 K 争取 1.5 轮重叠（多出的 0.5 轮实为溢出冗余，而 V 反而缩水为 0.5 轮），不得不把
       wait_phase(K_FREE[s]) 与第二个 if 分支重新塞回循环腰部，再次付出与 v2d 相同的“每 8 列两次全 CTA
       对齐 + 基本块切碎税”，长序列退化至 ~3.04 ms。至此 v2 全系（v2a~v2f）收敛为一条清晰准则：
       【满装双缓冲 + 整轮计算零打断 + 循环尾单次合并同步与预取（v2e, S=2）】即为 mbarrier 同构模型的最优形态。
"""

