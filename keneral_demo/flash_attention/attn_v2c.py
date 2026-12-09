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


"""
================================================================================
v2c vs v2d (OUTER_STAGE = 2, 3, 4) 性能实测记录与流水线架构洞见
硬件环境：NVIDIA GeForce RTX 4070 Ti SUPER (66 SMs, SM89 / Ada)
================================================================================

1. 两种流水线拓扑对照
   - v2c（合并尾同步 + 合并突发预取）：
     拔掉夹在 online_softmax 与 mma_attn_v 之间的 wait_phase(K_FREE[s])，让 4 个 Warp 在整轮
     QK -> Softmax -> PV 中无阻塞冲刺，仅在循环尾部统一等待 K_FREE[s] + V_FREE[s] 1 次，并背靠背
     合并发出下一拍 (K, V) 预取。跨轮完整计算重叠轮数为 Δ = S - 2。
   - v2d（错峰乒乓双同步）：
     保留循环腰部 wait_phase(K_FREE[s]) 并在其后立刻发 next_K（试图借 PV 半拍飞行），在循环底部
     wait_phase(V_FREE[s]) 后发 next_V（试图借下一轮 QK+Softmax 半拍飞行），每轮 2 次全 CTA 同步、
     2 处独立 if (next_kv < main_turns) 分支。

2. 编译资源（ptxas -v，全部通过 4288x4288 跨轮及 D=256 数值校验，均 0 B spill，304 B stack frame）
   - v2c：D=128 占 127(S=2,3) / 128(S=4) regs；D=256 占 254(S=2,4) / 255(S=3, %3 魔数取模多 1 reg) regs。
   - v2d：D=128 占 127(S=2,3) / 128(S=4) regs；D=256 在 S=2,3,4 下均顶满 255 regs。

3. 七路同场交替 A/B 实测耗时（单位 ms，5 轮交替中位数；c2/c3/c4 = v2c S=2/3/4，d2/d3/d4 = v2d S=2/3/4）
   Shape (M, N, D)   |   v1  |   c2  |   c3  |   c4  |   d2  |   d3  |   d4  | 最优配置 (等效 Causal TFLOPS / vs v1)
   ------------------+-------+-------+-------+-------+-------+-------+-------+--------------------------------------
   ( 1024, 1024,128) | 0.099 | 0.085 | 0.080 | 0.080 | 0.109 | 0.084 | 0.112 | c4 / c3  ( 3.37 TF, +23.9%)
   ( 2048, 2048,128) | 0.193 | 0.166 | 0.152 | 0.142 | 0.196 | 0.150 | 0.200 | c4       ( 7.56 TF, +36.2%)
   ( 4096, 4096,128) | 0.384 | 0.323 | 0.285 | 0.283 | 0.392 | 0.299 | 0.398 | c4       (15.20 TF, +36.0%)
   ( 4224, 4224,128) | 0.396 | 0.341 | 0.320 | 0.317 | 0.440 | 0.336 | 0.446 | c4       (14.39 TF, +24.7%)
   ( 4288, 4288,128) | 0.350 | 0.363 | 0.331 | 0.338 | 0.370 | 0.368 | 0.364 | c3       (14.21 TF,  +5.7%)
   ( 8192, 8192,128) | 0.886 | 0.916 | 0.837 | 0.852 | 0.937 | 0.931 | 0.919 | c3       (20.52 TF,  +5.8%)
   (16384,16384,128) | 2.930 | 3.018 | 2.768 | 2.815 | 3.098 | 3.081 | 3.038 | c3       (24.82 TF,  +5.8%)
   ( 4096, 4096,256) | 0.448 | 0.469 | 0.433 | 0.408 | 0.427 | 0.424 | 0.424 | c4       (21.06 TF,  +9.7%)
   ( 8192, 8192,256) | 1.236 | 1.307 | 1.214 | 1.207 | 1.278 | 1.260 | 1.280 | c4       (28.46 TF,  +2.4%)

4. 核心架构洞见（为什么 v2c 全面碾压 v2d，以及流水级数 S 的物理规律）
   (1) 主要矛盾是“同步与控制流税”，而非“半拍访存延迟”：
       即便给 v2d 升到 3 级或 4 级缓冲（d3/d4，预取距离已绰绰有余），在长序列 8192/16384 下 v2d 依然
       全线慢于 v1（3.04~3.10 ms vs 2.93 ms），比 c3（2.768 ms）慢 ~11%！原因在于 Bc=8 的单步计算极薄
       （PV 仅 16 条 HMMA），v2d 每 8 列强迫 4 个进度参差不齐的 Warp 在腰部和底部踩两次全 CTA 刹车对齐
       （Barrier Skew），加上两处独立 if 分支切碎基本块并在 V_READY 前争抢 LSU/SMEM 端口，固定同步税
       永久吃掉了 ~10% 吞吐。v2c 赢在“整轮计算零打断 + 尾部一次合并同步”。

   (2) “拿空间（Ring Buffer 深度 S=3/4）换重叠”远优于“拿控制流复杂度（拆碎同步点 v2d）换重叠”：
       * S=2 时 v2c 的跨轮重叠 Δ = S - 2 = 0（纯单流水），长序列略慢于 v1；
       * 一旦多花 4 KiB SMEM 升至 S=3（Δ = 1 整轮计算重叠），v2c 保持极简控制流的同时彻底掩盖 L2/DRAM
         搬运延迟：单 Wave 暴涨 +34.7%（4096: 0.384 -> 0.285 ms），长序列全面反超 v1 +5.8%（16384: 2.768 ms）；
       * S=4（Δ = 2）在单 Wave 及大头维 D=256（单步搬运量翻倍至 8 KiB，且 %4 编译为单周期位运算 &3，比 %3
         省 1 个寄存器和整数取模开销）下取得全场最高算力（4096x128 提速 +36.0%；8192x256 达 28.46 TFLOPS）；
         而在 D=128 多轮长序列下 S=3 已完全藏住延迟，S=3 略优于 S=4（2.768 vs 2.815 ms）。

   (3) Persistent Kernel 跨轮复用的 mbarrier 奇偶相位自洽法则：
       当 S=3 时，单块迭代轮数（8 的倍数，8 % 3 != 0）会使各槽位 mbarrier 翻转奇数/偶数次不一（停在 [1,1,0]）。
       软件 phase 数组必须与硬件 mbarrier 同生命周期（在最外层 persistent turn 循环外初始化，绝不可每轮清零），
       才能保证跨 block 复用时软硬件 parity 严丝合缝。

   (4) 同构 Warp 模型的天花板与下一代破局方向：
       在 4 个 Warp 同时兼任生产者与消费者的 SM89 同构架构下，v2c(S=3/4) 已基本榨干当前骨架极限（~25–28.5 TFLOPS）。
       若要实现 v2d 理想中“零打扰后台错峰补数”，在 Hopper+ 上需走向 Warp Specialization（独立 Producer Warp）；
       而在 Ada (SM89) 上，下一步破局点是：① 用硬件计数器 cp.async.commit_group / wait_group + __syncthreads()
       替代 4*S 个 mbarrier 并消灭 304B Local Memory 栈帧；② 将 Bc 从 8 扩大到 32/64，成倍摊薄同步与 Softmax 重缩放税。
"""
