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


def flash_attention_v3c(M: int, N: int, D: int, outer_stage: int = OUTER_STAGE):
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

                if kv_idx < q_idx + Q_TILE_M:
                    state.mma_attn_v(s)

                # v 加载完成，同时意味着 k 用完了，可以发起下一轮加载了。
                next_kv = i + outer_stage
                next_row_offset = next_kv * K_TILE_N
                next_s = next_kv % outer_stage
                if next_kv < main_turns:
                    state.load_k_to_smem(next_s, next_row_offset)
                T.ptx.cp_async.commit_group()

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


"""
================================================================================
v3 系列 (v3a / v3b / v3c, OUTER_STAGE = 2, 3, 4) 性能实测记录与微架构结论
硬件环境：NVIDIA GeForce RTX 4070 Ti SUPER (66 SMs, SM89 / Ada)
================================================================================

1. v3 核心架构升级与三个版本对照
   - 核心升级：用 SM 硬件异步计数器 cp.async.commit_group / wait_group + 硬件栅栏 cta_sync (bar.sync 0)
     全面替换 v1/v2 中的 4*S 个 Shared Memory mbarrier 及动态索引的 phase[] 数组，彻底消灭了
     304 Bytes Local Memory 栈帧（实现 0 B stack frame, 0 B spill）以及每轮 12 条 LDL/STL 栈读写与
     SMEM 原子轮询开销；同时将 commit_group() 置于 if (next_kv < main_turns) 外，以空组保持 FIFO
     在途队列深度恒定。
   - v3a（3 次 cta_sync / 轮）：
     循环头等 K[i]_READY (sync #1) -> QK+Softmax -> 腰部等 V[i]_READY 兼 K[i]_FREE (sync #2) ->
     发 next_K -> PV -> 尾部等 V[i]_FREE (sync #3) -> 发 next_V。
   - v3b（双锁合一 2 次 cta_sync / 轮，先发 next_K 再算 PV）：
     将首拍 K[0] 等待剥离到循环外；循环内仅保留 2 次双功能同步：
     * 腰部 wait_group(2S-2) + cta_sync() = V[i]_READY + K[i]_FREE -> 立刻发 next_K -> 算 PV；
     * 尾部 wait_group(2S-2) + cta_sync() = K[i+1]_READY + V[i]_FREE -> 立刻发 next_V（消除跨 Warp 踩 V 竞态）。
   - v3c（2 次 cta_sync / 轮，先算 PV 再发 next_K）：
     与 v3b 同步次数完全相同，仅将腰部顺序调换为“先算 PV (mma_attn_v)，再发 next_K + commit_group，
     紧贴尾部 wait_group(2S-2) + cta_sync()”。

2. 编译资源（ptxas -v，全部通过 64x64 / 64x72 / 128x128x256 / 4288x4288 数值校验）
   - v3a / v3b / v3c 全系均达成：0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads！
   - 寄存器占用：D=128 占 127~128 regs；D=256 占 254~255 regs。

3. 交替 A/B 实测耗时表 A：跨代跃迁 v1 vs v2 最优 (c3/e2/e3) vs v3a(2,3,4)（单位 ms）
   Shape (M, N, D)   |   v1  | v2_c3 | v2_e2 | v2_e3 | v3a_2 | v3a_3 | v3a_4 | v3a 最优 (TFLOPS / vs v1)
   ------------------+-------+-------+-------+-------+-------+-------+-------+----------------------------
   ( 1024, 1024,128) | 0.099 | 0.081 | 0.080 | 0.080 | 0.069 | 0.080 | 0.069 | v3a_2 ( 3.88 TF, +42.8%)
   ( 2048, 2048,128) | 0.194 | 0.157 | 0.156 | 0.156 | 0.135 | 0.157 | 0.135 | v3a_2 ( 7.98 TF, +44.0%)
   ( 4096, 4096,128) | 0.385 | 0.312 | 0.309 | 0.309 | 0.265 | 0.310 | 0.266 | v3a_2 (16.19 TF, +45.1%)
   ( 4224, 4224,128) | 0.363 | 0.294 | 0.291 | 0.292 | 0.251 | 0.293 | 0.251 | v3a_2 (18.22 TF, +44.7%)
   ( 4288, 4288,128) | 0.350 | 0.331 | 0.326 | 0.304 | 0.224 | 0.216 | 0.224 | v3a_3 (21.83 TF, +62.2%)
   ( 8192, 8192,128) | 0.886 | 0.837 | 0.857 | 0.838 | 0.612 | 0.590 | 0.612 | v3a_3 (29.13 TF, +50.2%)
   (16384,16384,128) | 2.935 | 2.773 | 2.838 | 2.775 | 2.020 | 1.948 | 2.021 | v3a_3 (35.27 TF, +50.6%)
   ( 4096, 4096,256) | 0.429 | 0.400 | 0.406 | 0.401 | 0.333 | 0.340 | 0.333 | v3a_2 (25.80 TF, +29.0%)
   ( 8192, 8192,256) | 1.237 | 1.215 | 1.205 | 1.214 | 1.025 | 1.025 | 1.028 | v3a_3 (33.53 TF, +20.7%)

4. 交替 A/B 实测耗时表 B：v3 内部演进 v3a(3) vs v3b(2,3,4) vs v3c(2,3,4)（单位 ms，7 轮中位数）
   Shape (M, N, D)   |   a3  |   b2  |   b3  |   b4  |   c2  |   c3  |   c4  | c3 vs b3 | 胜出配置 (等效算力)
   ------------------+-------+-------+-------+-------+-------+-------+-------+----------+--------------------
   ( 1024, 1024,128) | 0.080 | 0.064 | 0.060 | 0.064 | 0.070 | 0.066 | 0.070 |  -8.49%  | b3 ( 4.44 TF)
   ( 2048, 2048,128) | 0.157 | 0.125 | 0.117 | 0.125 | 0.136 | 0.128 | 0.136 |  -8.66%  | b3 ( 9.15 TF)
   ( 4096, 4096,128) | 0.284 | 0.226 | 0.212 | 0.226 | 0.246 | 0.233 | 0.246 |  -8.76%  | b3 (20.22 TF, vs v1 +81%!)
   ( 4224, 4224,128) | 0.293 | 0.233 | 0.219 | 0.233 | 0.254 | 0.240 | 0.254 |  -8.77%  | b3 (20.90 TF)
   ( 4288, 4288,128) | 0.236 | 0.239 | 0.234 | 0.239 | 0.262 | 0.262 | 0.262 | -10.70%  | b3 (20.13 TF)
   ( 8192, 8192,128) | 0.593 | 0.606 | 0.586 | 0.606 | 0.664 | 0.663 | 0.664 | -11.56%  | b3 (29.30 TF)
   (16384,16384,128) | 1.946 | 1.990 | 1.922 | 1.990 | 2.178 | 2.175 | 2.178 | -11.62%  | b3 (35.75 TF, vs v1 +52.6%)
   ( 4096, 4096,256) | 0.355 | 0.340 | 0.332 | 0.332 | 0.334 | 0.339 | 0.334 |  -2.01%  | b3 / b4 (25.88 TF)
   ( 8192, 8192,256) | 1.025 | 1.016 | 0.999 | 1.015 | 1.014 | 1.029 | 1.013 |  -2.87%  | b3 (34.38 TF, < 1 ms!)

5. 核心微架构结论
   (1) 硬件同步取代 mbarrier + 消灭 304B 栈帧带来 +42% 跨代飞跃：
       SM89 同构 Warp 模型下，mbarrier 自旋轮询与 phase[] 落入 Local Memory 的 12 条 LDL/STL 读写是锁死
       v2 天花板（2.77 ms）的元凶；切换至 wait_group + bar.sync 0 后，16384x128 直接从 2.773 ms 暴降至
       1.922 ms（+44%），算力跃升至 35.75 TFLOPS。
   (2) 双锁合一与 WAR 跨 Warp 竞态防护（v3b）：
       由于 Causal Mask 下低序号 Warp 会跳过 mma_attn_v(s)，若在覆写 VSMEM[s] 前缺少 cta_sync，快 Warp 会当场
       踩坏慢 Warp 正在 ldmatrix 读取的 VSMEM[s]（实测约 25.8% 元素失真）。v3b 将 wait_group(2S-2) + cta_sync
       置于 load_v 之前，使每次 cta_sync 同时承担“上一资源 FREE + 下一资源 READY”双重职责，零竞态将每轮同步
       从 3 次压至 2 次，单轮 4096x128 从 0.310 ms 进一步压至 0.212 ms。
   (3) CUTLASS 指令调度军规——为何 v3c 先算 PV 再发 next_K 反而恒定慢 8.5%~11.6%：
       观察到 c2 / c3 / c4 在长序列下耗时几乎逐微秒相等（2.178 / 2.175 / 2.178 ms），证明回退与 DRAM 缓冲级数 S
       无关，而是 SM 内部指令级并行（ILP）损失：cp.async (LDGSTS) 是非阻塞发射指令，v3b 将其排在 mma_attn_v
       之前，使 Swizzle 地址 ALU 计算与 MIO 队列消化 LDGSTS 的过程完全隐藏在 Tensor Core 执行 16 条 HMMA 之下；
       而 v3c 先等 Tensor Core 算完再串行发 LDGSTS + commit_group 并紧贴 wait_group (DEPBAR.LE) + bar.sync，
       导致地址计算与 MIO 管线排空延迟完全裸露在关键路径上。
       准则：【异步搬运发射永远前置到 MMA 计算块之前，绝不紧贴塞在 wait_group + syncthreads 正前方】。
   (4) 后续进一步突破方向：
       * 若将 (load_k, load_v) 合为同一 commit_group 并拔掉腰部 cta_sync（整轮 QK->Softmax->PV 零打断），
         实测可再提速 ~10%~17%（16384x128 达 1.744 ms / 39.4 TFLOPS，8192x256 达 0.844 ms / 40.7 TFLOPS）；
       * 进一步迈向 55~65 TFLOPS 生产级上限的关键则是扩大 Bc（8 -> 32/64，成倍摊薄同步与 64 个 RES 寄存器重缩放税）
         以及将首尾 Q/O 的标量 u16 访存向量化合并。
"""
