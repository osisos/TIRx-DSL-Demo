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


def flash_attention_v3d(M: int, N: int, D: int, outer_stage: int = OUTER_STAGE):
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

            # 预热第 0 组：单独发起 K[0]
            if 0 < main_turns:
                state.load_k_to_smem(0, 0)
            T.ptx.cp_async.commit_group()

            # 预热后续 outer_stage - 1 组：按消费时间线成对交错发起 (V[s], K[s + 1])
            for s in T.unroll(outer_stage - 1):
                if s < main_turns:
                    state.load_v_to_smem(s, s * K_TILE_N)
                next_pre_k = s + 1
                if next_pre_k < main_turns:
                    state.load_k_to_smem(next_pre_k, next_pre_k * K_TILE_N)
                T.ptx.cp_async.commit_group()

            # 等待第 0 组 K[0] 就绪，保留 outer_stage - 1 组 (V, K) 对在途
            T.ptx.cp_async.wait_group(outer_stage - 1)
            T.cuda.cta_sync()

            # 主循环（每轮仅 1 次 cta_sync，同时承载 V[i-1]_FREE / K[i]_FREE / V[i]_READY / K[i+1]_READY）
            for i in range(main_turns):
                s = i % outer_stage
                kv_idx = i * MMA_N

                if kv_idx < q_idx + Q_TILE_M:
                    state.mma_q_k(s)

                if kv_idx < q_idx + Q_TILE_M:
                    if kv_idx + K_TILE_N > q_idx:
                        state.causal_mask(q_idx, kv_idx)
                    state.online_softmax()

                # 等待当轮成对的 (V[i], K[i + 1]) 加载完成
                T.ptx.cp_async.wait_group(outer_stage - 2)
                T.cuda.cta_sync()

                # 成对发起 (V[i + outer_stage - 1], K[i + outer_stage]) 并合并为 1 个 commit_group
                next_v = i + outer_stage - 1
                next_v_row_offset = next_v * K_TILE_N
                # 直接对循环变量 i 取模，使 TIRx 识别非负上界（2/4 级自动退化为位与，3 级免去有符号 floormod 修正）
                next_vs = (i + outer_stage - 1) % outer_stage
                if next_v < main_turns:
                    state.load_v_to_smem(next_vs, next_v_row_offset)

                next_k = i + outer_stage
                next_k_row_offset = next_k * K_TILE_N
                if next_k < main_turns:
                    # (i + outer_stage) % outer_stage == s，原地复用刚释放的 K[s] 槽位，省去一次取模
                    state.load_k_to_smem(s, next_k_row_offset)
                T.ptx.cp_async.commit_group()

                # mma p v
                if kv_idx < q_idx + Q_TILE_M:
                    state.mma_attn_v(s)

            # 收尾清空在途队列并同步，防止 Persistent 下一轮 turn 预热覆盖慢 warp 正在读的尾拍 V
            T.ptx.cp_async.wait_group(0)
            T.cuda.cta_sync()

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
flash_attention_v1 = flash_attention_v3d


"""
================================================================================
v3d (四锁合一：单次腰部 cta_sync / 轮, OUTER_STAGE = 2, 3, 4) 性能实测记录与结论
硬件环境：NVIDIA GeForce RTX 4070 Ti SUPER (66 SMs, SM89 / Ada, FP16 TC 峰值 ~88.2 TFLOPS)
================================================================================

1. v3d 核心流水线拓扑（四锁合一 + 半拍错相成对入队）
   - 相位错开设计：预热阶段让 K 领先 S 拍、V 领先 S - 1 拍（第 0 组单发 K[0]，后续 S - 1 组按实际
     消费时间线成对打包 (V[s], K[s+1])），将主循环内唯一的 T.cuda.cta_sync() 置于腰部
     （mma_q_k + online_softmax 之后、mma_attn_v 之前）。
   - 一把锁同时兑现 4 个跨 Warp 同步承诺（即使在 OUTER_STAGE = 2 下也零竞态成立）：
     (1) V[i-1]_FREE：所有 Warp 已完成上一轮后半段的 mma_attn_v(i-1)，可安全复用 (i + S - 1) % S 槽位；
     (2) K[i]_FREE  ：所有 Warp 已完成本轮前半段的 mma_q_k(i)，可原地复用当前槽位 (i + S) % S == s；
     (3) V[i]_READY ：配合 wait_group(S - 2)，本轮后半段 mma_attn_v(i) 可立即执行；
     (4) K[i+1]_READY：下一轮开头的 mma_q_k(i+1) 无需循环头/尾栅栏即可直接启动。
   - 三个关键边界与指令细节：
     * 成对合并 commit_group：(V[i + S - 1], K[i + S]) 同生共死，合并为每轮 1 次 commit_group()，
       既严格对齐 S >= 3 时的 cp.async FIFO 退休顺序，又将 MIO 队列提交指令减半；
     * 免分支/免冗余取模：next_k 直接复用槽位 s；next_vs 直接对循环归纳变量写 (i + S - 1) % S，使 TIRx
       保留 i >= 0 非负上界（S = 2, 4 自动退化为位运算 & 1 / & 3；S = 3 免去有符号 floormod 修正）；
     * Persistent 跨轮次收尾同步：主循环退出后执行 wait_group(0) + cta_sync()，防止 M >= 4288 多轮调度
       时快 Warp 进入下一轮 turn 预热踩坏慢 Warp 正在消费的尾拍 V。

2. 编译资源（ptxas -v，全部通过 64x64 / 64x72 / 128x128x256 / 4288x4288 数值校验）
   - OUTER_STAGE = 2, 3, 4 全系达成：0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads。
   - 寄存器占用：D = 128 恒为 128 registers；1 barrier。

3. 交替 A/B 实测耗时对比表：v3b (2 次同步/轮) vs v3d (1 次同步/轮, S = 2, 3, 4)（单位 ms，5 轮中位数）
   Shape (M, N, D)   | v3b_2 | v3b_3 | v3d_2 | v3d_3 | v3d_4 | v3d 最优配置 (等效算力 / 对比基准)
   ------------------+-------+-------+-------+-------+-------+------------------------------------------
   ( 1024, 1024,128) | 0.065 | 0.060 | 0.063 | 0.056 | 0.064 | v3d_3 ( 5.09 TF, vs v3b_3 +7.1%)
   ( 2048, 2048,128) | 0.126 | 0.117 | 0.123 | 0.109 | 0.125 | v3d_3 (10.13 TF, vs v3b_3 +7.3%)
   ( 4096, 4096,128) | 0.249 | 0.231 | 0.242 | 0.214 | 0.246 | v3d_3 (20.34 TF, vs v3b_3 +7.9%)
   ( 4224, 4224,128) | 0.256 | 0.238 | 0.250 | 0.220 | 0.253 | v3d_3 (21.09 TF, vs v3b_3 +8.2%)
   ( 4288, 4288,128) | 0.240 | 0.232 | 0.235 | 0.256 | 0.239 | v3d_2 (20.34 TF, vs v3b_2 +2.1%)
   ( 8192, 8192,128) | 0.602 | 0.581 | 0.591 | 0.643 | 0.599 | v3d_2 (29.29 TF, vs v3b_2 +1.9%)
   (16384,16384,128) | 1.992 | 1.923 | 1.955 | 2.123 | 1.983 | v3d_2 (35.28 TF, vs v3b_2 +1.9%)
   ( 4096, 4096,256) | 0.360 | 0.358 | 0.354 | 0.358 | 0.341 | v3d_4 (25.56 TF, vs v3b_3 +5.0%)
   ( 8192, 8192,256) | 1.016 | 0.999 | 1.008 | 0.982 | 1.005 | v3d_3 (35.28 TF, vs v3b_3 +1.7%, < 1 ms)

4. 微架构分析与为何当前架构卡在 ~35.5 TFLOPS（尚未突破 40+ TFLOPS 的根本原因）
   (1) v3d 的收益与边界：
       * 同阶 S = 2 下，v3d_2 在全部 9 个形状上稳定击败 v3b_2；单波次 (M <= 4224) 与 D = 256 大头维下，
         v3d_3 / v3d_4 刷新整个 v1~v3 系列的最佳成绩（4096x128 压至 0.214 ms，8192x256 压至 0.982 ms）。
       * 多波次 (M >= 4288, D = 128) 下 S = 3 回退至 2.123 ms，是因为半拍错相在 S = 3 时每轮需执行两次
         独立的非 2 次幂 % 3 魔数乘法（i % 3 与 (i + 2) % 3），整数 ALU 税超过了第 3 级缓冲收益；而 S = 2, 4
         依靠位与运算免除除法税，回落至 1.955 / 1.983 ms。
   (2) 为什么把同步压到极致（1 次 cta_sync / 轮）后，依然卡在 ~35.5~40 TFLOPS 门前？
       核心瓶颈已经从“外层同步开销”转移到了【attn_common.py 的分块粒度 K_TILE_N (Bc) = 8】：
       * 在 Bc = 8 下，每轮有效 Tensor Core 计算仅有 24 条 HMMA（8 条 QK m16n8k16 + 16 条 PV m16n8k8，
         单 Warp 仅需 ~96 周期）；
       * 但每推进这短短 8 列，online_softmax 都要对全部 64 个输出累加寄存器（D=128，D=256 时为 128 个）执行
         64 条 FP32 FMUL 重缩放，外加 8 条 Warp Shuffle (SHFL.SYNC)、6 条超越函数 MUFU.EX2、24 条单矩阵
         ldmatrix.x1 以及 Swizzle 地址计算；且 PV 被迫使用半吞吐的 m16n8k8 而非满吞吐的 m16n8k16！
       * 同时 BLOCK_CNT = 66（每 SM 仅驻留 1 个 CTA = 4 个 Warp，恰好每个 Warp Scheduler 只有 1 个活跃 Warp），
         一旦遇到 SHFL / MUFU / DEPBAR / BAR.SYNC 延迟，硬件调度器零备选 Warp 可切换。
   (3) 迈向 40 -> 60+ TFLOPS（v4 演进路线）：
       * 第一步（仍在 Bc = 8 内微调，可摸到 ~39.5~40.7 TFLOPS）：在 S >= 3 下将唯一一次 cta_sync 从“腰部”移到
         “尾部”，让 QK -> Softmax -> PV 全程零栅栏连贯执行；
       * 真正的跨代突破（v4，冲刺 50~65+ TFLOPS）：将 K_TILE_N (Bc) 从 8 扩大到 32 或 64！这样：
         1) 64 个 RES 累加器的重缩放 FMUL、行规约 SHFL 与每轮 cta_sync 瞬间被摊薄 4~8 倍；
         2) PV 从半速的 m16n8k8 + ldmatrix.x1 升级为满速的 m16n8k16 + ldmatrix.x4（PV 指令数直接减半）；
         3) 将 Q/O 全局内存标量半字读写升级为 128-bit 向量化访存，并用 exp2f + log2(e) 预缩放消除昂贵乘法。
"""
