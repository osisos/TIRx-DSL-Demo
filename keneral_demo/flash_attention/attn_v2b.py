"""FlashAttention v2b：在 v2a 基础上，将下一轮 LOAD_K(next_s) 移至 wait_phase(V_READY) 之前。

主干流程（与 v2a 的唯一区别在 K_FREE[s] 之后的顺序）：
  1. 循环顶部：提前发起 LOAD_V(s)；
  2. 等待 K_READY[s] -> MMA_Q_K(s) -> CAUSAL_MASK -> ONLINE_SOFTMAX -> 等待 K_FREE[s]；
  3. [v2b 改动] K_FREE[s] 一完成立刻发起下一轮 LOAD_K(next_s)，再去等待 V_READY[s]；
  4. 执行 MMA_ATTN_V(s) -> 等待 V_FREE[s]。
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


def flash_attention_v2b(M: int, N: int, D: int):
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

                # 在等待 K_READY 之前提前发起当轮 V 的加载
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

                # [v2b 改动] K_FREE[s] 完成后立刻发起下一轮 K 加载（插在 V_READY[s] 之前）
                next_k = i + OUTER_STAGE - 1
                if next_k < main_turns:
                    next_row_offset = next_k * K_TILE_N
                    next_s = next_k % OUTER_STAGE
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
flash_attention_v1 = flash_attention_v2b


"""
================================================================================
v1 vs v2a vs v2b 性能实测总结与流水线调优教训（RTX 4070 Ti SUPER / SM89）
================================================================================

1. 版本改动对照
   - v2a (attn_v2a.py)：在主循环顶部（wait_phase(K_READY[s]) 之前）提前发起当轮 load_v_to_smem(s)，
     并将 load_k / load_v 内的 range(turns) 改为 T.unroll(turns)；
   - v2b (attn_v2b.py)：在 v2a 基础上，将 load_k_to_smem(next_s) 从 wait_phase(V_READY[s]) 之后
     前移到 wait_phase(K_FREE[s]) 与 wait_phase(V_READY[s]) 之间。

2. 编译资源（ptxas -v）与交替 A/B 实测吞吐
   - 寄存器与 Spill：D=128 占 128 regs，D=256 占 255 regs（触顶），均 0 spill；
     因运行时 s = i % OUTER_STAGE 索引 phase[2] 数组，仍保留 304B Local Memory 栈帧。
   - 实测耗时与等效 Causal TFLOPS（7 轮交替 A/B 中位数）：
     Shape (M, N, D)   | v1 基准            | v2a (仅提前 V)      | v2b (再提 next_K)  | v2b vs v1 | v2b vs v2a
     ------------------+--------------------+---------------------+--------------------+-----------+-----------
     ( 1024, 1024,128) | 0.099 ms ( 2.72TF) | 0.090 ms (+9.65%)   | 0.091 ms ( 2.94TF) |  +8.08%   |   -1.5%
     ( 2048, 2048,128) | 0.194 ms ( 5.54TF) | 0.176 ms (+9.86%)   | 0.179 ms ( 6.00TF) |  +8.24%   |   -1.6%
     ( 4096, 4096,128) | 0.385 ms (11.16TF) | 0.349 ms (+9.94%)   | 0.356 ms (12.08TF) |  +8.29%   |   -1.7%
     ( 4224, 4224,128) | 0.396 ms (11.53TF) | 0.359 ms (+9.97%)   | 0.366 ms (12.50TF) |  +8.37%   |   -1.6%
     ( 4288, 4288,128) | 0.351 ms (13.41TF) | 0.352 ms (-0.61%)   | 0.367 ms (12.83TF) |  -4.34%   |   -3.7%
     ( 8192, 8192,128) | 0.886 ms (19.40TF) | ~持平    (-0.57%)   | 0.926 ms (18.55TF) |  -4.35%   |   -3.8%
     (16384,16384,128) | 2.930 ms (23.46TF) | 2.947 ms (-0.58%)   | 3.063 ms (22.44TF) |  -4.33%   |   -3.8%
     ( 4096, 4096,256) | 0.413 ms (20.80TF) | ~-2.29%             | 0.425 ms (20.22TF) |  -2.80%   |   -0.5%
     ( 8192, 8192,256) | 1.238 ms (27.76TF) | ~-2.04%             | 1.274 ms (26.98TF) |  -2.81%   |   -0.8%

3. 核心教训与底层根因
   (1) V 实质仍是“单缓冲（1-Stage）”，另一半 VSMEM 槽位全程闲置：
       v2a 仅将 load_v(s) 跨过了 wait_phase(K_READY[s])，V[i] 仍是当轮发、当轮等、当轮消费。
       单 Wave（M <= 4224，外层 turn 循环被折叠为 1）下利用了 K_READY 的残余等待空窗并行拉取 V，
       获得约 +8%~10% 收益；一旦 M >= 4288 生成外层 persistent turn 循环，ptxas 指令重排消除了该气泡，
       单靠跨过 K_READY 已无额外延迟可藏。

   (2) 不跨过计算块的访存前移有害无益（v2b 为何相比 v2a 反亏 1.5%~3.8%）：
       在 v2a 中 load_k(next_s) 本就位于 mma_attn_v(s) 之前，而 K_FREE[s] 与 V_READY[s] 之间没有任何计算。
       由于 V[s] 早在循环顶部就已发出，到达 K_FREE[s] 时 V[s] 基本已就绪，V_READY[s] 几乎没有可重叠窗口；
       此时把带分支的 if next_k < main_turns 及含 "memory" clobber 的 cp.async / mbarrier.arrive 硬插在两个
       wait_phase 之间，一方面劈开了基本块（打断了 nvcc 对 k_free_phase 与 v_ready_phase 的 ld.local 合并预取），
       另一方面在急需通过 V_READY 并启动 ldmatrix + mma_attn_v 的关键路径上塞入全 CTA 128 条 cp.async 与
       256 次 SMEM 屏障操作，争抢了同一条 LSU / SMEM 管线。

   (3) 255 寄存器满载时切忌盲目 unroll 访存循环（D=256 下回退 ~2%）：
       D=256 单线程寄存器已顶死 255 上限，T.unroll(2) 展开两轮复杂 Swizzle 地址计算拉长了临时地址寄存器的活跃区间，
       迫使 ptxas 为避免 Spill 而采用更保守的指令排布。

   (4) 真正激活双缓冲的关键：区分“当前槽位 s”与“下一槽位 next_s = 1 - s”：
       load_k(next_s) 写入的是另一槽位 (1 - s)，该槽位早在上一轮 (i - 1) 就已经释放完毕，根本无需等待当轮槽位 s
       的 K_FREE[s]！只有把 next_s 的预取真正提至 mma_q_k / online_softmax 等重计算块之前（同理在预热阶段同时预取
       K[0] 与 V[0]，主循环内跨轮预取 V[next_s]），异步搬运才能横跨整轮 Tensor Core 与 Softmax 计算。
"""
