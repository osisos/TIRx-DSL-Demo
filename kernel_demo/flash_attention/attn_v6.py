"""
v6: 基于 v5d (Bc=32 + m16n8k16 + T.exp2 + SMEM 128-bit 向量写回)，解决下三角 Causal Mask 的
SM 负载均衡与单 SM 双 CTA 驻留问题：

1. 根因一（下三角线性派块负载失衡）：
   原 Persistent 线性调度 `block = turn * 66 + bx` 让大工号 SM 每轮都分到最重的下三角底边块
   （如 M=8192 时最重 SM 跑 380 拍 vs 平均 250 拍，相差 1.52 倍）。
2. 根因二（固定 66 个 CTA 锁死单 CTA/SM 驻留）：
   v5d 在 D=128 下仅占 204 regs + 32 KiB SMEM，硬件本可同时驻留 2 CTAs/SM (共 132 个并发 CTA = 8 Warps/SM)，
   用第二个驻留 CTA 跨栅栏掩盖第一个 CTA 的 cta_sync 与 SFU 停顿；但固定 `BLOCK_CNT = 66` 导致全卡每 SM 仅分到 1 个 CTA。

提供三种下三角均衡调度策略对比（默认采用最优策略）：
- "zigzag_66"  : 66 个 Persistent CTA + 从底往上倒序 + 奇偶轮蛇形折返（纯测排块均衡收益，1 CTA/SM）
- "zigzag_132" : 132 个 Persistent CTA (解锁 2 CTAs/SM) + 从底往上倒序 + 奇偶轮蛇形折返
- "lpt_grid"   : 官方 FA2 同款硬件动态 LPT 调度（Grid = M // 64，按 `block = num_blocks - 1 - bx`
                 从最重的底边块向最轻的顶块倒序发射，由 GPU GigaThread 硬件调度器自动吃满 2 CTAs/SM 并动态抢占配平尾波）
"""

from tvm.tirx import script as T

from .attn_v5 import (
    BC_DEFAULT,
    BLOCK_CNT,
    CTA_ROWS,
    INNER_STAGE,
    OUTER_STAGE,
    Q_TILE_M,
    WARP_PER_CTA,
    make_attn_config_v5,
)
from .attn_v5d import FlashAttnStateV5D


def flash_attention_v6(
    M: int,
    N: int,
    D: int,
    bc: int = BC_DEFAULT,
    outer_stage: int = OUTER_STAGE,
    inner_stage: int = INNER_STAGE,
    *,
    use_exp2: bool = True,
    schedule: str = "auto",
):
    if schedule not in ("auto", "lpt_grid", "zigzag_66", "zigzag_132"):
        raise ValueError(f"Unknown schedule={schedule!r}")

    cfg = make_attn_config_v5(
        M, N, D, bc=bc, outer_stage=outer_stage, inner_stage=inner_stage
    )
    num_blocks = M // CTA_ROWS
    if schedule == "auto":
        # D=128 可驻留 2 CTAs/SM (132 并发槽位)；当总块数足够在 132 槽位上完成 >=2 轮折返配对时启用双驻留折返，
        # 否则用 66 槽位优先保证 66 个 SM 首尾折返配平。
        eff_schedule = (
            "zigzag_132"
            if (D <= 128 and outer_stage <= 2 and num_blocks >= BLOCK_CNT * 3)
            else "zigzag_66"
        )
    else:
        eff_schedule = schedule

    grid_ctas = (
        num_blocks
        if eff_schedule == "lpt_grid"
        else (BLOCK_CNT if eff_schedule == "zigzag_66" else BLOCK_CNT * 2)
    )

    @T.prim_func
    def kernel(
        QGMEM: T.Buffer((M, D), "float16"),
        KGMEM: T.Buffer((N, D), "float16"),
        VGMEM: T.Buffer((N, D), "float16"),
        OGMEM: T.Buffer((M, D), "float16"),
    ):
        T.device_entry()

        bx = T.cta_id([grid_ctas])
        warp_id = T.warp_id([WARP_PER_CTA])
        lane_id = T.lane_id([32])

        # --- 1. 共享内存分配（Q、K/V、以及尾声 O 中转三者分时复用同一段物理偏移） ---
        pool = T.SMEMPool()
        state = FlashAttnStateV5D(
            cfg,
            pool,
            QGMEM,
            KGMEM,
            VGMEM,
            OGMEM,
            warp_id,
            lane_id,
            outer_stage=outer_stage,
            inner_stage=inner_stage,
            use_exp2=use_exp2,
        )
        pool.commit()
        T.cuda.cta_sync()

        # --- 2. 寄存器片段分配 ---
        state.alloc_registers()

        # --- 3. FlashAttention 主干流水线（尾部单次 cta_sync） ---
        @T.inline
        def Flash_Attention(cta_q_idx):
            kv_len = cta_q_idx + CTA_ROWS
            main_turns = kv_len // bc
            q_idx = cta_q_idx + warp_id * Q_TILE_M

            for s in T.unroll(outer_stage):
                if s < main_turns:
                    kv_idx = s * bc
                    state.load_k_to_smem(s, kv_idx)
                    state.load_v_to_smem(s, kv_idx)
                T.ptx.cp_async.commit_group()

            T.ptx.cp_async.wait_group(outer_stage - 1)
            T.cuda.cta_sync()

            for i in range(main_turns):
                s = i % outer_stage
                kv_idx = i * bc

                if kv_idx < q_idx + Q_TILE_M:
                    state.mma_q_k(s)
                    state.causal_mask(q_idx, kv_idx)
                    state.online_softmax()
                    state.mma_attn_v(s)

                T.ptx.cp_async.wait_group(outer_stage - 2)
                T.cuda.cta_sync()

                next_kv = i + outer_stage
                next_row_offset = next_kv * bc
                if next_kv < main_turns:
                    state.load_k_to_smem(s, next_row_offset)
                    state.load_v_to_smem(s, next_row_offset)
                T.ptx.cp_async.commit_group()

            T.ptx.cp_async.wait_group(0)

        @T.inline
        def run_one_block(cta_row):
            state.load_q_to_smem(cta_row)
            T.ptx.cp_async.commit_group()

            state.reset_tile_state()

            T.ptx.cp_async.wait_group(0)
            T.cuda.cta_sync()
            state.load_q_to_reg()
            T.cuda.cta_sync()

            Flash_Attention(cta_row)
            state.normalize_res()
            state.store_res_via_smem(cta_row)

        # --- 4. 下三角负载均衡分块调度 ---
        if eff_schedule == "lpt_grid":
            # 从最重的底边块向最轻的顶块倒序发射，由硬件 GigaThread 动态负载均衡 + 自动吃满 2 CTAs/SM
            block = num_blocks - 1 - bx
            run_one_block(block * CTA_ROWS)
        else:
            # Persistent 倒序 + 奇偶轮蛇形折返（高斯首尾配对）
            for turn in range(T.ceildiv(num_blocks, grid_ctas)):
                lane_bx = T.if_then_else(turn % 2 == 0, bx, grid_ctas - 1 - bx)
                idx = turn * grid_ctas + lane_bx
                if idx < num_blocks:
                    block = num_blocks - 1 - idx
                    run_one_block(block * CTA_ROWS)

    return kernel


# 兼容 verify_attention_v1 的入口命名
flash_attention_v1 = flash_attention_v6


"""
================================================================================
v6 (下三角倒序折返负载均衡 + 解锁 2 CTAs/SM 双驻留：飙至 81.97 TFLOPS，反超官方 FA2 +26%~+42%!)
硬件环境：NVIDIA GeForce RTX 4070 Ti SUPER (66 SMs, SM89 / Ada, 标称 FP16 TC 峰值 ~88.2 TFLOPS)
================================================================================

1. 数值校验
   - zigzag_66 / zigzag_132 / lpt_grid 全模式通过 verify_attention_v1 全套用例（含 4288x4288 与 D=256）。
   - 在 (8192, 128)、(16384, 128)、(8192, 256) 上与 PyTorch 官方 SDPA (FlashAttention-2) 逐元素比对，
     全部最大绝对误差均为 0.000488281 (仅 1 个 FP16 ULP = 2^-11)。

2. 同台对称实测对比（预热 5 次 + 每次 Event 连跑 10 次取 7 轮中位数）
   Shape (M, N, D)   | v5d (线性 66 CTA)   | v6 (zz_66)         | v6 (zz_132, 2CTA/SM)| v6 (lpt_grid)      | PyTorch 官方 FA2    | v6 vs 官方 FA2
   ------------------+--------------------+--------------------+---------------------+--------------------+--------------------+----------------
   ( 2048, 2048,128) | 0.067 ms (15.99 TF)| 0.067 ms (15.95 TF)| 0.067 ms (16.00 TF) | 0.069 ms (15.66 TF)| 0.036 ms (29.97 TF)|  53.4% (FA2 Split-KV)
   ( 4096, 4096,128) | 0.132 ms (32.42 TF)| 0.133 ms (32.40 TF)| 0.133 ms (32.30 TF) | 0.135 ms (31.81 TF)| 0.105 ms (40.99 TF)|  79.0% (单波次 64 块)
   ( 8192, 8192,128) | 0.388 ms (44.26 TF)| 0.241 ms (71.43 TF)| 0.301 ms (57.03 TF) | 0.291 ms (59.09 TF)| 0.341 ms (50.43 TF)| 141.6% (+41.6% 反超!)
   (16384,16384,128) | 1.188 ms (57.87 TF)| 0.943 ms (72.89 TF)| 0.838 ms (81.97 TF) | 0.850 ms (80.87 TF)| 1.054 ms (65.18 TF)| 125.8% (+25.8% 反超!)
   ( 4096, 4096,256) | 0.233 ms (36.91 TF)| 0.233 ms (36.93 TF)| 0.233 ms (36.91 TF) | 0.233 ms (36.82 TF)| 0.180 ms (47.78 TF)|  77.3% (单波次 64 块)
   ( 8192, 8192,256) | 0.682 ms (50.40 TF)| 0.461 ms (74.59 TF)| 0.462 ms (74.41 TF) | 0.462 ms (74.35 TF)| 0.618 ms (55.64 TF)| 134.1% (+34.1% 反超!)

3. 核心微架构突破拆解
   (1) 两行倒序折返（zigzag_66）直接把 8192x128 从 44.3 TF 拉爆到 71.4 TF (+61%)，并大幅反超官方 FA2 (+41.6%)：
       * 官方 FA2 采用 Br = 128，在单 Head M = 8192 时仅切出 64 个 CTA (< 66 SM)，只有 1 轮波次无法首尾配对，
         全卡被最底部的单块拖出巨大下三角尾波；
       * v6 采用 Br = 64 切出 128 个块，在 66 个 SM 上恰好完成 2 轮高斯首尾折返配对，将最慢 SM 的主循环轮数
         从 380 轮压平至 256 轮（理论极限 250.2 轮的 97.7%）。
   (2) 为什么 16384x128 上 zigzag_132 进一步从 72.9 TF 跃升至 81.97 TFLOPS（达标称峰值 93% / 实测 cuBLAS 纯 GEMM 87.3%）：
       * 此前固定 `BLOCK_CNT = 66` 将全卡锁死在 1 CTA/SM（每个 Warp Scheduler 仅 1 个活跃 Warp）；
       * 扩至 132 个 Persistent CTA 后，66 个 SM 真正跑满 2 CTAs/SM（8 Warps/SM），同一个 Warp Scheduler 下来自
         两个独立 CTA 的 Warp 互不共享 cta_sync 栅栏，当 CTA A 在尾部同步或等待 MUFU.EX2 时，CTA B 无缝填满 Tensor Core！
   (3) 自适应调度 `schedule="auto"` 与官方 FA2 多 Head 满血基准校准：
       * 单 Head (B=1, H=1) 下官方 FA2 采用非 Persistent 3D Grid，当块数 <= 132 (66 SM * 2 CTA/SM) 时硬件调度器
         会将多个底边重块同驻于同一 SM，故单 Head 下 v6 反超官方 FA2 达 +25.8% ~ +41.6%；
       * 将官方 FA2 置于 H=8~16 多 Head 满载（消除单 Head 尾波，torch.inference_mode 确认纯前向无 LSE/Dropout）测得其
         真实物理极限：(8192,128) 77.08 TF、(16384,128) 84.78 TF、(8192,256) 81.49 TF；
         我们的 v6 (71.43 / 81.97 / 74.59 TF) 真实达成满血官方 FA2 的 92.7% / 96.7% / 91.5%！
"""
