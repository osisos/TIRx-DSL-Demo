# 三代 GPU 算子 DSL 深度横评：Triton vs TileLang vs TIRx (`attn_v6`)

> **实验硬件**：NVIDIA GeForce RTX 4070 Ti SUPER（66 SMs，Ada Lovelace `sm_89`，每 SM `65,536` 个 32-bit 寄存器，`100 KiB` 共享内存上限 / 单 CTA 可用动态共享内存上限 `99 KiB` = `101,376 B`，系统保留 `1 KiB`/CTA；48 MiB L2 Cache；FP16 Tensor Core 标称峰值 `~88.2 TFLOPS`）
> **软件栈**：CUDA Toolkit `12.9`、PyTorch `2.6.0`、Triton `3.2.0`、TileLang（内置 TVM/TIRx）与 TVM `0.26`（`TIRx` 扩展 DSL）
> **任务定义**：单 Head 因果下三角 Causal FlashAttention-2 前向（FP16 输入 `Q, K, V` $\to$ FP32 累加 Online Softmax 与 $P V$ $\to$ FP16 输出 `O`，掩码条件 $k \le q$）
> **关联代码与编译产物**：
> - `TIRx` 手写极限版：[attn_v6.py](./attn_v6.py)、[attn_v5.py](./attn_v5.py)、[attn_v5d.py](./attn_v5d.py)
> - `TileLang` 声明式实现：[attn_tilelang.py](./attn_tilelang.py)、[attn_v6_tilelang.py](./attn_v6_tilelang.py)（降级 TIRx 快照：[attn_v6_tilelang.sm89.tirx](./attn_v6_tilelang.sm89.tirx)）
> - `Triton` 高性能实现：[attn_triton.py](./attn_triton.py)
>   - `BLOCK_M=64` 退化布局快照（`warpsPerCTA = [1, 4]`）：[attn_triton_64x32_w4s2.sm89.ttgir](./attn_triton_64x32_w4s2.sm89.ttgir)
>   - `BLOCK_M=128` 甜点布局快照（`warpsPerCTA = [8, 1]`）：[attn_triton_128x64_w8s3.sm89.ttgir](./attn_triton_128x64_w8s3.sm89.ttgir)

---

## 一、 问题缘起与实验方法论校准（推理起点）

在完成了 `TIRx` 从 `v1`（`23.5 TFLOPS`）到 `v6`（`82.0 TFLOPS`）的手工微架构打磨后，一个自然的工程追问是：**如果改用更高层抽象的编译器 DSL——如声明式 Tile 级框架 `TileLang` 或工业界主流的 Block 级 SPMD 框架 `Triton`——编译器自动综合出的 Kernel 距离手写 `attn_v6` 究竟有多远？差距产生在哪一层硬件资源或编译 Pass 上？**

在动手下结论前，我们先排除了两处极易污染结论的**测量陷阱**：

1. **环境路由隔离**：本仓库 `.pth` 钩子（`_gpu_source_paths.py`）检测到脚本路径含 `keneral_demo/` 时默认切换至 `tvm026` 兼容层，直接运行 `attn_tilelang.py` 会因混链旧版 TVM 报 `_ZTIN3tvm7codegen8CodeGenCE` 未定义符号；因此运行 `TileLang` 必须显式指定 `GPU_DEV_PROFILE=tilelang`，运行 `attn_v6` 指定 `GPU_DEV_PROFILE=tvm026`，而 `attn_triton.py` 仅依赖 PyTorch + Triton，独立于 TVM 运行时。
2. **计时口径对称化（消除 ~7% 虚假损耗）**：
   - `attn_tilelang.py` 默认使用 `@tilelang.jit(out_idx=[3])` 搭配 `profiler.do_bench()`：每次计时调用内部都会执行一次 `torch.empty((M, D))` 输出内存分配，且每次运行前刷空 `256 MiB` L2 缓冲区并取均值（在 `8192×8192×128` 上测出 `357.3 μs / 48.08 TFLOPS`）；
   - 而 `attn_v6` 的历史基准采用**预分配输出张量 + L2 热态（10 次连发 CUDA Event 取多轮中位数）**。对于 `8192×128`，`Q, K, V, O` 四张量合计仅 `8 MiB`，完全常驻于 RTX 4070 Ti SUPER 的 `48 MiB` L2 Cache 中；
   - 为保证绝对公平，我们在测试前统一执行 50 次 `4096×4096` FP16 GEMM 预热以拉满并锁定 GPU Boost 稳态时钟，统一采用**预分配输出张量（零动态内存分配）**，同时采集 **L2 热态（10 连发中位数）** 与 **L2 冷态（每次刷空 `256 MiB` 缓冲区中位数）** 双口径数据，并在每个独立进程内实测 PyTorch 官方 `F.scaled_dot_product_attention(..., is_causal=True)`（FlashAttention-2）作为跨进程时钟校准锚点（两进程 `16384×128` FA2 锚点分别为 `64.69 TF` 与 `64.68 TF`，漂移 `< 0.02%`）。

---

## 二、 四方同台对称实测总表

### 1. 数值精度校验
在全部 7 组测试尺寸（$M \in [1024, 16384], D \in \{128, 256\}$）下，`attn_v6`、`attn_tilelang` 与 `attn_triton` 对比 PyTorch 官方 FlashAttention-2 的逐元素最大绝对误差均为 **`0.0002441 ~ 0.00048828125`**（即 $0.5 \sim 1$ 个 FP16 ULP $= 2^{-11}$），对比 CPU/GPU FP64 精确参考的最大绝对误差为 $5.5 \times 10^{-4} \sim 1.2 \times 10^{-3}$，三者在数学与 IEEE 半精度舍入行为上完全等价。

### 2. 全尺寸吞吐与延迟对比（因果有效算力按 $2 M N D$ 计）

下表同时列出 `Triton` 的**同分块基线**（与 `v6`、`TileLang` 完全一致的 `64×32, 4 warps, 2 stages` + 官方教程默认顺序派块 `spt`）与 **SM89 调优版**（`schedule="auto"`，自适应最优分块 + `lpt` 倒序派块），单元格格式为 **`L2 热态 TFLOPS`（括号内为 `L2 冷态 TFLOPS`）**：

| Shape `(M, N, D)` | `Triton` 同分块 (`64x32 spt`) | `Triton` 调优 (`auto lpt`) | `TileLang` 原版 (`64x32 spt`) | `TIRx attn_v6` (`auto` 折返) | PyTorch 官方 FA2 (`H=1`) | 单核最优胜出者 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `( 1024,  1024, 128)` | `5.28 TF` | `6.71` (`6.40`) `TF` | `7.45` (`7.08`) `TF` | **`7.80`** (**`7.08`**) `TF` | `14.32` (`11.92`) `TF`* | `attn_v6` *(FA2 切 Split-KV)* |
| `( 2048,  2048, 128)` | `10.72 TF` | `14.04` (`14.16`) `TF` | `15.58` (`15.20`) `TF` | **`15.99`** (**`15.20`**) `TF` | `29.85` (`28.13`) `TF`* | `attn_v6` *(FA2 切 Split-KV)* |
| `( 4096,  4096, 128)` | `22.23 TF` | `29.33` (`29.13`) `TF` | `31.90` (`31.30`) `TF` | **`32.49`** (**`31.33`**) `TF` | `41.20` (`39.95`) `TF`* | `attn_v6` / `TileLang` |
| `( 8192,  8192, 128)` | `37.60 TF` | `60.44` (`60.13`) `TF` | `52.30` (`51.43`) `TF` | **`65.54`** (**`64.08`**) `TF` | `50.50` (`49.20`) `TF` | **`attn_v6` (领先 +8%~+25%)** |
| `(16384, 16384, 128)` | `47.67 TF` | **`86.61`** (`79.32`) `TF` | `61.37` (`61.01`) `TF` | `80.90` (**`80.12`**) `TF` | `64.68` (`64.34`) `TF` | **热态 `Triton` / 冷态 `attn_v6`** |
| `( 4096,  4096, 256)` | `27.37 TF` | `29.24` (`24.97`) `TF` | `36.36` (`35.79`) `TF` | **`36.66`** (**`35.85`**) `TF` | `43.58` (`42.15`) `TF`* | `attn_v6` / `TileLang` |
| `( 8192,  8192, 256)` | `37.42 TF` | `59.66` (`55.55`) `TF` | `49.86` (`54.03`) `TF` | **`74.30`** (**`72.79`**) `TF` | `51.17` (`50.46`) `TF` | **`attn_v6` (领先 +25%~+49%)** |

*(注：桌面级 RTX 4070 Ti SUPER 在冷芯片瞬态 Boost `~2850 MHz` 下，`attn_v6` 在 `8192×128` 可达 `71.4 TF`、`16384×128` 可达 `82.0 TF`；上表所有框架均锁定在连续负载稳态频率 `~2640 MHz` 下同场比对，相对倍率完全一致。)*

---

## 三、 推理第一站：`TileLang` vs `attn_v6` 的消融归因

观察上表中 `TileLang` 与 `attn_v6` 的曲线，最引人注目的反差在于：**当 $M \le 4096$ 时（总块数 $M/64 \le 64 < 66\text{ SMs}$，全卡不足 1 个波次，总耗时 100% 由最底部单个重块 CTA 决定），160 行 `TileLang` 与 650 行手写 `attn_v6` 在冷态下几乎毫秒不差（`4096×128` 同为 `31.3 TF`，`4096×256` 同为 `35.8 TF`）；但一旦跨过 $M \ge 8192$，`attn_v6` 突然拉开 `+25% ~ +49%` 的巨大优势！**

检查 `TileLang` 生成的 CUDA 源码与 `ptxas -v` 统计可以确认，在**单 CTA 内部**，`TileLang` 编译器确实自动综合出了极高质量的代码：`128B Swizzle` 共享内存、`cp.async.cg 16B` 双级流水线并静态剥离（Loop Peeling）最后 2 步、`ldmatrix.x4` / `ldmatrix.x4.trans` 配合 `mma.m16n8k16`（`GemmWarpPolicy.FullRow` 对应 `warpsPerCTA = [4, 1]`）、4-lane `shfl.xor` 归约、`exp2f` 换底，以及尾声将 `O_shared` 别名复用到 `Q_shared`（偏移 `+0`）做 `uint4` 128-bit 向量写回。

为了精确定量长序列下 $+25\% \sim +49\%$ 差距的来源，我们对 `TileLang` 做了逐步单变量消融实验：

### 1. `TileLang` 消融实验数据（稳态频率下对比）

| `TileLang` 变体改动 | `(8192, 8192, 128)` 热 / 冷 | `(16384, 16384, 128)` 热 / 冷 | `(8192, 8192, 256)` 热 / 冷 | 动态 SMEM / 驻留表现 |
| :--- | :---: | :---: | :---: | :--- |
| `orig`（原版正向 `bx` 递增） | `47.87` / `47.26 TF` | `56.35` / `61.23 TF` | `54.12` / `53.69 TF` | `48 KiB` ($D=128$) / `96 KiB` ($D=256$) |
| `+ lpt`（仅改 1 行 `bx = nb - 1 - raw_bx`） | `51.24` / `50.62 TF` | `71.31` / **`76.87 TF`** | **`73.01`** / **`72.35 TF`** | `48 KiB` ($D=128$, 2 CTA/SM) / `96 KiB` ($D=256$) |
| `+ lpt_fastmask`（主循环跳过满块掩码） | `52.01` / `51.31 TF` | `72.33` / `72.01 TF` | `70.49` / `69.66 TF` | `48 KiB`，消除非对角块 `q_idx >= k_idx` |
| `+ lpt_qfrag`（`Q` 搬入 `alloc_fragment`） | `50.85` / `50.29 TF` | `70.60` / `70.48 TF` | `70.48` / `69.76 TF` | 叠加 `B_local[64]` 顶满寄存器上限 |
| `+ zigzag_66`（66 Persistent CTA 蛇形折返） | **`68.25`** / **`67.11 TF`** | `70.46` / `70.29 TF` | **崩溃 (`128 KiB > 99 KiB`)** | **跨 `turn` 循环别名失效，暴涨至 `64/128 KiB`！** |
| `+ zigzag_132`（132 Persistent CTA 蛇形折返） | `52.87` / `52.22 TF` | `70.57` / `76.17 TF` | **`74.02`** / **`73.10 TF`** | $16\text{K}$ 下因 `64 KiB` **静默丢失 2 CTA/SM 退回 1 CTA/SM** |

*(注：`8192×256` 下 `zigzag_132` 之所以未崩溃，是因为 `ceildiv(128, 132) = 1` 轮被编译器化简消去了外层 `turn` 循环，使 `O_shared` 与 `Q_shared` 重新合并回 `96 KiB`；而 `zigzag_66` 有 2 轮循环，直接触发 `128 KiB` 越界。)*

### 2. 三层物理根因拆解

1. **根因一（占长序列差距的 65%~75%）：正向 `bx` 递增派块触发了最坏的 SPT（Shortest-Processing-Time-First）尾波。**
   原版 `with T.Kernel(ceildiv(M, 64)) as bx` 中，`bx = 0` 仅迭代 2 步 KV，而末尾块迭代 256 步（$8\text{K}$）或 512 步（$16\text{K}$）。硬件 GigaThread 调度器按 `blockIdx.x` 从小到大发射，导致全卡先飞速吃完顶角轻块，**把最沉重的底边巨块留到最后才上卡**，数十个 SM 提前完工干等。仅加一行倒序 `bx = num_blocks - 1 - raw_bx`（LPT），`8192×256` 立即从 `53.7 TF` 暴涨 `+35%` 至 **`72.4 ~ 73.0 TF`**（直接追平 `attn_v6`！）。而在 `8192×128` 上单改 LPT 仍停在 `51.2 TF`，是因为 $D=128$ 可驻留 2 CTAs/SM（全卡 `132` 并发槽位 $> 128$ 块），所有块在第一波同时上卡导致重块同驻同一 SM；一旦改用 1 CTA/SM 的 `zigzag_66` 做首尾高斯配对，吞吐立刻跳至 **`68.25 TF`**（甚至因 `TileLang` 静态剥离了对角线最后 2 步、主循环无分支，在单 CTA/SM 下比 `v6 zigzag_66` 的 `65.5 TF` 还略快 `~4%`）。
2. **根因二（决定 $16\text{K}$ 能否站稳 `80+ TFLOPS` 的天花板）：`Q` 常驻 SMEM 叠加跨循环生命周期盲区，击穿了 2 CTAs/SM 双驻留。**
   - 在 `TileLang` 中，`Q` 全程放在 `Q_shared`（`16 KiB`）参与 `T.gemm(Q_shared, K_shared, ...)`，加上双缓冲 `K_shared`（`16 KiB`）和 `V_shared`（`16 KiB`）共占 **`48 KiB`**；当套上 Persistent `for turn` 循环实现 `zigzag_132` 时，编译器的共享内存复用分析无法跨循环迭代证明上一轮尾声的 `O_shared` 与下一轮开头的 `Q_shared` 生命周期互不重叠，导致动态 SMEM 膨胀至 **`64 KiB`**（$D=256$ 下膨胀至 **`128 KiB`** 直接报错）。$64\text{ KiB} \times 2 > 100\text{ KiB}$，使 `zigzag_132` 在 `16384×128` 上**静默退化回 1 CTA/SM**，卡在 `~70.6 TF`；
   - 反观 `attn_v6`：开局将 `Q` `ldmatrix` 进常驻寄存器后，立即通过 `T.SMEMPool.move_base_to` 让 `q_smem`、`k/v_smem` 与尾声 `O` 分时共享同一段 **`32 KiB`** 物理内存，且凭借 `inner_stage=2` 的 `V` 寄存器双缓冲（仅用 8 个寄存器，而 `TileLang` 生成了 `half_t B_local[64]` 一口气吃掉 32 个寄存器）将总寄存器压在 **`200 regs`**（对比 `TileLang` 的 `220 regs`），稳稳跑满 **2 CTAs/SM** 冲上 **`80.9 ~ 82.0 TFLOPS`**。
3. **根因三（内层管线开销）：4 倍栅栏与重复 SMEM 读 `Q`。**
   `TileLang` 将 `K` 与 `V` 的 `cp.async` 拆成两组独立提交与等待，每步 `k` 循环生成了 **4 条 `__syncthreads()`**，且每步都要从 `Q_shared` 重复执行 8 条 `ldmatrix.x4` 读同一块 `Q`；而 `attn_v6` 同相提交 `(K, V)`，每步**仅 1 条 `cta_sync()`** 且主循环零 `Q` 共享内存流量——在 2 CTAs/SM 共享 MIO 管线时优势彻底显现。

---

## 四、 推理第二站：`Triton` 的两极分化与 `TTGIR` 逐行取证

接下来看更具戏剧性的 `Triton` 实验结果：
- 一方面，在 `M <= 8192` 和全部 `D = 256` 尺寸上，`Triton` 全面落后于 `attn_v6`。尤其当强制使用与 `attn_v6`、`TileLang` 完全相同的几何分块 `(BLOCK_M=64, BLOCK_N=32, num_warps=4, num_stages=2)` 时，哪怕加上 `lpt` 或 `zigzag_66`，在 `8192×128` 上也只有 **`40.5 ~ 48.7 TFLOPS`**（顺序派块 `spt` 更是低至 `37.6 TFLOPS`）；
- 另一方面，在 `(16384, 16384, 128)` 上，当切换至 `(BLOCK_M=128, BLOCK_N=64, num_warps=8, num_stages=3)` 并加上我们的 `lpt` 倒序派块后（注意：若用官方教程默认 `spt` 仍只有 `53.81 TF`！），`Triton` 竟一举飙出 **热态 `86.61 TFLOPS`（`793.4 μs`）/ 冷态 `79.32 TFLOPS`（`866.3 μs`）**！

为什么 `BLOCK_M = 64` 与 `BLOCK_M = 128` 在 `Triton` 内部像两个完全不同世代的编译器？答案就写在我们导出的两份 SM89 `TTGIR` 快照里。

### 1. 铁证一：`BLOCK_M = 64` 触发 `warpsPerCTA = [1, 4]` 列切分灾难（[attn_triton_64x32_w4s2.sm89.ttgir](./attn_triton_64x32_w4s2.sm89.ttgir)）

扫描不同 `(BLOCK_M, BLOCK_N, num_warps)` 下的 `TTGIR` 头部 `#mma` 属性，我们抓到了 `Triton 3.2` `AccelerateMatmul` Pass 的硬编码分界线：
- `(64, 32, w=4)`、`(64, 64, w=4)`、`(64, 64, w=8)` $\longrightarrow$ **`warpsPerCTA = [1, 4]` / `[1, 8]`**（沿列 $N$ 切分 Warp！）
- `(128, 32, w=4)`、`(128, 64, w=4)`、`(128, 64, w=8)` $\longrightarrow$ **`warpsPerCTA = [4, 1]` / `[8, 1]`**（沿行 $M$ 切分 Warp！）

在 `Triton` 的 C++ 启发式 `warpsPerTileV2` 中，针对 FlashAttention 链式矩阵乘（$P V$ 消费 $Q K^T$ 的累加器）强制按行切分 Warp 的规则**硬编码了门槛 `BLOCK_M >= 128`**，且 Python 前端没有任何参数可以覆盖 `warpsPerCTA`！

打开 [attn_triton_64x32_w4s2.sm89.ttgir](./attn_triton_64x32_w4s2.sm89.ttgir) 直接看关键行：
- **第 10 行（错误的列切分 MMA 布局）**：
  ```mlir
  #mma = #triton_gpu.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
  ```
- **第 69 行（`Q` 被分配在共享内存而非跨轮纯寄存器）**：
  ```mlir
  %32 = triton_gpu.local_alloc %31 : (tensor<64x128xf16, #blocked>) -> !tt.memdesc<64x128xf16, #shared, #triton_gpu.shared_memory>
  ```
- **第 109~124 行 & 第 134~137 行（每步 KV 循环被迫将 Softmax 归约和整个 $P$ 矩阵落盘共享内存！）**：
  ```mlir
  %136 = arith.truncf %127 : tensor<64x32xf32, #mma> to tensor<64x32xf16, #mma>
  %137 = triton_gpu.local_alloc %136 : (tensor<64x32xf16, #mma>) -> !tt.memdesc<64x32xf16, #shared2, #triton_gpu.shared_memory>
  %138 = triton_gpu.local_load %137 : !tt.memdesc<64x32xf16, #shared2, #triton_gpu.shared_memory> -> tensor<64x32xf16, #triton_gpu.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
  %140 = tt.dot %138, %139, %135 : ...
  ```

因为 `warpsPerCTA = [1, 4]` 把同一行的 32 列劈给了 4 个不同的 Warp：
1. 每步求行最大值 `%120 = tt.reduce` 和行指数和 `%128 = tt.reduce` 都必须跨 Warp 读写共享内存并同步；
2. 紧接着做 $P V$ 矩阵乘时，左矩阵 $P$ 必须被所有列切分 Warp 完整读取，迫使编译器插入 `%137 = triton_gpu.local_alloc`（Stage 2 第 246 行 `%142` 同理），**每一步都把 $P$ 矩阵（`4 KiB` SMEM）写入共享内存、插入 `bar.sync`、再用 `ldmatrix` 读回寄存器**！对应生成的 PTX 中出现了高达 **96 条 `st.shared`、48 条 `ld.shared` 和 29 条 `bar.sync`**，动态共享内存也从理论的 `32 KiB` 涨到了 `36 KiB`（`36,864 B`）。

### 2. 铁证二：`BLOCK_M = 128` 解锁 `[8, 1]` 零拷贝寄存器链，以及它在 $8\text{K}$ / $D=256$ 上的死锁（[attn_triton_128x64_w8s3.sm89.ttgir](./attn_triton_128x64_w8s3.sm89.ttgir)）

再打开 `128×64, 8 warps, 3 stages` 的编译产物 [attn_triton_128x64_w8s3.sm89.ttgir](./attn_triton_128x64_w8s3.sm89.ttgir)：
- **第 10 行（切换为全行独占 `FullRow` 布局）**：
  ```mlir
  #mma = #triton_gpu.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [8, 1], instrShape = [16, 8]}>
  ```
- **第 155~157 行（$P$ 矩阵完全驻留寄存器，零共享内存分配！）**：
  ```mlir
  %183 = arith.truncf %173 : tensor<128x64xf32, #mma> to tensor<128x64xf16, #mma>
  %184 = triton_gpu.convert_layout %183 : tensor<128x64xf16, #mma> -> tensor<128x64xf16, #triton_gpu.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
  %185 = tt.dot %184, %182, %181 : ...
  ```
  由于每个 Warp 独占 $128 / 8 = 16$ 行的全部 64 列，从 `#mma` 累加器到左操作数 `#dot_op<{opIdx = 0}>` 的元素-线程映射天然同构，`%184 = convert_layout` 直接在寄存器内原位传递，**零 `local_alloc`、零 SMEM 往返、行内归约也退化为单 Warp 内 4-lane `shfl.xor`**！编译后仅占 `185 regs, 0 spill, 96 KiB SMEM`。

这完美解释了 `Triton` 在不同形状下的全部表现：
- **为什么 `(16384, 16384, 128)` 下 `Triton (128x64, w=8, s=3, lpt)` 能冲上热态 `86.61 TF` / 冷态 `79.32 TF`？**
  此时 $16384 / 128 = 128$ 个 CTA 在 66 个 SM 上形成了近 2 轮波次，配合 `lpt` 倒序发射消除了下三角长尾（且无需外层 Persistent 循环，规避了 `Triton` 在 `zigzag` 外层循环下寄存器涨至 `255` 并产生 `36` 处 Spill 的问题）。更重要的是：
  1. 单 CTA 内 **8 个 Warp 共享同一份 `K, V` 共享内存**，相比同 SM 驻留 2 个独立 `64×32` CTA 的方案，单 SM 对 L2 Cache 的 $K/V$ 读取流量减半（L2 热态红利极大）；
  2. $B_c = 64$ 相比 $B_c = 32$ 让主循环总步数减半，把非 Tensor Core 的 Online Softmax 累加器重缩放（`acc *= alpha` 的 FP32 FMA 指令税）和循环同步次数直接砍半；
  3. `num_stages = 3` 三级 `cp.async` 流水充分隐藏了访存延迟。
- **为什么 `(8192, 8192, 128)` 下 `Triton` 被锁死在 `60.4 TF`（输给 `attn_v6` 的 `65.5 ~ 71.4 TF`）？**
  用 `128×64` 只能切出 $8192 / 128 = 64 < 66\text{ SMs}$ 个块，不足一波无法折返配平，实测跌至 **`39.45 TF`**；退回 `64×64 (w=4, s=3, lpt)` 虽有 128 个块，却立刻踩中 `warpsPerCTA = [1, 4]` 的 $P$ 矩阵 SMEM 往返税，天花板封死在 `60.44 TF`。
- **为什么 `D = 256` 下 `Triton` 全面溃退（`8192×256` 仅 `59.7 TF` 热 / `55.6 TF` 冷，远低于 `attn_v6` 的 `74.3 / 72.8 TF`）？**
  `Triton` 无法像 `attn_v6` 的 `T.SMEMPool` 那样在 `Q` 进寄存器后分时回收 `Q` 的共享内存给 `K/V` 使用。在 $D = 256$ 下，`128×64 (s=2)` 需要 `144 KiB`、`64×64 (s=2)` 需要 `104 KiB`、`64×32 (s=3)` 需要 `100 KiB`，全部超出 SM89 单 CTA `99 KiB` 硬件上限报错 `OutOfResources`；仅存的 `64×64 (w=8, s=1)`（无跨轮软件流水）和 `64×32 (w=4, s=2)` 同时受困于单级流水与 `[1, num_warps]` 列切分退化。

---

## 五、 核心结论：三代 GPU 算子 DSL 的工程定位光谱

将本次三套实现的编译产物与实测曲线放在同一张架构图谱上，可以得到非常清晰的 AI Infra 选型与演进认知：

| 维度 | `Triton` (Block-level SPMD) | `TileLang` (Tile + Warp-Policy DSL) | `TIRx` (`attn_v6`, Explicit Layout/PTX DSL) |
| :--- | :--- | :--- | :--- |
| **抽象层级** | Block 张量级（隐藏 SMEM、寄存器与 Warp 切分） | Tile + 显式存储层级（`alloc_shared` / `alloc_fragment` + Warp 策略） | Warp / Thread 显式 `TileLayout` + `SMEMPool` + PTX 同步原语 |
| **代码量** | `~180` 行（核心 Kernel 约 90 行） | `~165` 行 | `~650` 行（跨 `attn_v5` / `v5d` / `v6` 模块化复用） |
| **Warp 映射控制** | 黑盒启发式（`BLOCK_M < 128` 强行退化为 `[1, W]` 导致 $P$ 落盘 SMEM） | 支持 `T.GemmWarpPolicy.FullRow` 显式锁定 `[W, 1]` | `TileLayout` 精确控制到每个 `lane_id` 的矩阵坐标 |
| **共享内存管理** | 编译器自动分配（`Q` 常驻 SMEM，$D=256$ 大块易爆 `99 KiB`） | 单轮内可自动复用 `O/Q`，但跨 Persistent `turn` 循环别名失效涨至 `64/128 KiB` | `T.SMEMPool.move_base_to` 确定性分时复用（$D=128$ 锁死 `32 KiB`，稳保 2 CTA/SM） |
| **流水线与同步** | 自动多级流水 + 两阶段无分支拆分（甜点区极强，Persistent 循环易爆寄存器 Spill） | `T.Pipelined` 自动剥离尾声，但 `K/V` 分离产生 4 次 `__syncthreads()`/步 | 手工同相 `commit_group` + 尾部单次 `cta_sync()`/步，零冗余栅栏 |
| **最佳适用场景** | 快速交付、形状落在编译器甜点区（如多 Head 或 $M \ge 16\text{K}, D \le 128$ 配合 LPT） | 用极低代码成本获得接近手写算子的单核质量，快速探索分块与算子融合原型 | 冲击全尺寸/全维度 $92\%+$ 硬件物理极限、解决边界尺寸波次量化与严苛资源卡位 |

### 沉淀的三条实战启示

1. **任何因果下三角算子，先查 Grid 发射顺序**：无论是 `TileLang` 还是 `Triton` 官方教程，默认按 `bx / program_id(0)` 从 `0` 递增发射都会落入下三角最坏的 **SPT 尾波陷阱**。仅仅一行 `num_blocks - 1 - pid`（LPT）就能在不改任何内层指令的前提下白拿 `+25% ~ +60%` 的端到端提速；而在单波次双驻留边界（如 66 SM 卡上的 `8192×128`），唯有 `attn_v6` 的 `zigzag_66` 首尾高斯折返能彻底消灭同 SM 重块碰撞。
2. **警惕高层编译器的隐式阶跃阈值**：当 `Triton` 性能反常时，不要盲猜参数，第一时间导出 `TTGIR` 检查 `#mma` 的 `warpsPerCTA` 以及循环体内是否凭空多出了 `triton_gpu.local_alloc`——隐式共享内存往返是拖垮 Tensor Core 利用率的头号元凶。
3. **双向反哺方向**：`Triton` 在 `16384×128` 上的 `86.6 TF` 证明了 **“静态两阶段循环剥离（主循环零分支）+ $B_c = 64$ 减半 Online Softmax 非矩阵乘指令税 + 8 Warps 共享 K/V 减半 L2 流量”** 的威力；把这套静态 Loop Peeling 与大分块策略反哺进拥有显式 `SMEMPool` 的 `TIRx attn_v6`，正是通往 `v7` 满血极限的清晰路径。
