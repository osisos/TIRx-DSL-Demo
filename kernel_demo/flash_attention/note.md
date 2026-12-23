# FlashAttention (SM89 / Ada) 从零手写到 90 TFLOPS 完整优化迭代录

> **实验硬件**：NVIDIA GeForce RTX 4070 Ti SUPER（66 SMs，Ada Lovelace `sm_89`，48 MiB L2 Cache，显存带宽 672 GB/s；FP16 Tensor Core + FP32 累加标称峰值 `~88.2 TFLOPS`，同机 `cuBLAS` 实测纯 GEMM 峰值 `93.88 TFLOPS`）
> **任务定义**：单精度累加 Causal FlashAttention（FP16 输入 `Q, K, V` $\to$ FP32 累加 Online Softmax 与 $P V$ $\to$ FP16 输出 `O`，含主对角线 $k \le q$ 下三角掩码）
> **最终成果**：从初版 `v1` 的 **`23.46 TFLOPS`** 一路迭代至 `v6`（`81.97 TFLOPS`）与 **`v7`（单头 `89.76 TFLOPS` / 同条件 16-Head `90.30 TFLOPS`）**，总提速 **`3.85×`**，在严格同条件多 Head（`B=1, H=16, D=128`）下正面反超 PyTorch 官方 CUTLASS FlashAttention-2（`86.06 TFLOPS`，达 **`104.9% ~ 107.3%`**）。

---

## 一、全版本演进总览（Master Milestone Table）

以最具代表性的三个基准形状统一对比各代最优配置（单位：`ms` / 等效有效算力 `TFLOPS`，分子按标准因果有效计算量 $4 \cdot \frac{M(M+1)}{2} \cdot D$ 计）：

| 阶段 | 代表文件 | 核心架构改动 | `(4096, 128)` | `(8192, 128)` | `(16384, 128)` | `(8192, 256)` | 阶段突破点 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **v1** | [attention_v1.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attention_v1.py) | $B_r=64, B_c=8$，`mbarrier` + `phase[]` 双层流水基线 | `0.385 ms` (`11.2 TF`) | `0.886 ms` (`19.4 TF`) | `2.930 ms` (`23.5 TF`) | `1.238 ms` (`27.8 TF`) | 跑通 `ldmatrix` + `m16n8k16/k8` + Online Softmax |
| **v2** | [attn_v2a.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v2a.py) ~ [attn_v2e.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v2e.py) | 激活 $K/V$ 跨轮满装预取（$\Delta = S-1$），修 `T.unroll` | `0.308 ms` (`13.9 TF`) | `0.837 ms` (`20.5 TF`) | `2.768 ms` (`24.8 TF`) | `1.197 ms` (`28.7 TF`) | 单波次 `+24.7%`，暴露 `mbarrier` 与 `304B` 栈帧瓶颈 |
| **v3a/b** | [attn_v3.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v3.py) | `cp.async.wait_group` + `cta_sync` 取代 `mbarrier`（2 次同步/轮） | `0.212 ms` (`20.2 TF`) | `0.586 ms` (`29.3 TF`) | `1.922 ms` (`35.8 TF`) | `0.999 ms` (`34.4 TF`) | **彻底清零 `304B` Local Memory 栈帧**，跨代 `+44%` |
| **v3d** | [attn_v3d.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v3d.py) | K/V 半拍错相，压至**腰部 1 次 `cta_sync`/轮** | `0.214 ms` (`20.3 TF`) | `0.591 ms` (`29.3 TF`) | `1.955 ms` (`35.3 TF`) | `0.982 ms` (`35.3 TF`) | 同步次数减半但劈开了 `Softmax -> PV` 计算链 |
| **v3e** | [attn_v3e.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v3e.py) | K/V 同相成对预取，移至**尾部 1 次 `cta_sync`/轮** | `0.222 ms` (`19.7 TF`) | `0.520 ms` (`33.3 TF`) | `1.712 ms` (`40.3 TF`) | `0.843 ms` (`41.1 TF`) | **计算链零打断定律**，在 $B_c=8$ 下双线破 `40 TF` |
| **v4/v4b** | [attn_v4.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v4.py), [attn_v4b.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v4b.py) | Q 改为 `cp.async -> SMEM -> ldmatrix`，Q/KV **分时共享 SMEM** | `0.196 ms` (`21.9 TF`) | `0.698 ms`* (`24.6 TF`) | `2.283 ms`* (`30.1 TF`) | `0.918 ms`* (`37.4 TF`) | 零额外 SMEM 完成 Q 向量化加载，为大 $B_c$ 腾出空间 *(注：`v4b` 测于 `S=2`)* |
| **v5** | [attn_v5.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v5.py) | **$B_c$ 扩至 `32`** + `ldmatrix.trans` + 全满吞吐 `m16n8k16` | `0.131 ms` (`32.9 TF`) | `0.386 ms` (`44.5 TF`) | `1.178 ms` (`58.4 TF`) | `0.754 ms` (`45.6 TF`) | PV 吞吐翻倍 + Softmax/同步开销砍 75%，跃升 `+45%` |
| **v5b** | [attn_v5b.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v5b.py) | 官方 FA2 风格 `outer_stage=1` K/V 乒乓流水，**解锁 $B_c=64$** | `0.133 ms` (`32.2 TF`) | `0.401 ms` (`42.8 TF`) | `1.318 ms`* (`52.1 TF`) | `0.743 ms` (`46.2 TF`) | SMEM 减半解锁 `(Bc=64, D=256)`，验证 $S=1$ 的真实定位 |
| **v5c/d** | [attn_v5c.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v5c.py), [attn_v5d.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v5d.py) | `T.exp2` 融合 $\log_2 e$ + 复用 `q_smem` 做 `128-bit` 合并写回 | `0.132 ms` (`32.5 TF`) | `0.391 ms` (`43.9 TF`) | `1.179 ms` (`58.3 TF`) | `0.745 ms` (`46.1 TF`) | 零额外资源，短序列 (`M=256~1024`) 提速 `+3.4%~+11.2%` |
| **v6** | [attn_v6.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v6.py) | **下三角倒序蛇形折返 (`Zig-Zag`) + 解封 `132 CTA` 双驻留** | `0.133 ms` (`32.4 TF`) | **`0.241 ms` (`71.4 TF`)** | **`0.838 ms` (`82.0 TF`)** | **`0.461 ms` (`74.6 TF`)** | **抹平下三角尾波 + 2 CTAs/SM 跨栅栏互补，逼近硬件极限** |
| **v7** | [attn_v7.py](./attn_v7.py) | **未缩放 `fmaf` 融合 + 对角线剥离二拍展开 + 三段 SMEM 复用 `128×64` + 多头 Head-major LPT** | `0.118 ms` (`36.4 TF`) / `H=16`: `78.2 TF` | **`0.222 ms` (`77.3 TF`)** / `H=16`: **`88.8 TF`** | **`0.766 ms` (`89.8 TF`)** / `H=16`: **`90.3 TF`** | **`0.462 ms` (`74.5 TF`)** / `H=16`: **`76.2 TF`** | **同条件 `H=16, D=128` 全面追平并反超官方 CUTLASS FA2 (`104.9%~107.3%`)** |

---

## 二、初始方案设计与硬件边界测算（v0 设计推演）

### 1. SM89 (Ada) 硬件预算与基本分工
在动手写第一行 Kernel 前，先锚定 RTX 4070 Ti SUPER (`sm_89`) 的硬约束：

| 硬件资源 | SM89 单 SM / CTA 预算 | 关键约束说明 |
| --- | --- | --- |
| 每 SM 共享内存 / L1 总池 | `128 KiB`（其中共享内存最高 `100 KiB`） | 单 CTA 可用动态共享内存上限为 **`99 KiB` (`101,376 B`)**（系统保留 `1 KiB`） |
| 每 SM 寄存器文件 | `65,536` 个 32-bit 寄存器（`256 KiB`） | 4 Warps/CTA (`128` 线程) 下，单 CTA 总寄存器 $\le 32,768$（如 $D=128$ 时 `204 regs × 128 = 26,112 <= 32,768`）且 SMEM $\le 49.5\text{ KiB}$ 时，单 SM 可同时驻留 **2 CTAs/SM（8 Warps/SM）** |
| 单线程寄存器上限 | `255` 个 32-bit 寄存器 | 触及 255 后继续拉长活跃变量区间将触发 Local Memory Spill（`STL/LDL`） |
| 子分区（Sub-partition） | 每 SM 含 **4 个** Warp Scheduler | 每个子分区配 1 个 Tensor Core、宽 FP32 ALU，但 **SFU 超越函数单元仅 4 通道**（1 条 Warp 级 `MUFU.EX2` 需 `8 cycles`，与 1 条 `m16n8k16` 同为 `8 cycles`） |

核心分工策略：**固定 `Q` Tile 常驻寄存器，沿序列维度流式遍历 `K, V` Tile**。每个 CTA 配置 `4` 个 Warp（`128` 线程），每个 Warp 独立负责 $16$ 行 `Q`（即 CTA 级 $B_r = 64$），$4$ 个 Warp 共享同一份 `K, V` 共享内存以将 GMEM 带宽放大 $4$ 倍。

### 2. Online Softmax 与因果下三角边界
不能对每个 K/V 分块独立做 Softmax 后相加，必须为每行维护运行最大值 $m$、运行指数和 $l$ 以及未归一化输出累加器 $O$：
$$m_{\text{new}} = \max(m_{\text{old}}, \text{rowmax}(S)), \quad \alpha = e^{m_{\text{old}} - m_{\text{new}}}, \quad \tilde{P} = e^{S - m_{\text{new}}}$$
$$l_{\text{new}} = \alpha \cdot l_{\text{old}} + \text{rowsum}(\tilde{P}), \quad O_{\text{new}} = \alpha \cdot O_{\text{old}} + \tilde{P} V$$
全部 K/V 块累加完毕后，做一次尾声归一化 $O_{\text{final}} = O / l$。

针对包含主对角线的因果掩码（$k \le q$ 保留，$k > q$ 置 $-\infty$）：
- **块级三段剪枝**：整块在对角线右上（$\text{kv\_idx} \ge \text{q\_idx} + 16$）直接跳过全部计算；整块在左下（$\text{kv\_idx} + B_c \le \text{q\_idx}$）跳过掩码指令；**仅对跨越对角线的边界块执行逐元素掩码**。
- **全行 $-\infty$ 的 NaN 防护**：因为从 $\text{kv\_idx} = 0$ 从左向右扫描，第 0 块必定至少包含 $k = 0 \le q$ 的有效元素，使 $m_{\text{old}}$ 在第 0 块后立即变为有限值；后续边界块即便某一行在当前块内全被置为 $-\infty$（$m_{\text{curr}} = -\infty$），通过 $\Delta m = \max(0, m_{\text{curr}} - m_{\text{old}}) = 0$ 也能保证 $\alpha = e^0 = 1$、$\tilde{P} = e^{-\infty - m_{\text{old}}} = 0$，绝不触发 $(-\infty) - (-\infty) = \text{NaN}$。

---

## 三、六个大版本的完整闯关与微架构发现

### 第一代：`v1`（[attention_v1.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attention_v1.py)）—— 跑通双层流水基线与第一课“寄存器动态寻址陷阱”
- **设计**：采用最小分块 $B_c = 8$。`QK`（$[16, D] \times [D, 8]$）沿 $D$ 维用 `ldmatrix` + `mma.m16n8k16`；`PV`（$[16, 8] \times [8, D]$）因归约维 $K=8$，使用 `mma.m16n8k8`。外层用 4 组 SMEM `mbarrier`（`K_READY / K_FREE / V_READY / V_FREE`）配合 `phase[2]` 数组同步。
- **关键踩坑与修复**：在遍历寄存器片段时，若使用普通 Python `range(Q_TILES)`，循环变量在 TIR 中是运行时变量，**编译器无法静态确定寄存器编号，会把整个 `Q_REG` 数组踢进缓慢的 Local Memory（栈内存）**！将其全部替换为编译期展开的 `T.unroll(...)` 后成功驻留寄存器，`16384×128` 跑出第一份基线 **`23.46 TFLOPS`**。
- **遗留问题**：外层循环用运行时变量 `s = i % OUTER_STAGE` 索引 `phase[s]`，导致仍残留 **`304 Bytes` Local Memory 栈帧**；且 `V` 实质是当轮发、当轮等、当轮消费的“假双缓冲”。

---

### 第二代：`v2` 系列（[attn_v2a.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v2a.py) ~ [attn_v2e.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v2e.py)）—— 预取时机消融与反直觉教训
为了真正激活外层多级缓冲，在 [attn_common.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_common.py) 抽离出 `@T.meta_class FlashAttnState` 后连续做了多组对比实验：
1. **教训一：不跨过重计算块的访存前移有害无益（`v2b` 比 `v2a` 反慢 `1.5% ~ 3.8%`）**。`v2b` 把 `load_k(next_s)` 硬塞进 `wait_phase(K_FREE)` 与 `wait_phase(V_READY)` 两个紧邻屏障之间——中间没有任何计算可重叠，反而劈开了基本块，并在急需启动 `mma_attn_v` 的关键路径上塞入全 CTA `cp.async` 与屏障原子操作争抢 LSU/SMEM 管线。
2. **教训二：255 寄存器满载时切忌盲目展开复杂地址计算**。$D=256$ 已触及 255 寄存器上限，`T.unroll` 展开多轮 Swizzle 地址拉长了临时地址寄存器生命周期，迫使 `ptxas` 采取保守排布而回退 `~2%`。
3. **突破（`v2c` / `v2e`）**：在预热阶段一次性把 $S$ 个槽位的 `(K, V)` 全部装满，主循环末尾等完 `FREE` 后原位补入 `i + outer_stage`，获得完整的 $\Delta = S - 1$ 轮跨计算重叠。单波次（$M \le 4224$）提速 **`+24.7%`**，但长序列在 `16384×128` 上仅微涨至 **`24.83 TFLOPS`**——说明真正的卡脖子已经不是 DRAM 延迟，而是 `mbarrier` 自旋与 `304B` 栈帧读写。

---

### 第三代：`v3` 系列（[attn_v3.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v3.py) ~ [attn_v3e.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v3e.py)）—— 硬件计数器破局与“计算链零打断”定律
这一代带来了两次质的飞跃，并彻底回答了“同步该切在哪”的微架构命题：
1. **飞跃一：硬件 `cp.async.wait_group` + `cta_sync` 全面取代 SMEM `mbarrier`（`v3a / v3b`：从 `24.8` 跳至 `35.75 TFLOPS`）**
   SM89 的 4 个 Warp 是同构消费者，根本不需要 Hopper 异构 Producer-Consumer 的 `mbarrier` 自旋轮询。改用 SM 硬件内置计数器 `commit_group / wait_group` 配合单条 `bar.sync`（并在 `if next_kv < main_turns` 外无条件提交空 `commit_group` 以保持 FIFO 队列深度恒定）后，**`304B` 栈帧与每轮 12 条 `LDL/STL` 彻底归零（`0B stack frame, 0B spill`）**，吞吐瞬间暴涨 **`+44%`**！同时 `v3b`（先发 `next_K` 再算 `PV`）击败 `v3c`（先算 `PV` 再发 `next_K`）达 `+11.6%`，实锤了 `cp.async` 必须跨在重计算块之前才能隐藏延迟。
2. **飞跃二：`v3d`（腰部 1 次同步）vs `v3e`（尾部 1 次同步：冲破 `40.30 ~ 41.07 TFLOPS`）**
   `v3d` 与 `v3e` 的搬运量、计算量、甚至每轮同步指令数（**均仅 1 次 `wait_group` + 1 次 `cta_sync` + 1 次 `commit_group`**）100% 相同，唯一区别是 `cta_sync` 落刀的位置：
   - `v3d` 切在**腰部**（`Softmax` 与 `PV` 之间）：强迫所有管线每轮在腰部彻底排空（Pipeline Drain）并对齐最慢 Warp，`16384×128` 卡在 `35.28 TFLOPS`；
   - `v3e` 移至**尾部**（`QK -> Softmax -> PV` 一口气连跑零打断，尾部一把锁同时兑现 `(K[i],V[i])_FREE` 与 `(K[i+1],V[i+1])_READY`）：保住了 Softmax 尾部 `MUFU.EX2 / F2FP` 与 PV 头部 `ldmatrix` 的**跨管线重叠（Cross-Pipe Overlap）**，解放了 `ptxas` 跨阶段指令重排窗口，并消除了非 2 次幂 $S=3$ 下的第二次 `% 3` 整数除法税，吞吐直接跃升 `+14% ~ +19%`，在 $B_c=8$ 窄分块下双线突破 **`40.30 ~ 41.07 TFLOPS`**！

同时，`v3d / v3e` 的周期账单也指明了 $B_c = 8$ 的终点：每推进短短 8 列只有 24 条 HMMA（且 PV 还是半速 `m16n8k8`），却要做全套 Softmax shuffle 和 64 条 `res_local *= alpha` 重缩放。**不扩大 $B_c$，绝无可能迈过 45 TFLOPS。**

---

### 第四代：`v4` 系列（[attn_v4.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v4.py), [attn_v4b.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v4b.py)）—— Q 异步向量化加载与 Q/KV 共享内存分时复用
在扩大 $B_c$ 之前，先解决两件基础设施：
1. **`v4`**：废除 `v1~v3` 中按 MMA 坐标逐个 `float16` 标量读 `QGMEM` 的慢路径，改用 `T.cta.copy_async`（128-bit `cp.async`）先把 `Q[64, D]` 搬入 Swizzled `q_smem`，在 `Q` 飞行途中顺手重叠 `reset_tile_state()` 清零累加器，同步后再用 `T.warp.copy(..., dispatch="ldstmatrix")` 加载进常驻寄存器。
2. **`v4b`**：注意到 `q_smem` 只在每个 Q 块开头的几微秒内使用，一旦 `ldmatrix` 读进 `self.q` 寄存器便彻底闲置！通过 `pool.move_base_to(base_offset)` 让 **`q_smem` 与 `(k_smem + v_smem)` 分时共享同一段物理共享内存偏移**（中间用一次 `cta_sync` 隔离生命周期），省下整整 `16 ~ 32 KiB` SMEM，为下一代扩大 $B_c$ 腾足了空间。

---

### 第五代：`v5` 系列（[attn_v5.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v5.py) ~ [attn_v5d.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v5d.py)）—— 扩大 $B_c = 32/64$、全满吞吐 `m16n8k16` 与四大消融实验
`v5` 完成了核心算力引擎的升级，将吞吐从 `40.3 TFLOPS` 直接推上 **`58.35 TFLOPS`（`+44.8%`）**，并围绕它做了三组干净的单变量消融：

1. **`v5`（参数化 $B_c \in \{16, 32, 64\}$，默认 $B_c = 32, S = 2$）**：
   - **PV 升格满吞吐 `m16n8k16`**：为 `V` 设计转置寄存器布局 `v_layout`，由 `T.warp.copy` 自动派发 `ldmatrix.sync.aligned.m8n8.x4.trans`，使 `QK` 与 `PV` 全部使用 `T.warp.gemm` 满速 `m16n8k16`（彻底告别 `m16n8k8`）。
   - **外层固定税摊薄 4 倍**：$B_c$ 从 $8 \to 32$ 使主循环总拍数降为 $1/4$，每拍连续发射 `64` 条 `m16n8k16`（$D=128$），而昂贵的尾部 `cta_sync`、4-lane `shuffle_xor` 行归约（无论 $B_c$ 多大，同一行始终只分布在相邻 4 个 lane 上！）以及 `res_local *= alpha` 的 64 次乘法频率全部直降 75%。
   - **为什么长序列下 $S = 2$（`58.35 TF`）反超 $S = 3$（`54.26 TF`）**：`184` regs $\times 128$ 线程下两者同为 2 CTAs/SM 预算；$B_c=32$ 单拍计算窗已扩大 4 倍，$S=2$ 足以掩盖访存延迟，且单 SM 少占 $32\text{ KiB}$ SMEM（多留出 $32\text{ KiB}$ L1 Cache）并免除了 `i % 3` 整数乘法取模开销。

2. **`v5b`（[attn_v5b.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v5b.py)：解答原 TODO——官方 FA2 的 `outer_stage = 1` 单缓冲 K/V 乒乓流水何时更优？）**：
   - 实现单槽位 `k_smem` + 单槽位 `v_smem` 错拍乒乓（算 `QK+Softmax` 时后台飞 `V[i]`，算 `PV` 时后台飞 `K[i+1]`，每拍含 2 次 `cta_sync`）。
   - **实测结论**：在相同 $B_c = 32$ 下，`S = 1` 比 `S = 2` 稳定慢 **`~9.5%`**（再次验证腰部 `cta_sync` 打断 `Softmax -> PV` 交叠的代价）；但 **`S = 1` 的真正战略价值是省出一半共享内存去把 $B_c$ 翻倍到 `64`**！换成 $B_c = 64$ 后，总循环拍数再减半，总 `cta_sync` 次数重新降回 $\frac{N}{64} \times 2 = \frac{N}{32}$（与 `Bc=32, S=2` 打平），同时把 Softmax 归约与 `res_local` 缩放再砍半——不仅解锁了原先在 $S=2$ 下因 $128\text{ KiB} > 99\text{ KiB}$ 报错的 `(Bc=64, D=256)`，还在 `8192×256` 上反超了 `(Bc=32, S=2)`！

3. **`v5c`（[attn_v5c.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v5c.py)：`T.exp` $\to$ `T.exp2` 与硬件 SFU 瓶颈认知）**：
   - GPU 硬件原生只有以 2 为底的 `MUFU.EX2`（`ex2.approx.f32`）。在未开 `--use_fast_math` 时，`T.exp`（`expf`）会被展开为十余条 Cody-Waite 双字范围约简与移位指令，而 `T.exp2`（`exp2f`）直接编译为 **1 条** `ex2.approx.f32`。利用 $e^{x/\sqrt{D}} = 2^{x \cdot (D^{-0.5}\log_2 e)}$ 把 $\log_2 e$ 编译期折入 `softmax_scale`，实现零额外指令换底。
   - **实测结论**：稳定提速 **`+0.5% ~ +0.7%`**。幅度不大反而揭示了关键微架构事实：Ada 子分区的 FP32 ALU 极宽（1 cycle/inst），真正卡脖子的是窄通道的 **SFU（4 lanes，1 条 `MUFU.EX2` 占 8 cycles）** 与 **Tensor Core（8 cycles/inst）**；`exp2` 砍掉的宽裕 FP32 指令原本已被双 Warp 交错掩盖大半，而 18 条 `MUFU.EX2`（$144\text{ cycles}$）本身一次未少。

4. **`v5d`（[attn_v5d.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v5d.py)：尾声借道 `q_smem` 做 `128-bit` 向量化合并写回）**：
   - 利用 `res_layout` 与 `q_layout` 元素到线程的完全同构性，主循环结束后**零额外寄存器、零额外共享内存**原地复用 `self.q`（`T.warp.cast` 打包 `cvt.rn.f16x2.f32`）和 `self.q_smem`（Swizzled `st.shared.b32`），最后由 `T.cta.copy` 发射 `st.global.v4.b32` 128-bit 满带宽写回。
   - **实测结论（Amdahl 定律的完美教材）**：每次写回稳定节省固定常数时间（$D=128$ 省 **`~1.1 μs`**，$D=256$ 省 **`~3.5 ~ 4.1 μs`**）。在短序列（$M = 256 \sim 1024$）下提速高达 **`+3.4% ~ +11.2%`**；而在长序列（$M = 16384$，总耗时 `1178 μs`，$O(MD)$ 输出仅 `4 MiB` 直接命中 `48 MiB` L2 Cache）下占比不足 `0.1%`。这用排除法把长序列最后的差距 100% 锁定在了 CTA 调度上。

---

### 第六代：`v6`（[attn_v6.py](file:///home/kael/src/github.com/osisos/TIRx-DSL-Demo/kernel_demo/flash_attention/attn_v6.py)）—— 下三角高斯折返调度 + 解封双 CTA 驻留，飙至 `81.97 TFLOPS`！

`v6` 只改了最外层 CTA 调度的十几行代码，就让 `8192` 和 `16384` 的吞吐直接从 `44 ~ 58 TFLOPS` 暴涨到 **`71.4 ~ 82.0 TFLOPS`**！它同时解开了此前一直潜伏的两个结构性封印：

#### 1. 封印一：下三角线性派块导致的严重尾波（Tail Imbalance）
因果下三角矩阵每块的工作量随行号线性递增（以 $M = 8192, B_r = 64, B_c = 32$ 共 `128` 块为例：顶上 `0` 号块只跑 $2$ 圈，底下 `127` 号块要跑 $256$ 圈，相差 $128$ 倍）。
- 原线性调度 `block = turn * 66 + bx` 让工号大的 SM 轮轮拿重块：`bx = 0` 两轮合计只跑 $2 + 134 = 136$ 圈，而 **`bx = 61` 两轮被迫硬扛 $124 + 256 = 380$ 圈**（全卡理想均值仅 $250.2$ 圈，最慢 SM 超载 **$1.52\times$**，其余 SM 全部干等）！
- **解法（倒序 Longest-Job-First + 奇偶轮蛇形折返 Zig-Zag，高斯首尾配对）**：
  ```python
  lane_bx = T.if_then_else(turn % 2 == 0, bx, grid_ctas - 1 - bx)
  idx = turn * grid_ctas + lane_bx
  if idx < num_blocks:
      block = num_blocks - 1 - idx
  ```
  先把最重的底边大块派出去，奇数轮反转工号让上一轮拿重块的 SM 下一轮拿轻块，最后用几圈的羽毛级顶角小块收尾。仍以 $M = 8192$ 验算：66 个 SM 的总圈数从 `[130 ~ 380]` 瞬间被压平到 **`[250 ~ 256]`**（离理论下界 $250.2$ 仅差 $2.3\%$）！实测 `(8192, 128)` 耗时当场从 `0.388 ms` 暴跌至 **`0.241 ms`（`71.43 TFLOPS`，暴涨 `+61.4%`）**，`(8192, 256)` 从 `0.682 ms` 暴跌至 **`0.461 ms`（`74.59 TFLOPS`，暴涨 `+48.0%`）**！

#### 2. 封印二：`BLOCK_CNT = 66` 锁死了单 CTA 驻留，浪费了一半并发槽位
在 $D = 128, B_c = 32, S = 2$ 下，单 CTA 仅用 `204` 个寄存器（$204 \times 128 = 26,112 \le 32,768$）和 `32 KiB` SMEM（$32 \times 2 = 64\text{ KiB} \le 99\text{ KiB}$），**硬件明明允许每个 SM 同时驻留 2 个 CTA（全卡 `132` 个并发 CTA = 8 Warps/SM）**，但此前固定 `BLOCK_CNT = 66` 导致每个 SM 永远只分到 1 个 CTA（每个 Warp Scheduler 手里只有 1 个活跃 Warp）。
- 当总块数充足（如 $M = 16384$ 共 `256` 块，足够在 `132` 槽位上完成 2 轮折返配平）时，`v6` 的 `schedule="auto"` 自动将 Persistent Grid 扩至 **`132` 个 CTA（`zigzag_132`）**；
- 一旦激活 **2 CTAs/SM 双驻留**，同一个 Warp Scheduler 下来自两个**独立 CTA** 的 Warp 互不受对方的 `cta_sync` 栅栏阻塞——当 CTA A 在循环尾部等同步或等 `MUFU.EX2` 时，CTA B 无缝顶上喂满 Tensor Core，将 `(16384, 128)` 从单驻留折返的 `72.89 TFLOPS` 进一步推上 **`81.97 TFLOPS`（`0.838 ms`）**！

---

## 四、与工业界官方算子（PyTorch FlashAttention-2 & cuDNN）的终极对标校准

在同一进程、完全对称的 CUDA Event 计时口径（`torch.inference_mode()` 纯前向，预热 5 轮 + 每轮连发 10 次取 7 轮中位数）及全矩阵逐元素数值比对（最大绝对误差严格为 `0.000488281` = **1 个 FP16 ULP**）下，完整对标如下：

| Shape `(M, N, D)` | NVIDIA cuDNN (单 Head) | 官方 FA2 (单 Head `H=1`) | **官方 FA2 (多 Head 满血极限)** | **我们的 `v6`** | `v6` vs 单 Head FA2 | **`v6` vs 满血官方 FA2** |
| --- | --- | --- | --- | --- | --- | --- |
| `( 2048, 128)` | `0.064 ms` (`16.7 TF`) | `0.036 ms` (`30.0 TF`)* | — | `0.067 ms` (`16.0 TF`) | `53.4%` *(FA2 切 Split-KV)* | `~96%` vs cuDNN |
| `( 4096, 128)` | `0.126 ms` (`34.2 TF`) | `0.105 ms` (`41.0 TF`)* | `0.061 ms/h` (`70.8 TF`) | `0.133 ms` (`32.4 TF`) | `79.0%` *(FA2 切 Split-KV)* | *(单 Head 仅 64 块 < 66 SM)* |
| `( 8192, 128)` | `0.339 ms` (`50.7 TF`) | `0.341 ms` (`50.4 TF`) | **`0.223 ms/h` (`77.08 TF`)** | **`0.241 ms` (`71.43 TF`)** | **`141.6%` (反超 +41.6%)** | **`92.7%`** *(注：v6 单 Head 仅开 1CTA/SM)* |
| `(16384, 128)` | `1.058 ms` (`65.0 TF`) | `1.054 ms` (`65.2 TF`) | **`0.811 ms/h` (`84.78 TF`)** | **`0.838 ms` (`81.97 TF`)** | **`125.8%` (反超 +25.8%)** | **`96.7%`（仅差 3.3%！）** |
| `( 8192, 256)` | *不支持 ($D>128$)* | `0.618 ms` (`55.6 TF`) | **`0.422 ms/h` (`81.49 TF`)** | **`0.461 ms` (`74.59 TF`)** | **`134.1%` (反超 +34.1%)** | **`91.5%`** |

通过 `torch.profiler` 抓取底层符号，彻底厘清了三个核心现象：
1. **为什么单 Head `2K / 4K` 官方 FA2 更快？** 当 `B * H * (M / 64) <= 64 < 66 SMs` 时，只切 Q 无法填满 66 个 SM（`M=4096` 的耗时被第 63 号块独自串行跑完 4096 列的 `0.132 ms` 物理锁死）；官方 FA2 此时自动切到了双 Kernel 的 **`Split-KV` 模式**（`flash_fwd_splitkv_kernel` + `combine_kernel`），把同一行 Q 的 KV 列劈给空闲 SM 并行算再归约（这也是大模型 Decode 阶段 $M=1$ **Flash-Decoding** 的核心机制）。而在真实 Prefill 多 Head（$H=16 \sim 32$）并发时，Q 块数上千天然塞满全卡，无需开启 Split-KV。
2. **为什么单 Head `8K / 16K` 我们的 `v6` 反而大幅反超官方 FA2 `+26% ~ +42%`？** 官方 FA2 为多 Head 设计，使用非 Persistent Grid 交由硬件调度器派发；当单 Head $M=8192$（`128` 个块）遇到全卡 `132` 个双驻留硬件槽位时，硬件调度器一次性吸走全部块，把多个底边最重块同驻到了同一个 SM 上导致单 SM 负载翻倍，而 `v6` 通过软件高斯折返精确配平了每个 SM。
3. **满血状态下最后 `3.3%`（$D=128$）与 `8.5%`（$D=256$）差距在哪里？**
   - **$D = 256$ 的 `~5%` 主差距**：我们将 `Q`（64 regs）与 `RES`（128 regs）同时常驻寄存器，在 $D=256$ 下顶满 `255` 寄存器上限触发了轻微 Spill（`80B`）并锁死 1 CTA/SM；官方 FA2 在 $D=256$ 下关闭 `Is_Q_in_regs`，从 `q_smem` 流式 `ldmatrix` 读 Q，省出 50+ 寄存器实现 0 spill。
   - **$D = 128$ 最后 `~3.3%` 雕花空间**：一是在 **2 CTAs/SM 双驻留**掩盖下配合 `S = 1, Bc = 64`（官方模板 `<128, 64, 64, 4>`）可将 Softmax 归约与 `res_local *= alpha` 缩放再砍半；二是 **Loop Peeling**（将跨越对角线的 1 拍剥离出主循环，使 99% 的左下历史块循环彻底零条件分支）。

---

## 五、沉淀下来的六条 GPU 算子优化铁律

1. **寄存器寻址铁律**：任何访问寄存器片段数组的循环**必须编译期 `T.unroll`**；一旦混入运行时下标（如普通 `range` 或动态索引 `phase[s]`），编译器会立刻将数组降级到 Local Memory 栈帧，百倍延迟直接锁死吞吐上限。
2. **同步机制选型铁律**：在 SM8x 同构 Warp 消费模型下，优先用硬件内置异步计数器 `cp.async.wait_group` + `bar.sync`（零寄存器/零栈帧/单指令），不要滥用为异构 Producer-Consumer 设计的 SMEM `mbarrier` 自旋轮询。
3. **计算链完整性铁律（`v3d -> v3e` & `v5 -> v5b`）**：不仅要减少 `cta_sync` 次数，**更绝不能把 `cta_sync` 插在连续计算链的腰部**。保住 `QK (HMMA) -> Softmax (ALU/SFU/SHFL) -> PV (ldmatrix + HMMA)` 零栅栏贯通，才能让 SM 内部的多执行管线跨阶段重叠。
4. **分块粒度摊薄铁律（`v3e -> v5`）**：当同步压到极致仍卡瓶颈时，看**计算/非计算指令比**。把 $B_c$ 从 $8$ 扩到 $32$，不仅让 `PV` 用上满吞吐 `m16n8k16`，更将每步固定税（同步、Warp Shuffle、累加器重缩放）一次性砍掉 75%。
5. **非对称管线与 Amdahl 铁律（`v5c` & `v5d`）**：优化前先分清窄脖子管线（8 cycles/inst 的 Tensor Core 与 4 通道 SFU `MUFU.EX2`）与宽管线（1 cycle/inst 的 FP32 ALU），以及 $O(M^2D)$ 主干与 $O(MD)$ 尾声的权重——只优化宽管线或长序列下的 $O(MD)$ 尾声不会动摇总耗时大盘。
6. **网格级负载均衡与驻留度铁律（`v6`）**：单核指令雕花到极致后，真正的胜负手在**全卡级调度**——下三角任务必须用**倒序 + 蛇形折返（或动态工作队列 / Split-KV）**消灭长尾 SM 等待，同时确保 Grid 并发度真正喂满硬件允许的多 CTA 驻留（2 CTAs/SM 跨栅栏互补）。

---

## 六、 延伸横评：Triton vs TileLang vs TIRx (`attn_v6`) 编译产物与微架构对比

针对同款单 Head Causal FlashAttention 任务，进一步补齐了 `TileLang` 与 `Triton 3.2` 高性能实现，并导出了 SM89 `TTGIR` 编译快照进行四方同台对称实测与逐行归因，完整推理过程与数据详见：
- 深度横评报告：[dsl_comparison_note.md](./dsl_comparison_note.md)
- `Triton` 实现与 `TTGIR` 导出入口：[attn_triton.py](./attn_triton.py)
- `Triton` SM89 `TTGIR` 对照快照：[attn_triton_64x32_w4s2.sm89.ttgir](./attn_triton_64x32_w4s2.sm89.ttgir)（`warpsPerCTA = [1, 4]` 退化落盘 SMEM） vs [attn_triton_128x64_w8s3.sm89.ttgir](./attn_triton_128x64_w8s3.sm89.ttgir)（`warpsPerCTA = [8, 1]` 寄存器直连）
- 共享内存复用缺陷剖析、指令级 Roofline、`attn_v6` Nsight Compute 40-pass 实测与 **`attn_v7` 同条件多 Head 反超官方 FA2 闭环报告**：[smem_reuse_and_ncu_analysis.md](./smem_reuse_and_ncu_analysis.md) & [attn_v7.py](./attn_v7.py)
