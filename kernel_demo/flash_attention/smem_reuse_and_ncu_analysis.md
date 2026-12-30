# TileLang 共享内存复用缺陷、指令级 Roofline 与 `attn_v6` Nsight Compute 实测剖析

> **实验硬件**：NVIDIA GeForce RTX 4070 Ti SUPER（66 SMs，Ada Lovelace `sm_89` / `AD103`，每 SM `65,536` 个 32-bit 寄存器，单 SM 共享内存上限 `100 KiB` / 单 CTA 可用动态共享内存上限 `99 KiB` = `101,376 B`；FP16 Tensor Core + FP16 累加峰值 `~176.4 TFLOPS`，**FP32 累加物理上限减半为 `~88.2 TFLOPS`**）
> **软件与工具栈**：CUDA `12.9`、Nsight Compute `2025.2.1.0`、TileLang（前端 `eb20310e`，走读源码 `src/transform/merge_shared_memory_allocations.cc`）、TVM `0.26`（`TIRx` 扩展 DSL）
> **关联文件与产物**：
> - TileLang 共享内存复用最小复现：[bug-1221.py](../../tilelang-demo/repros/shared_memory/bug-1221.py)、[bug-1221.md](../../tilelang-demo/repros/shared_memory/bug-1221.md)、[bug-1221-attn-min.py](../../tilelang-demo/repros/shared_memory/bug-1221-attn-min.py)
> - FlashAttention 实现对照：[attn_v7.py](./attn_v7.py)、[attn_v6.py](./attn_v6.py)、[attn_v5.py](./attn_v5.py)、[attn_v5b.py](./attn_v5b.py)、[attn_v6_tilelang.py](./attn_v6_tilelang.py)、[attn_v6_持久化调度.py](./attn_v6_持久化调度.py)
> - 前序笔记：[note.md](./note.md)、[dsl_comparison_note.md](./dsl_comparison_note.md)
> - 本次 Nsight Compute 实测报告：`tmp/attn_v6_ncu.ncu-rep`（40 passes 全量采集：`16384×16384×128` 下 `zigzag_132` 与 `zigzag_66` 同场对照）

---

## 一、 TileLang 共享内存复用 Bug 全景解剖（`MergeSharedMemoryAllocations`）

### 1. 核心直觉：循环回边上的活跃性决定能否复用

在带循环的 GPU Kernel 中，两个共享内存缓冲区（如开局读入的 `Q_shared` 与尾声写出的 `O_shared`）能否共享同一段物理字节偏移，本质上取决于**循环回边（Back-edge, $t \to t+1$）上是否存在跨轮存活的值**：
- 若缓冲区在每一轮被读取前都**必定先被无条件完整覆写（Must-Kill before Use）**，则上一轮的数据在当轮尾声已经死亡，回边上无活跃值，应当复用；
- 若缓冲区在循环外初始化，或仅在部分迭代中有条件写入（如 `if t == 0` 预热、或跨轮预取下一拍数据），后续迭代仍需读取旧值，则其生命周期穿过了回边 $t \to t+1$，严禁在循环尾部被其他缓冲区覆盖。

TileLang 的 `tl.MergeSharedMemoryAllocations` Pass 没有建立控制流图（CFG）求解回边数据流方程 $\text{LiveIn} = \text{Use} \cup (\text{LiveOut} - \text{MustDef})$，而是将 AST 拍平为一维序列做线性区间打包，并通过 `TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE` 开关在两种极端策略间切换——**默认模式在持久化循环下漏掉合法复用，激进模式则在跨轮存活变量上产生静默数据覆盖的真实正确性 Bug**。

### 2. 实验矩阵与现场对照

综合 [bug-1221.py](../../tilelang-demo/repros/shared_memory/bug-1221.py)（1 CTA、1 线程、2 轮串行循环，各 `16 B` 的 `Q` 与 `O`）、[bug-1221-attn-min.py](../../tilelang-demo/repros/shared_memory/bug-1221-attn-min.py) 以及持久化 FlashAttention（[lower_trace](./lower_trace) 下 `8192 / 16384` 的 `default` vs `aggressive` 追踪报告），完整表现汇总如下：

| 场景 / 模式 | `Q` 的写入方式与真实回边活跃性 | 默认 (`aggressive=False`) `Q / O` 偏移 | 激进 (`aggressive=True`) `Q / O` 偏移 | 实测结论 |
| :--- | :--- | :---: | :---: | :--- |
| `attn_v6_tilelang` / `no_outer_loop` | 无外层 `for turn`，单轮线性用完 `Q` 再写 `O` | `0 / 0`（复用） | `0 / 0`（复用） | 正常复用（$D=128$ 占 `48 KiB`） |
| `each` / `attn_v6_持久化调度` | 每轮开头无条件重写 `Q`（**回边不活跃，应复用**） | `16 / 0`（**未复用**） | `0 / 0`（复用） | **默认模式漏复用**（FlashAttn 涨至 `64 / 128 KiB`） |
| `before`（循环前初始化） | 循环外写 `Q[0]`，每轮只读（**跨轮存活，禁复用**） | `0 / 16`（隔离） | `0 / 16`（隔离） | 两侧均正确隔离 |
| `first`（循环内 `if t == 0` 写） | 仅首轮写 `Q[0]`，次轮继续读（**跨轮存活，禁复用**） | `16 / 0`（隔离） | **`0 / 0`（错误同址！）** | **激进模式真实正确性 Bug（静默算错）** |

### 3. 应该复用却没有复用（默认模式 `aggressive=False`）

- **硬件与性能后果（实测事实）**：在 [attn_v6_持久化调度.py](./attn_v6_持久化调度.py) 中，即便把 `T.alloc_shared` 写在 `for turn` 和 `if idx < num_blocks` **内部**（甚至如 `bug-1221-attn-min.py` 的 `persistent_even` 去掉尾部 `if`），一旦套上外层 `for turn` 循环，`Q_shared` 与 `O_shared` 的复用立即失效。在 $D = 128$ 下动态 SMEM 从 `48 KiB` 涨至 **`64 KiB`**（$64 \times 2 = 128 > 100\text{ KiB}$，导致 `zigzag_132` 在 `16384×128` 上静默丢失 2 CTAs/SM 双驻留，退化回 1 CTA/SM，吞吐卡在 `~70.6 TFLOPS`）；在 $D = 256$ 下从 `96 KiB` 涨至 **`128 KiB > 99 KiB`**，`zigzag_66` 直接超单 CTA 硬件上限崩溃。
- **编译器根因（`lower_trace` + C++ 源码验证）**：检查 `lower_trace/8192/default/report.html` 第 76 号 Pass `MergeSharedMemoryAllocations` 之前的 IR 可见，前置 Pass 已将所有 `T.alloc_buffer(..., scope="shared.dyn")` 提升（Hoist）到了最外层 `blockIdx.x` 作用域下（`for turn` 之外），故 `alloc_info_[buf].level = 1`。在 `merge_shared_memory_allocations.cc` 中，当 `enable_aggressive_merge == false` 时，`BufferStore` / `BufferLoad` / `Var` 不会把访问记在当前叶节点语句 `scope_[scope_.size() - 1]` 上，而是强行归属到 `scope_[alloc_level]`——该槽位恰好对应整个外层 `for turn` 循环节点本身。结果 `Q_shared` 与 `O_shared` 的 `GEN` 和 `KILL` 全被绑在同一个外层 `ForNode` 的首尾哨兵上，活跃区间双双坍缩为整条 `[begin(for turn), end(for turn) + 1)`。

### 4. 真实的静默算错 Bug（激进模式 `aggressive=True`）

- **单线程最小故障过程（实测事实）**：在 [bug-1221.py](../../tilelang-demo/repros/shared_memory/bug-1221.py) 的 `first` 模式下，输入 `X = [7, 9]`，第 $t = 0$ 轮满足 `if t == 0` 写入 `Q[0] = 7` 并读出 `Y[0, 0] = 7`，随后写 `O[0] = 107`。因激进模式将 `Q` 与 `O` 合并到同一字节偏移 `0`，`O[0] = 107` 直接覆盖了 `Q[0]`；第 $t = 1$ 轮跳过初始化，从 `Q[0]` 错误读回 `107`，输出由 `[[7, 107], [7, 109]]` 变为 `[[7, 107], [107, 109]]`。
- **源码精确漏判位置（`merge_shared_memory_allocations.cc` 走读结论）**：
  1. **只记 `touched`，不区分无条件全量写与条件写/部分写/读取**：激进模式下所有读写直接记在叶节点语句 `scope_[scope_.size() - 1].touched` 上（第 174、213、234 行），随后 `LivenessAnalysis`（第 1085~1114 行）仅在一维语句序列上正扫取首个 `touched` 为 `GEN`、倒扫取末个 `touched` 为 `KILL`。
  2. **`kill_level > gen_level` 补丁在循环内条件初始化上完全失明**：第 1185~1255 行的 `Reorder kill points` 仅在 `kill_level > gen_level` 时才将 `KILL` 推迟到外层作用域末尾。`before` 模式因 `Q[0] = X[0]` 在循环外（`gen_level = 0`）、读取在循环内（`kill_level = 1 > 0`），侥幸触发补丁保住了隔离；而 `first` 模式中 `if t == 0: Q[0] = X[0]` 位于 `for t` 内部（且 `IfThenElseNode` 在第 267 行不递增 `scope_level_`），导致 `Q` 的 `GEN` 与 `KILL` 均处于 `level = 1`（`kill_level == gen_level`），补丁完全不触发。在一维文本顺序上 `Q` 的末次读取早于 `O` 的首次写入（`Q.end <= O.start`），`LinearScanPack` 遂将 `Q` 提前回收并同址分配给 `O`。
  3. **同类衍生风险（推断）**：凡在循环内先读后写、仅更新子切片（如 `Q[t] = ...`）且文本位置早于尾声缓冲区的跨轮共享内存状态，开启 `aggressive=True` 均会遭遇尾部踩内存；此外第 279 行 `VisitStmt_(ForNode)` 仅在 `ContainsSeqStmt(op->body)` 为真时才递增 `scope_level_`，单语句循环体甚至可能绕过 `before` 模式的保护。

### 5. 推论：为什么官方 FlashAttention 的 Ping-Pong 写法在 TileLang 持久化调度下左右受阻？

将官方 FlashAttention 的乒乓思想搬进 TileLang 的持久化循环 `for turn` 时，会正面撞上上述两难死局：
- **跨 `turn` 乒乓预取（FA3 / CUTLASS Persistent Ping-Pong 核心范式）**：为了掩盖 Tile 切换气泡，在第 `turn` 轮借道 `O_shared` 写回之前提前异步预取第 `turn + 1` 轮的 `Q`（回边跨轮存活）。在 TileLang 中，若关激进模式则零复用爆 SMEM（连 TileLang 上游仓库自己的持久化示例 `example_mla_decode_persistent.py` 都被迫注释掉了 `O_shared`）；若开激进模式，预取语句在循环文本中排在 `O_shared` 之前且同处 `level = 1`，当轮写 `O` 会立刻踩烂刚预取好的下一轮 `Q[turn+1]`。
- **FA2 官方单缓冲 K/V 乒乓（`outer_stage=1` + `Share_Q_K_smem`，对应 [attn_v5b.py](./attn_v5b.py)）**：单缓冲乒乓之所以能解锁 `(Bc=64, D=256)`，全靠 `Q` 进寄存器后让 `q_smem`（`32 KiB`）、`k_smem + v_smem`（`64 KiB`）与 `o_smem`（`32 KiB`）三段分时共享同一块 `64 KiB` 物理池。在 TileLang 默认 `for turn` 下，四块独立累加至 `128 KiB > 99 KiB` 直接崩溃。
- **手工 Python 变量别名（`O_shared = Q_shared`）的两个死穴**：一则要求两者维度、类型及 `LayoutInference` 推导的 Swizzle 布局完全一致，无法像 `TIRx` 的 `T.SMEMPool.move_base_to` 那样把一块 `[128, D]` 的 `Q` 物理池拆给两块 `[64, D]`（甚至不同转置方向）的 `K, V` 做字节级 `union` 复用；二则在跨 `turn` 双槽乒乓下，`O[turn]` 只能按轮次奇偶去复用刚退出的旧槽位 `Q_shared[turn % 2]`，静态单变量别名无法表达。

---

## 二、 SM 内部“指令级 Roofline”建模：官方 FA2 扩 $B_c = 64$ 到底赚了什么？

在 [attn_v5b.py](./attn_v5b.py) 中，单缓冲 K/V 乒乓每拍必须在 `Softmax` 与 `PV` 腰部多加一次 `cta_sync`，触发了 `v3d` 发现的**腰部管线排空（Pipeline Drain）**问题（同为 $B_c = 32$ 时比双缓冲慢 `~9.5%`）；但把省下的一半 SMEM 换成 **$B_c = 64$** 后，性能不仅追平还在 $D=256$ 上反超了 `(Bc=32, S=2)`。

需要注意：**当 $B_c \ge 16$（`PV` 已升级满速 `m16n8k16`）后，从 $B_c = 32$ 扩到 $B_c = 64$ 并不会减少全序列的 `HMMA` 总指令数**（拍数从 $N/32$ 减半为 $N/64$，每拍 `HMMA` 从 $64$ 翻倍为 $128$，全序列恒为 $2N$ 条 `HMMA`；`ldmatrix` 与 $P$ 矩阵的 `MUFU.EX2` 总数同样守恒）。它真正赚到的是 **SM 内部指令级 Roofline 上的“指令算术强度” $I_{\text{inst}} = \frac{N_{\text{MMA}}}{N_{\text{non-MMA}}}$ 爬坡红利**：

1. **发射槽拐点（Issue-Slot Ridge Point）**：每个 Warp Scheduler 每周期最多发射 1 条指令。当 1 条 `HMMA` 占用 Tensor Core 持续 $T_{\text{mma}}$ 个周期（数据中心卡 $8\text{ cycles}$，消费级 Ada FP32 累加为 $16\text{ cycles}$）时，调度器最多只剩 $T_{\text{mma}} - 1$ 个空闲发射周期去派发所有非 MMA 指令。一旦单条 `HMMA` 摊到的普通指令超过该阈值（或卡住 ALU / SFU 子管线吞吐），算子就会掉进斜坡区（Issue / ALU-Bound）。
2. **指令强度随 $B_c$ 的爬坡方程**：单 Warp（负责 $16$ 行 $Q$）每拍发射 $N_{\text{MMA}} = \frac{B_c D}{64}$ 条 `HMMA`；非 MMA 指令则分为随 $B_c$ 线性增长的变动项 $\alpha(D) B_c$（`ldmatrix` 与逐元素 `exp2 / cvt`）和**与 $B_c$ 无关的按拍固定税** $C_0 + \frac{D}{2}$（4-lane 的 $8$ 条 `SHFL.BFLY`、求 $\alpha$ 的 $2$ 条 `EX2`，以及最沉重的 $\frac{D}{2}$ 条 `acc_o *= alpha` FP32 累加器重缩放乘法——$D=128$ 为 $64$ 条，$D=256$ 高达 $128$ 条）：
   $$I_{\text{inst}}(B_c, D) = \frac{\frac{D}{64} B_c}{\alpha(D) B_c + \left(C_0 + \frac{D}{2}\right)} = \frac{D / 64}{\alpha(D) + \dfrac{C_0 + D/2}{B_c}}$$
   - 腰部 `bar.sync` 排空相当于把水平屋顶略微压低（同时 $B_c = 64$ 让总同步次数 $\frac{N}{64} \times 2 = \frac{N}{32}$ 重新降回与 `Bc=32, S=2` 相等，且每半拍都有 $64 \sim 128$ 条厚实的连续 `HMMA` 摊薄单次排空气泡）；
   - 扩大 $B_c = 64$ 则将分母中的固定税 $\frac{C_0 + D/2}{B_c}$ 直接砍半，推着工作点沿斜坡大幅右移。在 $D = 256$ 下 $\frac{D}{2} = 128$ 条 `FMUL` 固定税极重，$B_c = 32$ 尚未完全脱离斜坡区，扩到 $B_c = 64$ 爬坡赚回的吞吐直接盖过了腰部排空的屋顶折损，从而实现反超。
3. **SFU 子管线的渐近极限与 FA3 演进源流**：即便 $B_c \to \infty$，逐元素 Softmax 的 $\frac{B_c}{2}$ 条 `MUFU.EX2` 也与 $B_c$ 同阶增长，无法靠扩 $B_c$ 摊薄：
   $$\frac{N_{\text{MMA}}}{N_{\text{EX2}}} \approx \frac{B_c D / 64}{B_c / 2} = \frac{D}{32}$$
   在 $D = 128$ 下每 $4$ 条 `HMMA` 才配 $1$ 条 `EX2`，SFU 极易隐藏；但到了小头维 $D = 64$（降至 $2:1$）或 Hopper H100（异步 `WGMMA` 吞吐暴涨而 SFU 几乎未变，且腰部 `bar.sync` 排空彻底压不住）时，`Softmax / SFU` 就会变成压死单 Warpgroup 的硬天花板——这正是 **FlashAttention-3** 抛弃同构 Warp 腰部同步、改用**双 Consumer Warpgroup 错相跷跷板（Ping-Pong）**把 Warpgroup 1 的 Softmax 叠在 Warpgroup 2 的 WGMMA 之下的根本原因。

---

## 三、 `attn_v6` Nsight Compute 实测剖析：证伪 SFU 卡点猜想

### 1. 复现采集命令

在已启用 GPU 性能计数器权限（或 `sudo`）下，采集 `(16384, 16384, 128)` 最强双驻留版 `zigzag_132`（Launch #0）与单驻留对照版 `zigzag_66`（Launch #1）的全量 40-pass 报告（注：TVM `SplitHostDevice` 生成的设备侧入口符号名为 `kernel_kernel`）：

```bash
sudo env HOME="$HOME" /usr/local/cuda/bin/ncu --set full --kernel-name kernel_kernel --launch-skip 1 --launch-count 2 -f -o tmp/attn_v6_ncu /home/kael/dev/scripts/run-tvm026.sh -c '
import numpy as np, tvm
from kernel_demo.flash_attention.attn_v6 import flash_attention_v6
M, N, D = 16384, 16384, 128
target = tvm.target.Target({"kind": "cuda", "arch": "sm_89"}, host="llvm")
mod132 = tvm.tirx.build(flash_attention_v6(M, N, D, schedule="zigzag_132"), target=target, pipeline="tirx")
mod66  = tvm.tirx.build(flash_attention_v6(M, N, D, schedule="zigzag_66"),  target=target, pipeline="tirx")
dev = tvm.cuda(0); rng = np.random.default_rng(0)
q = tvm.runtime.empty((M, D), "float16", device=dev); q.copyfrom(rng.standard_normal((M, D), dtype=np.float32).astype(np.float16))
k = tvm.runtime.empty((N, D), "float16", device=dev); k.copyfrom(rng.standard_normal((N, D), dtype=np.float32).astype(np.float16))
v = tvm.runtime.empty((N, D), "float16", device=dev); v.copyfrom(rng.standard_normal((N, D), dtype=np.float32).astype(np.float16))
o = tvm.runtime.empty((M, D), "float16", device=dev)
mod132["kernel"](q, k, v, o); dev.sync()
mod132["kernel"](q, k, v, o); dev.sync()
mod66["kernel"](q, k, v, o);  dev.sync()
'
```

### 2. 关键硬件计数器对照（`zigzag_132` vs `zigzag_66`）

| 指标维度 | Nsight Compute 原始指标名 | `zigzag_132` (2 CTA/SM) | `zigzag_66` (1 CTA/SM) | 物理含义解读 |
| :--- | :--- | :---: | :---: | :--- |
| **锁频耗时** | `Duration` (`SM Frequency = 2.34 GHz`) | **`1.03 ms`** (`2.42M cyc`) | `1.16 ms` (`2.72M cyc`) | 双驻留跨栅栏互补提速 **`+12.6%`** |
| **驻留活跃度** | `Achieved Active Warps Per SM` (理论 `8.00`) | **`6.89 warps`** (`86.1%`) | `4.00 warps` (`50.0%`) | `256` 块分 `132` 槽位余 8 空轮致驻留未满 `8.0` |
| **Tensor 管线** | `sm__pipe_tensor_op_hmma_cycles_active` | **`42.73%`** (**物理 `85.46%`**) | `37.93%` (物理 `75.87%`) | **消费级 Ada FP32 累加封顶在 NCU 刻度的 `50%`！** |
| **LSU 管线** | `sm__inst_executed_pipe_lsu` | `17.46%` | `15.50%` | `LDSM` (`ldmatrix`) + `LDGSTS` (`cp.async`) |
| **ALU / FMA** | `sm__pipe_alu` / `sm__pipe_fma` (`fmaheavy`) | `11.12%` / `10.08%` (`12.93%`) | `9.87%` / `8.95%` (`11.57%`) | Swizzle 地址整数运算 + `acc_o` 重缩放与 Softmax |
| **SFU (`XU`) 管线** | `sm__inst_executed_pipe_xu` | **`6.01%`** | **`5.34%`** | **远低于 Tensor / LSU / ALU / FMA，绝非瓶颈** |
| **L2 命中率** | `L2 Hit Rate` / `DRAM Throughput` | `98.84%` / `1.86%` | `98.84%` / `1.66%` | `16K×128` 四张量仅 `16 MiB`，常驻 `48 MiB` L2 |
| **头号停顿** | `Stall Math Pipe Throttle` (每指令平均等待) | **`4.98 / 8.04 cyc` (`61.9%`)** | `2.66 / 5.26 cyc` (`50.6%`) | 全部排队等待满载的 `HMMA.16816.F32` 管线 |
| **其余停顿** | `Wait` / `Barrier` / `Short SB` / `MIO` | `1.10` / `0.29` / `0.15` / `0.08` | `1.08` / `0.15` / `0.13` / `0.04` | `MIO Throttle` 极微弱（主要来自尾部 `LDGSTS`） |

### 3. 两条决定性的微架构实证

1. **消费级 Ada 半速 `HMMA.16816.F32` 的看表校准**：
   NCU 默认规则以满速 FP16 累加（`176.4 TFLOPS` = 1 条/8 cycles）作为 `Tensor` 管线的 `100%` 基准，因此看到 `42.73%` 时会误报 *"Tensor should not be a bottleneck"*。但在消费级 `AD103` 上，FP32 累加的 `HMMA.16816.F32` 物理上限被硬件限制为一半（`88.2 TFLOPS` = 1 条/16 cycles，即 **NCU 刻度 `50.0%` 即为物理 `100%` 满载**）。实测 `42.73% / 50.0% = 85.46%` 与高达 `61.9%` 的 `Math Pipe Throttle`（PC 采样中 `92,603` 个数学节流点有 `92,157` 个直接落在 `HMMA.16816.F32` 上）互相印证：**`attn_v6` 已经实打实顶在了 FP32 累加 Tensor Core 的硬件天花板上**。同时 `16 cycles/条` 的慢速 `HMMA.F32` 也给 `8 cycles/条` 的 `MUFU.EX2` 提供了双倍宽裕的掩盖窗口。
2. **SASS 第 `517 ~ 744` 行抓到的跨阶段穿插奇迹（为什么 SFU 几乎零停顿）**：
   全核 `134.82M` 条执行指令中，`HMMA` 占 `16.81M`（`12.5%`），`MUFU` 占 `4.73M`（`3.5%`，实测比值 $16.81 / 4.73 = 3.554$，与理论 $64 / 18 = 3.555$ 完全吻合）。在全核 `153,800` 个 PC 停顿采样中，`MUFU` 仅占 `1.3%`（其中 SFU 走的前端 `MIO Throttle` 在全部 20 条静态 `MUFU` 指令上合计**仅有 1 个采样点**！）。
   查看 `ncu --page source` 导出的 SASS 序列可知：正因为 `v3e -> v6` 砍掉了腰部 `cta_sync`，`ptxas` 在一个横跨 `QK -> Softmax -> PV` 的超大基本块内做了激进重排——它在第 `517 ~ 581` 行**只先发射了前半块（$k = 0..15$）的 `8` 条 `MUFU.EX2`**（与 `acc_o *= alpha` 的 `64` 条 `FMUL.FTZ` 及 $V$ 的 `LDSM` 交错），一旦凑齐前半块 $P$ 的 `F2FP` 打包结果，**立即在第 `604` 行提前启动 `PV` 的前 16 条 `HMMA.16816.F32`**；而**后半块（$k = 16..31$）的 `8` 条 `MUFU.EX2`（第 `661 ~ 709` 行）与 `row_sum` 的 `SHFL.BFLY`（第 `720 ~ 729` 行）全部被塞进了 `PV` 的 `HMMA` 矩阵乘指令缝隙里后台并行执行**！SFU 根本没有独占任何串行时间窗。

---

## 四、 对账满血官方 CUTLASS FA2：最后 `3.3% ~ 8.5%` 慢在哪里？

在单 Head 长序列同场测试中，`attn_v6`（`71.4 / 82.0 TFLOPS`）已反超 PyTorch 官方 FA2 单 Head（`50.4 / 65.2 TFLOPS`）达 `+26% ~ +42%`；但对比**多 Head 满载无尾波下的官方 CUTLASS FA2 物理极限**（$D=128$ 为 `84.78 TFLOPS`，差 **`3.3%`**；$D=256$ 为 `81.49 TFLOPS`，差 **`8.5%`**），本次 NCU 报告将最后的差距精准锁定在四笔账上：

1. **前置独立缩放乘法错失 `FFMA` 融合，并拉长了 `QK -> row_max` 串行桥（NCU 明确告警项，预估收益 `~4.96%`）**：
   NCU `InstructionStats` 抓出全核执行了 **`31.06M` 条非融合 FP32 指令**（`FMUL 15.6%` + `FADD 7.4%`），而融合 `FFMA` 仅 `0.53M` 条。在 [attn_v5.py](./attn_v5.py) 的 `online_softmax()` 中，当前代码先对 16 个分数执行 `qk_local *= softmax_scale`（16 条独立 `FMUL`），再求 `row_max`，最后又执行 `qk_local - row_max`（16 条独立 `FADD`）。
   官方 CUTLASS FA2 利用 $c > 0$ 时 $\max_j(c \cdot S_j) = c \cdot \max_j(S_j)$，**直接在未缩放的原始 `HMMA` 累加器上求 `row_max`**，仅对每行最大值做一次标量缩放 `max_scaled = m_new * scale`，随后用一条融合 **`fmaf(S[r, j], scale, -max_scaled)`** 送入 `exp2`——既每拍省掉 16 条 FP32 指令，又把 16 条 `FMUL` 移出了 `QK -> row_max`（SASS 第 `499 ~ 507` 行 `FMNMX / SHFL` 高 `Short Scoreboard` 停顿区）的串行关键路径。
2. **主循环未剥离对角线（No Loop Peeling）且未静态展开双缓冲，整数/地址指令高达 `37.7%`**：
   SASS 统计显示全核 `IMAD`（`30.82M`, `22.9%`）+ `LOP3`（`10.11M`, `7.5%`）+ `IADD3`（`9.79M`, `7.3%`）合计达 **`50.72M` 条（占总指令 `37.7%`，是 `HMMA` 条数的 3 倍）**。原因在于 [attn_v6.py](./attn_v6.py) 主循环每一拍都在执行 `if kv_idx < q_idx + 16`、`causal_mask` 内部的 `if kv_idx + bc > q_idx` 以及 `if next_kv < main_turns` 三道分支，并用运行时 `s = i % 2` 动态计算 Swizzle 偏移。官方 FA2 将对角线最后 1~2 拍静态剥离到尾声，使 99% 的主循环彻底零分支，并通过双拍静态展开将双缓冲偏移硬化为 `LDSM [R + imm]` 立即数。
3. **单 Head `256` 块喂不饱 `132` 个双驻留槽位（NCU 实测 `Achieved Active Warps = 6.89 / 8.00`）**：
   多 Head 官方极限测试拥有数千个分块，全程维持近 `8.00 Warps/SM` 满双驻留；而单 Head `16384` 仅有 $256 = 132 \times 1 + 124$ 个块，第 2 轮有 **8 个 CTA 提前空轮退出**，导致 8 个 SM 在后半程退回单 CTA 驻留，实测平均活跃 Warp 降至 `6.89`（`86.1%`），与 `85.46%` 的实测 Tensor Core 利用率直接对应。
4. **`<Br=128, Bc=64>` 分块与 $D = 256$ 流式读 `Q` 策略**：
   在 $D = 128$ 下，官方 `<128, 64>` 让单 CTA 内 8 个 Warp 共享同一份 `K, V` SMEM（相比同 SM 驻留 2 个独立 `64×32` CTA 各读一遍 `K, V` 减半了 L2 $\to$ SMEM 流量），且 $B_c = 64$ 将每拍 `QK -> row_max` 串行桥和 `acc_o *= alpha` 频率再砍半；在 $D = 256$ 下，官方关闭 `Is_Q_in_regs` 改从 `q_smem` 流式 `ldmatrix` 读 `Q`，消除了 `Q`（64 regs）+ `acc_o`（128 regs）同时常驻导致的 `255` 寄存器顶满与 `80B` Local Memory Spill。

---

## 五、 `attn_v7` 落地闭环：同条件（单 Head / 多 Head）实测对标与反超官方 FA2

基于第四节 NCU 锁定的四笔账，在 [attn_v7.py](./attn_v7.py) 中落地了第七代 `TIRx` 实现，并补齐了与 PyTorch `F.scaled_dot_product_attention` 完全同构的四维多头入口 `flash_attention_v7_mha(B, H, M, N, D)`，确保在**完全相同输入形状与同一份张量**下进行严格同条件对标。

### 1. `attn_v7` 的四项核心改动与三段分时 SMEM 复用

1. **未缩放域 `row_max` + `fmaf` 融合 Online Softmax**：直接在原始 `HMMA` 累加器上归约行最大值，仅对标量 `m_new` 乘一次 `scale`，再用单条 `fmaf(S, scale, -m_new * scale)` 送入 `exp2`，省去每拍 16 条前置 `FMUL` 并缩短 `QK -> row_max` 串行桥。
2. **因果对角线两段剥离（Loop Peeling）+ 双缓冲二拍静态展开**：将跨越对角线的最后 $B_r / B_c$ 拍剥离出主循环，使 99% 的左下历史块循环彻底零条件分支，并将 `s = 0 / 1` 双缓冲槽位静态展开硬化为立即数偏移。
3. **三段分时 `T.SMEMPool` 复用解锁 `128×64`（8 Warps）**：序言 `q_smem`、主循环 `k_smem + v_smem`（`outer_stage=2` 双缓冲）与尾声 `O` 合并写回三段共享同一块 `base_offset = 0` 物理池：
   - 在 `64×32`（4 Warps, $D=128$）下，单 CTA 峰值 SMEM 由不复用的 `16 + 32 + 16 = 64 KiB`（会卡死单驻留）压至 **`32 KiB`**，使 2 CTAs/SM（共 `64 KiB <= 100 KiB`）跑满 **8 active Warps/SM**（注：SM89 每 SM 拥有 `65,536` 个寄存器，`2 × 128 = 256` 线程即便顶满 `255` 寄存器也仅需 `65,280 <= 65,536`，经 `cuOccupancyMaxActiveBlocksPerMultiprocessor` 验证严格保持 2 CTAs/SM 双驻留不掉挡）；
   - 在 `128×64`（8 Warps, $M \ge 8192, D=128$）下，单 CTA 峰值 SMEM 由不复用的 `32 + 64 + 32 = 128 KiB > 99 KiB`（无法启动）压至 **`64 KiB <= 99 KiB`**，实现 1 CTA/SM 满 **8 active Warps/SM** 合租同一份 `64 KiB` `(K, V)` 双缓冲。
4. **多头同构支持与 Head-major LPT 倒序派块**：针对多头总块数充足的场景（`lpt_grid`），将 `bx` 映射为 `bh = bx // num_blocks`、`block = num_blocks - 1 - (bx % num_blocks)`，优先派发单 Head 底边重块并让全卡同一时刻仅集中驻留 $1 \sim 2$ 个 Head。

### 2. 严格同条件实测结果（全部通过 FP16 逐元素校验，`max_err` 为 `1 ~ 2` ULP）

复现命令：`/home/kael/dev/scripts/run-tvm026.sh -m kernel_demo.flash_attention.attn_v7`

#### （1）同条件多 Head 对决（$B=1, H=16$，同一份 `(1, 16, M, D)` FP16 张量）

| Shape `(B=1, H=16)` | `v7_mha` (`64×32` 固定) | `v7_mha` (`auto`) | PyTorch 官方 FA2 (`H=16`) | `v7(auto)` / 官方 | `max_err` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `(1024, 1024, 128)` | `0.077 ms` (`55.66 TF`) | `0.077 ms` (`55.78 TF`) | `0.082 ms` (`52.35 TF`) | **`106.5%`** | `0.0004883` |
| `(2048, 2048, 128)` | `0.247 ms` (`69.69 TF`) | `0.248 ms` (`69.27 TF`) | `0.252 ms` (`68.14 TF`) | **`101.7%`** | `0.0004883` |
| `(4096, 4096, 128)` | `0.879 ms` (`78.20 TF`) | `0.885 ms` (`77.64 TF`) | `0.884 ms` (`77.72 TF`) | **`99.9%`** | `0.0009766` |
| `(8192, 8192, 128)` | `3.327 ms` (`82.62 TF`) | **`3.096 ms` (`88.77 TF`)** | `3.323 ms` (`82.73 TF`) | **`107.3%`** | `0.0004883` |
| `(16384, 16384, 128)` | `12.950 ms` (`84.91 TF`) | **`12.176 ms` (`90.30 TF`)** | `12.776 ms` (`86.06 TF`) | **`104.9%`** | `0.0004883` |
| `(4096, 4096, 256)` | `1.851 ms` (`74.25 TF`) | `1.844 ms` (`74.53 TF`) | `1.798 ms` (`76.43 TF`) | **`97.5%`** | `0.0009766` |
| `(8192, 8192, 256)` | `7.222 ms` (`76.12 TF`) | `7.218 ms` (`76.17 TF`) | `6.771 ms` (`81.19 TF`) | **`93.8%`** | `0.0004883` |

#### （2）同条件单 Head 对决（$B=1, H=1$，完全相同输入规模）

| Shape `(B=1, H=1)` | `TIRx v6` (`auto`) | `TIRx v7` (`auto`) | PyTorch 官方 FA2 (`H=1`) | `v7` / 官方 |
| :--- | :---: | :---: | :---: | :---: |
| `(1024, 1024, 128)` | `35.0 us` (`7.67 TF`) | `31.4 us` (`8.54 TF`) | `22.6 us` (`11.86 TF`) | `72.0%` *(官方切 Split-KV)* |
| `(2048, 2048, 128)` | `67.6 us` (`15.89 TF`) | `59.8 us` (`17.96 TF`) | `36.6 us` (`29.37 TF`) | `61.1%` *(官方切 Split-KV)* |
| `(4096, 4096, 128)` | `131.9 us` (`32.57 TF`) | `118.0 us` (`36.41 TF`) | `104.8 us` (`40.96 TF`) | `88.9%` *(官方切 Split-KV)* |
| `(8192, 8192, 128)` | `242.8 us` (`70.76 TF`) | **`222.4 us` (`77.26 TF`)** | `341.4 us` (`50.32 TF`) | **`153.5%`** |
| `(16384, 16384, 128)` | `854.3 us` (`80.44 TF`) | **`765.6 us` (`89.76 TF`)** | `1059.0 us` (`64.89 TF`) | **`138.3%`** |
| `(4096, 4096, 256)` | `235.3 us` (`36.50 TF`) | `238.4 us` (`36.03 TF`) | `181.9 us` (`47.23 TF`) | `76.3%` *(官方切 Split-KV)* |
| `(8192, 8192, 256)` | `463.2 us` (`74.17 TF`) | **`461.5 us` (`74.45 TF`)** | `622.9 us` (`55.16 TF`) | **`135.0%`** |

### 3. 核心结论汇总

1. **即便不改 `64×32` 分块，同条件多头下也已追平官方 FA2**：在 $H=16, D=128$ 下，固定 `64×32` 在 `1K / 2K` 反超官方，在 `4K / 8K / 16K` 达到 `78.20 / 82.62 / 84.91 TF`（与官方差距 `< 1.4%`）。
2. **`auto` 切 `128×64` 在真实 `256 MiB` 多头显存负载下反超官方 FA2（`90.30 vs 86.06 TF`）**：
   - **L2 局部性闭环**：$(1, 16, 16384, 128)$ 四张量共 `256 MiB` 远超 `48 MiB` L2，但 Head-major LPT 派块让 66 个 SM 同一时刻仅活跃处理 $1 \sim 2$ 个 Head（单 Head `K, V` 仅 `8 MiB << 48 MiB` L2），每个 Head 从 DRAM 读入一次即在 L2 内被 128 个 CTA 完全复用，同时 `2048` 个总块消除了单头时的 Wave 尾波；
   - **SM89 微架构流水线优势**：`torch.profiler` 确认 PyTorch 2.6 在 SM89（`99 KiB` SMEM 上限）上退化至 `Flash_fwd_kernel_traits<128, 64, 64, 4, false, false>`（`Is_Q_in_regs=false` 每步重读 `sQ` + 单级 K/V 腰部同步 + 同 SM 两个独立 4-Warp CTA 各自读一遍 L2），而 `v7_mha` 借助 `SMEMPool` 三段复用同时保住了 `Q` 常驻寄存器、`outer_stage=2` 零腰部排空、以及 8 Warps 合租一份 `K, V` 减半 L2 读取与循环步数。
3. **$D = 256$ 的寄存器天花板权衡**：在 $D = 256$ 下 `Q`（64 regs）+ `O`（128 regs）同时常驻寄存器顶满 `255` 寄存器上限，无法展开二级内层预取，达到官方流式读 `Q` 方案的 `93.8% ~ 97.5%`。
