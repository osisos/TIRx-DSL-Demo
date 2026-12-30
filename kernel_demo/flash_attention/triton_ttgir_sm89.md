# 从 TTGIR 看 Triton FlashAttention 的 warp 分工

**先问一个问题。算完 $QK^\top$ 后，哪个 warp 拥有第 17 行的全部分数？** 在 [64×32 快照](attn_triton_64x32_w4s2.sm89.ttgir#L10) 里，没有一个 warp 拥有完整的一行。接下来的两个行归约和第二个矩阵乘却都需要整行信息。这个矛盾可以沿着同一条 SSA 数据流追到 SM89 的机器指令。

本文针对 [attn_triton.py](attn_triton.py#L55-L82) 的 FP16 causal forward、常规倒序网格、Triton 3.2.0 和 SM89。下面先读仓库单头快照，再用同一分块分别编译两种布局。性能结论限于实测配置。这里的 bug 指错过优化，测试中没有发现数值错误。

## 1. 跟着一块 P 读完循环

用 $B_M$ 表示每个 CTA 的 Q 行数，$B_N$ 表示一轮的 K/V token 数，$D$ 表示 head dim。第一个 dot 的形状是 $(B_M,D)(D,B_N)$，第二个是 $(B_M,B_N)(B_N,D)$。中间的 $B_N$ 从**输出列**变成了**归约维**。这正是两个 dot 共用同一种输出布局仍会搬数据的原因。

在 [64×32、4 warp、2 stage、D=128 的 TTGIR](attn_triton_64x32_w4s2.sm89.ttgir) 中按以下顺序读。SSA 编号只能在对应的函数和区域内追踪。

| 行号 | 值 | 对应计算及检查点 |
|---|---|---|
| [1–13](attn_triton_64x32_w4s2.sm89.ttgir#L1-L13) | `#blocked`、`#blocked1`、`#mma` | 前两个用于指针和访存等操作。两个 `tt.dot` 结果都标了第 10 行的 `#mma`，这里才是 `[1,4]`。`instrShape=[16,8]` 是单条 MMA 的输出形状。 |
| [68–82](attn_triton_64x32_w4s2.sm89.ttgir#L68-L82) | `%32`、`%44`、`%45` | Q 经过 `tt.load` 放入共享内存。K、V 分别有可写的共享缓冲。这些分配在主循环外，和 P 中转分开看。 |
| [103–108](attn_triton_64x32_w4s2.sm89.ttgir#L103-L108) | `%117`、`%118`、`%119` | 读 Q 和 K 的 MMA 片段，`tt.dot` 得 $64\times32$ 个 FP32 分数。`opIdx=0` 是左操作数，`1` 是右操作数。 |
| [109–119](attn_triton_64x32_w4s2.sm89.ttgir#L109-L119) | `%120`、`%122`、`%126` | 沿列做 `maxnumf`，乘正的换底缩放系数，和旧行最大值合并，再广播并从缩放后的分数中减掉。 |
| [120–132](attn_triton_64x32_w4s2.sm89.ttgir#L120-L132) | `%127`、`%128`、`%130`、`%132`、`%135` | `%127` 是 FP32 的未归一化 $P$。`%128` 是它的行和。`%130` 是旧状态修正因子 $\alpha$，用于更新分母和重缩放旧输出。 |
| [133–137](attn_triton_64x32_w4s2.sm89.ttgir#L133-L137) | `%136 → %137 → %138 → %140` | 将 P 转成 FP16，带初值地分配共享内存，再读成第二个 dot 的左操作数。`%139` 才是 V。`%140` 计算 $\alpha O_{\rm old}+PV$。 |
| [155–174](attn_triton_64x32_w4s2.sm89.ttgir#L155-L174) | `async_copy_global_to_local`、`scf.yield` | 预取下一轮 K/V，传回分母、输出、行最大值等。P 的生产和消费都在本轮内。 |
| [210–249](attn_triton_64x32_w4s2.sm89.ttgir#L210-L249) | `%141 → %142 → %143 → %145` | 对角带多了因果掩码，同样出现 P 中转。两个循环各有一处静态中转，每执行一次循环体都走一次。 |
| [288–299](attn_triton_64x32_w4s2.sm89.ttgir#L288-L299) | `%106`、`%114` | 除以最终分母后转回适合写出的布局。这个 `convert_layout` 属于尾声。 |

三个读 IR 容易踩的坑。`#triton_gpu.slice<{dim = 1, parent = #mma}>` 表示沿第 1 维归约后的结果布局，TTGIR 的 `tt.reduce` 还没展开同步细节。`local_alloc` 的目标地址空间明确是 `#triton_gpu.shared_memory`，和寄存器溢出用的线程私有 local memory 是两件事。最后，`inputPrecision = tf32` 不能单独用来判断精度，两个输入类型是 `f16`，实际 PTX 是 `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`。

## 2. 同一个 warp 编号在两次 dot 里负责什么

以从 0 开始编号的块内第 17 行为例。`[1,4]` 中 W0 到 W3 各持有分数列 0–7、8–15、16–23、24–31。同一行的最大值需要四个局部最大值，行和也需要四个局部和。`SHFL` 只能交换同一个 warp 内的值，本例跨 warp 的部分通过共享内存和 CTA 同步合并。

更关键的是，拿到一个行最大值和一个行和，仍然得不到其他 warp 的 24 个权重。对任意输出列 $d$，本轮增量是

$$
\Delta O_{17,d}=\sum_{j=0}^{31}P_{17,j}V_{j,d}.
$$

第二次 dot 仍按列分工，此时分的是 $D=128$ 个输出特征。W0 负责其中 32 列，计算任一列都要遍历完整的 32 项 P。四个 warp 都需要整行。于是 `%137` 写入整块 $64\times32\times2=4096$ 字节的 P，`%138` 按左操作数布局重读。4 KiB 是缓冲区容量，不能直接等同总访存流量。

改为 `[4,1]`，每个 warp 拿到 16 行。W1 持有行 16–31 的全部 32 个分数，也负责这些行的全部 128 个输出特征。max 和 sum 都可以在 warp 内做，P 也可以留在本 warp。

**为什么连跨 lane 的 P 交换也能省？** 看 [PTX ISA 的浮点 mma.m16n8k16 片段映射](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-16816-float)。在一个 $16\times8$ 输出片段里，lane 0 持有行 0 和 8 的列 0、1。相邻的下一个 8 列片段中，同一 lane 又持有列 8、9。这两组值恰好可以组成下一次 MMA 左操作数 $16\times16$ 片段中该 lane 的 8 个 FP16 元素。按行分工让这两组值落在同一 warp 的同一 lane。按列分工时它们落在不同 warp。归约本身仍需 lane 间通信，按行版 PTX 中可见 XOR 距离 2 和 1 的 `shfl.sync.bfly`。

仓库的 [128×64、8 warp、D=128 快照](attn_triton_128x64_w8s3.sm89.ttgir#L155-L157) 自然选择 `[8,1]`。其中 `%183 → %184 → %185` 只剩截断、布局转换和 dot，[对角带](attn_triton_128x64_w8s3.sm89.ttgir#L291-L293) 也一样。这是理解 IR 的参照。两个快照的序列长度、分块和流水参数不同，不能直接拿它们计时归因。

## 3. 为什么编译器会这样选

[3.2.0 的 warpsPerTileV2](https://github.com/triton-lang/triton/blob/v3.2.0/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp#L43-L85) 会在同一 region 检查有数据流联系的 dot。若另一个同阶 dot 已有 MMA 编码，直接继承其 warp 排布。若识别到链、尚无现成布局，就比较当前 dot 的输出行数和列数，行数不小于列数选 `[W,1]`，否则选 `[1,W]`。这条分支没有对链中每个 dot 分别检查 MMA 覆盖率和中间归约成本。

要区分是哪个 dot 的形状在起作用。$64\times32$ 的分数若独立按该规则会选行，实际两次 dot 都沿列切。$64\times128$ 的 PV 输出可以解释这个结果。固定 $B_M,B_N,W$ 和流水参数只改 $D$，离线编译结果如下。

| 分块 | D | QK 输出 | PV 输出 | 两个 dot 的 `#mma` | P 路径 |
|---|---:|---|---|---|---|
| 64×32 w4 s2 | 64 | 64×32 | 64×64 | [4,1] | `convert_layout` |
| 64×32 w4 s2 | 128 | 64×32 | 64×128 | [1,4] | 共享内存 |
| 128×32 w8 s1 | 128 | 128×32 | 128×128 | [8,1] | `convert_layout` |
| 128×32 w8 s1 | 256 | 128×32 | 128×256 | [1,8] | 共享内存 |

因此在这份 kernel 中，决定结果的是 PV 输出的长宽关系。这个判断由源码分支和形状对照共同支持，具体 rewrite 访问顺序没有单独插桩。[配置选择器注释](attn_triton.py#L297-L305) 里的固定 128 门槛只符合部分样例。3.6.0 的 [同一启发式](https://github.com/triton-lang/triton/blob/v3.6.0/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp#L72-L105) 在本机离线编译时也复现了两组列切分。下文的 pass 回放和计时均使用 3.2.0。

### 用同形状对照定位到具体 pass

按照 [NVIDIA 后端的 pass 顺序](https://github.com/triton-lang/triton/blob/v3.2.0/third_party/nvidia/backend/compiler.py) 回放。下表中的文件由[离线复现脚本](inspect_attn_ttgir.py)生成，位于 `tmp/attn_ttgir/64x32w4s2_d128/`。文件名前缀 `col` 和 `row` 分别代表原版和按行版。

| 检查点 | 编译器原选项 | 试验分支 |
|---|---|---|
| 输入 TTIR | `input.ttir` 第 77–111 行没有 MMA 编码 | 共用同一份输入 |
| `AccelerateMatmul` 后 | `col.after_mma.ttgir` 第 12 行为 `[1,4]` | `row.after_mma.ttgir` 仅改第 12 行为 `[4,1]` |
| `ReduceDataDuplication` 前 | `col.before_dup.ttgir` 第 135 行为 `convert_layout` | `row.before_dup.ttgir` 第 135 行同样为 `convert_layout` |
| 最终 TTGIR | `col.ttgir` [第 134–135 行](attn_triton_64x32_w4s2.sm89.ttgir#L133-L137) 出现 `local_alloc` 和 `local_load` | `row.ttgir` 第 134 行保留 `convert_layout` |

完整 MLIR dump 中，原版在 `ReduceDataDuplication` 前还有两处 P 的 `convert_layout`，紧接的 `ReorderInstructions` 入口就已变成两对共享内存操作。按行版重跑同一批 pass 后自然保留转换。两种 shape 的原始分支都和标准编译的最终 TTGIR 逐字节相同。

这也解释了为什么**晚改布局**与**早改布局**是两个不同实验。若从最终 TTGIR 入口重新编译，已经显式写出来的中转会保留。若在 MMA 分配后立即改，后续 pass 可以自行选择低成本转换。仅凭 `convert_layout` 的名字不能证明没有 SMEM 操作，还要检查机器码。

## 4. D=256 的额外代价可以精确数出来

在 `tmp/attn_ttgir/128x32w8s1_d256/` 下，原版 `col.ttgir` 第 92–130 行的两个 dot 共用 `[1,8]`。QK 只有 32 个输出列，单条 MMA 占 8 列，沿列只有 4 份独立工作。8 个 warp 也不会让硬件执行宽度为 4 的 MMA。

对照同一目录的 `col.ptx` 可以直接验证。第 49–51 行令 `%r4 = tid.x >> 5`，即 warp 编号 $w$。第 339 行左移 3 位，第 563 行与十进制 24 相与。K 片段地址中的 warp 项因此是 `(w << 3) & 24`，也就是 `8 * (w % 4)`。W0 到 W7 的取值依次为 0、8、16、24、0、8、16、24。第 371–375 行 Q 片段地址只取决于 lane 和公共基址。第 977、1363 行的 `ldmatrix` 分别取出 Q 和 K，送到 第 1416 行的 MMA。因此 W0 与 W4、W1 与 W5 等 warp 对拿到相同的 QK 子问题。具体寄存器名和行号可能随重新编译变化。

每个 warp 一次循环体的静态 MMA 数可以按 $16\times8\times16$ 指令形状核算。

- QK 列切分时每个 warp 计算 $128\times8$，归约长度是 256，需 $8\times1\times16=128$ 条。按行版计算 $16\times32$，需 $1\times4\times16=64$ 条。
- PV 列切分时每个 warp 计算 $128\times32$，归约长度是 32，需 $8\times4\times2=64$ 条。按行版计算 $16\times256$，同样需 $1\times32\times2=64$ 条。
- 静态二进制中有主循环和对角循环两份代码。合计从 $2(128+64)=384$ 条变成 $2(64+64)=256$ 条。实际运行时需要乘上各自的执行次数与参与的 warp 数。

### 用源码行号核对 SASS

下面是本轮单头 cubin 的静态指令数。每组的列切分和行切分分别对应 `col.sass` 和 `row.sass`。`nvdisasm -g -c` 把 HMMA 分别定位到 [第 58 行 QK](attn_triton.py#L58) 和 [第 76 行 PV](attn_triton.py#L76)。

| D 和布局 | QK HMMA | PV HMMA | SHFL | BAR.SYNC | LDL / STL | KiB SMEM / CTA |
|---|---:|---:|---:|---:|---:|---:|
| 128，按列 | 64 | 64 | 80 | 29 | 0 / 0 | 36 |
| 128，按行 | 64 | 64 | 16 | 9 | 6 / 6 | 32 |
| 256，按列 | 256 | 128 | 144 | 36 | 167 / 189 | 88 |
| 256，按行 | 128 | 128 | 16 | 10 | 0 / 0 | 80 |

对 D=128 还能进一步拆开。归到 `standard.py` 中 max 和 sum 的 `SHFL` 分别从 40 降到 8，各自的 20 条 `STS` 和 20 条 `LDS` 都消失。归到 P 转换所在源码第 76 行的 16 条 `STS` 和 16 条 `LDSM` 也消失。Q 的 `LDSM` 从 64 降到 16，K 和 V 的 `LDSM` 则分别从 16、8 增至 32、32。这和按行分工后 Q 少复制、K/V 需要被各 warp 复用相符。尾声也有同步变化，不能把全 kernel 少掉的 20 条 barrier 都算成 P 的开销。

## 5. 固定分块后的本机复测

RTX 4070 Ti SUPER，PyTorch 2.6.0+cu124，Triton 3.2.0，序列长 8192，FP16 输入输出，FP32 累加，倒序常规网格。单头使用仓库 kernel，16 头使用此前补了 head 基址的实验副本，两者内循环一致。每行只比较同一分块、网格、warp 数和流水参数下的三个版本。

- **原版**保留编译器生成的列分工和共享内存中转。
- **晚改**只改最终 TTGIR 的 `#mma`，保留显式 P 中转。
- **早改**在 `AccelerateMatmul` 后只改 `#mma`，重新执行余下 pass。两组 16 头的 `cuobjdump -sass` 输出均与此前手动去掉中转的版本相同。

| H | D | 分块 | 原版 ms | 晚改 ms | 早改 ms | 原版 / 早改 |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 128 | 64×32 w4 s2 | 0.4250 | 0.3546 | 0.3401 | 1.25× |
| 16 | 128 | 64×32 w4 s2 | 3.9209 | 3.4294 | 3.3238 | 1.18× |
| 1 | 256 | 128×32 w8 s1 | 1.7352 | 0.8836 | 0.8411 | 2.06× |
| 16 | 256 | 128×32 w8 s1 | 14.2796 | 7.3390 | 6.9395 | 2.06× |

16 头 D=128 的第一步省了 0.492 ms，第二步又省了 0.106 ms。即使保留 P 中转，大部分收益也已经出现。D=256 列切分还会重复算 QK，并且输出累加器平均每线程已经需要 $128\times256/(8\times32)=128$ 个 FP32 元素。16 头三版的寄存器都达到 255，Triton 报告的 `n_spills` 依次为 78、2、0。无法将整个加速比归给任何一个因素。单头 D=128 早改版反而有 24 B 栈空间，`n_spills=6`，但仍更快。不能把“P 走寄存器”扩大成“整个 kernel 零溢出”。

本轮使用 CUDA Graph 和 Event。每次计时前先重放一次，31 轮内随机打乱三版次序，取每次前向的中位数。单头每轮计时 10 次重放，16 头每轮 1 次。没有锁频，单头 D=128 的离散较大。三个随机种子均全量对照 PyTorch Flash SDPA，每次另抽每头 11 行对照 FP64，跨版本最大绝对误差分别为 0.000977 和 0.001101。不同编译进程对相同 TTGIR 可能生成不同机器码，本轮原版和早改版直接加载已反汇编的 cubin。结果限于这些输入和编译产物，2.06× 只描述这一个固定配置的布局对照。

## 6. 如何重做和修复

在仓库根目录用安装了 PyTorch 和 Triton 3.2.0 的 Python 运行 `python kernel_demo/flash_attention/inspect_attn_ttgir.py`。脚本无需 GPU，使用 3.2.0 的内部 pass 接口。`nvdisasm` 在 PATH 时同时导出带源码行号的 SASS。生成目录 `tmp/attn_ttgir/` 已被 Git 忽略。

最小检查是对比 `col.after_mma.ttgir` 和 `row.after_mma.ttgir`，应只有一行差异。再依次打开 `*.before_dup.ttgir` 和最终的 `col.ttgir`、`row.ttgir`，在 `arith.truncf` 后找 P 的使用者。脚本校验列分工回放结果与常规编译一致，不包含 GPU 计时。

若从编译器入手，先识别左操作数来自前一个 dot 且中间沿列归约的链。对两个 dot 都能覆盖的按行方案优先做代价比较，至少检查 $B_M\ge16W$ 是否能提供足够独立的行片段，以及 $B_N<8W$ 是否导致全列切分重复计算。还应考虑 K/V 复制、输出累加器、共享内存和寄存器压力。例如 `32×32 w4` 只有两个独立的 16 行片段，直接改成 `[4,1]` 又可能沿行浪费。建议在布局选择处做条件优化，保留后续转换 pass，并为窄 N、宽 D、行片段不足和非 attention 的 dot 链分别做回归测试。
