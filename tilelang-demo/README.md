# TileLang 示例与问题复现

在仓库根目录运行。环境配置见 [ENVIRONMENTS.md](../ENVIRONMENTS.md)。

```bash
conda activate tilelang
python tilelang-demo/examples/vector_add.py
```

[向量加法](examples/vector_add.py)（原 `test.py`）用 NVRTC 编译，并与 PyTorch 逐元素对照。当前本机默认后端在 LLVM 生成代码时会触发 `tirx.ret` 检查，因此这个示例显式指定了 NVRTC。

## 阅读入口

- 想看一个 GEMM 如何编译成 CUDA，从 [tilelang_gemm.py](examples/tilelang_gemm.py) 开始。它打印各阶段的 IR 变化，并将 Lower Trace 报告和生成源码写入仓库根目录的 `tmp/lower_trace/`。
- 想看 FlashAttention 前向计算，从 [v6 基线](repros/flash_attn/attn_v6_baseline.py) 开始，再对照 [BHSD 示例](repros/flash_attn/example_mha_fwd_bhsd.py)。只研究两个连续 GEMM 的 warp 划分时，可用 [attn_two_dot.py](repros/flash_attn/attn_two_dot.py)。

## 按问题复现

下列脚本中有些会故意触发编译错误或数值不一致，结果取决于编译器版本。

| 主题 | 建议入口 |
| --- | --- |
| Fragment 归约 | 先读[寄存器顺序问题](repros/fragment_reduce/fragment-reduce-issue.md)，再用 [显式布局](repros/fragment_reduce/repro_reduce_main_explicit.py) 或 [MMA 累加器](repros/fragment_reduce/repro-reduce-reg-order.py) 复现。目录内的 `ir/` 保存中间表示片段。 |
| 布局推导 #4056 | [原始复现](repros/layout_4056/bug-4056.py) 只做 lowering，可与[中间轴最小例](repros/layout_4056/bug-4056-middle-axis-min.py) 和 [Triton 对照](repros/layout_4056/bug-4056-triton.py) 比较。 |
| 共享内存复用 | [bug-1221 说明](repros/shared_memory/bug-1221.md) 给出对照矩阵，再看 [Attention 最小例](repros/shared_memory/bug-1221-attn-min.py)。另有[自定义布局对齐问题](repros/shared_memory/bug-annotation.py)，基线与故障模式需分进程运行。 |
| 软件流水线 | 对照[最小例](repros/pipeline/repro-pipeline-min.py)和[短循环](repros/pipeline/repro-pipeline-short-loop.py)，观察迭代次数与流水线阶段的关系。 |
| Triton Gather | 在 `triton` 环境运行 [gather-test.py](repros/gather/gather-test.py)，历史 IR 见 [repros/gather/ir/](repros/gather/ir/)。 |

历史编译报告可直接打开 [GEMM](examples/trace/tilelang_gemm/report.html) 和 [布局推导 #4056](repros/layout_4056/trace/report.html) 各自的 `report.html`。
