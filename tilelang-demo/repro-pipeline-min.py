"""One logical increment. Run directly on CUDA, or use --source for lowering only."""

import sys

import tilelang as tl
import tilelang.language as T


@T.prim_func
def kernel(b: T.Tensor((1,), "int32"), c: T.Tensor((1,), "int32")):
    with T.Kernel(1, threads=1):
        for i in T.Pipelined(1, stage=[1, 2], order=[0, 1]):
            b[i] += 1
            c[i] = 9


if __name__ == "__main__":
    if "--source" in sys.argv:
        from tvm.target import Target

        with Target({"kind": "cuda", "arch": "sm_89"}) as target:
            print(tl.lower(kernel, target=target).kernel_source)
    else:
        import torch

        b = torch.zeros(1, device="cuda", dtype=torch.int32)
        c = torch.empty_like(b)
        tl.compile(kernel, target="cuda")(b, c)
        assert b.item() == 1, f"expected b[0] == 1, got {b.item()}"


# 短循环为什么会重复执行自增？
#
# TileLang 的 tl.InjectSoftwarePipeline 在 src/transform/inject_pipeline.cc
# 中调用三次 EmitImpl。设循环从 0 开始，N 为迭代次数，S 为最大 stage 编号。
# 三段使用的流水线时间 t 分别为
#   Prologue  填充   [0, S)
#   Body      稳态   [S, N)
#   Epilogue  排空   [N, N + S)
#
# 当 N < S 时，稳态段没有迭代，填充段与排空段却都覆盖 [N, S)。
# stage 为 s 的语句在时间 t 对应逻辑迭代 i = t - s。边界检查只判断
# 0 <= i < N，因此同一时间步里的有效语句在两段中都会被保留。
#
# 本例 N = 1，S = 2。填充段覆盖 t = 0, 1，排空段覆盖 t = 1, 2。
#   t = 1  两段都生成 stage 1 的 b[0] += 1，因为 i = 1 - 1 = 0。
#   t = 2  只有排空段生成 stage 2 的 c[0] = 9。
# 用 --source 可看到 CUDA 中连续两条自增。单线程 GPU 实测 b[0] 从 0 变成 2，
# 预期为 1。只把 stage 改为 [0, 1] 后两段不再重叠，断言通过。
#
# 另见 repro-pipeline-short-loop.py。stage = [0, 1, 3] 时，N = 1, 2
# 分别重复自增 b[0]、b[1]，N = 3, 4 时每个元素都只自增一次。
#
# 修复思路（待验证）是把排空段起点改为 max(N, S)，保持终点 N + S，
# 并在 N <= S 时跳过稳态段。还需检查动态 N 和异步拷贝的等待计数。
#
# 验证环境为 RTX 4070 Ti SUPER (sm_89)、Python 3.10、TileLang eb20310e
# 的 Python 前端和本机已有的编译库。a9748cff 源码仍采用上述区间划分，
# 该版本要求 Python >= 3.11，尚未重新构建并实测。
