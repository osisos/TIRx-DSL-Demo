"""检查 TileLang 对两个连续 GEMM 的 warp 切分，保留 FP16 中间结果。

在 tilelang 环境运行 python tilelang-demo/repros/flash_attn/attn_two_dot.py
生成的 CUDA、Fragment 布局和默认策略的诊断写入 tmp/tilelang_two_dot/。
"""

import argparse
from pathlib import Path
from statistics import median

import tilelang
import tilelang.language as T
import torch
from tilelang.instrumentation import PassInstrumentationTool, compile_pass_instrumentation
from tvm import arith, error, ir, tirx

BM, BN, D, THREADS = 64, 32, 128, 128
OUTPUT = Path(__file__).resolve().parents[3] / "tmp" / "tilelang_two_dot"


def two_dot(seq=8192, stages=2, *, policy=None, shared_p=None):
    """每轮计算 S = Q @ K.T, P = half(S), Acc += P @ V。无 mask 和 softmax。"""
    if seq <= 0 or seq % BM or seq % BN:
        raise ValueError("seq must be a positive multiple of 64")
    # 基线省略 policy，让两个 T.gemm 各自使用 TileLang 的默认策略。
    options = {} if policy is None else {"policy": policy}
    if shared_p is None:
        shared_p = policy != T.GemmWarpPolicy.FullRow

    @T.prim_func
    def main(
        Q: T.Tensor((seq, D), T.float16),
        K: T.Tensor((seq, D), T.float16),
        V: T.Tensor((seq, D), T.float16),
        O: T.Tensor((seq, D), T.float16),
    ):
        with T.Kernel(seq // BM, threads=THREADS) as bx:
            Q_s = T.alloc_shared((BM, D), T.float16)
            K_s = T.alloc_shared((BN, D), T.float16)
            V_s = T.alloc_shared((BN, D), T.float16)
            O_s = T.alloc_shared((BM, D), T.float16)
            if shared_p:
                P_s = T.alloc_shared((BM, BN), T.float16)
            S = T.alloc_fragment((BM, BN), T.float32)
            P = T.alloc_fragment((BM, BN), T.float16)
            Acc = T.alloc_fragment((BM, D), T.float32)

            row = (seq // BM - 1 - bx) * BM
            T.copy(Q[row : row + BM, :], Q_s)
            T.clear(Acc)
            for t in T.Pipelined(seq // BN, num_stages=stages):
                T.copy(K[t * BN : (t + 1) * BN, :], K_s)
                T.gemm(Q_s, K_s, S, transpose_B=True, clear_accum=True, **options)
                if shared_p:
                    T.copy(S, P_s)
                    T.copy(P_s, P)
                else:
                    T.copy(S, P)
                T.copy(V[t * BN : (t + 1) * BN, :], V_s)
                T.gemm(P, V_s, Acc, **options)

            T.copy(Acc, O_s)
            T.copy(O_s, O[row : row + BM, :])

    return main


class CaptureLayouts(PassInstrumentationTool):
    """从实际编译的 LayoutInference 结果中读取三个 Fragment。"""

    def __init__(self):
        self.fragments = {}

    def create_pass_instrument(self):
        def collect(node):
            if isinstance(node, tirx.SBlock) and "layout_map" in node.annotations:
                for buf, layout in node.annotations["layout_map"].items():
                    if isinstance(layout, T.Fragment):
                        self.fragments[buf.name] = layout

        @ir.instrument.pass_instrument
        class Observer:
            def run_after_pass(_, mod, info):
                if info.name == "tl.LayoutInference":
                    for func in mod.functions.values():
                        tirx.stmt_functor.post_order_visit(func.body, collect)

        return Observer()


def warp_ranges(fragment):
    """枚举逻辑坐标和所有副本，按 thread_id // 32 还原各 warp 持有的矩形。"""
    m, n = map(int, fragment.input_size)
    x, y = fragment.forward_vars
    rep = fragment.replicate_var
    analyzer = arith.Analyzer()
    tiles = [set() for _ in range(THREADS // 32)]
    for r in range(int(fragment.replicate_size)):
        for i in range(m):
            for j in range(n):
                tid = tirx.stmt_functor.substitute(fragment.thread, {x: i, y: j, rep: r})
                tiles[int(analyzer.simplify(tid)) // 32].add((i, j))

    result = []
    for tile in tiles:
        rows, cols = zip(*tile)
        lo, hi = min(rows), max(rows) + 1
        left, right = min(cols), max(cols) + 1
        if (hi - lo) * (right - left) != len(tile):
            raise ValueError("Warp owns a non-rectangular tile")
        result.append((lo, hi, left, right))
    return result


def partition(tiles):
    return [len({tile[0] for tile in tiles}), len({tile[2] for tile in tiles})]


def compile_case(name, func, folder):
    capture = CaptureLayouts()
    with compile_pass_instrumentation(tools=[capture]):
        kernel = tilelang.compile(func, target="cuda", target_host="c", execution_backend="cython")
    (folder / f"{name}.cu").write_text(kernel.get_kernel_source())
    fragments = capture.fragments
    ranges = [warp_ranges(fragments[key]) for key in ("S", "P", "Acc")]
    lines = [
        f"{name}  QK {partition(ranges[0])}  PV {partition(ranges[2])}"
        f"  P replicas = {fragments['P'].replicate_size}",
        "         S (QK)           P (PV input)     Acc (PV output)",
    ]
    for warp, tiles in enumerate(zip(*ranges)):
        cells = [f"[{r0}:{r1}, {c0}:{c1}]" for r0, r1, c0, c1 in tiles]
        lines.append(f"warp {warp}   {cells[0]:16} {cells[1]:16} {cells[2]}")
    print("\n".join(lines))
    lines.extend(f"{key} = {fragments[key]}" for key in ("S", "P", "Acc"))
    (folder / f"{name}.layout.txt").write_text("\n".join(lines) + "\n")
    return kernel


def verify(kernels, seq):
    gen = torch.Generator(device="cuda").manual_seed(613)
    q, k, v, out = [torch.empty((seq, D), device="cuda", dtype=torch.float16) for _ in range(4)]
    ref = torch.empty_like(out)
    for exact in (True, False):
        for tensor in (q, k, v):
            if exact:
                tensor.random_(-3, 4, generator=gen).div_(16)
            else:
                tensor.normal_(generator=gen).mul_(0.125)
        # 与 kernel 一样，两个 FP32 累加的 GEMM 中间只做一次 FP16 舍入。
        for start in range(0, seq, 512):
            rows = slice(start, start + 512)
            p = (q[rows].float() @ k.float().T).half()
            ref[rows] = (p.float() @ v.float()).half()
        first = None
        for name, kernel in kernels.items():
            out.fill_(torch.nan)
            kernel(q, k, v, out)
            atol, rtol = (0, 0) if exact else (0.008, 0.001)
            torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)
            if first is None:
                first = out.clone()
            torch.testing.assert_close(out, first, atol=0, rtol=0)
            print(f"{name} exact_input={exact} max_abs_error={(out - ref).abs().max().item()}")
    return q, k, v, out


def benchmark(kernels, args):
    # 预热后交替测量，各版本复用同一批输入和输出。
    samples = {name: [] for name in kernels}
    pairs = list(kernels.items())
    for turn in range(40):
        for name, kernel in pairs:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(12):
                kernel(*args)
            end.record()
            end.synchronize()
            if turn >= 8:
                samples[name].append(start.elapsed_time(end) * 1000 / 12)
        pairs.append(pairs.pop(0))
    return {name: median(times) for name, times in samples.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=int, default=8192)
    parser.add_argument("--stages", type=int, default=2, choices=(2, 3))
    args = parser.parse_args()
    folder = OUTPUT / f"n{args.seq}_s{args.stages}"
    folder.mkdir(parents=True, exist_ok=True)
    print(tilelang.__version__, torch.cuda.get_device_name(), folder)
    tilelang.disable_cache()  # 缓存命中时不会重新运行 LayoutInference。
    torch.backends.cuda.matmul.allow_tf32 = False
    kernels = {}
    for name, policy, shared in [
        ("default_direct", None, False),
        ("default", None, True),
        ("FullRow", T.GemmWarpPolicy.FullRow, False),
        ("FullRow_shared", T.GemmWarpPolicy.FullRow, True),
        ("FullCol", T.GemmWarpPolicy.FullCol, True),
    ]:
        func = two_dot(args.seq, args.stages, policy=policy, shared_p=shared)
        try:
            kernels[name] = compile_case(name, func, folder)
        except error.InternalError as exc:
            if name != "default_direct" or "Layout infer conflict between S and P" not in str(exc):
                raise
            (folder / "default_direct.error.txt").write_text(str(exc))
            print(name, str(exc).splitlines()[0])

    tensors = verify(kernels, args.seq)
    print("All runnable layouts agree elementwise.")
    timings = benchmark(kernels, tensors)
    report = [f"{name} median {us:.2f} us" for name, us in timings.items()]
    print("\n".join(report))
    (folder / "timings.txt").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
