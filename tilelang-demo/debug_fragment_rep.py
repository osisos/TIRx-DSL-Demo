"""用真实 Fragment 和 TVM Analyzer 观察副本轴如何影响线程编号。"""

from tilelang.layout import Fragment
from tvm import arith, ir, tirx


def test_fragment_rep():
    layout = Fragment(
        [2],
        replicate=4,
        forward_thread_fn=lambda i, rep: 4 * i + rep,
        forward_index_fn=lambda i: 0,
    )
    (i,) = layout.forward_vars
    rep = layout.replicate_var
    local_thread = layout.thread
    # 模拟 ThreadRange.min 为 64 时，GetAllReduceThreadBound 加回起点。
    thread = local_thread + 64

    analyzer = arith.Analyzer()
    analyzer.bind(i, ir.Range.from_min_extent(0, layout.input_size[0]))
    before = analyzer.const_int_bound(thread)
    analyzer.bind(rep, ir.Range.from_min_extent(0, layout.replicate_size))
    after = analyzer.const_int_bound(thread)

    print(f"逻辑坐标 {i}，副本变量 {rep}，局部线程表达式 {local_thread}")
    print(f"只绑定 {i} 时，CTA 线程边界 [{before.min_value}, {before.max_value}]")
    print(f"再绑定 {rep} 后，CTA 线程边界 [{after.min_value}, {after.max_value}]")
    assert (after.min_value, after.max_value) == (64, 71)

    # 枚举只用于展示各副本的位置，上面的 Analyzer 已经算出了边界。
    for index in range(int(layout.input_size[0])):
        ids = []
        for replica in range(int(layout.replicate_size)):
            expr = tirx.stmt_functor.substitute(thread, {i: index, rep: replica})
            ids.append(int(analyzer.simplify(expr)))
        print(f"A[{index}] 的 rep=0,1,2,3 分别落在 CTA 线程 {ids}")


if __name__ == "__main__":
    test_fragment_rep()
