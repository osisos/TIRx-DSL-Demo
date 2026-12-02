# TileLang 归约能否只用 warp 0 和 warp 2？

2026-12-02，在 TileLang 分支 `cleanup/reduce-layout-comments`（HEAD `2d01639`）的本地开发环境验证，目标为 CUDA SM80。

**结论**　把同一行的 64 个元素分别交给线程 0–31 和 64–95，再用一次 `T.reduce_sum` 求和，在本次测试中编译失败。失败发生在 `LayoutInference`，报错为 `Could not normalize iterators`，还没走到 AllReduce 的 barrier 参数生成。这个例子不能作为运行时死锁的证据。

| 64 个元素的线程映射（j 从 0 到 63） | 实际参与的线程 | 本地 lowering 结果 |
| --- | --- | --- |
| `j // 32 * 32 + j % 32` | 0–63 | 成功，生成 `tl::NamedBarrier<64>` |
| `j // 32 * 64 + j % 32` | 0–31 和 64–95 | 布局推断拒绝该映射 |

两次使用同一份 kernel，只改第二个 warp 的起点。只检查编译和生成的 CUDA 源码，没有启动 GPU kernel。

## 以后修改 reduce.h 时要记住什么

- `TryResolveAllReduceThreadRange` 从线程映射的上下界计算 `end - base + 1`。对上面的稀疏集合，外包区间为 [0, 96)，实际只有 64 个线程。区间长度和起点都按 32 对齐，单靠这两项无法证明参与集合连续。见 TileLang 的 `src/backend/common/op/reduce.h`。
- 仓库已有测试 `testing/python/language/test_tilelang_language_reduce.py::test_reduce_partial_thread_barrier_rejects_discontiguous_warps`，明确期待另一种不连续布局编译失败。该测试是两行各自归约，每行占连续 64 个线程，与这里两个 warp 合算一行有区别。
- 如果目标是缩小 #4056 的改动，先确认 fallback 从目标布局反推源布局时，有没有其他稀疏映射能通过推断、到达 lowering。现有测试和本次复现都不足以证明所有路径都会提前拒绝。还原头文件时须同步处理 `src/op/reduce.cc` 对 `TryResolveAllReduceThreadRange` 的调用。
- 如果目标是新增支持，验收时应同时检查标量及批量归约的执行谓词、barrier 到达数、共享内存索引与归约伙伴选择，并用数值用例验证两个 warp 确实合成同一个和。单改 barrier 计数不足以证明归约正确。

## 复现

将下面的代码保存为 `probe.py`，在本机 `tilelang` 环境分别运行 `python probe.py 32` 和 `python probe.py 64`。

```python
from tilelang import language as T
import tilelang
import sys
s = int(sys.argv[1])
@T.prim_func
def main(x:T.Tensor((1,64),"float32"), out:T.Tensor((1,),"float32")):
    with T.Kernel(1,threads=128):
        a=T.alloc_fragment((1,64),"float32")
        b=T.alloc_fragment((1,),"float32")
        T.annotate_layout({a:T.Fragment((1,64),forward_fn=lambda i,j: ((j//32)*s+j%32,0)), b:T.Fragment((1,),forward_fn=lambda i,r: ((r//32)*s+r%32,0),replicate=64)})
        for i,j in T.Parallel(1,64):
            a[i,j]=x[i,j]
        T.reduce_sum(a,b,dim=1)
        for i in T.Parallel(1):
            out[i]=b[i]
import tvm
with tvm.target.Target({"kind":"cuda","arch":"sm_80"}):
    print(tilelang.lower(main,target={"kind":"cuda","arch":"sm_80"}).kernel_source)
```
