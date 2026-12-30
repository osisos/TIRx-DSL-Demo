# [CUDA] Default planner misses shared memory reuse inside an outer T.serial loop

### What version of TileLang are you using?

`0.1.16+gitd6542fe6` (built from source)

### System information

RTX 4070 Ti SUPER (SM89), CUDA 12.9.86, driver 580.178.04, Fedora 43, Python 3.12.16, PyTorch 2.11.0+cu128.

### Problem description

Processing four tiles with two CTAs and two iterations uses **1,024 B** of dynamic shared memory per CTA. Processing the same tiles with four CTAs and no outer loop uses **512 B**. Both produce identical results. In a causal FlashAttention kernel at head dimension 256, the same loss of reuse increased the allocation from 96 to 128 KiB and prevented launch on this GPU.

I expected the two 512 B buffers to share storage. Each iteration finishes reading `Q_shared` before writing `O_shared` and fully reloads Q on the next iteration.

### Reproducible example code

The output check passes. The last assertion fails with `AssertionError: 1024`.

```python
import torch
import tilelang as tl
import tilelang.language as T

tl.disable_cache()

@T.prim_func
def kernel(Q: T.Tensor((64, 16), "float16"),
           O: T.Tensor((64, 16), "float16")):
    with T.Kernel(2, threads=32) as cta:
        for turn in T.serial(2):
            bx = 2 * turn + cta
            Q_shared = T.alloc_shared((16, 16), "float16")
            O_shared = T.alloc_shared((16, 16), "float16")
            acc = T.alloc_fragment((16, 16), "float32")

            T.copy(Q[bx * 16 : (bx + 1) * 16, :], Q_shared)
            for i, j in T.Parallel(16, 16):
                acc[i, j] = 2 * T.cast(Q_shared[i, j], "float32") + 1
            T.copy(acc, O_shared)
            T.copy(O_shared, O[bx * 16 : (bx + 1) * 16, :])

fn = tl.compile(kernel, out_idx=[1], target="cuda", target_host="c")
q = torch.arange(1024, device="cuda", dtype=torch.float16).view(64, 16) / 64
torch.testing.assert_close(fn(q), (2 * q.float() + 1).half(), rtol=0, atol=0)

dev = next(iter(fn.artifact.device_mod.functions.values()))
size = int(dev.attrs["dyn_shared_memory_buf"])
print(size)
assert size <= 512, size
```

Replace the following lines and dedent the loop body one level. Both checks now pass.

```diff
-    with T.Kernel(2, threads=32) as cta:
-        for turn in T.serial(2):
-            bx = 2 * turn + cta
+    with T.Kernel(4, threads=32) as bx:
```

### Additional context

#### Where the default CUDA pipeline loses reuse

I traced the [CUDA passes](https://github.com/tile-ai/tilelang/blob/d6542fe6e5426d0f689565e8d5f1383368b5965f/tilelang/cuda/pipeline.py#L194-L265) with `tl.enable_aggressive_shared_memory_merge=False`. The device IR still shows the last Q read before the first O write. **The access trace used for liveness analysis loses that ordering.**

1. **Allocation planning moves Q and O into the loop.** Both start on `tilelang_root`. `tl.PlanAndUpdateBufferAllocationLocation` places them in a block inside `for turn`. After `tl.LowerOpaqueBlock` and `tl.FlattenBuffer`, each is a 256-element FP16 `T.alloc_buffer` inside the loop.
2. **`tir.StorageRewrite` moves both allocations back out.** Shared storage [follows the thread scope](https://github.com/tile-ai/tilelang/blob/d6542fe6e5426d0f689565e8d5f1383368b5965f/src/transform/storage_rewrite.cc#L901-L914). The allocations now sit between `blockIdx.x` and `threadIdx.x`. Only the `T.decl_buffer` views and accesses remain inside `turn`. This pass [defers reuse](https://github.com/tile-ai/tilelang/blob/d6542fe6e5426d0f689565e8d5f1383368b5965f/src/transform/storage_rewrite.cc#L1931-L1939) to the shared memory planner. `tl.SplitHostDevice` preserves that placement.
3. **`tl.MergeSharedMemoryAllocations` groups both buffers’ accesses under the same loop.** The [access visitor](https://github.com/tile-ai/tilelang/blob/d6542fe6e5426d0f689565e8d5f1383368b5965f/src/transform/merge_shared_memory_allocations.cc#L152-L251) records the scope stack depth at each allocation. Only the outermost thread extent opens a thread scope, so both allocations record depth 1. In default mode, the visitor attributes the loads and stores here to `scope_[1]`. That slot represents the entire outer `For` with the loop and individual `BufferStore` statements without it.

The merge pass logs show both lifetimes starting and ending on the same node.

```text
Statement: tirx.For (scope_level: 1)
  GEN: Q_shared O_shared
  KILL: Q_shared O_shared
```

The [allocator](https://github.com/tile-ai/tilelang/blob/d6542fe6e5426d0f689565e8d5f1383368b5965f/src/transform/merge_shared_memory_allocations.cc#L1004-L1022) can reuse a range only after its lifetime ends. With identical intervals it assigns two offsets within one allocation.

| Default mode | Q interval | O interval | Q / O offsets (B) | Total (B) |
| --- | --- | --- | ---: | ---: |
| No outer loop | `[1, 3)` | `[7, 9)` | 0 / 0 | 512 |
| Two turns | `[1, 7)` | `[1, 7)` | 512 / 0 | **1,024** |
| Two turns, skip only `StorageRewrite` | `[2, 4)` | `[8, 10)` | 0 / 0 | 512 |
| Two turns, skip both allocation planning and `StorageRewrite` | `[1, 7)` | `[1, 7)` | 512 / 0 | **1,024** |

The last two rows are lowering-only diagnostics. Skipping `StorageRewrite` restores reuse only when allocation planning has already moved the buffers into the loop. A fix still needs to protect values that survive across iterations.

To inspect the intervals, call `tl.set_log_level("DEBUG")` and pass `pass_configs={"tl.debug_merge_shared_memory_allocations": True}` to `tl.compile`.
