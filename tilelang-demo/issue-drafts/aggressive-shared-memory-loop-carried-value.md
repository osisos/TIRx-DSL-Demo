# [BUG] Aggressive shared memory reuse overwrites loop-carried values on CUDA

### Required prerequisites

- [x] I have read the [TileLang documentation on shared memory reuse](https://tilelang.com/autoapi/tilelang/transform/pass_config/index.html#tilelang.transform.pass_config.PassConfigKey.TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE).
- [x] I have searched the [Issue Tracker](https://github.com/tile-ai/tilelang/issues) for an existing report of this bug.

### What version of TileLang are you using?

`0.1.16+gitd6542fe6`

### System information

- TileLang built from source at [d6542fe6](https://github.com/tile-ai/tilelang/commit/d6542fe6e5426d0f689565e8d5f1383368b5965f)
- Fedora 43, Python 3.12.16, PyTorch 2.11.0+cu128
- NVIDIA GeForce RTX 4070 Ti SUPER (SM89), CUDA Toolkit 12.9.86, driver 580.178.04

### Problem description

With `tl.enable_aggressive_shared_memory_merge=True`, a single CUDA thread reads **107 instead of 7** from `Q[0]` in the second iteration. The generated kernel places `Q` and `O` at the same shared memory offset, so writing `O[0]` in the first iteration overwrites a value that the next iteration still needs.

Both variants below return `[[7, 107], [107, 109]]`. The second iteration either skips the write to Q (A) or writes only `Q[1]` (B).

### Reproducible example code

**A. Conditional write**

```python
import torch
import tilelang as tl
import tilelang.language as T

tl.disable_cache()

@T.prim_func
def kernel(X: T.Tensor((2,), "int32"), Y: T.Tensor((2, 2), "int32")):
    with T.Kernel(1, threads=1):
        Q = T.alloc_shared((4,), "int32")
        O = T.alloc_shared((4,), "int32")
        for t in T.serial(2):
            if t == 0:
                Q[0] = X[0]
            Y[t, 0] = Q[0]
            O[0] = X[t] + 100
            Y[t, 1] = O[0]

cfg = {"tl.enable_aggressive_shared_memory_merge": True}
fn = tl.compile(kernel, out_idx=[1], target="cuda", target_host="c", pass_configs=cfg)
x = torch.tensor([7, 9], device="cuda", dtype=torch.int32)
y = fn(x).tolist()
assert y == [[7, 107], [7, 109]], y
```

**B. Partial write**

Replace only the guarded store in A. The same assertion applies.

```diff
         for t in T.serial(2):
-            if t == 0:
-                Q[0] = X[0]
+            Q[t] = X[t]
             Y[t, 0] = Q[0]
             O[0] = X[t] + 100
             Y[t, 1] = O[0]
```

### Traceback

The kernel completes. The output assertion fails in case A as shown below. Case B fails at the same assertion on line 22.

```pytb
Traceback (most recent call last):
  File "repro.py", line 23, in <module>
    assert y == [[7, 107], [7, 109]], y
           ^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: [[7, 107], [107, 109]]
```

### Expected behavior

Both kernels should return `[[7, 107], [7, 109]]`. The write to `Q[0]` at `t = 0` supplies both reads, so its value must survive the write to `O[0]`.

### Additional context

With aggressive reuse enabled, both kernels generate the same CUDA pointer assignments for `O` and `Q`.

```cpp
void* O = ((void*)((char*)buf_dyn_shmem + 0));
void* Q = ((void*)((char*)buf_dyn_shmem + 0));
```

On the unmodified build, each case failed **20/20** launches with aggressive reuse (16 B of dynamic shared memory) and passed **20/20** with either the default settings or `tl.disable_shared_memory_reuse=True` (32 B).

#### Why the last touch is too early

The IR entering `MergeSharedMemoryAllocations` has distinct buffers. The pass preserves the guard in A and the index in B, but assigns both buffers byte offset 0.

```text
t = 0   Q[0] = 7  →  read Q[0]  →  O[0] = 107  →  read O[0]
           │
           └─────────── value needed across the loop back edge ────┐
t = 1   skip the store (A) or write Q[1] = 9 (B)  →  read Q[0]  ←──┘
```

<details>
<summary>Compiler trace and controls — how the planner chooses the same offset</summary>

I verified that instrumentation preserved the generated CUDA and GPU results. The intervals below are half-open indices in each kernel's linear access sequence.

| Q initialization | Q interval | O interval | Q / O offsets (B) | Second read, expected → actual |
| --- | --- | --- | --- | --- |
| A. Conditional store | `[3, 6)` | `[6, 8)` | 0 / 0 | 7 → **107** |
| Control A. Move `Q[0] = X[0]` before the loop | `[1, 6)` | `[4, 6)` | 0 / 16 | 7 → 7 |
| B. Store to `Q[t]` | `[2, 4)` | `[4, 6)` | 0 / 0 | 7 → **107** |
| Control B. Store `Q[0] = X[t]` every iteration | `[2, 4)` | `[4, 6)` | 0 / 0 | 9 → 9 |

#### 1. From `scope_` to `linear_seq_`

In B, [the visitor](https://github.com/tile-ai/tilelang/blob/d6542fe6e5426d0f689565e8d5f1383368b5965f/src/transform/merge_shared_memory_allocations.cc#L152-L228) records `alloc_info_[Q].level = 1` at allocation. During the load in `Y[t, 0] = Q[0]`, the stack has three frames.

```text
scope_[0]  AttrStmt
scope_[1]  For
scope_[2]  BufferStore(Y)   touched = [Q]
```

The nested load adds Q to the temporary frame for the store to global Y. When the frame is popped, the visitor appends a [`StmtEntry`](https://github.com/tile-ai/tilelang/blob/d6542fe6e5426d0f689565e8d5f1383368b5965f/src/transform/merge_shared_memory_allocations.cc#L119-L130) to `linear_seq_`. The entry retains the original statement, but `touched` records only Q’s data variable, with no read/write tag or index.

Default mode uses the recorded allocation level to select slot 1, the `For` frame. All four touches accumulate there as `[Q, Q, O, O]`, so both intervals span the loop.

#### 2. From touches to `event_map_`

[`LivenessAnalysis`](https://github.com/tile-ai/tilelang/blob/d6542fe6e5426d0f689565e8d5f1383368b5965f/src/transform/merge_shared_memory_allocations.cc#L1054-L1093) scans backward for each buffer's last touch (KILL), then forward for its first (GEN). The events are keyed by statement. The trace below is identical for B (`index = t`) and control B (`index = 0`). Statement labels are abbreviated.

```text
index  statement              scope_pair_offset  touched  event
  1    For begin                      +5            []
  2    Q[index] = X[t]                 0            [Q]    GEN Q
  3    Y[t, 0] = Q[0]                  0            [Q]    KILL Q
  4    O[0] = X[t] + 100               0            [O]    GEN O
  5    Y[t, 1] = O[0]                  0            [O]    KILL O
  6    For end                        -5            []
```

`scope_pair_offset` pairs entries 1 and 6. The pass marks the **read** at entry 3 as `KILL Q`. Here `KILL` means the last static touch. [`PlanMemory`](https://github.com/tile-ai/tilelang/blob/d6542fe6e5426d0f689565e8d5f1383368b5965f/src/transform/merge_shared_memory_allocations.cc#L1336-L1350) sets Q's exclusive end to 4, so [`LinearScanPack`](https://github.com/tile-ai/tilelang/blob/d6542fe6e5426d0f689565e8d5f1383368b5965f/src/transform/merge_shared_memory_allocations.cc#L1004-L1022) releases Q exactly when O starts.

#### 3. Why the scope check misses A

The [KILL adjustment](https://github.com/tile-ai/tilelang/blob/d6542fe6e5426d0f689565e8d5f1383368b5965f/src/transform/merge_shared_memory_allocations.cc#L1155-L1246) from [#508](https://github.com/tile-ai/tilelang/pull/508) uses `stmt_attrs_` and extends a lifetime when `kill_level > gen_level`. Control A triggers it (`1 > 0`), moving Q's KILL from index 3 to 5.

In A, [the guard pushes a frame](https://github.com/tile-ai/tilelang/blob/d6542fe6e5426d0f689565e8d5f1383368b5965f/src/transform/merge_shared_memory_allocations.cc#L255-L317) but leaves `scope_level_` unchanged. Its boundaries at 2 and 4 have no events and drop out of `gen_kill_seq`. The guarded store at 3 and the read at 5 both have level 1. Counting the guard in a diagnostic build changed the test from `1 > 1` to `1 > 2`. Both are false. The generated CUDA was identical and the GPU still returned 107.

</details>
