from tvm.script import ir as I
from tvm.script import tirx as T


@I.ir_module
class Module:
    @T.prim_func
    def repro(out_handle: T.handle):
        T.func_attr(
            {
                "target": T.target(
                    {
                        "arch": "sm_89",
                        "host": {
                            "keys": ["cpu"],
                            "kind": "llvm",
                            "mtriple": "x86_64-redhat-linux-gnu",
                            "tag": "",
                        },
                        "keys": ["cuda", "gpu"],
                        "kind": "cuda",
                        "max_num_threads": 1024,
                        "tag": "",
                        "thread_warp_size": 32,
                    }
                )
            }
        )
        out = T.match_buffer(out_handle, (16, 16), strides=(16, 1))
        with T.sblock("root"):
            T.reads()
            T.writes()
            a = T.Buffer((16, 16), "float16", scope="shared.dyn")
            acc = T.Buffer((16, 16), scope="local.fragment")
            stat = T.Buffer((16, 16), scope="local.fragment")
            wide = T.Buffer((16, 2, 16), scope="local.fragment")
            T.sblock_attr(
                {
                    "layout_map": {
                        a: metadata["tl.Layout"][0],
                        acc: metadata["tl.Fragment"][0],
                        stat: metadata["tl.Fragment"][1],
                        wide: metadata["tl.Fragment"][2],
                    }
                }
            )
            bx = T.launch_thread("blockIdx.x", 1)
            tx = T.launch_thread("threadIdx.x", 32)
            ty = T.launch_thread("threadIdx.y", 1)
            tz = T.launch_thread("threadIdx.z", 1)
            with T.sblock("tilelang_root"):
                T.reads()
                T.writes()
                T.sblock_attr(
                    {
                        "layout_map": {
                            a: metadata["tl.Layout"][0],
                            acc: metadata["tl.Fragment"][0],
                            stat: metadata["tl.Fragment"][1],
                            wide: metadata["tl.Fragment"][2],
                        },
                        "tl.launch_threads": [32, 1, 1],
                    }
                )
                a = T.sblock_alloc_buffer(
                    (16, 16), "float16", data=a.data, scope="shared.dyn"
                )
                acc = T.sblock_alloc_buffer(
                    (16, 16), data=acc.data, scope="local.fragment"
                )
                wide = T.sblock_alloc_buffer(
                    (16, 2, 16), data=wide.data, scope="local.fragment"
                )
                stat = T.sblock_alloc_buffer(
                    (16, 16), data=stat.data, scope="local.fragment"
                )
                T.fill(T.region(a[0, 0], 2, 16, 16), 0)
                T.gemm(
                    T.region(a[0, 0], 1, 16, 16),
                    T.region(a[0, 0], 1, 16, 16),
                    T.region(acc[0, 0], 2, 16, 16),
                    T.bool(False),
                    T.bool(False),
                    16,
                    16,
                    16,
                    0,
                    T.bool(True),
                    0,
                    0,
                    0,
                )
                for i in T.parallel(
                    16, annotations={"parallel_loop_layout": metadata["tl.Fragment"][2]}
                ):
                    for r in T.parallel(2):
                        for j in T.parallel(16):
                            wide[i, r, j] = T.Cast("float32", i * 16 + j + r)
                T.reduce(
                    T.region(wide[0, 0, 0], 1, 16, 2, 16),
                    T.region(stat[0, 0], 2, 16, 16),
                    "sum",
                    1,
                    T.bool(True),
                )
                for i in T.parallel(
                    16, annotations={"parallel_loop_layout": metadata["tl.Fragment"][0]}
                ):
                    for j in T.parallel(16):
                        out[i, j] = stat[i, j] + acc[i, j]


# Metadata omitted. Use show_meta=True in script() method to show it.
