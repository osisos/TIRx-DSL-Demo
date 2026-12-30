from tvm.script import ir as I
from tvm.script import tirx as T


@I.ir_module
class Module:
    @T.prim_func
    def bug_kernel(out_handle: T.handle):
        T.func_attr(
            {
                "target": T.target(
                    {
                        "arch": "sm_89",
                        "host": {"keys": ["cpu"], "kind": "c", "tag": ""},
                        "keys": ["cuda", "gpu"],
                        "kind": "cuda",
                        "max_num_threads": 1024,
                        "tag": "",
                        "thread_warp_size": 32,
                    }
                ),
                "tl.has_tma": T.bool(False),
            }
        )
        out = T.match_buffer(out_handle, (2, 64), strides=(64, 1))
        with T.sblock("root"):
            T.reads()
            T.writes()
            wide = T.Buffer((8,), scope="local")
            stat = T.Buffer((4,), scope="local")
            T.sblock_attr(
                {
                    "layout_map": {
                        wide: metadata["tl.Fragment"][0],
                        stat: metadata["tl.Fragment"][1],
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
                            wide: metadata["tl.Fragment"][0],
                            stat: metadata["tl.Fragment"][1],
                        },
                        "tl.launch_threads": [32, 1, 1],
                    }
                )
                wide = T.sblock_alloc_buffer((8,), data=wide.data, scope="local")
                stat = T.sblock_alloc_buffer((4,), data=stat.data, scope="local")
                for i in T.unroll(2):
                    for vec in T.vectorized(4):
                        wide[i * 4 + vec] = T.Cast(
                            "float32", i * 64 + vec % 2 * 32 + vec // 2 + tx
                        )
                for i in T.unroll(4):
                    stat[i] = T.float32(0.0)
                    for rv in T.unroll(2):
                        stat[i] = stat[i] + wide[i // 2 * 4 + rv * 2 + i % 2]
                for i in T.unroll(4):
                    out[i % 2, i // 2 * 32 + tx] = stat[i]


# Metadata omitted. Use show_meta=True in script() method to show it.
