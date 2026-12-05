import tilelang
import tilelang.language as T
import torch
import triton
import triton.language as tl


def make_kernel():
    @T.prim_func
    def main(out: T.Tensor((2, 64), "float32")):
        with T.Kernel(1, threads=128):
            wide = T.alloc_fragment((2, 2, 64), "float32")
            stat = T.alloc_fragment((2, 64), "float32")

            T.annotate_layout(
                {
                    stat: T.Fragment(
                        (2, 64),
                        forward_thread_fn=lambda i, j: j % 32,
                        forward_index_fn=lambda i, j: (j // 32) * 2 + i,
                    )
                }
            )

            for i, r, j in T.Parallel(2, 2, 64):
                wide[i, r, j] = i * 64 + j + r

            T.reduce_sum(wide, stat, dim=1)
            T.copy(stat, out)

    return main


if __name__ == "__main__":
    kernel = tilelang.compile(make_kernel(), out_idx=[0], target="cuda")
    actual = kernel()

    wide = torch.empty((2, 2, 64), device=actual.device, dtype=torch.float32)
    for i in range(2):
        for r in range(2):
            for j in range(64):
                wide[i, r, j] = i * 64 + j + r

    expected = wide.sum(dim=1)

    print(f"out[0, 32]: kernel={actual[0, 32].item()}, torch={expected[0, 32].item()}")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
