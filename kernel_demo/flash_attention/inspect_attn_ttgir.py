"""Offline SM89 layout experiment for attn_triton.py using Triton 3.2.0.

Run with the tilelang environment's Python. No CUDA device is needed.
Writes TTIR, intermediate/final TTGIR, PTX and cubins under tmp/attn_ttgir/.
"""
import re
import shutil
import subprocess
from pathlib import Path

import triton


ROOT = Path(__file__).resolve().parents[2]
TARGET_DIR = ROOT / "tmp" / "attn_ttgir"


def compile_reference(kernel, block_m, block_n, warps, stages, dim, length):
    from triton.backends.compiler import AttrsDescriptor, GPUTarget
    from triton.compiler import ASTSource

    # Contiguous FP16 tensors. The four row strides remain runtime parameters.
    names = kernel.arg_names
    signature = dict(zip(names, ["*fp16"] * 4 + ["i32"] * 8 + ["fp32"]))
    constants = dict(zip(names[13:], (length, length, dim, block_m, block_n, True), strict=True))
    unit_strides = (5, 7, 9, 11)
    constants.update({names[i]: 1 for i in unit_strides})
    attrs = AttrsDescriptor.from_hints({i: 1 if i in unit_strides else 16 for i in range(12)})
    return triton.compile(
        ASTSource(kernel, signature, constants, attrs),
        target=GPUTarget("cuda", 89, 32),
        options={"num_warps": warps, "num_stages": stages},
    )


def run_passes(path, warps, stages):
    """Split the 3.2.0 CUDA backend's default SM89 pipeline at two pass boundaries."""
    from triton._C.libtriton import ir, nvidia, passes

    ctx = ir.context()
    ir.load_dialects(ctx)
    nvidia.load_dialects(ctx)
    mod = ir.parse_mlir_module(str(path), ctx)
    mod.context = ctx
    gpu = passes.ttgpuir
    pm = ir.pass_manager(ctx)
    if path.suffix == ".ttir":
        passes.ttir.add_convert_to_ttgpuir(pm, "cuda:89", warps, 32, 1)
        gpu.add_coalesce(pm)
        gpu.add_f32_dot_tc(pm)
        cluster_info = nvidia.ClusterInfo()
        nvidia.passes.ttnvgpuir.add_plan_cta(pm, cluster_info)
        gpu.add_remove_layout_conversions(pm)
        gpu.add_optimize_thread_locality(pm)
        gpu.add_accelerate_matmul(pm)
        pm.run(mod)
        return str(mod)

    gpu.add_remove_layout_conversions(pm)
    gpu.add_optimize_dot_operands(pm, True)
    passes.common.add_cse(pm)
    gpu.add_optimize_accumulator_init(pm)
    gpu.add_combine_tensor_select_and_if(pm)
    # Default warp specialization parameters for this backend version.
    gpu.add_ws_task_partition(pm, 0)
    gpu.add_taskid_propagate(pm, 0)
    gpu.add_ws_data_partition(pm, 0)
    gpu.add_ws_code_partition(pm, 0, 0, 0, 0)
    gpu.add_pipeline(pm, stages)
    gpu.add_ws_lowering(pm, 0)
    gpu.add_prefetch(pm)
    gpu.add_optimize_dot_operands(pm, True)
    gpu.add_remove_layout_conversions(pm)
    pm.run(mod)
    before = str(mod)
    pm = ir.pass_manager(ctx)
    gpu.add_reduce_data_duplication(pm)
    gpu.add_reorder_instructions(pm)
    passes.common.add_cse(pm)
    passes.common.add_symbol_dce(pm)
    passes.common.add_canonicalizer(pm)
    pm.run(mod)
    return before, str(mod)


def count_hmma(sass):
    """Attribute static HMMA sites to the two tl.dot lines via nvdisasm -g."""
    counts = {}
    line = "unknown"
    for instruction in sass.splitlines():
        if location := re.search(r'//## File "(.+?)", line (\d+)', instruction):
            line = f"{Path(location[1]).name}:{location[2]}"
        if "HMMA." in instruction:
            counts[line] = counts.get(line, 0) + 1
    return counts


def inspect(kernel, block_m, block_n, warps, stages, dim):
    from triton.backends.compiler import GPUTarget

    case = f"{block_m}x{block_n}w{warps}s{stages}_d{dim}"
    folder = TARGET_DIR / case
    folder.mkdir(exist_ok=True, parents=True)
    ref = compile_reference(kernel, block_m, block_n, warps, stages, dim, 8192)
    source = folder / "input.ttir"
    source.write_text(ref.asm["ttir"])
    original = run_passes(source, warps, stages)
    rows, changes = re.subn(
        rf"(#mma = #triton_gpu.nvidia_mma<.*?warpsPerCTA = )\[1, {warps}\]",
        rf"\g<1>[{warps}, 1]", original,
    )
    if changes != 1:
        raise ValueError(f"{case} expected one column-split MMA encoding")
    for layout, text in (("col", original), ("row", rows)):
        after_mma = folder / f"{layout}.after_mma.ttgir"
        after_mma.write_text(text)
        before, final = run_passes(after_mma, warps, stages)
        (folder / f"{layout}.before_dup.ttgir").write_text(before)
        if layout == "col" and final != ref.asm["ttgir"]:
            raise ValueError(f"{case} baseline differs from the normal pipeline")
        output = folder / f"{layout}.ttgir"
        output.write_text(final)
        compiled = triton.compile(
            str(output), target=GPUTarget("cuda", 89, 32), options={"num_stages": stages}
        )
        ptx = compiled.asm["ptx"]
        output.with_suffix(".ptx").write_text(ptx)
        cubin = output.with_suffix(".cubin")
        cubin.write_bytes(compiled.asm["cubin"])
        bridges = len(re.findall(r"local_alloc .*#mma>", final))
        print(
            f"{case} {layout}   P via SMEM: {bridges} sites   "
            f"SMEM: {compiled.metadata.shared // 1024} KiB   "
            f"PTX MMA: {ptx.count('mma.sync.aligned.')}   "
            f"SHFL: {ptx.count('shfl.sync.')}   BAR: {ptx.count('bar.sync')}"
        )
        if tool := shutil.which("nvdisasm"):
            sass = subprocess.check_output([tool, "-g", "-c", str(cubin)], text=True)
            output.with_suffix(".sass").write_text(sass)
            print("  SASS HMMA by source line", count_hmma(sass))


if __name__ == "__main__":
    if triton.__version__ != "3.2.0":
        raise SystemExit("This pass replay uses Triton 3.2.0 internals.")
    from attn_triton import _attn_fwd_grid_kernel

    inspect(_attn_fwd_grid_kernel, 64, 32, 4, 2, 128)
    inspect(_attn_fwd_grid_kernel, 128, 32, 8, 1, 256)
