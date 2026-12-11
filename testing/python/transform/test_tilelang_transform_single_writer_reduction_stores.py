"""CUDA publication of a replicated row result from a mixed parallel loop."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.testing.ir import collect_nodes


def _row_sum(rows, threads, case="plain", dtype="float32"):
    n, width = 16, 1024

    @T.prim_func
    def main(x: T.Tensor((n, width), dtype), stat: T.Tensor((n,), dtype), y: T.Tensor((n, width), dtype)):
        with T.Kernel(n // rows, threads=threads) as bx:
            values = T.alloc_fragment((rows, width), dtype)
            sums = T.alloc_fragment((rows,), dtype)
            scaled = T.alloc_fragment((rows,), dtype)
            if case == "alias":
                T.annotate_restrict_buffers(x, stat)
            for i, j in T.Parallel(rows, width):
                values[i, j] = x[bx * rows + i, j]
            if case == "accumulate":
                T.fill(sums, 1.0)
            if case == "other_reduction":
                T.reduce_max(values, sums, dim=1)
            else:
                T.reduce_sum(values, sums, dim=1, clear=case != "accumulate")
            for i in T.Parallel(rows):
                scaled[i] = sums[i] * 2
                if case == "thread_value":
                    stat[bx * rows + i] = scaled[i] + T.get_thread_binding()
                elif case == "thread_address":
                    stat[T.get_thread_binding() % n] = scaled[i]
                elif case == "conditional":
                    if T.get_thread_binding() > 0:
                        stat[bx * rows + i] = scaled[i]
                elif case == "atomic":
                    T.atomic_add(stat[bx * rows + i], scaled[i])
                else:
                    stat[bx * rows + i] = scaled[i]
            if case == "escape":
                T.evaluate(T.call_extern("int32", "consume", stat.data))
            for i, j in T.Parallel(rows, width):
                if case == "readback":
                    y[bx * rows + i, j] = stat[bx * rows + i] + scaled[i]
                else:
                    y[bx * rows + i, j] = values[i, j] + scaled[i]

    return main


@tilelang.testing.requires_cuda
@pytest.mark.parametrize(
    "case,threads,expected",
    [("plain", 128, 1), ("plain", 32, 0)]
    + [
        (case, 128, 0)
        for case in (
            "readback",
            "escape",
            "thread_value",
            "thread_address",
            "conditional",
            "accumulate",
            "alias",
            "atomic",
            "other_reduction",
        )
    ],
)
def test_marks_only_the_write_only_reduction_output(case, threads, expected):
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_80"})
    with target:
        mod = tvm.IRModule.from_expr(_row_sum(1, threads, case))
        mod = tvm.tirx.transform.BindTarget(target)(mod)
        mod = tilelang.transform.MaterializeKernelLaunch()(mod)
        mod = tilelang.transform.Simplify()(mod)
        mod = tilelang.transform.LayoutInference()(mod)
        marked = tilelang.cuda.transform.MarkSingleWriterReductionStores()(mod)
    if not expected:
        tvm.ir.assert_structural_equal(mod, marked)
        return
    f = marked["main"]
    marks = [s for s in collect_nodes(f, tvm.tirx.AttrStmt) if s.attr_key == "tl.parallel_multiplicity"]
    assert len(marks) == expected
    assert marks[0].body.buffer.same_as(f.buffer_map[f.params[1]])


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("rows,dtype", [(1, "float32"), (4, "int32")])
def test_replicas_keep_their_fragment_values(rows, dtype):
    f = _row_sum(rows, 256, dtype=dtype)
    x = torch.randint(-10, 11, (16, 1024), device="cuda").to(getattr(torch, dtype))
    stat = x.sum(dim=1, dtype=x.dtype) * 2
    sources = []
    for config in ({}, {tilelang.PassConfigKey.TL_ENABLE_SINGLE_WRITER_REDUCTION_STORES: True}):
        kernel = tilelang.compile(f, out_idx=[1, 2], target="cuda", pass_configs=config)
        actual_stat, y = kernel(x)
        torch.testing.assert_close(actual_stat, stat, atol=0, rtol=0)
        torch.testing.assert_close(y, x + stat[:, None], atol=0, rtol=0)
        sources.append(kernel.get_kernel_source())
    assert sources[0] != sources[1]
