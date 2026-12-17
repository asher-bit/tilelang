import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.engine.lower import lower


def _serial_copy(stride=1):
    @T.prim_func
    def main(
        A: T.Tensor((32, 8), T.float16),
        B: T.Tensor((32, 8 * stride), T.float16),
        C: T.Tensor((32, 8), T.float16),
    ):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding(0)
            a = T.alloc_shared((32, 8), T.float16)
            b = T.alloc_shared((32, 8), T.float16)
            for i in T.serial(8):
                a[tx, i] = A[tx, i]
                b[tx, i] = B[tx, i * stride]
            for j in T.serial(8):
                C[tx, j] = a[tx, j] + b[tx, j]

    return main


@tilelang.testing.requires_cuda
def test_guarded_serial_loads_offset_views():
    kernel = tilelang.compile(_serial_copy(), out_idx=[2], target="cuda")
    source = kernel.get_kernel_source()
    assert source.count("__builtin_assume_aligned") == 2
    # Reuse one binary with independent storage offsets on either input.
    x = torch.randn(264, device="cuda", dtype=torch.float16)
    y = torch.randn_like(x)
    for dx, dy in [(0, 0), (1, 0), (0, 1), (4, 4), (7, 3), (8, 8)]:
        a = x[dx : dx + 256].view(32, 8)
        b = y[dy : dy + 256].view(32, 8)
        torch.testing.assert_close(kernel(a, b), a + b, rtol=0, atol=0)


@pytest.mark.parametrize(
    "stride,config",
    [
        (2, {}),
        (1, {tilelang.PassConfigKey.TL_ENABLE_GUARDED_SERIAL_LOADS: False}),
        (1, {tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True}),
    ],
)
def test_skip_guarded_serial_loads(stride, config):
    with tilelang.tvm.transform.PassContext(config=config):
        source = lower(_serial_copy(stride), target={"kind": "cuda", "arch": "sm_80"}).kernel_source
    assert "__builtin_assume_aligned" not in source


@pytest.mark.parametrize("pitch", [8, 9])
def test_serial_local_copy_row_alignment(pitch):
    @T.prim_func
    def main(A: T.Tensor((32, pitch), T.float16), C: T.Tensor((32, 8), T.float16)):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding(0)
            a = T.alloc_local((8,), T.float16)
            for i in T.serial(8):
                a[i] = A[tx, i]
            for j in T.serial(8):
                C[tx, j] = a[7 - j]

    source = lower(main, target={"kind": "cuda", "arch": "sm_100"}).kernel_source
    assert ("__builtin_assume_aligned" in source) == (pitch == 8)


if __name__ == "__main__":
    tilelang.testing.main()
