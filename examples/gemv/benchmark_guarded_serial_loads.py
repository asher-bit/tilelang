"""Compare CUDA serial load specialization on the same naive GEMV.

Run with `python examples/gemv/benchmark_guarded_serial_loads.py`.
Use --offset 1 to exercise a misaligned FP16 view and --profile to
capture one launch per variant with ncu --profile-from-start off.
"""

import argparse
from statistics import median

import torch

import tilelang as tl
from example_gemv import naive_gemv


def measure(kernels, inputs):
    # Amortize launch overhead and alternate the order to reduce clock bias.
    graphs = []
    count = 32
    for kernel in kernels:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(count):
                kernel(*inputs)
        graphs.append(graph)

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = [[], []]
    for trial in range(39):
        for i in (trial % 2, 1 - trial % 2):
            start.record()
            for _ in range(4):
                graphs[i].replay()
            end.record()
            end.synchronize()
            if trial >= 8:
                samples[i].append(start.elapsed_time(end) * 1000 / (4 * count))
    base, guarded = map(median, samples)
    print(f"Median per launch in microseconds    baseline {base:.3f}    guarded {guarded:.3f}    speedup {base / guarded:.3f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--block-k", type=int, default=32)
    parser.add_argument("--offset", type=int, default=0, help="Storage offset of the input vector in FP16 elements")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if min(args.n, args.k, args.block_k) <= 0 or args.n % 128 or args.k % args.block_k or args.offset < 0:
        parser.error("Use positive sizes, N divisible by 128, K divisible by block-k and a nonnegative offset")

    func = naive_gemv.get_tir(N=args.n, K=args.k, BLOCK_N=128, BLOCK_K=args.block_k)
    kernels = [
        tl.compile(func, target="cuda", pass_configs={tl.PassConfigKey.TL_ENABLE_GUARDED_SERIAL_LOADS: enabled})
        for enabled in (False, True)
    ]
    torch.manual_seed(17)
    a = torch.randn(args.k + args.offset, device="cuda", dtype=torch.float16)[args.offset :]
    b = torch.randn(args.n, args.k, device="cuda", dtype=torch.float16)
    expected = (b.float() @ a.float()).half()
    print(f"{torch.cuda.get_device_name()}    N={args.n} K={args.k}    A address mod 16 = {a.data_ptr() % 16}")
    for kernel in kernels:
        for _ in range(8):
            result = kernel(a, b)
        torch.testing.assert_close(result, expected, atol=1e-2, rtol=1e-2)
    torch.cuda.synchronize()
    if args.profile:
        torch.cuda.cudart().cudaProfilerStart()
        for kernel in kernels:
            kernel(a, b)
            torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    else:
        measure(kernels, (a, b))


if __name__ == "__main__":
    main()
