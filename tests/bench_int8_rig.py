"""Live 3-GPU benchmark: raw INT8 Tensor Core TOPS vs FP16/BF16 TFLOPS + end-to-end INT8FrozenLinear + LoRA parity."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from ese_train.int8_ops import INT8FrozenLinear


def bench_raw_gemm(dev: torch.device, M: int = 4096, N: int = 4096, K: int = 4096, iters: int = 30) -> dict[str, float]:
    res: dict[str, float] = {}
    flops = 2.0 * M * N * K
    for name, dtype in [("fp16", torch.float16), ("bf16", torch.bfloat16)]:
        try:
            a = torch.randn(M, K, device=dev, dtype=dtype)
            b = torch.randn(K, N, device=dev, dtype=dtype)
            for _ in range(5):
                _ = a @ b
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = a @ b
            torch.cuda.synchronize(dev)
            res[name] = flops / ((time.perf_counter() - t0) / iters) / 1e12
            del a, b
        except Exception:
            res[name] = 0.0

    # INT8 Tensor Core GEMM (A row-major [M, K], B col-major [K, N])
    a8 = torch.randint(-127, 127, (M, K), device=dev, dtype=torch.int8)
    b8 = torch.randint(-127, 127, (N, K), device=dev, dtype=torch.int8).t()  # col-major [K, N]
    for _ in range(5):
        _ = torch._int_mm(a8, b8)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = torch._int_mm(a8, b8)
    torch.cuda.synchronize(dev)
    res["int8_raw"] = flops / ((time.perf_counter() - t0) / iters) / 1e12
    del a8, b8
    torch.cuda.empty_cache()
    return res


def bench_lora_layer_parity(dev: torch.device, dtype: torch.dtype, M: int = 2048, K: int = 4096, N: int = 4096, r: int = 64) -> dict[str, float]:
    torch.manual_seed(42)
    ref_lin = nn.Linear(K, N, bias=False, device=dev, dtype=torch.float32)
    for p in ref_lin.parameters():
        p.requires_grad_(False)
    a_ref = nn.Parameter(torch.randn(r, K, device=dev, dtype=torch.float32) * 0.02)
    b_ref = nn.Parameter(torch.randn(N, r, device=dev, dtype=torch.float32) * 0.02)

    i8_lin = INT8FrozenLinear.from_linear(ref_lin)
    a_i8 = nn.Parameter(a_ref.detach().clone().to(dtype))
    b_i8 = nn.Parameter(b_ref.detach().clone().to(dtype))

    fp_lin = nn.Linear(K, N, bias=False, device=dev, dtype=dtype)
    with torch.no_grad():
        fp_lin.weight.copy_(ref_lin.weight.to(dtype))
    for p in fp_lin.parameters():
        p.requires_grad_(False)
    a_fp = nn.Parameter(a_ref.detach().clone().to(dtype))
    b_fp = nn.Parameter(b_ref.detach().clone().to(dtype))

    x_ref = torch.randn(M, K, device=dev, dtype=torch.float32, requires_grad=True)
    x_i8 = x_ref.detach().to(dtype).requires_grad_(True)
    x_fp = x_ref.detach().to(dtype).requires_grad_(True)
    dy = torch.randn(M, N, device=dev, dtype=torch.float32)

    # Exact FP32 reference forward + backward
    y_ref = ref_lin(x_ref) + (x_ref @ a_ref.t()) @ b_ref.t()
    y_ref.backward(dy)

    # INT8 forward + backward
    y_i8 = i8_lin(x_i8) + (x_i8 @ a_i8.t()) @ b_i8.t()
    y_i8.backward(dy.to(dtype))

    cos_y = torch.nn.functional.cosine_similarity(y_ref.flatten(), y_i8.float().flatten(), dim=0).item()
    cos_dx = torch.nn.functional.cosine_similarity(x_ref.grad.flatten(), x_i8.grad.float().flatten(), dim=0).item()
    cos_da = torch.nn.functional.cosine_similarity(a_ref.grad.flatten(), a_i8.grad.float().flatten(), dim=0).item()
    cos_db = torch.nn.functional.cosine_similarity(b_ref.grad.flatten(), b_i8.grad.float().flatten(), dim=0).item()

    # Timed fwd+bwd comparison (15 iters)
    def _time_fwd_bwd(lin, pa, pb):
        xx = x_ref.detach().to(dtype).requires_grad_(True)
        dd = dy.to(dtype)
        for _ in range(3):
            xx.grad = pa.grad = pb.grad = None
            yy = lin(xx) + (xx @ pa.t()) @ pb.t()
            yy.backward(dd)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        iters = 15
        for _ in range(iters):
            xx.grad = pa.grad = pb.grad = None
            yy = lin(xx) + (xx @ pa.t()) @ pb.t()
            yy.backward(dd)
        torch.cuda.synchronize(dev)
        return (time.perf_counter() - t0) / iters * 1000.0

    ms_fp = _time_fwd_bwd(fp_lin, a_fp, b_fp)
    ms_i8 = _time_fwd_bwd(i8_lin, a_i8, b_i8)
    del ref_lin, i8_lin, fp_lin
    torch.cuda.empty_cache()
    return {
        "cos_y": cos_y,
        "cos_dx": cos_dx,
        "cos_da": cos_da,
        "cos_db": cos_db,
        "ms_16bit": ms_fp,
        "ms_int8": ms_i8,
        "speedup": ms_fp / max(1e-6, ms_i8),
    }


def main() -> None:
    n = torch.cuda.device_count()
    tot_fp16 = tot_bf16 = tot_i8 = 0.0
    print(f"=== LIVE {n}-GPU INT8 TENSOR CORE BENCHMARK (4096x4096x4096) ===", flush=True)
    for i in range(n):
        dev = torch.device(f"cuda:{i}")
        name = torch.cuda.get_device_name(i)
        cc = torch.cuda.get_device_capability(i)
        raw = bench_raw_gemm(dev)
        dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
        par2k = bench_lora_layer_parity(dev, dtype=dtype, M=2048, K=4096, N=4096)
        par4k = bench_lora_layer_parity(dev, dtype=dtype, M=4096, K=4096, N=4096)
        best_16 = raw["bf16"] if cc[0] >= 8 else raw["fp16"]
        tot_fp16 += raw["fp16"]
        tot_bf16 += best_16
        tot_i8 += raw["int8_raw"]
        print(
            f"  cuda:{i} ({name:28s}, sm_{cc[0]}{cc[1]}) | "
            f"16b={best_16:6.1f} TF | INT8={raw['int8_raw']:6.1f} TOPS ({raw['int8_raw']/max(1e-6,best_16):.2f}x)\n"
            f"     LoRA M=2048 Fwd+Bwd: {par2k['ms_16bit']:.2f}ms -> {par2k['ms_int8']:.2f}ms ({par2k['speedup']:.2f}x) | "
            f"M=4096: {par4k['ms_16bit']:.2f}ms -> {par4k['ms_int8']:.2f}ms ({par4k['speedup']:.2f}x) | "
            f"cos={par2k['cos_y']:.5f}/{par2k['cos_dx']:.5f}/{par2k['cos_da']:.5f}/{par2k['cos_db']:.5f}",
            flush=True,
        )
    print(f"\n  AGGREGATE RIG COMPUTE: 16-bit={tot_bf16:.1f} TFLOPS -> INT8={tot_i8:.1f} TOPS ({tot_i8/max(1e-6,tot_bf16):.2f}x!)", flush=True)


if __name__ == "__main__":
    main()
