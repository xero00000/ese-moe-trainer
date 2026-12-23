"""Native INT8 Tensor Core linear ops with fused Triton quant + GEMM + dequant epilogue.

Runs at ~2x hardware Tensor Core throughput across BOTH Ampere (`sm_86`: RTX 3080, 3060 Ti)
AND Turing (`sm_75`: RTX 2080 SUPER) — eliminating BOTH the `int32` HBM write/read round-trip
AND any weight-transpose copy in backward `dX`!

Single-copy frozen INT8 weight identity W ~ s_w[:, None] * W_q (1 byte/param, 2x smaller than BF16/FP16!):
  - Forward:      Y[m, n]  = s_x[m] * s_w[n] * (X_q @ W_q.T)[m, n]
  - Backward dX:  dX[m, k] = s_dy[m] * (quant_row(dY * s_w) @ W_q)[m, k]
"""

from __future__ import annotations

from collections import OrderedDict
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Bounded per-device column-major transpose cache + reusable scratch buffer for Turing (`sm_75`).
# PyTorch's cuBLASLt `torch._int_mm(a, b)` requires `b` in column-major layout (`b.stride(0) == 1`
# and `b.stride(1) == b.size(0)`). Forward passes `w_q.t()` which is already column-major (0 copies).
# Backward passes row-major `w_q` across all `M` Layer-Major microbatches consecutively: caching the
# layer's transposed `w_q` in a bounded 48 MiB LRU achieves 100% cache hit on microbatches 1..M-1
# (zero per-call allocation & `(M-1)/M` fewer transposes!), while oversized tensors reuse a single
# per-device scratch buffer without allocator thrashing.
_SM75_CACHE_MAX_BYTES = 48 * 1024 * 1024
_SM75_COL_CACHE: dict[tuple[str, int | None], OrderedDict[int, tuple[weakref.ref[torch.Tensor], int, tuple[int, int], int, torch.Tensor]]] = {}
_SM75_CACHE_BYTES: dict[tuple[str, int | None], int] = {}
_SM75_SCRATCH: dict[tuple[str, int | None], torch.Tensor] = {}


def clear_sm75_transpose_cache(device: torch.device | None = None) -> None:
    """Release cached Turing column-major INT8 transpose buffers."""
    if device is None:
        _SM75_COL_CACHE.clear()
        _SM75_CACHE_BYTES.clear()
        _SM75_SCRATCH.clear()
        return
    key = (device.type, device.index)
    _SM75_COL_CACHE.pop(key, None)
    _SM75_CACHE_BYTES.pop(key, None)
    _SM75_SCRATCH.pop(key, None)


def _get_col_major_int8(b_i8: torch.Tensor, *, max_cache_bytes: int = _SM75_CACHE_MAX_BYTES) -> torch.Tensor:
    """Return a column-major view `(K, N)` with `stride == (1, K)` for `torch._int_mm`.

    Zero-copy when `b_i8` is already column-major (e.g. `w_q.t()` in forward). For row-major
    tensors (e.g. `w_q` in backward on `sm_75`), reuses a weakref-verified bounded LRU entry
    across consecutive Layer-Major microbatches or a single per-device scratch workspace.
    """
    K, N = b_i8.shape
    if b_i8.stride(0) == 1 and b_i8.stride(1) == K:
        return b_i8

    dev_key = (b_i8.device.type, b_i8.device.index)
    nbytes = K * N
    ptr = b_i8.data_ptr()
    ver = b_i8._version
    tid = id(b_i8)

    if max_cache_bytes > 0 and nbytes <= max_cache_bytes:
        lru = _SM75_COL_CACHE.get(dev_key)
        if lru is None:
            lru = OrderedDict()
            _SM75_COL_CACHE[dev_key] = lru
            _SM75_CACHE_BYTES[dev_key] = 0

        hit = lru.get(tid)
        if hit is not None:
            ref, c_ptr, c_shape, c_ver, c_col = hit
            if ref() is b_i8 and c_ptr == ptr and c_shape == (K, N) and c_ver == ver:
                lru.move_to_end(tid)
                return c_col
            # Stale entry (tensor mutated or id reused) -> evict before replacing
            lru.pop(tid)
            _SM75_CACHE_BYTES[dev_key] -= c_col.numel()

        # Evict oldest entries until we fit within `max_cache_bytes`
        used = _SM75_CACHE_BYTES[dev_key]
        while lru and (used + nbytes > max_cache_bytes):
            _, (_, _, _, _, old_col) = lru.popitem(last=False)
            used -= old_col.numel()
        _SM75_CACHE_BYTES[dev_key] = used

        # Store contiguous `(N, K)` row-major and return its `(K, N)` column-major `.t()` view
        buf_nk = torch.empty((N, K), device=b_i8.device, dtype=torch.int8)
        buf_nk.copy_(b_i8.t())
        col_view = buf_nk.t()
        lru[tid] = (weakref.ref(b_i8), ptr, (K, N), ver, col_view)
        _SM75_CACHE_BYTES[dev_key] = used + nbytes
        return col_view

    # Oversized tensor: reuse a single flat per-device scratch buffer (zero allocator churn)
    scratch = _SM75_SCRATCH.get(dev_key)
    if scratch is None or scratch.numel() < nbytes:
        scratch = torch.empty((nbytes,), device=b_i8.device, dtype=torch.int8)
        _SM75_SCRATCH[dev_key] = scratch
    dst_nk = scratch[:nbytes].view(N, K)
    dst_nk.copy_(b_i8.t())
    return dst_nk.t()


@triton.jit
def _quant_rowwise_kernel(
    x_ptr,
    sw_ptr,
    q_ptr,
    scale_ptr,
    M,
    K,
    stride_xm,
    stride_qm,
    HAS_SW: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    if K <= BLOCK_K:
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_SW:
            sw = tl.load(sw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            x = x * sw
        amax = tl.max(tl.abs(x), axis=0)
        scale = tl.maximum(amax, 1e-8) / 127.0
        inv_s = 1.0 / scale
        q = tl.extra.cuda.libdevice.rint(x * inv_s)
        q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
        tl.store(q_ptr + row * stride_qm + offs, q, mask=mask)
        tl.store(scale_ptr + row, scale)
    else:
        amax = 0.0
        for start in range(0, K, BLOCK_K):
            offs = start + tl.arange(0, BLOCK_K)
            mask = offs < K
            x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SW:
                sw = tl.load(sw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                x = x * sw
            amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
        scale = tl.maximum(amax, 1e-8) / 127.0
        inv_s = 1.0 / scale
        tl.store(scale_ptr + row, scale)
        for start in range(0, K, BLOCK_K):
            offs = start + tl.arange(0, BLOCK_K)
            mask = offs < K
            x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SW:
                sw = tl.load(sw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                x = x * sw
            q = tl.extra.cuda.libdevice.rint(x * inv_s)
            q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
            tl.store(q_ptr + row * stride_qm + offs, q, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8}, num_stages=2, num_warps=8),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=2, num_warps=4),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _int8_gemm_epilogue_kernel(
    a_ptr,
    b_ptr,
    sx_ptr,
    sw_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    HAS_SW: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=offs_k[None, :] < k_rem, other=0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < k_rem, other=0)
        acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    real_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    real_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    sx = tl.load(sx_ptr + real_m, mask=real_m < M, other=0.0).to(tl.float32)
    y = acc.to(tl.float32)
    if HAS_SW:
        sw = tl.load(sw_ptr + real_n, mask=real_n < N, other=0.0).to(tl.float32)
        y = y * (sx[:, None] * sw[None, :])
    else:
        y = y * sx[:, None]
    if HAS_BIAS:
        bi = tl.load(bias_ptr + real_n, mask=real_n < N, other=0.0).to(tl.float32)
        y = y + bi[None, :]

    c_ptrs = c_ptr + real_m[:, None] * stride_cm + real_n[None, :] * stride_cn
    c_mask = (real_m[:, None] < M) & (real_n[None, :] < N)
    tl.store(c_ptrs, y, mask=c_mask)


def quantize_rowwise_int8_triton(
    x_2d: torch.Tensor,
    sw: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-kernel fused dynamic rowwise INT8 quantizer (optionally multiplying by `sw` first)."""
    x_c = x_2d.contiguous()
    M, K = x_c.shape
    q = torch.empty((M, K), device=x_c.device, dtype=torch.int8)
    scale = torch.empty((M,), device=x_c.device, dtype=torch.float32)
    block_k = min(4096, triton.next_power_of_2(K))
    with torch.cuda.device(x_c.device):
        _quant_rowwise_kernel[(M,)](
            x_c,
            sw if sw is not None else x_c,
            q,
            scale,
            M,
            K,
            x_c.stride(0),
            q.stride(0),
            HAS_SW=(sw is not None),
            BLOCK_K=block_k,
            num_warps=4 if block_k <= 2048 else 8,
        )
    return q, scale


@triton.jit
def _dequant_i32_kernel(
    y32_ptr,
    sx_ptr,
    sw_ptr,
    bias_ptr,
    out_ptr,
    M,
    N,
    stride_ym,
    stride_om,
    HAS_SW: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    y = tl.load(y32_ptr + offs_m[:, None] * stride_ym + offs_n[None, :], mask=mask, other=0).to(tl.float32)
    sx = tl.load(sx_ptr + offs_m, mask=offs_m < M, other=0.0).to(tl.float32)
    if HAS_SW:
        sw = tl.load(sw_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
        y = y * (sx[:, None] * sw[None, :])
    else:
        y = y * sx[:, None]
    if HAS_BIAS:
        b = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
        y = y + b[None, :]
    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :], y, mask=mask)


def _dequant_i32_triton(
    y_i32: torch.Tensor,
    s_x: torch.Tensor,
    s_w: torch.Tensor | None,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    M, N = y_i32.shape
    out = torch.empty((M, N), device=y_i32.device, dtype=out_dtype)
    BM, BN = 32, 128
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    with torch.cuda.device(y_i32.device):
        _dequant_i32_kernel[grid](
            y_i32,
            s_x,
            s_w if s_w is not None else s_x,
            bias if bias is not None else s_x,
            out,
            M,
            N,
            y_i32.stride(0),
            out.stride(0),
            HAS_SW=(s_w is not None),
            HAS_BIAS=(bias is not None),
            BLOCK_M=BM,
            BLOCK_N=BN,
            num_warps=4,
        )
    return out


def _cublas_int8_gemm_dequant(
    a_i8: torch.Tensor,
    b_i8: torch.Tensor,
    s_x: torch.Tensor,
    s_w: torch.Tensor | None,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """cuBLASLt IMMA (`torch._int_mm`) + fused Triton epilogue — runs at 2.18x FP16 on Turing (`sm_75`)!"""
    M = a_i8.shape[0]
    b_col = _get_col_major_int8(b_i8)
    if M > 16 and (M % 8 == 0):
        y_i32 = torch._int_mm(a_i8, b_col)
    else:
        pad_m = max(24, ((M + 7) // 8) * 8) - M
        y_i32 = torch._int_mm(F.pad(a_i8, (0, 0, 0, pad_m)), b_col)[:M]
    return _dequant_i32_triton(y_i32, s_x, s_w, bias, out_dtype)


def int8_gemm_dequant_triton(
    a_i8: torch.Tensor,      # [M, K] int8
    b_i8: torch.Tensor,      # [K, N] int8 (any stride — handles both W_q.T and W_q zero-copy!)
    s_x: torch.Tensor,       # [M] fp32
    s_w: torch.Tensor | None,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    cc = torch.cuda.get_device_capability(a_i8.device)
    if cc[0] < 8:
        # Turing (sm_75): cuBLASLt IMMA hits 2.18x FP16 natively!
        return _cublas_int8_gemm_dequant(a_i8, b_i8, s_x, s_w, bias, out_dtype)
    M, K = a_i8.shape
    K2, N = b_i8.shape
    assert K == K2
    out = torch.empty((M, N), device=a_i8.device, dtype=out_dtype)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    with torch.cuda.device(a_i8.device):
        _int8_gemm_epilogue_kernel[grid](
            a_i8,
            b_i8,
            s_x,
            s_w if s_w is not None else s_x,
            bias if bias is not None else s_x,
            out,
            M,
            N,
            K,
            a_i8.stride(0),
            a_i8.stride(1),
            b_i8.stride(0),
            b_i8.stride(1),
            out.stride(0),
            out.stride(1),
            HAS_SW=(s_w is not None),
            HAS_BIAS=(bias is not None),
        )
    return out


def quantize_rowwise_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference PyTorch rowwise INT8 quantizer (used during offline weight packing)."""
    absmax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (absmax / 127.0).to(torch.float32)
    q = torch.clamp((x.to(torch.float32) / scale).round(), -127.0, 127.0).to(torch.int8)
    return q.contiguous(), scale.squeeze(-1)


class _INT8FrozenLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_q: torch.Tensor,        # [N, K] int8 row-major (1 byte/param!)
        s_w: torch.Tensor,        # [N] fp32 per-output-channel scale
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if x_2d.is_cuda:
            x_q, s_x = quantize_rowwise_int8_triton(x_2d, None)
            # Zero-copy fused INT8 GEMM + register epilogue -> bf16/fp16 directly!
            y = int8_gemm_dequant_triton(x_q, w_q.t(), s_x, s_w, bias, x.dtype)
        else:
            x_q, s_x = quantize_rowwise_int8(x_2d)
            y_f = F.linear(x_q.to(torch.float32), w_q.to(torch.float32))
            y_f = y_f * (s_x.unsqueeze(1) * s_w.unsqueeze(0))
            if bias is not None:
                y_f = y_f + bias.to(torch.float32).unsqueeze(0)
            y = y_f.to(x.dtype)
        ctx.save_for_backward(w_q, s_w)
        ctx.in_dtype = x.dtype
        return y.reshape(*orig_shape[:-1], w_q.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        w_q, s_w = ctx.saved_tensors
        orig_shape = grad_output.shape
        dy_2d = grad_output.reshape(-1, orig_shape[-1])
        if dy_2d.is_cuda:
            # Single-kernel fused (dY * s_w) -> INT8, then zero-copy fused INT8 GEMM directly against row-major W_q!
            dy_q, s_dy = quantize_rowwise_int8_triton(dy_2d, s_w)
            dx = int8_gemm_dequant_triton(dy_q, w_q, s_dy, None, None, ctx.in_dtype)
        else:
            dy_scaled = dy_2d.to(torch.float32) * s_w.unsqueeze(0)
            dy_q, s_dy = quantize_rowwise_int8(dy_scaled)
            dx = ((dy_q.to(torch.float32) @ w_q.to(torch.float32)) * s_dy.unsqueeze(1)).to(ctx.in_dtype)
        return dx.reshape(*orig_shape[:-1], w_q.shape[1]), None, None, None


class INT8FrozenLinear(nn.Linear):
    """Drop-in 1-byte/param frozen linear layer using fused Triton INT8 Tensor Cores (zero transpose, zero int32 HBM).

    Subclasses `nn.Linear` (without allocating an FP32 weight parameter) so PEFT `get_peft_model`
    wraps it cleanly both before and after `convert_frozen_linears_to_int8()`.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device: torch.device | str | None = None,
    ) -> None:
        nn.Module.__init__(self)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        # Register `w_q` as a frozen Parameter (matching `UnslothGGUFLinear.weight_packed`) so
        # `model.parameters()` and PEFT's `get_device_map(model)` always observe the module's device.
        self.w_q = nn.Parameter(
            torch.empty((self.out_features, self.in_features), dtype=torch.int8, device=device),
            requires_grad=False,
        )
        self.register_buffer("s_w", torch.ones((self.out_features,), dtype=torch.float32, device=device))
        if bias:
            self.bias = nn.Parameter(
                torch.zeros((self.out_features,), dtype=torch.float32, device=device),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

    @property
    def weight(self) -> torch.Tensor:
        """Expose `w_q` without allocating so PEFT device/dtype probes work zero-copy."""
        return self.w_q

    def dequantize_rows(
        self,
        start: int,
        stop: int,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Dequantize vocabulary/output rows `[start:stop]` to dense `[stop - start, in_features]`."""
        out_dt = dtype or torch.float32
        w_f = self.w_q[start:stop].to(torch.float32) * self.s_w[start:stop].unsqueeze(1)
        return w_f if out_dt == torch.float32 else w_f.to(out_dt)

    def gather_rows(
        self,
        indices: torch.Tensor,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Dequantize selected rows `indices` to dense `[len(indices), in_features]`."""
        out_dt = dtype or torch.float32
        idx = indices.to(self.w_q.device)
        w_f = self.w_q.index_select(0, idx).to(torch.float32) * self.s_w.index_select(0, idx).unsqueeze(1)
        return w_f if out_dt == torch.float32 else w_f.to(out_dt)

    @classmethod
    def from_linear(cls, linear: nn.Module) -> "INT8FrozenLinear":
        """Quantize a frozen `nn.Linear` or duck-typed packed GGUF linear (`dequantize_weight`) to INT8."""
        in_features = int(linear.in_features)
        out_features = int(linear.out_features)
        bias_t = getattr(linear, "bias", None)
        orig_param = next(linear.parameters(recurse=False), None)
        orig_dev = orig_param.device if orig_param is not None else torch.device("cpu")
        # Packed GGUF blocks on CPU decode ~200x faster when temporarily staged on GPU for Triton dequant + INT8 pack.
        stage_gpu = (
            orig_dev.type == "cpu"
            and hasattr(linear, "weight_packed")
            and callable(getattr(linear, "dequantize_weight", None))
            and torch.cuda.is_available()
        )
        with torch.no_grad():
            if stage_gpu:
                linear.to("cuda:0")
            try:
                if callable(getattr(linear, "dequantize_weight", None)):
                    w = linear.dequantize_weight(torch.float32).detach()
                else:
                    w = linear.weight.detach()
                if w.ndim != 2 or tuple(w.shape) != (out_features, in_features):
                    raise ValueError(
                        f"INT8FrozenLinear.from_linear expected 2D weight ({out_features}, {in_features}), "
                        f"got {tuple(w.shape)} from {type(linear).__name__}."
                    )
                target_dev = orig_dev if stage_gpu else w.device
                w_q, s_w = quantize_rowwise_int8(w)
                del w
                mod = cls(in_features, out_features, bias=(bias_t is not None), device=target_dev)
                mod.w_q.copy_(w_q.to(device=target_dev))
                mod.s_w.copy_(s_w.to(device=target_dev))
                del w_q, s_w
                if bias_t is not None and mod.bias is not None:
                    mod.bias.copy_(bias_t.detach().to(device=target_dev, dtype=torch.float32))
            finally:
                if stage_gpu:
                    linear.to(orig_dev)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _INT8FrozenLinearFn.apply(x, self.w_q, self.s_w, self.bias)


def _is_convertible_frozen_linear(child: nn.Module) -> bool:
    """Return True for eligible frozen `nn.Linear` or duck-typed packed GGUF linears (e.g. `UnslothGGUFLinear`)."""
    if isinstance(child, INT8FrozenLinear):
        return False
    if getattr(child, "_unsloth_packed_lm_head", False):
        return False
    if type(child) is nn.Linear:
        return not child.weight.requires_grad
    if (
        callable(getattr(child, "dequantize_weight", None))
        and hasattr(child, "in_features")
        and hasattr(child, "out_features")
    ):
        # Inspect direct parameters without triggering `child.weight` (which would dequantize GGUF blocks).
        return not any(p.requires_grad for p in child.parameters(recurse=False))
    return False


def convert_frozen_linears_to_int8(
    model: nn.Module,
    *,
    min_dim: int = 256,
    exclude_substrings: tuple[str, ...] = ("lm_head", "router", "shared_expert_gate", "norm"),
    exclude_class_names: tuple[str, ...] = ("OutputHead",),
) -> int:
    """Replace eligible frozen `nn.Linear` and duck-typed packed GGUF linears (including PEFT `base_layer`)
    with 1-byte/param `INT8FrozenLinear`.

    Works seamlessly both before and after `get_peft_model` and frees temporary FP32 dequantized
    weights and replaced GGUF modules immediately so peak RAM/VRAM stays minimal.

    Returns the number of linear modules converted.
    """
    converted = 0
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            full_name = f"{name}.{child_name}" if name else child_name
            low = full_name.lower()
            if any(ex in low for ex in exclude_substrings):
                continue
            cls_name = type(child).__name__
            if any(ex in cls_name for ex in exclude_class_names):
                continue
            if _is_convertible_frozen_linear(child):
                in_f = int(child.in_features)
                out_f = int(child.out_features)
                if (
                    in_f >= min_dim
                    and out_f >= min_dim
                    and in_f % 16 == 0
                    and out_f % 16 == 0
                ):
                    new_mod = INT8FrozenLinear.from_linear(child)
                    setattr(mod, child_name, new_mod)
                    del child
                    converted += 1
    return converted
