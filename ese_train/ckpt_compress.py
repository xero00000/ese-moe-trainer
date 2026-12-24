"""Triton Group-64 activation checkpoint compression & async pinned-RAM checkpoint pool.

Eliminates the two dominant activation-checkpoint bottlenecks on heterogeneous consumer GPU rigs:
  1. Slow-PCIe GPUs (e.g., PCIe x1 0.70 GiB/s or x4 2.65 GiB/s): compresses layer-input
     checkpoints on-VRAM using fused Triton Group-64 symmetric INT8 (1.94x, >0.99998 cosine)
     or packed INT4 (3.76x, >0.997 cosine), keeping 100% of slow-GPU checkpoints resident in
     VRAM so zero bytes ever stall across slow PCIe links.
  2. Fast-PCIe GPUs (e.g., Gen4 x16 22+ GiB/s): replaces blocking pageable `.to("cpu")`
     allocations with a reusable pinned host slab + dedicated `ckpt_stream` enabling fully
     overlapped async D2H saves in forward and async H2D lookahead prefetches in backward.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


CkptFormat = Literal["raw", "int8", "int4"]


@dataclass
class CompressedActivation:
    """Compact on-VRAM representation of a layer-input activation checkpoint."""

    fmt: CkptFormat
    shape: tuple[int, ...]
    orig_dtype: torch.dtype
    data: torch.Tensor
    scales: torch.Tensor | None = None  # [n_groups] fp16/fp32 scale for int8/int4
    group_size: int = 64

    @property
    def nbytes(self) -> int:
        total = self.data.numel() * self.data.element_size()
        if self.scales is not None:
            total += self.scales.numel() * self.scales.element_size()
        return total

    @property
    def device(self) -> torch.device:
        return self.data.device


if _HAS_TRITON:

    @triton.jit
    def _quant_g64_int8_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        n_groups,
        GROUP: tl.constexpr,
        GROUPS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_idx = pid * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
        g_mask = g_idx < n_groups
        offs = g_idx[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
        mask = g_mask[:, None]
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.maximum(amax / 127.0, 1e-8)
        q = tl.extra.cuda.libdevice.rint(x / scale[:, None])
        q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
        tl.store(q_ptr + offs, q, mask=mask)
        tl.store(s_ptr + g_idx, scale.to(tl.float16), mask=g_mask)

    @triton.jit
    def _dequant_g64_int8_kernel(
        q_ptr,
        s_ptr,
        out_ptr,
        n_groups,
        GROUP: tl.constexpr,
        GROUPS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_idx = pid * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
        g_mask = g_idx < n_groups
        offs = g_idx[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
        mask = g_mask[:, None]
        q = tl.load(q_ptr + offs, mask=mask, other=0).to(tl.float32)
        scale = tl.load(s_ptr + g_idx, mask=g_mask, other=0.0).to(tl.float32)
        out = q * scale[:, None]
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _quant_g64_int4_kernel(
        x_ptr,
        packed_ptr,
        s_ptr,
        n_groups,
        HALF_GROUP: tl.constexpr,
        GROUPS_PER_CTA: tl.constexpr,
    ):
        # Each group has 2 * HALF_GROUP = 64 fp16/bf16 elements -> HALF_GROUP = 32 packed uint8 bytes.
        # Pair even/odd adjacent elements into low/high nibbles (offset-binary +8 -> [1..15]).
        pid = tl.program_id(0)
        g_idx = pid * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
        g_mask = g_idx < n_groups
        pair_offs = tl.arange(0, HALF_GROUP)[None, :]
        base_elem = g_idx[:, None] * (2 * HALF_GROUP)
        x_lo = tl.load(x_ptr + base_elem + 2 * pair_offs, mask=g_mask[:, None], other=0.0).to(tl.float32)
        x_hi = tl.load(x_ptr + base_elem + 2 * pair_offs + 1, mask=g_mask[:, None], other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x_lo), axis=1), tl.max(tl.abs(x_hi), axis=1))
        scale = tl.maximum(amax / 7.0, 1e-8)
        inv_s = 1.0 / scale[:, None]
        q_lo = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(x_lo * inv_s), -7.0), 7.0).to(tl.int32) + 8
        q_hi = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(x_hi * inv_s), -7.0), 7.0).to(tl.int32) + 8
        packed = ((q_hi << 4) | (q_lo & 0xF)).to(tl.uint8)
        p_offs = g_idx[:, None] * HALF_GROUP + pair_offs
        tl.store(packed_ptr + p_offs, packed, mask=g_mask[:, None])
        tl.store(s_ptr + g_idx, scale.to(tl.float16), mask=g_mask)

    @triton.jit
    def _dequant_g64_int4_kernel(
        packed_ptr,
        s_ptr,
        out_ptr,
        n_groups,
        HALF_GROUP: tl.constexpr,
        GROUPS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_idx = pid * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
        g_mask = g_idx < n_groups
        pair_offs = tl.arange(0, HALF_GROUP)[None, :]
        p_offs = g_idx[:, None] * HALF_GROUP + pair_offs
        packed = tl.load(packed_ptr + p_offs, mask=g_mask[:, None], other=0).to(tl.int32)
        scale = tl.load(s_ptr + g_idx, mask=g_mask, other=0.0).to(tl.float32)[:, None]
        q_lo = ((packed & 0xF) - 8).to(tl.float32) * scale
        q_hi = (((packed >> 4) & 0xF) - 8).to(tl.float32) * scale
        base_elem = g_idx[:, None] * (2 * HALF_GROUP)
        tl.store(out_ptr + base_elem + 2 * pair_offs, q_lo, mask=g_mask[:, None])
        tl.store(out_ptr + base_elem + 2 * pair_offs + 1, q_hi, mask=g_mask[:, None])


def compress_activation(
    x: torch.Tensor,
    fmt: CkptFormat = "int8",
    group_size: int = 64,
) -> CompressedActivation:
    """Compress a layer-input activation tensor on its current device."""
    x_c = x.detach().contiguous()
    if fmt == "raw" or (x_c.numel() % group_size != 0):
        return CompressedActivation(
            fmt="raw",
            shape=tuple(x_c.shape),
            orig_dtype=x_c.dtype,
            data=x_c,
            scales=None,
            group_size=group_size,
        )

    n_groups = x_c.numel() // group_size
    if _HAS_TRITON and x_c.is_cuda and group_size == 64:
        groups_per_cta = 16
        grid = (triton.cdiv(n_groups, groups_per_cta),)
        with torch.cuda.device(x_c.device):
            scales = torch.empty((n_groups,), dtype=torch.float16, device=x_c.device)
            if fmt == "int8":
                q = torch.empty_like(x_c, dtype=torch.int8)
                _quant_g64_int8_kernel[grid](
                    x_c, q, scales, n_groups, GROUP=64, GROUPS_PER_CTA=groups_per_cta
                )
                return CompressedActivation("int8", tuple(x_c.shape), x_c.dtype, q, scales, 64)
            else:
                packed = torch.empty((n_groups * 32,), dtype=torch.uint8, device=x_c.device)
                _quant_g64_int4_kernel[grid](
                    x_c, packed, scales, n_groups, HALF_GROUP=32, GROUPS_PER_CTA=groups_per_cta
                )
                return CompressedActivation("int4", tuple(x_c.shape), x_c.dtype, packed, scales, 64)

    # Exact PyTorch fallback (CPU or non-64 group size)
    xg = x_c.reshape(n_groups, group_size).to(torch.float32)
    amax = xg.abs().amax(dim=-1)
    if fmt == "int8":
        scales = (amax / 127.0).clamp(min=1e-8).to(torch.float16)
        q = torch.clamp((xg / scales.to(torch.float32).unsqueeze(-1)).round(), -127.0, 127.0).to(torch.int8)
        return CompressedActivation("int8", tuple(x_c.shape), x_c.dtype, q.reshape(x_c.shape), scales, group_size)
    else:
        scales = (amax / 7.0).clamp(min=1e-8).to(torch.float16)
        q = torch.clamp((xg / scales.to(torch.float32).unsqueeze(-1)).round(), -7.0, 7.0).to(torch.int32) + 8
        q_pairs = q.reshape(n_groups, group_size // 2, 2)
        packed = ((q_pairs[..., 1] << 4) | (q_pairs[..., 0] & 0xF)).to(torch.uint8).reshape(-1)
        return CompressedActivation("int4", tuple(x_c.shape), x_c.dtype, packed, scales, group_size)


def decompress_activation(
    ckpt: CompressedActivation | torch.Tensor,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Decompress a checkpoint back to a dense tensor on `device` in `dtype`."""
    if isinstance(ckpt, torch.Tensor):
        out = ckpt
        if device is not None and out.device != device:
            out = out.to(device=device, dtype=dtype or out.dtype, non_blocking=False)
        elif dtype is not None and out.dtype != dtype:
            out = out.to(dtype=dtype)
        return out

    target_dev = device or ckpt.device
    target_dt = dtype or ckpt.orig_dtype
    if ckpt.fmt == "raw":
        out = ckpt.data
        if out.device != target_dev or out.dtype != target_dt:
            out = out.to(device=target_dev, dtype=target_dt, non_blocking=False)
        return out

    data = ckpt.data if ckpt.data.device == target_dev else ckpt.data.to(device=target_dev, non_blocking=False)
    assert ckpt.scales is not None
    scales = ckpt.scales if ckpt.scales.device == target_dev else ckpt.scales.to(device=target_dev, non_blocking=False)
    n_groups = scales.numel()

    if _HAS_TRITON and target_dev.type == "cuda" and ckpt.group_size == 64:
        groups_per_cta = 16
        grid = (triton.cdiv(n_groups, groups_per_cta),)
        with torch.cuda.device(target_dev):
            out = torch.empty(ckpt.shape, dtype=target_dt, device=target_dev)
            if ckpt.fmt == "int8":
                _dequant_g64_int8_kernel[grid](
                    data, scales, out, n_groups, GROUP=64, GROUPS_PER_CTA=groups_per_cta
                )
            else:
                _dequant_g64_int4_kernel[grid](
                    data, scales, out, n_groups, HALF_GROUP=32, GROUPS_PER_CTA=groups_per_cta
                )
            return out

    if ckpt.fmt == "int8":
        out_f = data.reshape(n_groups, ckpt.group_size).to(torch.float32) * scales.to(torch.float32).unsqueeze(-1)
        return out_f.reshape(ckpt.shape).to(target_dt)
    else:
        p = data.reshape(n_groups, ckpt.group_size // 2).to(torch.int32)
        lo = ((p & 0xF) - 8).to(torch.float32)
        hi = (((p >> 4) & 0xF) - 8).to(torch.float32)
        s = scales.to(torch.float32).unsqueeze(-1)
        out_f = torch.stack([lo * s, hi * s], dim=-1).reshape(ckpt.shape)
        return out_f.to(target_dt)


@dataclass
class PinnedOffloadHandle:
    """Reference to an async-offloaded activation stored in a pre-allocated pinned host buffer."""

    host_buf: torch.Tensor
    shape: tuple[int, ...]
    dtype: torch.dtype
    backing_slab: torch.Tensor | None = None
    copy_done: torch.cuda.Event | None = None
    prefetched_gpu: torch.Tensor | None = None
    prefetch_done: torch.cuda.Event | None = None


class AsyncPinnedCheckpointPool:
    """Shape-agnostic reusable pinned host slab pool with dedicated async CUDA copy stream.

    Stores reusable 1D pinned `uint8` slabs (not keyed by exact tensor shape) so variable-length
    or bucket-trimmed batches NEVER leak unswappable pinned RAM across sequence lengths.
    """

    def __init__(self, device: torch.device, max_pinned_bytes: int = 3 * (1024**3)) -> None:
        self.device = device
        self.max_pinned_bytes = int(max_pinned_bytes)
        self.copy_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self._free_slabs: list[torch.Tensor] = []
        self._allocated_bytes: int = 0

    def _acquire_host_buf(self, shape: tuple[int, ...], dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor | None]:
        nbytes = int(torch.empty(0, dtype=dtype).element_size())
        for d in shape:
            nbytes *= int(d)
        # Best-fit reuse of an existing pinned slab (zero alloc, zero shape fragmentation!)
        best_idx = -1
        best_sz = 1 << 62
        for i, slab in enumerate(self._free_slabs):
            sz = int(slab.numel())
            if sz >= nbytes and sz < best_sz:
                best_idx = i
                best_sz = sz
                if sz == nbytes:
                    break
        if best_idx >= 0:
            slab = self._free_slabs.pop(best_idx)
            view = slab[:nbytes].view(dtype).reshape(shape)
            return view, slab

        # Evict smaller unused pinned slabs if we would otherwise exceed max_pinned_bytes
        while self._free_slabs and (self._allocated_bytes + nbytes > self.max_pinned_bytes):
            dropped = self._free_slabs.pop(0)
            self._allocated_bytes = max(0, self._allocated_bytes - int(dropped.numel()))
            del dropped

        pin = (self.device.type == "cuda") and (self._allocated_bytes + nbytes <= self.max_pinned_bytes)
        if pin:
            try:
                slab = torch.empty((nbytes,), dtype=torch.uint8, device="cpu", pin_memory=True)
                self._allocated_bytes += nbytes
                return slab.view(dtype).reshape(shape), slab
            except RuntimeError:
                pass
        return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=False), None

    def release(self, handle: PinnedOffloadHandle) -> None:
        """Return a pinned host slab to the pool for instant shape-agnostic reuse."""
        handle.prefetched_gpu = None
        handle.prefetch_done = None
        handle.copy_done = None
        if handle.backing_slab is not None and handle.backing_slab.is_pinned():
            self._free_slabs.append(handle.backing_slab)
            handle.backing_slab = None

    def save_async(self, x: torch.Tensor) -> PinnedOffloadHandle:
        """Schedule an asynchronous D2H copy of `x` onto `self.copy_stream`."""
        x_det = x.detach().contiguous()
        shape = tuple(x_det.shape)
        dtype = x_det.dtype
        host_buf, slab = self._acquire_host_buf(shape, dtype)
        if self.copy_stream is None or not x_det.is_cuda:
            host_buf.copy_(x_det)
            return PinnedOffloadHandle(host_buf=host_buf, shape=shape, dtype=dtype, backing_slab=slab)

        with torch.cuda.device(self.device):
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(self.device))
            done = torch.cuda.Event()
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(ready)
                # Keep `x_det` storage alive until copy_stream finishes reading it.
                x_det.record_stream(self.copy_stream)
                host_buf.copy_(x_det, non_blocking=host_buf.is_pinned())
                done.record(self.copy_stream)
        return PinnedOffloadHandle(host_buf=host_buf, shape=shape, dtype=dtype, backing_slab=slab, copy_done=done)

    def prefetch_async(self, handle: PinnedOffloadHandle, dtype: torch.dtype | None = None) -> None:
        """Prefetch `handle` back to GPU asynchronously on `self.copy_stream`."""
        if handle.prefetched_gpu is not None or self.copy_stream is None:
            return
        with torch.cuda.device(self.device):
            done = torch.cuda.Event()
            with torch.cuda.stream(self.copy_stream):
                if handle.copy_done is not None:
                    self.copy_stream.wait_event(handle.copy_done)
                gpu_t = torch.empty(handle.shape, dtype=handle.dtype, device=self.device)
                gpu_t.copy_(handle.host_buf, non_blocking=handle.host_buf.is_pinned())
                if dtype is not None and gpu_t.dtype != dtype:
                    gpu_t = gpu_t.to(dtype=dtype)
                done.record(self.copy_stream)
            handle.prefetched_gpu = gpu_t
            handle.prefetch_done = done

    def load(self, handle: PinnedOffloadHandle, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Wait for async prefetch (or copy now) and return dense GPU tensor; releases host buffer."""
        target_dt = dtype or handle.dtype
        if self.copy_stream is None:
            out = handle.host_buf.to(device=self.device, dtype=target_dt)
            self.release(handle)
            return out

        with torch.cuda.device(self.device):
            if handle.prefetched_gpu is None:
                # Always read host_buf on self.copy_stream so FIFO stream order guarantees
                # release() cannot race with a subsequent save_async() writing the same buffer.
                self.prefetch_async(handle, dtype=target_dt)
            cur = torch.cuda.current_stream(self.device)
            if handle.prefetch_done is not None:
                cur.wait_event(handle.prefetch_done)
            assert handle.prefetched_gpu is not None
            out = handle.prefetched_gpu
            out.record_stream(cur)
            if out.dtype != target_dt:
                out = out.to(dtype=target_dt)
        self.release(handle)
        return out
