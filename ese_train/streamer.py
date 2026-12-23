"""Double-buffered pinned-RAM frozen-expert streaming ring with async CUDA copy overlap.

Model-agnostic: operates on ANY frozen expert tensor (`requires_grad=False`) inside a decoder
layer — standard BF16/FP16/FP8 `nn.Parameter`, Unsloth packed uint8 `GgufExpertParam`, or
quantized byte tensors — keeping streaming VRAM strictly O(ring_slots * 1 layer) regardless
of total model size (35B -> 100B+ MoE).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn


_ALIGN_BYTES = 256


def _align_up(n: int, align: int = _ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


@dataclass
class _TensorSliceSpec:
    owner_module: nn.Module
    param_name: str
    param_obj: nn.Parameter
    shape: torch.Size
    dtype: torch.dtype
    offset_bytes: int
    nbytes: int
    empty_shell: torch.Tensor


@dataclass
class _LayerSlabRecord:
    layer_idx: int
    host_slab: torch.Tensor
    total_bytes: int
    specs: list[_TensorSliceSpec]
    is_pinned: bool


@dataclass
class StreamStats:
    num_fetches: int = 0
    total_h2d_bytes: int = 0
    total_cpu_wait_s: float = 0.0
    total_h2d_gpu_ms: float = 0.0
    pinned_layers: int = 0
    pageable_layers: int = 0

    @property
    def effective_h2d_gibs(self) -> float:
        if self.total_h2d_gpu_ms <= 0:
            return 0.0
        return (self.total_h2d_bytes / (1024**3)) / (self.total_h2d_gpu_ms / 1000.0)


class FrozenExpertStreamer:
    """Manages a `ring_slots`-slot GPU ping-pong staging ring for frozen routed MoE experts.

    Key invariants:
      - Authoritative frozen expert weights live in contiguous page-locked pinned host RAM.
      - Because routed experts are frozen (`requires_grad=False`), eviction NEVER writes D2H.
      - Prefetch runs asynchronously on a dedicated CUDA copy stream; compute stream synchronizes
        via lightweight GPU-side `wait_event(copy_done[slot])` with zero CPU pipeline bubbles.
      - `release(layer_idx)` records `compute_done[slot]` and restores 0-byte placeholder shells
        so PyTorch autograd never retains references to staging slots across layers.
    """

    def __init__(
        self,
        device: torch.device | int,
        ring_slots: int = 2,
        pin_reserve_bytes: int = 6 * (1024**3),
        record_gpu_timing: bool = True,
    ) -> None:
        self.device = torch.device(f"cuda:{device}") if isinstance(device, int) else torch.device(device)
        self.ring_slots = max(2, int(ring_slots))
        self.pin_reserve_bytes = int(pin_reserve_bytes)
        self.record_gpu_timing = record_gpu_timing

        self.copy_stream = torch.cuda.Stream(device=self.device)
        self._records: dict[int, _LayerSlabRecord] = {}
        self._gpu_slabs: list[torch.Tensor] = []
        self._copy_done: list[torch.cuda.Event] = []
        self._copy_start: list[torch.cuda.Event] = []
        self._compute_done: list[torch.cuda.Event] = []
        self._slot_owner: list[int | None] = []
        self._layer_to_slot: dict[int, int] = {}
        self._active_slot: int | None = None
        self._next_slot: int = 0
        self._max_slab_bytes: int = 0
        self._finalized: bool = False
        self.stats = StreamStats()

    @property
    def streamed_layer_indices(self) -> set[int]:
        return set(self._records.keys())

    def has_layer(self, layer_idx: int) -> bool:
        return layer_idx in self._records

    @staticmethod
    def _avail_host_ram() -> int:
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
        return 16 * (1024**3)

    def register_layer(
        self,
        layer_idx: int,
        expert_params: Sequence[tuple[nn.Module, str, nn.Parameter]],
    ) -> int:
        """Pack a layer's frozen expert parameters into one contiguous pinned host slab and evict GPU storage."""
        if self._finalized:
            raise RuntimeError("Cannot register layers after finalize() has been called.")
        if not expert_params:
            return 0

        # Compute aligned byte layout for all frozen expert tensors in this layer.
        offset = 0
        layout: list[tuple[nn.Module, str, nn.Parameter, int, int]] = []
        for mod, pname, param in expert_params:
            if param.requires_grad:
                raise ValueError(
                    f"FrozenExpertStreamer only streams frozen parameters (requires_grad=False), "
                    f"got trainable parameter '{pname}' in layer {layer_idx}."
                )
            raw = param.detach()
            nbytes = raw.numel() * raw.element_size()
            if nbytes == 0:
                continue
            offset = _align_up(offset)
            layout.append((mod, pname, param, offset, nbytes))
            offset += nbytes

        total_bytes = _align_up(offset)
        if total_bytes == 0:
            return 0

        # Decide whether to pin this host slab (protect OS RAM reserve so Linux never OOM-kills).
        can_pin = (self._avail_host_ram() - total_bytes) >= self.pin_reserve_bytes
        if can_pin:
            try:
                host_slab = torch.empty(total_bytes, dtype=torch.uint8, pin_memory=True)
                is_pinned = True
                self.stats.pinned_layers += 1
            except RuntimeError:
                host_slab = torch.empty(total_bytes, dtype=torch.uint8, pin_memory=False)
                is_pinned = False
                self.stats.pageable_layers += 1
        else:
            host_slab = torch.empty(total_bytes, dtype=torch.uint8, pin_memory=False)
            is_pinned = False
            self.stats.pageable_layers += 1

        specs: list[_TensorSliceSpec] = []
        with torch.no_grad():
            for mod, pname, param, off, nbytes in layout:
                raw_cpu = param.detach().to("cpu", non_blocking=False).contiguous()
                src_u8 = raw_cpu.view(torch.uint8).reshape(-1)
                host_slab[off : off + nbytes].copy_(src_u8)

                empty_shell = torch.empty((0,), dtype=param.dtype, device=self.device)
                specs.append(
                    _TensorSliceSpec(
                        owner_module=mod,
                        param_name=pname,
                        param_obj=param,
                        shape=raw_cpu.shape,
                        dtype=raw_cpu.dtype,
                        offset_bytes=off,
                        nbytes=nbytes,
                        empty_shell=empty_shell,
                    )
                )
                # Evict GPU bytes immediately while preserving Parameter subclass metadata (e.g. GgufExpertParam).
                param.data = empty_shell
                self._sync_companions_device(param, self.device)

        self._records[layer_idx] = _LayerSlabRecord(
            layer_idx=layer_idx,
            host_slab=host_slab,
            total_bytes=total_bytes,
            specs=specs,
            is_pinned=is_pinned,
        )
        self._max_slab_bytes = max(self._max_slab_bytes, total_bytes)
        return total_bytes

    def finalize(self) -> int:
        """Allocate the fixed GPU ping-pong staging slabs once all streamed layers are registered."""
        if self._finalized:
            return self._max_slab_bytes * len(self._gpu_slabs)
        self._finalized = True
        if self._max_slab_bytes == 0:
            return 0

        with torch.cuda.device(self.device):
            self._gpu_slabs = [
                torch.empty(self._max_slab_bytes, dtype=torch.uint8, device=self.device)
                for _ in range(self.ring_slots)
            ]
            self._copy_start = [
                torch.cuda.Event(enable_timing=self.record_gpu_timing)
                for _ in range(self.ring_slots)
            ]
            self._copy_done = [
                torch.cuda.Event(enable_timing=self.record_gpu_timing)
                for _ in range(self.ring_slots)
            ]
            self._compute_done = [
                torch.cuda.Event(enable_timing=False)
                for _ in range(self.ring_slots)
            ]
            self._slot_owner = [None for _ in range(self.ring_slots)]
        return self._max_slab_bytes * self.ring_slots

    @staticmethod
    def _sync_companions_device(param: nn.Parameter, dev: torch.device) -> None:
        """Keep Unsloth GgufExpertParam companion metadata (packed_scales / _ggml_tag) on target GPU."""
        if hasattr(param, "packed_scales") and isinstance(param.packed_scales, torch.Tensor):
            if param.packed_scales.device != dev:
                param.packed_scales = param.packed_scales.to(dev)
        if hasattr(param, "_ggml_tag") and isinstance(param._ggml_tag, torch.Tensor):
            if param._ggml_tag.device != dev:
                param._ggml_tag = param._ggml_tag.to(dev)

    def _choose_slot(self, layer_idx: int) -> int:
        if layer_idx in self._layer_to_slot:
            return self._layer_to_slot[layer_idx]
        slot = self._next_slot % self.ring_slots
        for _ in range(self.ring_slots):
            slot = self._next_slot % self.ring_slots
            self._next_slot += 1
            if slot != self._active_slot:
                break
        old_owner = self._slot_owner[slot]
        if old_owner is not None and old_owner != layer_idx:
            self._layer_to_slot.pop(old_owner, None)
        self._slot_owner[slot] = layer_idx
        self._layer_to_slot[layer_idx] = slot
        return slot

    def prefetch(self, layer_idx: int) -> None:
        """Asynchronously H2D-copy `layer_idx`'s frozen expert slab into the next free ring slot."""
        if layer_idx not in self._records:
            return
        if not self._finalized:
            self.finalize()
        if layer_idx in self._layer_to_slot:
            return  # Already resident or in-flight in a ring slot!

        rec = self._records[layer_idx]
        slot = self._choose_slot(layer_idx)
        dst = self._gpu_slabs[slot][: rec.total_bytes]

        with torch.cuda.device(self.device), torch.cuda.stream(self.copy_stream):
            # GPU-side fence: do NOT overwrite `slot` until previous consumer compute finishes!
            self.copy_stream.wait_event(self._compute_done[slot])
            if self.record_gpu_timing:
                self._copy_start[slot].record(self.copy_stream)
            dst.copy_(rec.host_slab, non_blocking=rec.is_pinned)
            self._copy_done[slot].record(self.copy_stream)

        self.stats.num_fetches += 1
        self.stats.total_h2d_bytes += rec.total_bytes

    def acquire(self, layer_idx: int) -> int | None:
        """Wait (GPU-side) for `layer_idx`'s expert slab and bind zero-copy views onto its parameters."""
        if layer_idx not in self._records:
            return None
        if layer_idx not in self._layer_to_slot:
            self.prefetch(layer_idx)

        rec = self._records[layer_idx]
        slot = self._layer_to_slot[layer_idx]
        self._active_slot = slot
        comp_stream = torch.cuda.current_stream(self.device)
        comp_stream.wait_event(self._copy_done[slot])

        gpu_slab = self._gpu_slabs[slot]
        with torch.no_grad():
            for sp in rec.specs:
                view_u8 = gpu_slab[sp.offset_bytes : sp.offset_bytes + sp.nbytes]
                typed_view = view_u8.view(sp.dtype).view(sp.shape)
                sp.param_obj.data = typed_view
                self._sync_companions_device(sp.param_obj, self.device)
        return slot

    def release(self, layer_idx: int) -> None:
        """Mark ring slot compute complete and detach parameter views back to 0-byte shells."""
        if layer_idx not in self._records:
            return
        rec = self._records[layer_idx]
        slot = self._layer_to_slot.get(layer_idx)
        comp_stream = torch.cuda.current_stream(self.device)
        if slot is not None:
            self._compute_done[slot].record(comp_stream)
            if self.record_gpu_timing and self._copy_done[slot].query():
                try:
                    self.stats.total_h2d_gpu_ms += float(
                        self._copy_start[slot].elapsed_time(self._copy_done[slot])
                    )
                except RuntimeError:
                    pass

        with torch.no_grad():
            for sp in rec.specs:
                sp.param_obj.data = sp.empty_shell
        if self._active_slot == slot:
            self._active_slot = None

    def reset_slot_bindings(self) -> None:
        """Invalidate cached slot owners (e.g. between phases if needed) safely."""
        if not self._finalized:
            return
        torch.cuda.synchronize(self.device)
        self._layer_to_slot.clear()
        self._slot_owner = [None for _ in range(self.ring_slots)]
        self._active_slot = None
        self._next_slot = 0

    def reset_stats(self) -> None:
        self.stats.num_fetches = 0
        self.stats.total_h2d_bytes = 0
        self.stats.total_cpu_wait_s = 0.0
        self.stats.total_h2d_gpu_ms = 0.0
