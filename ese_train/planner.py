"""Hardware-calibrated asymmetric heterogeneous placement solver for sparse MoE training."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch

from .hardware import GPUProfile, RigProfile


@dataclass
class LayerSizeInfo:
    layer_idx: int
    dense_bytes: int
    frozen_expert_bytes: int
    trainable_lora_bytes: int = 0

    @property
    def total_bytes(self) -> int:
        return self.dense_bytes + self.frozen_expert_bytes + self.trainable_lora_bytes


@dataclass
class LayerAssignment:
    layer_idx: int
    device_index: int
    compute_dtype: torch.dtype
    stream_experts: bool
    dense_bytes: int
    frozen_expert_bytes: int
    trainable_lora_bytes: int


@dataclass
class StagePlan:
    stage_idx: int
    device_index: int
    compute_dtype: torch.dtype
    layer_indices: list[int] = field(default_factory=list)
    resident_expert_layers: list[int] = field(default_factory=list)
    streamed_expert_layers: list[int] = field(default_factory=list)
    ring_slots: int = 0
    ring_slot_bytes: int = 0
    estimated_vram_bytes: int = 0
    vram_budget_bytes: int = 0

    @property
    def device(self) -> torch.device:
        return torch.device(f"cuda:{self.device_index}")


@dataclass
class PlacementPlan:
    rig: RigProfile
    stages: list[StagePlan]
    layers: list[LayerAssignment]
    embed_device_index: int
    head_device_index: int
    head_dtype: torch.dtype
    pinned_host_bytes_needed: int
    embed_on_cpu: bool = False

    def stage_for_layer(self, layer_idx: int) -> StagePlan:
        for s in self.stages:
            if layer_idx in s.layer_indices:
                return s
        raise KeyError(f"Layer {layer_idx} not assigned to any stage")

    def summary(self) -> str:
        emb_str = (
            f"CPU host RAM (frozen, 0.00 GiB VRAM; RoPE -> cuda:{self.embed_device_index})"
            if self.embed_on_cpu
            else f"cuda:{self.embed_device_index}"
        )
        lines = [
            "=== ESE-Train Asymmetric Placement Plan ===",
            f"Embeddings -> {emb_str} | Final Norm + LM Head -> cuda:{self.head_device_index} ({str(self.head_dtype).split('.')[-1]})",
            f"Pinned Host RAM required for streamed frozen experts: {self.pinned_host_bytes_needed / 1024**3:.2f} GiB",
        ]
        for s in self.stages:
            g = self.rig.gpu(s.device_index)
            lo = min(s.layer_indices) if s.layer_indices else -1
            hi = max(s.layer_indices) if s.layer_indices else -1
            dt = "bf16" if s.compute_dtype == torch.bfloat16 else "fp16"
            lines.append(
                f"  Stage {s.stage_idx} [cuda:{s.device_index} {g.name} | {dt} | H2D={g.h2d_gibs:.1f} GiB/s]: "
                f"layers {lo}..{hi} ({len(s.layer_indices)} total: "
                f"{len(s.resident_expert_layers)} resident, {len(s.streamed_expert_layers)} streamed "
                f"via {s.ring_slots}-slot ring={s.ring_slots*s.ring_slot_bytes/1024**2:.0f} MiB) | "
                f"est VRAM {s.estimated_vram_bytes/1024**3:.2f} / {s.vram_budget_bytes/1024**3:.2f} GiB"
            )
        return "\n".join(lines)


def plan_placement(
    rig: RigProfile,
    layer_sizes: Sequence[LayerSizeInfo],
    embed_bytes: int,
    head_bytes: int,
    *,
    vram_reserve_bytes: int = int(2.25 * (1024**3)),
    head_vram_reserve_bytes: int = int(2.50 * (1024**3)),
    optimizer_bytes_per_lora_byte: float = 1.5,
    ring_slots: int = 2,
    force_stream_on_fast_gpu: bool = False,
    allow_streaming_only_on_fast_gpu: bool = True,
    balance_pipeline_compute: bool = True,
    offload_frozen_embeddings: bool = True,
    embed_is_trainable: bool = False,
    embed_offload_min_bytes: int = 128 * (1024**2),
    force_dtype: torch.dtype | None = None,
) -> PlacementPlan:
    """Compute an asymmetric multi-GPU placement plan that eliminates slow-PCIe traffic.

    Strategy:
      1. Order static (slow-PCIe) GPUs first (e.g., x4 -> x1), followed by the fast-PCIe
         streaming GPU (e.g., Gen4 x16) as the final stage (which also hosts the LM head &
         Cut Cross-Entropy loss).
      2. Pack slow-PCIe GPUs strictly with 100% STATICALLY RESIDENT layers (zero expert H2D
         traffic over x1/x4 buses), keeping `vram_reserve_bytes` free for 1-layer recompute
         activations and CUDA allocator slack.
      3. Place ALL remaining layers on the fast-PCIe streaming GPU:
         - Keep every layer's dense weights + trainable LoRA + optimizer states resident.
         - If all remaining layers' frozen experts fit inside VRAM (and `force_stream_on_fast_gpu`
           is False), keep them resident too.
         - Otherwise, allocate a `ring_slots`-slot double-buffered ping-pong staging ring
           (`ring_slots * max_expert_bytes`), pin as many layers' experts as fit in leftover
           slack VRAM, and stream the rest from pinned host RAM over fast PCIe!
    """
    n_layers = len(layer_sizes)
    if n_layers == 0:
        raise ValueError("layer_sizes must be non-empty.")

    fast_idx = rig.fast_stream_gpu_index
    static_gpus = [g for g in rig.gpus if g.index != fast_idx]
    # Put moderately faster slow-PCIe GPU (e.g. 3060 Ti x4) before slowest (2080 SUPER x1) so
    # embeddings & early PLE layers sit on the faster-connected Ampere card when available.
    static_gpus.sort(key=lambda g: (-g.h2d_gibs, -g.free_vram_bytes))
    fast_gpu = rig.gpu(fast_idx)
    ordered_gpus: list[GPUProfile] = static_gpus + [fast_gpu]

    def _stage_dtype(g: GPUProfile) -> torch.dtype:
        return force_dtype if force_dtype is not None else g.recommended_dtype

    def _eff_layer_speed(g: GPUProfile) -> float:
        tf = g.bf16_tflops if _stage_dtype(g) == torch.bfloat16 else g.fp16_tflops
        # Pre-Ampere GPUs (e.g. Turing sm_75) lack native FLA Triton GDN & FlashAttention-2;
        # account for effective hybrid-layer compute speed when balancing multi-GPU 1F1B stages.
        arch_factor = 1.0 if g.cc_major >= 8 else 0.48
        return max(1.0, float(tf) * arch_factor)

    total_eff_speed = sum(_eff_layer_speed(g) for g in ordered_gpus)

    # Stage 0 hosts embeddings (or RoPE if frozen large embed_tokens is kept in CPU host RAM).
    embed_dev = ordered_gpus[0].index
    head_dev = fast_gpu.index
    embed_on_cpu = bool(
        offload_frozen_embeddings
        and (not embed_is_trainable)
        and embed_bytes >= int(embed_offload_min_bytes)
    )
    gpu_embed_bytes = 0 if embed_on_cpu else embed_bytes

    stages: list[StagePlan] = []
    assignments: list[LayerAssignment] = []
    next_layer = 0

    # 1. Fill static-resident slow-PCIe GPUs (zero expert streaming on slow PCIe!)
    for s_idx, g in enumerate(static_gpus):
        dt = _stage_dtype(g)
        budget = max(0, g.free_vram_bytes - vram_reserve_bytes)
        used = gpu_embed_bytes if g.index == embed_dev else 0
        max_stage_layers = n_layers
        if balance_pipeline_compute and not force_stream_on_fast_gpu and len(ordered_gpus) > 1:
            share = _eff_layer_speed(g) / max(1e-6, total_eff_speed)
            max_stage_layers = max(1, int(round(n_layers * share)))
        st = StagePlan(
            stage_idx=s_idx,
            device_index=g.index,
            compute_dtype=dt,
            vram_budget_bytes=budget,
        )
        while next_layer < n_layers and len(st.layer_indices) < max_stage_layers:
            info = layer_sizes[next_layer]
            # Leave at least 1 layer for the fast GPU stage so head stage owns real compute.
            if next_layer == n_layers - 1:
                break
            layer_vram = (
                info.dense_bytes
                + info.frozen_expert_bytes
                + int(info.trainable_lora_bytes * (1.0 + optimizer_bytes_per_lora_byte))
            )
            if used + layer_vram <= budget:
                st.layer_indices.append(info.layer_idx)
                st.resident_expert_layers.append(info.layer_idx)
                assignments.append(
                    LayerAssignment(
                        layer_idx=info.layer_idx,
                        device_index=g.index,
                        compute_dtype=dt,
                        stream_experts=False,
                        dense_bytes=info.dense_bytes,
                        frozen_expert_bytes=info.frozen_expert_bytes,
                        trainable_lora_bytes=info.trainable_lora_bytes,
                    )
                )
                used += layer_vram
                next_layer += 1
            else:
                break
        st.estimated_vram_bytes = used
        if st.layer_indices or g.index == embed_dev:
            stages.append(st)

    # 2. Assign ALL remaining layers to the Fast Streaming GPU (resident + double-buffered ring!)
    rem_infos = list(layer_sizes[next_layer:])
    fg_dt = _stage_dtype(fast_gpu)
    fg_budget = max(0, fast_gpu.free_vram_bytes - head_vram_reserve_bytes)
    fg_base_used = head_bytes + (gpu_embed_bytes if fast_gpu.index == embed_dev else 0)

    # Mandatory resident bytes on fast GPU: dense backbone + trainable LoRA + optimizer states for all rem layers
    dense_and_lora_bytes = sum(
        info.dense_bytes + int(info.trainable_lora_bytes * (1.0 + optimizer_bytes_per_lora_byte))
        for info in rem_infos
    )
    all_rem_exp_bytes = sum(info.frozen_expert_bytes for info in rem_infos)
    max_exp_bytes = max((info.frozen_expert_bytes for info in rem_infos), default=0)

    fg_stage = StagePlan(
        stage_idx=len(stages),
        device_index=fast_gpu.index,
        compute_dtype=fg_dt,
        layer_indices=[info.layer_idx for info in rem_infos],
        vram_budget_bytes=fg_budget,
    )

    fits_all_resident = (
        not force_stream_on_fast_gpu
        and (fg_base_used + dense_and_lora_bytes + all_rem_exp_bytes <= fg_budget)
    )

    pinned_host_bytes = 0
    if fits_all_resident or max_exp_bytes == 0:
        for info in rem_infos:
            fg_stage.resident_expert_layers.append(info.layer_idx)
            assignments.append(
                LayerAssignment(
                    layer_idx=info.layer_idx,
                    device_index=fast_gpu.index,
                    compute_dtype=fg_dt,
                    stream_experts=False,
                    dense_bytes=info.dense_bytes,
                    frozen_expert_bytes=info.frozen_expert_bytes,
                    trainable_lora_bytes=info.trainable_lora_bytes,
                )
            )
        fg_stage.estimated_vram_bytes = fg_base_used + dense_and_lora_bytes + all_rem_exp_bytes
    else:
        # Allocate 2-slot ping-pong staging ring for double-buffered async H2D streaming!
        eff_slots = max(2, ring_slots)
        ring_bytes = eff_slots * max_exp_bytes
        fg_stage.ring_slots = eff_slots
        fg_stage.ring_slot_bytes = max_exp_bytes
        used = fg_base_used + dense_and_lora_bytes + ring_bytes

        # Pin as many early layers of this stage statically in leftover slack VRAM as fit
        # (unless force_stream_on_fast_gpu is True), and stream the overflow layers!
        for info in rem_infos:
            can_pin = (
                not force_stream_on_fast_gpu
                and info.frozen_expert_bytes > 0
                and (used + info.frozen_expert_bytes <= fg_budget)
            )
            if can_pin:
                fg_stage.resident_expert_layers.append(info.layer_idx)
                used += info.frozen_expert_bytes
                stream_flag = False
            else:
                if info.frozen_expert_bytes > 0:
                    fg_stage.streamed_expert_layers.append(info.layer_idx)
                    pinned_host_bytes += info.frozen_expert_bytes
                    stream_flag = True
                else:
                    fg_stage.resident_expert_layers.append(info.layer_idx)
                    stream_flag = False

            assignments.append(
                LayerAssignment(
                    layer_idx=info.layer_idx,
                    device_index=fast_gpu.index,
                    compute_dtype=fg_dt,
                    stream_experts=stream_flag,
                    dense_bytes=info.dense_bytes,
                    frozen_expert_bytes=info.frozen_expert_bytes,
                    trainable_lora_bytes=info.trainable_lora_bytes,
                )
            )
        fg_stage.estimated_vram_bytes = used

    stages.append(fg_stage)
    assignments.sort(key=lambda a: a.layer_idx)

    return PlacementPlan(
        rig=rig,
        stages=stages,
        layers=assignments,
        embed_device_index=embed_dev,
        head_device_index=head_dev,
        head_dtype=fg_dt,
        pinned_host_bytes_needed=pinned_host_bytes,
        embed_on_cpu=embed_on_cpu,
    )
