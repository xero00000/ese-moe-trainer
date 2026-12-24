"""Asymmetric multi-GPU Layer-Major Pipeline Engine with Double-Buffered Frozen-Expert Streaming.

Core Compute Multipliers:
  1. Layer-Major Sweeps: amortize every frozen-expert PCIe H2D fetch across all microbatches in a
     wave while keeping streaming expert VRAM O(ring_slots * 1 layer).
  2. Auto-Tiered Zero-Stall Checkpoints:
       - Fast-PCIe GPUs (e.g., Gen4 x16): reusable pinned host slab + async D2H/H2D lookahead
         prefetch on a dedicated CUDA copy stream (zero blocking `.to("cpu")` stalls).
       - Slow-PCIe GPUs (e.g., PCIe x1/x4): fused Triton Group-64 INT8 (1.94x) / INT4 (3.76x)
         on-VRAM activation compression so zero checkpoint bytes ever cross slow PCIe links.
  3. Microbatch Stacking (`fwd_batch_size`, `bwd_batch_size`): packs compatible microbatches into
     batched layer calls, amortizing 256-expert `IQ4_XS` MoE dequantization and kernel launch
     overhead by 2-3x per microbatch.
  4. Concurrent Multi-GPU Wave-Pipelined 1F1B (`pipeline_waves > 1`): overlaps all GPU stages in
     parallel with strict BWD-over-FWD priority scheduling, eliminating the inter-GPU serial
     bubble while keeping in-flight checkpoint memory bounded to O(S - stage_idx) waves.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any, Callable, Literal, Sequence

import torch
import torch.nn as nn

from .ckpt_compress import (
    AsyncPinnedCheckpointPool,
    CkptFormat,
    CompressedActivation,
    PinnedOffloadHandle,
    compress_activation,
    decompress_activation,
)
from .fast_kernels import (
    clear_moe_stash_mode,
    ensure_gguf_triton_kernels,
    get_gguf_kernel_backend_status,
    get_moe_stash_stats,
    install_fast_gguf_grouped_mm,
    install_fused_frozen_moe_recompute_skip,
    set_moe_stash_mode,
)
from .model_adapter import BaseMoEAdapter, PreparedMicrobatch
from .planner import PlacementPlan, StagePlan
from .streamer import FrozenExpertStreamer


CkptPolicy = Literal["auto", "raw", "int8", "int4"]


def clip_grad_norm_multi_device_(
    params: Sequence[nn.Parameter],
    max_norm: float,
) -> float:
    """Compute exact global FP32 L2 grad norm across heterogeneous GPUs and clip in-place.

    Uses fused `torch._foreach_norm(..., dtype=torch.float32)` and `torch._foreach_mul_` grouped
    per `(device, dtype)` so each GPU executes 1 fused norm launch + 1 scalar sync instead of
    hundreds of per-parameter `.item()` blocking synchronizations.
    """
    groups: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for p in params:
        if p.grad is None:
            continue
        g = p.grad.detach()
        groups.setdefault((g.device, g.dtype), []).append(g)
    if not groups:
        return 0.0

    per_device_sq: dict[torch.device, list[torch.Tensor]] = {}
    for (dev, _dt), grads in groups.items():
        if dev.type == "cuda":
            with torch.cuda.device(dev):
                norms = torch._foreach_norm(grads, 2.0, dtype=torch.float32)
                sq = torch.stack(norms).pow(2).sum()
        else:
            norms = torch._foreach_norm(grads, 2.0, dtype=torch.float32)
            sq = torch.stack(norms).pow(2).sum()
        per_device_sq.setdefault(dev, []).append(sq)

    dev_scalars: list[torch.Tensor] = []
    for dev, sq_list in per_device_sq.items():
        if len(sq_list) == 1:
            dev_scalars.append(sq_list[0])
        elif dev.type == "cuda":
            with torch.cuda.device(dev):
                dev_scalars.append(torch.stack(sq_list).sum())
        else:
            dev_scalars.append(torch.stack(sq_list).sum())

    total_norm = sum(float(s.item()) for s in dev_scalars) ** 0.5
    if max_norm > 0.0 and total_norm > max_norm:
        clip_coef = float(max_norm / (total_norm + 1e-6))
        for (dev, _dt), grads in groups.items():
            if dev.type == "cuda":
                with torch.cuda.device(dev):
                    torch._foreach_mul_(grads, clip_coef)
            else:
                torch._foreach_mul_(grads, clip_coef)
    return float(total_norm)


@dataclass
class StepMetrics:
    loss: float
    num_microbatches: int
    total_tokens: int
    step_time_s: float
    fwd_time_s: float
    head_time_s: float
    bwd_time_s: float
    opt_time_s: float
    tokens_per_sec: float
    h2d_fetches: int
    h2d_gib: float
    h2d_gpu_ms: float
    grad_norm: float
    peak_vram_gib_by_gpu: dict[int, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


def _move_tree(obj: Any, device: torch.device, float_dtype: torch.dtype | None = None) -> Any:
    if isinstance(obj, torch.Tensor):
        nb = obj.device == device
        if float_dtype is not None and obj.is_floating_point():
            return obj.to(device=device, dtype=float_dtype, non_blocking=nb)
        return obj.to(device=device, non_blocking=nb)
    if isinstance(obj, tuple):
        return tuple(_move_tree(x, device, float_dtype) for x in obj)
    if isinstance(obj, list):
        return [_move_tree(x, device, float_dtype) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tree(v, device, float_dtype) for k, v in obj.items()}
    return obj


def _can_stack_values(vals: Sequence[Any]) -> bool:
    """Return True if a list of per-microbatch tensor/tree values can be concatenated on dim 0."""
    first = vals[0]
    if first is None:
        return all(v is None for v in vals)
    if isinstance(first, torch.Tensor):
        if first.ndim == 0:
            return False
        ref_tail = first.shape[1:]
        ref_dt = first.dtype
        ref_dev = first.device
        return all(
            isinstance(v, torch.Tensor)
            and v.ndim == first.ndim
            and v.shape[1:] == ref_tail
            and v.dtype == ref_dt
            and v.device == ref_dev
            for v in vals
        )
    if isinstance(first, (tuple, list)):
        n = len(first)
        if not all(isinstance(v, type(first)) and len(v) == n for v in vals):
            return False
        return all(_can_stack_values([v[i] for v in vals]) for i in range(n))
    if isinstance(first, (int, float, bool, str)):
        return all(v == first for v in vals)
    return False


def _stack_values(vals: Sequence[Any]) -> Any:
    first = vals[0]
    if first is None:
        return None
    if isinstance(first, torch.Tensor):
        return torch.cat(list(vals), dim=0)
    if isinstance(first, tuple):
        return tuple(_stack_values([v[i] for v in vals]) for i in range(len(first)))
    if isinstance(first, list):
        return [_stack_values([v[i] for v in vals]) for i in range(len(first))]
    return first


def _can_stack_kwargs(kw_list: Sequence[dict[str, Any]]) -> bool:
    if len(kw_list) <= 1:
        return True
    keys = kw_list[0].keys()
    if not all(kw.keys() == keys for kw in kw_list[1:]):
        return False
    return all(_can_stack_values([kw[k] for kw in kw_list]) for k in keys)


def _stack_kwargs(kw_list: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if len(kw_list) == 1:
        return kw_list[0]
    return {k: _stack_values([kw[k] for kw in kw_list]) for k in kw_list[0].keys()}


def _group_microbatch_indices(
    h_list: Sequence[torch.Tensor],
    kw_list: Sequence[dict[str, Any]],
    max_bs: int,
) -> list[list[int]]:
    """Greedily pack consecutive microbatches with matching shapes/kwargs up to `max_bs`."""
    n = len(h_list)
    if max_bs <= 1 or n <= 1:
        return [[i] for i in range(n)]
    groups: list[list[int]] = []
    i = 0
    while i < n:
        grp = [i]
        j = i + 1
        while j < n and len(grp) < max_bs:
            cand = grp + [j]
            if _can_stack_values([h_list[idx] for idx in cand]) and _can_stack_kwargs(
                [kw_list[idx] for idx in cand]
            ):
                grp.append(j)
                j += 1
            else:
                break
        groups.append(grp)
        i = j
    return groups


def _partition_waves(total_m: int, pipeline_waves: int, pairwise: bool) -> list[tuple[int, int]]:
    """Partition `[0, total_m)` into contiguous wave slices, preserving even pairs when `pairwise=True`."""
    if pipeline_waves <= 1:
        return [(0, total_m)]
    if pairwise:
        assert total_m % 2 == 0, f"pairwise_head_fn requires even microbatch count, got {total_m}"
        n_units = total_m // 2
        unit_size = 2
    else:
        n_units = total_m
        unit_size = 1
    w = min(int(pipeline_waves), n_units)
    if w <= 1:
        return [(0, total_m)]
    base, rem = divmod(n_units, w)
    slices: list[tuple[int, int]] = []
    cursor = 0
    for idx in range(w):
        cnt = (base + (1 if idx < rem else 0)) * unit_size
        slices.append((cursor, cursor + cnt))
        cursor += cnt
    return slices


class LayerMajorEngine:
    """Orchestrates asymmetric multi-GPU placement, double-buffered expert streaming, and exact Layer-Major autograd."""

    def __init__(
        self,
        adapter: BaseMoEAdapter,
        plan: PlacementPlan,
        *,
        offload_checkpoints_on_fast_gpu: bool = True,
        keep_checkpoints_on_slow_gpus: bool = True,
        slow_gpu_ckpt_budget_bytes: int = 512 * (1024**2),
        ckpt_compression: CkptPolicy = "auto",
        fwd_batch_size: int = 2,
        bwd_batch_size: int = 2,
        pipeline_waves: int = 4,
        stash_frozen_moe_outputs: bool = True,
        fp16_stage_grad_scale: float = 128.0,
        clamp_fp16_hidden: float = 65000.0,
    ) -> None:
        self.adapter = adapter
        self.plan = plan
        self.layers = adapter.get_decoder_layers()
        self.offload_checkpoints_on_fast_gpu = offload_checkpoints_on_fast_gpu
        self.keep_checkpoints_on_slow_gpus = keep_checkpoints_on_slow_gpus
        self.slow_gpu_ckpt_budget_bytes = int(slow_gpu_ckpt_budget_bytes)
        self.ckpt_compression: CkptPolicy = ckpt_compression
        self.fwd_batch_size = max(1, int(fwd_batch_size))
        self.bwd_batch_size = max(1, int(bwd_batch_size))
        self.pipeline_waves = max(1, int(pipeline_waves))
        self.stash_frozen_moe_outputs = bool(stash_frozen_moe_outputs)
        self.fp16_stage_grad_scale = float(fp16_stage_grad_scale)
        self.clamp_fp16_hidden = float(clamp_fp16_hidden)
        self._stage_ckpt_bytes_used: dict[int, int] = {}

        self.streamers: dict[int, FrozenExpertStreamer] = {}
        self.ckpt_pools: dict[int, AsyncPinnedCheckpointPool] = {}
        self._layer_to_stage: dict[int, StagePlan] = {}
        self._placed = False
        ensure_gguf_triton_kernels()
        install_fast_gguf_grouped_mm()
        if self.stash_frozen_moe_outputs:
            install_fused_frozen_moe_recompute_skip()
        if any(hasattr(m, "weight_packed") for m in adapter.model.modules()):
            get_gguf_kernel_backend_status(log=True)
        self._install_placement()

    def _install_placement(self) -> None:
        if self._placed:
            return
        self._placed = True

        embed_dev = torch.device(f"cuda:{self.plan.embed_device_index}")
        embed_dtype = self.plan.stages[0].compute_dtype
        embed_tbl = self.adapter.get_embed_table_module() if self.plan.embed_on_cpu else None
        for mod in self.adapter.get_embed_modules():
            if embed_tbl is not None and mod is embed_tbl:
                # Keep frozen large embedding table on CPU host RAM (0 GiB VRAM on Stage 0!)
                if any(p.is_cuda for p in mod.parameters()):
                    mod.to("cpu")
                continue
            self.adapter.move_layer_to_device(mod, embed_dev, embed_dtype)

        head_dev = torch.device(f"cuda:{self.plan.head_device_index}")
        for mod in self.adapter.get_head_modules():
            self.adapter.move_layer_to_device(mod, head_dev, self.plan.head_dtype)

        for stage in self.plan.stages:
            dev = stage.device
            self.ckpt_pools[stage.device_index] = AsyncPinnedCheckpointPool(dev)
            if stage.streamed_expert_layers:
                self.streamers[stage.device_index] = FrozenExpertStreamer(
                    device=dev,
                    ring_slots=max(2, stage.ring_slots),
                )
            streamed_set = set(stage.streamed_expert_layers)

            for l_idx in stage.layer_indices:
                self._layer_to_stage[l_idx] = stage
                layer = self.layers[l_idx]
                if l_idx in streamed_set:
                    exp_params = self.adapter.get_frozen_expert_params(layer)
                    skip_ids = {id(p) for _, _, p in exp_params}
                    self.adapter.move_layer_to_device(
                        layer, dev, stage.compute_dtype, skip_params=skip_ids
                    )
                    self.streamers[stage.device_index].register_layer(l_idx, exp_params)
                else:
                    self.adapter.move_layer_to_device(layer, dev, stage.compute_dtype)

        for streamer in self.streamers.values():
            streamer.finalize()

        for g in self.plan.rig.gpus:
            torch.cuda.empty_cache()

    def _next_streamed_in_stage(self, stage: StagePlan, pos_in_stage: int, reverse: bool = False) -> int | None:
        streamer = self.streamers.get(stage.device_index)
        if streamer is None:
            return None
        indices = stage.layer_indices
        rng = range(pos_in_stage - 1, -1, -1) if reverse else range(pos_in_stage + 1, len(indices))
        for j in rng:
            cand = indices[j]
            if streamer.has_layer(cand):
                return cand
        return None

    def _should_offload_ckpt(self, stage: StagePlan) -> bool:
        g = self.plan.rig.gpu(stage.device_index)
        if g.is_fast_pcie:
            return self.offload_checkpoints_on_fast_gpu
        return not self.keep_checkpoints_on_slow_gpus

    def _stage_ckpt_budget_bytes(self, stage: StagePlan) -> int:
        g = self.plan.rig.gpu(stage.device_index)
        slack = max(0, g.free_vram_bytes - stage.estimated_vram_bytes)
        # Keep >= 2.25 GiB headroom for stacked backward recompute + chunked MoE scratch on tight 8 GiB cards
        safe_cap = max(128 * (1024**2), slack - int(2.25 * (1024**3)))
        return min(self.slow_gpu_ckpt_budget_bytes, safe_cap)

    def _choose_slow_ckpt_fmt(self, stage: StagePlan, sample_nbytes: int, expected_live_ckpts: int) -> CkptFormat:
        if self.ckpt_compression != "auto":
            return self.ckpt_compression
        budget = self._stage_ckpt_budget_bytes(stage)
        n = max(1, int(expected_live_ckpts))
        if sample_nbytes * n <= budget:
            return "raw"
        # Group-64 INT8 = 1 byte/elem + 2 bytes/64 elems (~0.516x fp16/bf16)
        if int(sample_nbytes * 0.53) * n <= budget:
            return "int8"
        # Group-64 INT4 = 0.5 byte/elem + 2 bytes/64 elems (~0.266x fp16/bf16)
        return "int4"

    def _save_ckpt(
        self,
        x: torch.Tensor,
        stage: StagePlan,
        *,
        slow_fmt: CkptFormat = "raw",
    ) -> PinnedOffloadHandle | CompressedActivation | torch.Tensor:
        pool = self.ckpt_pools[stage.device_index]
        if self._should_offload_ckpt(stage):
            return pool.save_async(x)

        budget = self._stage_ckpt_budget_bytes(stage)
        if slow_fmt == "raw":
            nbytes = x.numel() * x.element_size()
            used = self._stage_ckpt_bytes_used.get(stage.device_index, 0)
            if used + nbytes <= budget:
                self._stage_ckpt_bytes_used[stage.device_index] = used + nbytes
                return x.detach()
            return pool.save_async(x)

        comp = compress_activation(x, fmt=slow_fmt)
        used = self._stage_ckpt_bytes_used.get(stage.device_index, 0)
        if used + comp.nbytes <= budget:
            self._stage_ckpt_bytes_used[stage.device_index] = used + comp.nbytes
            return comp
        del comp
        return pool.save_async(x)

    def _prefetch_ckpt_list(self, stage: StagePlan, ckpts: Sequence[Any]) -> None:
        pool = self.ckpt_pools[stage.device_index]
        dt = stage.compute_dtype
        for c in ckpts:
            if isinstance(c, PinnedOffloadHandle):
                pool.prefetch_async(c, dtype=dt)

    def _load_and_release_ckpt(self, stage: StagePlan, ckpt: Any, dtype: torch.dtype) -> torch.Tensor:
        if isinstance(ckpt, PinnedOffloadHandle):
            return self.ckpt_pools[stage.device_index].load(ckpt, dtype=dtype)
        if isinstance(ckpt, CompressedActivation):
            used = self._stage_ckpt_bytes_used.get(stage.device_index, 0)
            self._stage_ckpt_bytes_used[stage.device_index] = max(0, used - ckpt.nbytes)
            return decompress_activation(ckpt, device=stage.device, dtype=dtype)
        if isinstance(ckpt, torch.Tensor):
            if ckpt.is_cuda:
                used = self._stage_ckpt_bytes_used.get(stage.device_index, 0)
                self._stage_ckpt_bytes_used[stage.device_index] = max(
                    0, used - ckpt.numel() * ckpt.element_size()
                )
            return ckpt.to(device=stage.device, dtype=dtype, non_blocking=False)
        raise TypeError(f"Unsupported checkpoint object: {type(ckpt)}")

    def _discard_ckpt(self, stage: StagePlan, ckpt: Any) -> None:
        if isinstance(ckpt, PinnedOffloadHandle):
            self.ckpt_pools[stage.device_index].release(ckpt)
        elif isinstance(ckpt, CompressedActivation):
            used = self._stage_ckpt_bytes_used.get(stage.device_index, 0)
            self._stage_ckpt_bytes_used[stage.device_index] = max(0, used - ckpt.nbytes)
        elif isinstance(ckpt, torch.Tensor) and ckpt.is_cuda:
            used = self._stage_ckpt_bytes_used.get(stage.device_index, 0)
            self._stage_ckpt_bytes_used[stage.device_index] = max(
                0, used - ckpt.numel() * ckpt.element_size()
            )

    def _run_stage_forward(
        self,
        stage: StagePlan,
        h_list: list[torch.Tensor],
        base_kwargs_list: list[dict[str, Any]],
        *,
        save_checkpoints: bool,
        expected_live_waves: int = 1,
    ) -> tuple[list[torch.Tensor], list[dict[str, Any]], tuple[dict[int, list[Any]], dict[int, list[Any]]], str]:
        """Run one forward sweep of `stage` over `h_list` with microbatch stacking & tiered ckpts."""
        dev = stage.device
        dt = stage.compute_dtype
        streamer = self.streamers.get(stage.device_index)
        n_mbs = len(h_list)

        with torch.cuda.device(dev):
            h_cur = [h.to(device=dev, dtype=dt, non_blocking=False) for h in h_list]
            if dt == torch.float16:
                h_cur = [torch.clamp(h, -self.clamp_fp16_hidden, self.clamp_fp16_hidden) for h in h_cur]
            st_kwargs = [_move_tree(kw, dev, dt) for kw in base_kwargs_list]

            if streamer is not None and stage.streamed_expert_layers:
                streamer.prefetch(stage.streamed_expert_layers[0])

            ckpt_fmt_label = "none"
            slow_fmt: CkptFormat = "raw"
            if save_checkpoints:
                if self._should_offload_ckpt(stage):
                    ckpt_fmt_label = "pinned_async"
                else:
                    sample_b = h_cur[0].numel() * h_cur[0].element_size() if h_cur else 0
                    if self.stash_frozen_moe_outputs:
                        sample_b = int(sample_b * 1.25)
                    expected_ckpts = len(stage.layer_indices) * n_mbs * max(1, expected_live_waves)
                    slow_fmt = self._choose_slow_ckpt_fmt(stage, sample_b, expected_ckpts)
                    ckpt_fmt_label = slow_fmt

            saved_inputs: dict[int, list[Any]] = {}
            saved_moe: dict[int, list[Any]] = {}
            gpu_gib = self.plan.rig.gpu(stage.device_index).total_vram_bytes / float(1024**3)
            seq_len = int(h_cur[0].shape[1]) if (h_cur and h_cur[0].ndim >= 2) else 1
            eff_fwd_bs = self.fwd_batch_size
            if gpu_gib < 9.0 and seq_len > 0:
                eff_fwd_bs = min(eff_fwd_bs, max(1, 4096 // seq_len))
            groups = _group_microbatch_indices(h_cur, st_kwargs, eff_fwd_bs)
            stacked_kwargs = [_stack_kwargs([st_kwargs[m] for m in grp]) for grp in groups]
            do_stash_moe = bool(save_checkpoints and self.stash_frozen_moe_outputs)

            for pos, l_idx in enumerate(stage.layer_indices):
                layer = self.layers[l_idx]
                is_streamed = streamer is not None and streamer.has_layer(l_idx)
                if is_streamed:
                    streamer.acquire(l_idx)
                    nxt = self._next_streamed_in_stage(stage, pos, reverse=False)
                    if nxt is not None:
                        streamer.prefetch(nxt)

                if save_checkpoints:
                    saved_inputs[l_idx] = [
                        self._save_ckpt(h_cur[m], stage, slow_fmt=slow_fmt) for m in range(n_mbs)
                    ]

                layer_moe_ckpts: list[Any] | None = [None] * n_mbs if do_stash_moe else None
                any_moe_stashed = False

                with torch.amp.autocast("cuda", dtype=dt):
                    for grp, kw_cat in zip(groups, stacked_kwargs):
                        moe_sink: list[torch.Tensor] | None = [] if do_stash_moe else None
                        if do_stash_moe:
                            set_moe_stash_mode("record", sink=moe_sink)
                        try:
                            if len(grp) == 1:
                                m = grp[0]
                                b_sz, t_sz = int(h_cur[m].shape[0]), int(h_cur[m].shape[1])
                                out_m = self.adapter.forward_layer(layer, l_idx, h_cur[m], kw_cat)
                                if dt == torch.float16:
                                    out_m = torch.clamp(out_m, -self.clamp_fp16_hidden, self.clamp_fp16_hidden)
                                h_cur[m] = out_m
                                if moe_sink and len(moe_sink) == 1 and layer_moe_ckpts is not None:
                                    mo = moe_sink[0].reshape(b_sz, t_sz, -1)
                                    layer_moe_ckpts[m] = self._save_ckpt(mo, stage, slow_fmt=slow_fmt)
                                    any_moe_stashed = True
                            else:
                                sizes = [int(h_cur[m].shape[0]) for m in grp]
                                t_sz = int(h_cur[grp[0]].shape[1])
                                h_cat = torch.cat([h_cur[m] for m in grp], dim=0)
                                out_cat = self.adapter.forward_layer(layer, l_idx, h_cat, kw_cat)
                                if dt == torch.float16:
                                    out_cat = torch.clamp(
                                        out_cat, -self.clamp_fp16_hidden, self.clamp_fp16_hidden
                                    )
                                outs = out_cat.split(sizes, dim=0)
                                for m, o_m in zip(grp, outs):
                                    h_cur[m] = o_m
                                if moe_sink and len(moe_sink) == 1 and layer_moe_ckpts is not None:
                                    mo_parts = moe_sink[0].reshape(sum(sizes), t_sz, -1).split(sizes, dim=0)
                                    for m, mp in zip(grp, mo_parts):
                                        layer_moe_ckpts[m] = self._save_ckpt(mp, stage, slow_fmt=slow_fmt)
                                    any_moe_stashed = True
                                del h_cat, out_cat
                        finally:
                            if do_stash_moe:
                                clear_moe_stash_mode()

                if any_moe_stashed and layer_moe_ckpts is not None:
                    saved_moe[l_idx] = layer_moe_ckpts

                if is_streamed:
                    streamer.release(l_idx)

        return h_cur, st_kwargs, (saved_inputs, saved_moe), ckpt_fmt_label

    def _run_stage_backward(
        self,
        stage: StagePlan,
        grad_h_list: list[torch.Tensor],
        st_kwargs: list[dict[str, Any]],
        saved_bundle: tuple[dict[int, list[Any]], dict[int, list[Any]]],
    ) -> list[torch.Tensor]:
        """Run one reverse recompute backward sweep of `stage` with lookahead prefetch & stacking."""
        dev = stage.device
        dt = stage.compute_dtype
        streamer = self.streamers.get(stage.device_index)
        n_mbs = len(grad_h_list)
        saved_inputs, saved_moe = saved_bundle

        with torch.cuda.device(dev):
            cur_grads = [g.to(device=dev, dtype=dt, non_blocking=False) for g in grad_h_list]

            if streamer is not None and stage.streamed_expert_layers:
                streamer.prefetch(stage.streamed_expert_layers[-1])

            # Prime H2D prefetch of the very last layer's checkpoints immediately!
            if stage.layer_indices:
                last_l = stage.layer_indices[-1]
                if last_l in saved_inputs:
                    self._prefetch_ckpt_list(stage, saved_inputs[last_l])
                if last_l in saved_moe:
                    self._prefetch_ckpt_list(stage, saved_moe[last_l])

            use_local_scale = (dt == torch.float16) and (self.fp16_stage_grad_scale > 1.0)
            gscale = self.fp16_stage_grad_scale if use_local_scale else 1.0

            gpu_prof = self.plan.rig.gpu(stage.device_index)
            gpu_gib = gpu_prof.total_vram_bytes / float(1024**3)
            slack_gib = (gpu_prof.free_vram_bytes - stage.estimated_vram_bytes) / float(1024**3)
            seq_len = int(cur_grads[0].shape[1]) if (cur_grads and cur_grads[0].ndim >= 2) else 1
            eff_bwd_bs = self.bwd_batch_size
            # Cap backward stacking to 2048 tokens on tight <9 GiB GPUs (e.g. Turing GDN / 8 GiB bwd spike).
            if gpu_gib < 9.0 and slack_gib < 3.2 and seq_len > 0:
                if gpu_prof.cc_major < 8 or slack_gib < 2.6:
                    eff_bwd_bs = min(eff_bwd_bs, max(1, 2048 // seq_len))
            groups = _group_microbatch_indices(cur_grads, st_kwargs, eff_bwd_bs)
            stacked_kwargs = [_stack_kwargs([st_kwargs[m] for m in grp]) for grp in groups]

            for pos in range(len(stage.layer_indices) - 1, -1, -1):
                l_idx = stage.layer_indices[pos]
                layer = self.layers[l_idx]
                is_streamed = streamer is not None and streamer.has_layer(l_idx)

                if is_streamed:
                    streamer.acquire(l_idx)
                    prev_s = self._next_streamed_in_stage(stage, pos, reverse=True)
                    if prev_s is not None:
                        streamer.prefetch(prev_s)

                # Lookahead prefetch previous layer's pinned checkpoints overlapped with THIS layer's BWD!
                if pos > 0:
                    prev_l = stage.layer_indices[pos - 1]
                    if prev_l in saved_inputs:
                        self._prefetch_ckpt_list(stage, saved_inputs[prev_l])
                    if prev_l in saved_moe:
                        self._prefetch_ckpt_list(stage, saved_moe[prev_l])

                ckpts = saved_inputs.pop(l_idx)
                moe_ckpts = saved_moe.pop(l_idx, None)

                layer_train_params = [p for p in layer.parameters() if p.requires_grad]
                prev_grads = None
                if use_local_scale and layer_train_params:
                    prev_grads = [
                        p.grad.clone() if p.grad is not None else None for p in layer_train_params
                    ]
                    for p in layer_train_params:
                        p.grad = None

                next_grad_h: list[torch.Tensor | None] = [None] * n_mbs
                for grp, kw_cat in zip(groups, stacked_kwargs):
                    stashed_moe: torch.Tensor | None = None
                    if moe_ckpts is not None and all(moe_ckpts[m] is not None for m in grp):
                        m_parts = []
                        for m in grp:
                            m_parts.append(self._load_and_release_ckpt(stage, moe_ckpts[m], dt))
                            moe_ckpts[m] = None
                        stashed_moe = (
                            m_parts[0].reshape(-1, m_parts[0].shape[-1])
                            if len(m_parts) == 1
                            else torch.cat(m_parts, dim=0).reshape(-1, m_parts[0].shape[-1])
                        )
                        del m_parts

                    if len(grp) == 1:
                        m = grp[0]
                        xm = (
                            self._load_and_release_ckpt(stage, ckpts[m], dt)
                            .detach()
                            .requires_grad_(True)
                        )
                        ckpts[m] = None
                        if stashed_moe is not None:
                            set_moe_stash_mode("replay", stashed_out=stashed_moe)
                        try:
                            with torch.amp.autocast("cuda", dtype=dt):
                                ym = self.adapter.forward_layer(layer, l_idx, xm, kw_cat)
                                if dt == torch.float16:
                                    ym = torch.clamp(ym, -self.clamp_fp16_hidden, self.clamp_fp16_hidden)
                        finally:
                            if stashed_moe is not None:
                                clear_moe_stash_mode()
                                del stashed_moe
                        dy = cur_grads[m]
                        if use_local_scale:
                            dy = (dy.float() * gscale).to(ym.dtype)
                        else:
                            dy = dy.to(ym.dtype)
                        torch.autograd.backward(ym, dy)
                        assert xm.grad is not None, f"Layer {l_idx} backward produced None grad."
                        gx = xm.grad.detach()
                        if use_local_scale:
                            gx = (gx.float() / gscale).to(dt)
                        next_grad_h[m] = gx
                        del xm, ym, dy
                    else:
                        x_parts = []
                        for m in grp:
                            x_parts.append(self._load_and_release_ckpt(stage, ckpts[m], dt))
                            ckpts[m] = None
                        sizes = [xp.shape[0] for xp in x_parts]
                        xm = torch.cat(x_parts, dim=0).detach().requires_grad_(True)
                        del x_parts
                        if stashed_moe is not None:
                            set_moe_stash_mode("replay", stashed_out=stashed_moe)
                        try:
                            with torch.amp.autocast("cuda", dtype=dt):
                                ym = self.adapter.forward_layer(layer, l_idx, xm, kw_cat)
                                if dt == torch.float16:
                                    ym = torch.clamp(ym, -self.clamp_fp16_hidden, self.clamp_fp16_hidden)
                        finally:
                            if stashed_moe is not None:
                                clear_moe_stash_mode()
                                del stashed_moe
                        dy = torch.cat([cur_grads[m] for m in grp], dim=0)
                        if use_local_scale:
                            dy = (dy.float() * gscale).to(ym.dtype)
                        else:
                            dy = dy.to(ym.dtype)
                        torch.autograd.backward(ym, dy)
                        assert xm.grad is not None, f"Layer {l_idx} backward produced None grad."
                        gx_all = xm.grad.detach()
                        if use_local_scale:
                            gx_all = (gx_all.float() / gscale).to(dt)
                        for m, g_part in zip(grp, gx_all.split(sizes, dim=0)):
                            next_grad_h[m] = g_part
                        del xm, ym, dy, gx_all

                if moe_ckpts is not None:
                    for mc in moe_ckpts:
                        if mc is not None:
                            self._discard_ckpt(stage, mc)
                    del moe_ckpts

                if use_local_scale and layer_train_params:
                    assert prev_grads is not None
                    for p, pg in zip(layer_train_params, prev_grads):
                        if p.grad is not None:
                            g_unscaled = p.grad.detach().float() / gscale
                            if pg is not None:
                                g_unscaled.add_(pg.detach().float())
                            p.grad.copy_(g_unscaled.to(p.grad.dtype))
                        elif pg is not None:
                            p.grad = pg
                    del prev_grads

                cur_grads = [g for g in next_grad_h if g is not None]
                del ckpts

                if is_streamed:
                    streamer.release(l_idx)

        return cur_grads

    def _run_head_wave(
        self,
        h_wave: list[torch.Tensor],
        mb_wave: Sequence[dict[str, Any]],
        total_m: int,
        loss_fn: Callable[[torch.Tensor, nn.Module, dict[str, Any]], tuple[torch.Tensor, int, dict[str, Any]]] | None,
        pairwise_head_fn: Callable[
            [list[torch.Tensor], nn.Module, Sequence[dict[str, Any]], Callable[[torch.Tensor], torch.Tensor], torch.device, torch.dtype],
            tuple[list[torch.Tensor], float, int, dict[str, Any]],
        ] | None,
    ) -> tuple[list[torch.Tensor], float, int, dict[str, Any]]:
        """Run Head forward+backward for one wave with exact global `1 / total_m` gradient scaling."""
        head_dev = torch.device(f"cuda:{self.plan.head_device_index}")
        head_dt = self.plan.head_dtype
        lm_head = self.adapter.get_lm_head()
        n_w = len(h_wave)
        wave_weight = float(n_w) / float(total_m)

        grad_h_wave: list[torch.Tensor] = []
        loss_sum = 0.0
        tok_sum = 0
        extra_weighted: dict[str, Any] = {}

        with torch.cuda.device(head_dev):
            if pairwise_head_fn is not None:
                # Snapshot trainable head-module grads (e.g. Qwen4 hyper_connection_mixer LoRA)
                # so per-wave pairwise_head_fn grads are scaled by `wave_weight = n_w / total_m`!
                head_train_params: list[nn.Parameter] = []
                prev_head_grads: list[torch.Tensor | None] = []
                need_scale = abs(wave_weight - 1.0) > 1e-12
                if need_scale:
                    seen_ids: set[int] = set()
                    for mod in self.adapter.get_head_modules():
                        for p in mod.parameters():
                            if p.requires_grad and id(p) not in seen_ids:
                                seen_ids.add(id(p))
                                head_train_params.append(p)
                    for p in head_train_params:
                        prev_head_grads.append(p.grad.clone() if p.grad is not None else None)
                        p.grad = None

                grad_h_wave, loss_avg, tok_sum, extra_wave = pairwise_head_fn(
                    h_wave, lm_head, mb_wave, self.adapter.apply_final_norm, head_dev, head_dt
                )
                if need_scale:
                    grad_h_wave = [g * wave_weight for g in grad_h_wave]
                    for p, pg in zip(head_train_params, prev_head_grads):
                        if p.grad is not None:
                            g_sc = p.grad.detach().float() * wave_weight
                            if pg is not None:
                                g_sc.add_(pg.detach().float())
                            p.grad.copy_(g_sc.to(p.grad.dtype))
                        elif pg is not None:
                            p.grad = pg
                    del prev_head_grads

                loss_sum = loss_avg * float(n_w)
                for k, v in extra_wave.items():
                    if isinstance(v, (int, float)):
                        extra_weighted[k] = float(v) * wave_weight
            else:
                assert loss_fn is not None, "Either loss_fn or pairwise_head_fn must be supplied."
                for m in range(n_w):
                    hm = h_wave[m].to(device=head_dev, dtype=head_dt).detach().requires_grad_(True)
                    with torch.amp.autocast("cuda", dtype=head_dt):
                        normed = self.adapter.apply_final_norm(hm)
                        loss_m, n_tok_m, extra_m = loss_fn(normed, lm_head, mb_wave[m])
                    scaled_loss = loss_m / float(total_m)
                    scaled_loss.backward()
                    assert hm.grad is not None, "Head backward produced None gradient for hidden_states."
                    grad_h_wave.append(hm.grad.detach())
                    loss_sum += float(loss_m.detach().item())
                    tok_sum += int(n_tok_m)
                    for k, v in extra_m.items():
                        if isinstance(v, (int, float)):
                            extra_weighted[k] = extra_weighted.get(k, 0.0) + float(v) / float(total_m)
                    del hm, normed, loss_m, scaled_loss

        return grad_h_wave, loss_sum, tok_sum, extra_weighted

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.adapter.model.parameters() if p.requires_grad]

    def clip_grad_norm_(self, max_norm: float) -> float:
        """Compute exact global L2 grad norm across heterogeneous GPUs and clip in-place."""
        return clip_grad_norm_multi_device_(self.trainable_parameters(), max_norm)

    def _forward_backward_pipelined(
        self,
        microbatches: Sequence[dict[str, Any]],
        wave_slices: list[tuple[int, int]],
        loss_fn: Callable[[torch.Tensor, nn.Module, dict[str, Any]], tuple[torch.Tensor, int, dict[str, Any]]] | None,
        pairwise_head_fn: Callable[
            [list[torch.Tensor], nn.Module, Sequence[dict[str, Any]], Callable[[torch.Tensor], torch.Tensor], torch.device, torch.dtype],
            tuple[list[torch.Tensor], float, int, dict[str, Any]],
        ] | None,
    ) -> tuple[float, int, float, float, float, dict[str, Any]]:
        """Execute concurrent multi-GPU 1F1B wave-pipelined forward + head + backward."""
        M = len(microbatches)
        W = len(wave_slices)
        S = len(self.plan.stages)
        assert S >= 2 and W >= 2

        embed_dev = torch.device(f"cuda:{self.plan.embed_device_index}")
        embed_dtype = self.plan.stages[0].compute_dtype
        embed_on_stage0 = self.plan.embed_device_index == self.plan.stages[0].device_index
        head_on_last = self.plan.head_device_index == self.plan.stages[-1].device_index

        # Pre-embed on main thread only if embed_dev != stage 0 (rare); otherwise Stage 0 embeds per-wave!
        pre_embedded: list[tuple[list[torch.Tensor], list[dict[str, Any]]] | None] = [None] * W
        if not embed_on_stage0:
            with torch.no_grad(), torch.cuda.device(embed_dev):
                for w_id, (a, b) in enumerate(wave_slices):
                    hs, kws = [], []
                    for mb in microbatches[a:b]:
                        prep: PreparedMicrobatch = self.adapter.prepare_microbatch(mb, embed_dev, embed_dtype)
                        hs.append(prep.hidden_states)
                        kws.append(prep.layer_kwargs)
                    torch.cuda.current_stream(embed_dev).synchronize()
                    pre_embedded[w_id] = (hs, kws)

        # Per-stage thread-safe mailboxes with strict 1F1B priority (BWD before FWD)
        fwd_inboxes: list[deque[Any]] = [deque() for _ in range(S)]
        bwd_inboxes: list[deque[Any]] = [deque() for _ in range(S)]
        conds: list[threading.Condition] = [threading.Condition() for _ in range(S)]
        abort_event = threading.Event()
        errors_lock = threading.Lock()
        worker_errors: list[BaseException] = []

        # Seed Stage 0 forward queue with all wave IDs
        for w_id in range(W):
            fwd_inboxes[0].append((w_id, None, None, None))

        stage_fwd_s = [0.0] * S
        stage_bwd_s = [0.0] * S
        stage_ckpt_fmt = ["none"] * S
        head_time_acc = [0.0]
        loss_sum_box = [0.0]
        tok_sum_box = [0]
        extra_agg: dict[str, Any] = {}

        def _signal_abort(exc: BaseException) -> None:
            with errors_lock:
                worker_errors.append(exc)
            abort_event.set()
            for c in conds:
                with c:
                    c.notify_all()

        def _stage_worker(s_idx: int) -> None:
            stage = self.plan.stages[s_idx]
            dev = stage.device
            max_inflight = max(1, S - s_idx)
            saved_by_wave: dict[int, tuple[list[dict[str, Any]], tuple[dict[int, list[Any]], dict[int, list[Any]]]]] = {}
            fwd_done = 0
            bwd_done = 0

            try:
                torch.cuda.set_device(dev)
                while (fwd_done < W or bwd_done < W) and not abort_event.is_set():
                    task_kind: str | None = None
                    payload: Any = None
                    with conds[s_idx]:
                        while not abort_event.is_set():
                            if bwd_inboxes[s_idx]:
                                task_kind = "bwd"
                                payload = bwd_inboxes[s_idx].popleft()
                                break
                            if fwd_inboxes[s_idx] and len(saved_by_wave) < max_inflight:
                                task_kind = "fwd"
                                payload = fwd_inboxes[s_idx].popleft()
                                break
                            if fwd_done >= W and bwd_done >= W:
                                break
                            conds[s_idx].wait(timeout=0.05)

                    if abort_event.is_set() or task_kind is None:
                        break

                    if task_kind == "fwd":
                        w_id, h_in, kw_in, ev_in = payload
                        if ev_in is not None:
                            ev_in.synchronize()

                        tf0 = time.perf_counter()
                        with torch.no_grad():
                            if s_idx == 0:
                                a, b = wave_slices[w_id]
                                if pre_embedded[w_id] is not None:
                                    h_in, kw_in = pre_embedded[w_id]  # type: ignore[misc]
                                    pre_embedded[w_id] = None
                                else:
                                    h_in, kw_in = [], []
                                    with torch.cuda.device(dev):
                                        for mb in microbatches[a:b]:
                                            prep = self.adapter.prepare_microbatch(mb, dev, stage.compute_dtype)
                                            h_in.append(prep.hidden_states)
                                            kw_in.append(prep.layer_kwargs)

                            h_out, st_kw, saved_w, fmt_lbl = self._run_stage_forward(
                                stage,
                                h_in,
                                kw_in,
                                save_checkpoints=True,
                                expected_live_waves=min(W, max_inflight),
                            )
                            stage_ckpt_fmt[s_idx] = fmt_lbl
                        stage_fwd_s[s_idx] += time.perf_counter() - tf0
                        fwd_done += 1

                        if s_idx < S - 1:
                            saved_by_wave[w_id] = (st_kw, saved_w)
                            with torch.cuda.device(dev):
                                ev_out = torch.cuda.Event()
                                ev_out.record(torch.cuda.current_stream(dev))
                            # Pass CPU-resident/small kwargs forward; Stage s+1 moves them to its device
                            a, b = wave_slices[w_id]
                            # Keep clean copies of kw_in for downstream stages
                            with conds[s_idx + 1]:
                                fwd_inboxes[s_idx + 1].append((w_id, h_out, kw_in, ev_out))
                                conds[s_idx + 1].notify()
                        else:
                            # Last stage: run Head FWD+BWD and immediately run Stage S-1 BWD (1F1B!)
                            # Prime reverse prefetch of last streamed layer & last layer ckpts during head!
                            head_streamer = self.streamers.get(stage.device_index)
                            if head_streamer is not None and stage.streamed_expert_layers:
                                head_streamer.prefetch(stage.streamed_expert_layers[-1])
                            if stage.layer_indices:
                                last_l = stage.layer_indices[-1]
                                if last_l in saved_w[0]:
                                    self._prefetch_ckpt_list(stage, saved_w[0][last_l])
                                if last_l in saved_w[1]:
                                    self._prefetch_ckpt_list(stage, saved_w[1][last_l])

                            th0 = time.perf_counter()
                            if not head_on_last:
                                with torch.cuda.device(dev):
                                    torch.cuda.current_stream(dev).synchronize()
                            a, b = wave_slices[w_id]
                            grad_h_w, loss_w, tok_w, ex_w = self._run_head_wave(
                                h_out, microbatches[a:b], M, loss_fn, pairwise_head_fn
                            )
                            del h_out
                            head_time_acc[0] += time.perf_counter() - th0
                            loss_sum_box[0] += loss_w
                            tok_sum_box[0] += tok_w
                            for k, v in ex_w.items():
                                if isinstance(v, (int, float)):
                                    extra_agg[k] = extra_agg.get(k, 0.0) + float(v)

                            tb0 = time.perf_counter()
                            grad_prev = self._run_stage_backward(stage, grad_h_w, st_kw, saved_w)
                            del grad_h_w, st_kw, saved_w
                            stage_bwd_s[s_idx] += time.perf_counter() - tb0
                            bwd_done += 1

                            with torch.cuda.device(dev):
                                ev_bwd = torch.cuda.Event()
                                ev_bwd.record(torch.cuda.current_stream(dev))
                            with conds[s_idx - 1]:
                                bwd_inboxes[s_idx - 1].append((w_id, grad_prev, ev_bwd))
                                conds[s_idx - 1].notify()
                    else:
                        # task_kind == "bwd" (only stages 0 .. S-2 receive bwd_inbox items)
                        w_id, grad_in, ev_in = payload
                        if ev_in is not None:
                            ev_in.synchronize()

                        tb0 = time.perf_counter()
                        st_kw, saved_w = saved_by_wave.pop(w_id)
                        grad_prev = self._run_stage_backward(stage, grad_in, st_kw, saved_w)
                        del grad_in, st_kw, saved_w
                        stage_bwd_s[s_idx] += time.perf_counter() - tb0
                        bwd_done += 1

                        if s_idx > 0:
                            with torch.cuda.device(dev):
                                ev_bwd = torch.cuda.Event()
                                ev_bwd.record(torch.cuda.current_stream(dev))
                            with conds[s_idx - 1]:
                                bwd_inboxes[s_idx - 1].append((w_id, grad_prev, ev_bwd))
                                conds[s_idx - 1].notify()
                        else:
                            del grad_prev

                with torch.cuda.device(dev):
                    torch.cuda.current_stream(dev).synchronize()
            except BaseException as exc:
                _signal_abort(exc)
            finally:
                # Return any undisposed pinned handles if aborted mid-step
                for _st_kw, sw_bundle in saved_by_wave.values():
                    for sw_map in sw_bundle:
                        for ck_list in sw_map.values():
                            for ck in ck_list:
                                if ck is not None:
                                    self._discard_ckpt(stage, ck)
                saved_by_wave.clear()

        t_pipe0 = time.perf_counter()
        threads = [
            threading.Thread(target=_stage_worker, args=(s,), name=f"ese-stage-{s}", daemon=True)
            for s in range(S)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        if worker_errors:
            raise worker_errors[0]

        for g in self.plan.rig.gpus:
            torch.cuda.synchronize(g.device)
        t_pipe1 = time.perf_counter()

        extra_agg["pipeline_waves"] = W
        extra_agg["fwd_batch_size"] = self.fwd_batch_size
        extra_agg["bwd_batch_size"] = self.bwd_batch_size
        extra_agg["ckpt_formats"] = {
            self.plan.stages[s].device_index: stage_ckpt_fmt[s] for s in range(S)
        }
        extra_agg["stage_fwd_s"] = {
            self.plan.stages[s].device_index: round(stage_fwd_s[s], 3) for s in range(S)
        }
        extra_agg["stage_bwd_s"] = {
            self.plan.stages[s].device_index: round(stage_bwd_s[s], 3) for s in range(S)
        }
        pipe_wall = t_pipe1 - t_pipe0
        # Report approximate wall-time split alongside exact per-stage breakdown in extra
        max_fwd = max(stage_fwd_s) if stage_fwd_s else 0.0
        max_bwd = max(stage_bwd_s) if stage_bwd_s else 0.0
        head_s = head_time_acc[0]
        scale = pipe_wall / max(1e-9, max_fwd + head_s + max_bwd)
        return (
            loss_sum_box[0],
            tok_sum_box[0],
            max_fwd * scale,
            head_s * scale,
            max_bwd * scale,
            extra_agg,
        )

    def forward_backward_step(
        self,
        microbatches: Sequence[dict[str, Any]],
        loss_fn: Callable[[torch.Tensor, nn.Module, dict[str, Any]], tuple[torch.Tensor, int, dict[str, Any]]] | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        *,
        pairwise_head_fn: Callable[
            [list[torch.Tensor], nn.Module, Sequence[dict[str, Any]], Callable[[torch.Tensor], torch.Tensor], torch.device, torch.dtype],
            tuple[list[torch.Tensor], float, int, dict[str, Any]],
        ] | None = None,
        wave_head_fn: Callable[
            [list[torch.Tensor], nn.Module, Sequence[dict[str, Any]], Callable[[torch.Tensor], torch.Tensor], torch.device, torch.dtype],
            tuple[list[torch.Tensor], float, int, dict[str, Any]],
        ] | None = None,
        max_grad_norm: float = 1.0,
        zero_grad: bool = True,
    ) -> StepMetrics:
        """Execute ONE exact Layer-Major multi-GPU forward + backward (+ optional optimizer) step.

        Args:
            microbatches: List of `M` microbatch dicts (each has `input_ids`, `labels` or RL fields).
            loss_fn: Callable `(final_hidden_states, lm_head, batch_dict) -> (scalar_loss, n_tokens, extra_dict)`.
            optimizer: Optional optimizer to step after gradient clipping.
        """
        M = len(microbatches)
        if M == 0:
            raise ValueError("microbatches must be non-empty.")

        t_step0 = time.perf_counter()
        moe_stats_before = get_moe_stash_stats()
        for g in self.plan.rig.gpus:
            torch.cuda.reset_peak_memory_stats(g.device)
        for st in self.streamers.values():
            st.reset_stats()

        if zero_grad and optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        elif zero_grad:
            for p in self.trainable_parameters():
                p.grad = None

        self._stage_ckpt_bytes_used.clear()
        head_wave_cb = pairwise_head_fn if pairwise_head_fn is not None else wave_head_fn
        wave_slices = _partition_waves(M, self.pipeline_waves, pairwise=(pairwise_head_fn is not None))

        if len(wave_slices) > 1 and len(self.plan.stages) > 1:
            loss_sum, total_tokens, fwd_s, head_s, bwd_s, extra_agg = self._forward_backward_pipelined(
                microbatches, wave_slices, loss_fn, head_wave_cb
            )
        else:
            # =====================================================================
            # PHASE 1: EMBEDDINGS + LAYER-MAJOR FORWARD (torch.no_grad)
            # =====================================================================
            t_fwd0 = time.perf_counter()
            embed_dev = torch.device(f"cuda:{self.plan.embed_device_index}")
            embed_dtype = self.plan.stages[0].compute_dtype

            h_list: list[torch.Tensor] = []
            base_kwargs_list: list[dict[str, Any]] = []
            with torch.no_grad(), torch.cuda.device(embed_dev):
                for mb in microbatches:
                    prep: PreparedMicrobatch = self.adapter.prepare_microbatch(mb, embed_dev, embed_dtype)
                    h_list.append(prep.hidden_states)
                    base_kwargs_list.append(prep.layer_kwargs)

            saved_inputs_by_stage: dict[int, tuple[dict[int, list[Any]], dict[int, list[Any]]]] = {}
            stage_kwargs_cache: dict[int, list[dict[str, Any]]] = {}
            ckpt_formats: dict[int, str] = {}

            with torch.no_grad():
                for stage in self.plan.stages:
                    h_list, st_kwargs, saved_s, fmt_lbl = self._run_stage_forward(
                        stage,
                        h_list,
                        base_kwargs_list,
                        save_checkpoints=True,
                        expected_live_waves=1,
                    )
                    stage_kwargs_cache[stage.stage_idx] = st_kwargs
                    saved_inputs_by_stage[stage.stage_idx] = saved_s
                    ckpt_formats[stage.device_index] = fmt_lbl

            for g in self.plan.rig.gpus:
                torch.cuda.synchronize(g.device)
            t_fwd1 = time.perf_counter()

            # =====================================================================
            # PHASE 2: FINAL NORM + CUT CROSS-ENTROPY / REINFORCE-K HEAD BACKWARD
            # =====================================================================
            t_head0 = time.perf_counter()
            head_dev = torch.device(f"cuda:{self.plan.head_device_index}")

            # Prime reverse prefetch of last streamed layer & last layer ckpts during head compute!
            head_stage = self.plan.stages[-1]
            head_streamer = self.streamers.get(head_stage.device_index)
            if head_streamer is not None and head_stage.streamed_expert_layers:
                head_streamer.prefetch(head_stage.streamed_expert_layers[-1])
            head_saved = saved_inputs_by_stage[head_stage.stage_idx]
            if head_stage.layer_indices:
                last_l = head_stage.layer_indices[-1]
                if last_l in head_saved[0]:
                    self._prefetch_ckpt_list(head_stage, head_saved[0][last_l])
                if last_l in head_saved[1]:
                    self._prefetch_ckpt_list(head_stage, head_saved[1][last_l])

            grad_h_list, loss_sum, total_tokens, extra_agg = self._run_head_wave(
                h_list, microbatches, M, loss_fn, head_wave_cb
            )
            del h_list
            torch.cuda.synchronize(head_dev)
            t_head1 = time.perf_counter()

            # =====================================================================
            # PHASE 3: REVERSE LAYER-MAJOR RECOMPUTE BACKWARD (L-1 -> 0)
            # =====================================================================
            t_bwd0 = time.perf_counter()
            for stage in reversed(self.plan.stages):
                st_kwargs = stage_kwargs_cache.pop(stage.stage_idx)
                saved_s = saved_inputs_by_stage.pop(stage.stage_idx)
                grad_h_list = self._run_stage_backward(stage, grad_h_list, st_kwargs, saved_s)

            for g in self.plan.rig.gpus:
                torch.cuda.synchronize(g.device)
            t_bwd1 = time.perf_counter()

            fwd_s = t_fwd1 - t_fwd0
            head_s = t_head1 - t_head0
            bwd_s = t_bwd1 - t_bwd0
            extra_agg["pipeline_waves"] = 1
            extra_agg["fwd_batch_size"] = self.fwd_batch_size
            extra_agg["bwd_batch_size"] = self.bwd_batch_size
            extra_agg["ckpt_formats"] = ckpt_formats

        # =====================================================================
        # PHASE 4: GLOBAL GRAD CLIP + FINITE-GRAD GUARD + OPTIMIZER STEP
        # =====================================================================
        t_opt0 = time.perf_counter()
        grad_norm = self.clip_grad_norm_(max_grad_norm)
        if not math.isfinite(grad_norm):
            # Dynamic FP16 GradScaler backoff: never poison weights on a single Turing FP16 overflow!
            for p in self.trainable_parameters():
                p.grad = None
            old_scale = float(self.fp16_stage_grad_scale)
            if old_scale > 1.0:
                self.fp16_stage_grad_scale = max(1.0, old_scale * 0.5)
            extra_agg["skipped_nonfinite_step"] = True
            print(
                f"[ESE-Train] Non-finite grad_norm={grad_norm} — skipped optimizer.step() "
                f"(fp16_stage_grad_scale {old_scale:.1f} -> {self.fp16_stage_grad_scale:.1f})",
                flush=True,
            )
        elif optimizer is not None:
            optimizer.step()
            for g in self.plan.rig.gpus:
                torch.cuda.synchronize(g.device)
        t_opt1 = time.perf_counter()

        total_s = t_opt1 - t_step0
        moe_stats_after = get_moe_stash_stats()
        extra_agg["moe_stash_recorded"] = moe_stats_after["recorded"] - moe_stats_before["recorded"]
        extra_agg["moe_stash_replayed"] = moe_stats_after["replayed"] - moe_stats_before["replayed"]
        extra_agg["grouped_mm_fast_calls"] = (
            moe_stats_after["grouped_mm_fast"] - moe_stats_before["grouped_mm_fast"]
        )
        fetches = sum(st.stats.num_fetches for st in self.streamers.values())
        h2d_bytes = sum(st.stats.total_h2d_bytes for st in self.streamers.values())
        h2d_gpu_ms = sum(st.stats.total_h2d_gpu_ms for st in self.streamers.values())
        peak_vram = {
            g.index: torch.cuda.max_memory_allocated(g.device) / (1024**3)
            for g in self.plan.rig.gpus
        }

        return StepMetrics(
            loss=loss_sum / float(M),
            num_microbatches=M,
            total_tokens=total_tokens,
            step_time_s=total_s,
            fwd_time_s=fwd_s,
            head_time_s=head_s,
            bwd_time_s=bwd_s,
            opt_time_s=t_opt1 - t_opt0,
            tokens_per_sec=(total_tokens / total_s) if total_s > 0 else 0.0,
            h2d_fetches=fetches,
            h2d_gib=h2d_bytes / (1024**3),
            h2d_gpu_ms=h2d_gpu_ms,
            grad_norm=grad_norm,
            peak_vram_gib_by_gpu=peak_vram,
            extra=extra_agg,
        )

    @torch.no_grad()
    def compute_sequence_logprobs(
        self,
        microbatches: Sequence[dict[str, Any]],
        *,
        chunk_size: int = 256,
        vocab_chunk_size: int = 16384,
    ) -> list[tuple[float, int]]:
        """Run one no-grad Layer-Major forward sweep over `microbatches` (`input_ids`, `labels`)
        to obtain exact reference FP32 sequence log-probabilities on the exact same 3-GPU engine."""
        from .loss import batched_wave_sequence_logprobs, chunked_sequence_logprob

        M = len(microbatches)
        if M == 0:
            return []

        emb_dev = torch.device(f"cuda:{self.plan.embed_device_index}")
        embed_dtype = self.plan.stages[0].compute_dtype
        h_list: list[torch.Tensor] = []
        base_kwargs_list: list[dict[str, Any]] = []
        with torch.cuda.device(emb_dev):
            for mb in microbatches:
                prep: PreparedMicrobatch = self.adapter.prepare_microbatch(mb, emb_dev, embed_dtype)
                h_list.append(prep.hidden_states.detach())
                base_kwargs_list.append(prep.layer_kwargs)

        for stage in self.plan.stages:
            h_list, _, _, _ = self._run_stage_forward(
                stage,
                h_list,
                base_kwargs_list,
                save_checkpoints=False,
            )

        head_dev = torch.device(f"cuda:{self.plan.head_device_index}")
        head_dt = self.plan.head_dtype
        lm_head = self.adapter.get_lm_head()
        out: list[tuple[float, int]] = []
        with torch.cuda.device(head_dev):
            if M > 1 and not any(p.requires_grad for p in lm_head.parameters()):
                _, lp_list, ntok_list = batched_wave_sequence_logprobs(
                    h_list,
                    lm_head,
                    [mb["labels"] for mb in microbatches],
                    self.adapter.apply_final_norm,
                    head_dev,
                    head_dt,
                    vocab_chunk_size=vocab_chunk_size,
                    requires_grad=False,
                )
                for lp, ntok in zip(lp_list, ntok_list):
                    out.append((float(lp.item()), int(ntok)))
                del lp_list
            else:
                for m in range(M):
                    hm = h_list[m].to(device=head_dev, dtype=head_dt)
                    with torch.amp.autocast("cuda", dtype=head_dt):
                        normed = self.adapter.apply_final_norm(hm)
                        lp, ntok = chunked_sequence_logprob(
                            normed,
                            lm_head,
                            microbatches[m]["labels"],
                            chunk_size=chunk_size,
                            vocab_chunk_size=vocab_chunk_size,
                        )
                    out.append((float(lp.item()), int(ntok)))
                    del hm, normed, lp
        return out
