"""Asymmetric multi-GPU Layer-Major Pipeline Engine with Double-Buffered Frozen-Expert Streaming.

Core Compute Multiplier:
  Instead of streaming offloaded frozen MoE experts `2 * M` times per optimizer step (once per
  microbatch in forward and backward), Layer-Major execution sweeps ALL `M` microbatches through
  each layer before advancing — amortizing every PCIe H2D fetch by `M`x while keeping peak
  activation VRAM O(1) (a single layer of a single microbatch) and peak streaming expert VRAM
  O(2 * 1 layer) across heterogeneous multi-GPU rigs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

from .fast_kernels import ensure_gguf_triton_kernels, get_gguf_kernel_backend_status
from .model_adapter import BaseMoEAdapter, PreparedMicrobatch
from .planner import PlacementPlan, StagePlan
from .streamer import FrozenExpertStreamer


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

    # Launch fused per-device norm kernels asynchronously across all GPUs first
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

    # Reduce to 1 scalar per device on-device before a single host sync per device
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
        if float_dtype is not None and obj.is_floating_point():
            return obj.to(device=device, dtype=float_dtype, non_blocking=True)
        return obj.to(device=device, non_blocking=True)
    if isinstance(obj, tuple):
        return tuple(_move_tree(x, device, float_dtype) for x in obj)
    if isinstance(obj, list):
        return [_move_tree(x, device, float_dtype) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tree(v, device, float_dtype) for k, v in obj.items()}
    return obj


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
        fp16_stage_grad_scale: float = 128.0,
        clamp_fp16_hidden: float = 65000.0,
    ) -> None:
        self.adapter = adapter
        self.plan = plan
        self.layers = adapter.get_decoder_layers()
        self.offload_checkpoints_on_fast_gpu = offload_checkpoints_on_fast_gpu
        self.keep_checkpoints_on_slow_gpus = keep_checkpoints_on_slow_gpus
        self.slow_gpu_ckpt_budget_bytes = int(slow_gpu_ckpt_budget_bytes)
        self.fp16_stage_grad_scale = float(fp16_stage_grad_scale)
        self.clamp_fp16_hidden = float(clamp_fp16_hidden)
        self._stage_ckpt_bytes_used: dict[int, int] = {}

        self.streamers: dict[int, FrozenExpertStreamer] = {}
        self._layer_to_stage: dict[int, StagePlan] = {}
        self._placed = False
        ensure_gguf_triton_kernels()
        if any(hasattr(m, "weight_packed") for m in adapter.model.modules()):
            get_gguf_kernel_backend_status(log=True)
        self._install_placement()

    def _install_placement(self) -> None:
        if self._placed:
            return
        self._placed = True

        # 1. Place embeddings on Stage 0 device & final norm + lm_head on Head device
        embed_dev = torch.device(f"cuda:{self.plan.embed_device_index}")
        embed_dtype = self.plan.stages[0].compute_dtype
        for mod in self.adapter.get_embed_modules():
            self.adapter.move_layer_to_device(mod, embed_dev, embed_dtype)

        head_dev = torch.device(f"cuda:{self.plan.head_device_index}")
        for mod in self.adapter.get_head_modules():
            self.adapter.move_layer_to_device(mod, head_dev, self.plan.head_dtype)

        # 2. Place each stage's layers and register streamed layers into per-GPU FrozenExpertStreamer
        for stage in self.plan.stages:
            dev = stage.device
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
                    # Move ONLY dense weights + trainable LoRA to GPU; register frozen experts in pinned host ring!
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

    def _save_ckpt(self, x: torch.Tensor, stage: StagePlan) -> torch.Tensor:
        if self._should_offload_ckpt(stage):
            return x.detach().to("cpu", non_blocking=False)
        nbytes = x.numel() * x.element_size()
        used = self._stage_ckpt_bytes_used.get(stage.device_index, 0)
        if used + nbytes <= self.slow_gpu_ckpt_budget_bytes:
            self._stage_ckpt_bytes_used[stage.device_index] = used + nbytes
            return x.detach()
        return x.detach().to("cpu", non_blocking=False)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.adapter.model.parameters() if p.requires_grad]

    def clip_grad_norm_(self, max_norm: float) -> float:
        """Compute exact global L2 grad norm across heterogeneous GPUs and clip in-place."""
        return clip_grad_norm_multi_device_(self.trainable_parameters(), max_norm)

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
        for g in self.plan.rig.gpus:
            torch.cuda.reset_peak_memory_stats(g.device)
        for st in self.streamers.values():
            st.reset_stats()

        if zero_grad and optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        elif zero_grad:
            for p in self.trainable_parameters():
                p.grad = None

        # =====================================================================
        # PHASE 1: EMBEDDINGS + LAYER-MAJOR FORWARD (torch.no_grad)
        # =====================================================================
        t_fwd0 = time.perf_counter()
        embed_dev = torch.device(f"cuda:{self.plan.embed_device_index}")
        embed_dtype = self.plan.stages[0].compute_dtype

        h_list: list[torch.Tensor] = []
        base_kwargs_list: list[dict[str, Any]] = []
        with torch.no_grad():
            for mb in microbatches:
                prep: PreparedMicrobatch = self.adapter.prepare_microbatch(mb, embed_dev, embed_dtype)
                h_list.append(prep.hidden_states)
                base_kwargs_list.append(prep.layer_kwargs)

        # Saved per-layer inputs for exact recomputation during backward: `saved_inputs[layer_idx][m]`
        saved_inputs: dict[int, list[torch.Tensor]] = {}
        self._stage_ckpt_bytes_used.clear()
        # Cache stage-local copies of immutable layer kwargs (RoPE cos/sin, masks) once per stage!
        stage_kwargs_cache: dict[int, list[dict[str, Any]]] = {}

        with torch.no_grad():
            for stage in self.plan.stages:
                dev = stage.device
                dt = stage.compute_dtype
                streamer = self.streamers.get(stage.device_index)

                # Move microbatch hidden states & immutable kwargs onto this stage's GPU & dtype once!
                h_list = [h.to(device=dev, dtype=dt, non_blocking=False) for h in h_list]
                if dt == torch.float16:
                    h_list = [torch.clamp(h, -self.clamp_fp16_hidden, self.clamp_fp16_hidden) for h in h_list]
                st_kwargs = [_move_tree(kw, dev, dt) for kw in base_kwargs_list]
                stage_kwargs_cache[stage.stage_idx] = st_kwargs

                # Prime double-buffered prefetch ring for the very first streamed layer in this stage!
                if streamer is not None and stage.streamed_expert_layers:
                    streamer.prefetch(stage.streamed_expert_layers[0])

                for pos, l_idx in enumerate(stage.layer_indices):
                    layer = self.layers[l_idx]
                    is_streamed = streamer is not None and streamer.has_layer(l_idx)
                    if is_streamed:
                        streamer.acquire(l_idx)
                        # Overlap NEXT streamed layer's H2D copy with ALL M microbatches of THIS layer!
                        nxt = self._next_streamed_in_stage(stage, pos, reverse=False)
                        if nxt is not None:
                            streamer.prefetch(nxt)

                    saved_inputs[l_idx] = [self._save_ckpt(h_list[m], stage) for m in range(M)]

                    with torch.cuda.device(dev), torch.amp.autocast("cuda", dtype=dt):
                        for m in range(M):
                            out_m = self.adapter.forward_layer(layer, l_idx, h_list[m], st_kwargs[m])
                            if dt == torch.float16:
                                out_m = torch.clamp(out_m, -self.clamp_fp16_hidden, self.clamp_fp16_hidden)
                            h_list[m] = out_m

                    if is_streamed:
                        streamer.release(l_idx)

        for g in self.plan.rig.gpus:
            torch.cuda.synchronize(g.device)
        t_fwd1 = time.perf_counter()

        # =====================================================================
        # PHASE 2: FINAL NORM + CUT CROSS-ENTROPY / REINFORCE-K HEAD BACKWARD
        # =====================================================================
        t_head0 = time.perf_counter()
        head_dev = torch.device(f"cuda:{self.plan.head_device_index}")
        head_dt = self.plan.head_dtype
        lm_head = self.adapter.get_lm_head()

        grad_h_list: list[torch.Tensor] = []
        loss_sum = 0.0
        total_tokens = 0
        extra_agg: dict[str, Any] = {}

        # Prime reverse prefetch of the LAST streamed layer on head stage while computing head loss!
        head_stage = self.plan.stages[-1]
        head_streamer = self.streamers.get(head_stage.device_index)
        if head_streamer is not None and head_stage.streamed_expert_layers:
            head_streamer.prefetch(head_stage.streamed_expert_layers[-1])

        with torch.cuda.device(head_dev):
            if pairwise_head_fn is not None:
                grad_h_list, loss_avg, total_tokens, extra_agg = pairwise_head_fn(
                    h_list, lm_head, microbatches, self.adapter.apply_final_norm, head_dev, head_dt
                )
                loss_sum = loss_avg * float(M)
            else:
                assert loss_fn is not None, "Either loss_fn or pairwise_head_fn must be supplied."
                for m in range(M):
                    hm = h_list[m].to(device=head_dev, dtype=head_dt).detach().requires_grad_(True)
                    with torch.amp.autocast("cuda", dtype=head_dt):
                        normed = self.adapter.apply_final_norm(hm)
                        loss_m, n_tok_m, extra_m = loss_fn(normed, lm_head, microbatches[m])
                    scaled_loss = loss_m / float(M)
                    scaled_loss.backward()
                    assert hm.grad is not None, "Head backward produced None gradient for hidden_states."
                    grad_h_list.append(hm.grad.detach())
                    loss_sum += float(loss_m.detach().item())
                    total_tokens += int(n_tok_m)
                    for k, v in extra_m.items():
                        if isinstance(v, (int, float)):
                            extra_agg[k] = extra_agg.get(k, 0.0) + float(v) / float(M)
                    del hm, normed, loss_m, scaled_loss

        del h_list
        torch.cuda.synchronize(head_dev)
        t_head1 = time.perf_counter()

        # =====================================================================
        # PHASE 3: REVERSE LAYER-MAJOR RECOMPUTE BACKWARD (L-1 -> 0)
        # =====================================================================
        t_bwd0 = time.perf_counter()
        for stage in reversed(self.plan.stages):
            dev = stage.device
            dt = stage.compute_dtype
            streamer = self.streamers.get(stage.device_index)
            st_kwargs = stage_kwargs_cache.pop(stage.stage_idx)

            # Move upstream activation gradients to this stage's GPU
            grad_h_list = [g.to(device=dev, dtype=dt, non_blocking=False) for g in grad_h_list]

            # Prime reverse prefetch for the last streamed layer in this stage
            if streamer is not None and stage.streamed_expert_layers:
                streamer.prefetch(stage.streamed_expert_layers[-1])

            # Local FP16 gradient scale prevents Turing sm_75 subnormal underflow without touching Ampere BF16!
            use_local_scale = (dt == torch.float16) and (self.fp16_stage_grad_scale > 1.0)
            gscale = self.fp16_stage_grad_scale if use_local_scale else 1.0

            for pos in range(len(stage.layer_indices) - 1, -1, -1):
                l_idx = stage.layer_indices[pos]
                layer = self.layers[l_idx]
                is_streamed = streamer is not None and streamer.has_layer(l_idx)

                if is_streamed:
                    streamer.acquire(l_idx)
                    prev_s = self._next_streamed_in_stage(stage, pos, reverse=True)
                    if prev_s is not None:
                        streamer.prefetch(prev_s)

                ckpts = saved_inputs.pop(l_idx)

                # Snapshot pre-existing trainable grads on this layer if local FP16 scaling is used
                layer_train_params = [p for p in layer.parameters() if p.requires_grad]
                prev_grads = None
                if use_local_scale and layer_train_params:
                    prev_grads = [
                        p.grad.clone() if p.grad is not None else None for p in layer_train_params
                    ]
                    for p in layer_train_params:
                        p.grad = None

                next_grad_h: list[torch.Tensor] = []
                with torch.cuda.device(dev):
                    for m in range(M):
                        xm = ckpts[m].to(device=dev, dtype=dt, non_blocking=False).detach().requires_grad_(True)
                        with torch.amp.autocast("cuda", dtype=dt):
                            ym = self.adapter.forward_layer(layer, l_idx, xm, st_kwargs[m])
                            if dt == torch.float16:
                                ym = torch.clamp(ym, -self.clamp_fp16_hidden, self.clamp_fp16_hidden)
                        dy = grad_h_list[m]
                        if use_local_scale:
                            dy = (dy.float() * gscale).to(ym.dtype)
                        else:
                            dy = dy.to(ym.dtype)
                        torch.autograd.backward(ym, dy)
                        assert xm.grad is not None, f"Layer {l_idx} backward produced None grad."
                        gx = xm.grad.detach()
                        if use_local_scale:
                            gx = (gx.float() / gscale).to(dt)
                        next_grad_h.append(gx)
                        del xm, ym, dy

                if use_local_scale and layer_train_params:
                    for p, pg in zip(layer_train_params, prev_grads):
                        if p.grad is not None:
                            g_unscaled = p.grad.detach().float() / gscale
                            if pg is not None:
                                g_unscaled.add_(pg.detach().float())
                            p.grad.copy_(g_unscaled.to(p.grad.dtype))
                        elif pg is not None:
                            p.grad = pg
                    del prev_grads

                grad_h_list = next_grad_h
                del ckpts

                if is_streamed:
                    streamer.release(l_idx)

        for g in self.plan.rig.gpus:
            torch.cuda.synchronize(g.device)
        t_bwd1 = time.perf_counter()

        # =====================================================================
        # PHASE 4: GLOBAL GRAD CLIP + OPTIMIZER STEP
        # =====================================================================
        t_opt0 = time.perf_counter()
        grad_norm = self.clip_grad_norm_(max_grad_norm)
        if optimizer is not None:
            optimizer.step()
            for g in self.plan.rig.gpus:
                torch.cuda.synchronize(g.device)
        t_opt1 = time.perf_counter()

        total_s = t_opt1 - t_step0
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
            fwd_time_s=t_fwd1 - t_fwd0,
            head_time_s=t_head1 - t_head0,
            bwd_time_s=t_bwd1 - t_bwd0,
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
        from .loss import chunked_sequence_logprob

        M = len(microbatches)
        if M == 0:
            return []

        emb_dev = torch.device(f"cuda:{self.plan.embed_device_index}")
        embed_dtype = self.plan.stages[0].compute_dtype
        h_list: list[torch.Tensor] = []
        base_kwargs_list: list[dict[str, Any]] = []
        for mb in microbatches:
            prep: PreparedMicrobatch = self.adapter.prepare_microbatch(mb, emb_dev, embed_dtype)
            h_list.append(prep.hidden_states.detach())
            base_kwargs_list.append(prep.layer_kwargs)

        for stage in self.plan.stages:
            dev = stage.device
            dt = stage.compute_dtype
            streamer = self.streamers.get(stage.device_index)
            h_list = [h.to(device=dev, dtype=dt, non_blocking=False) for h in h_list]
            if dt == torch.float16:
                h_list = [torch.clamp(h, -self.clamp_fp16_hidden, self.clamp_fp16_hidden) for h in h_list]
            st_kwargs = [_move_tree(kw, dev, dt) for kw in base_kwargs_list]
            if streamer is not None and stage.streamed_expert_layers:
                streamer.prefetch(stage.streamed_expert_layers[0])
            for pos, l_idx in enumerate(stage.layer_indices):
                layer = self.layers[l_idx]
                is_streamed = streamer is not None and streamer.has_layer(l_idx)
                if is_streamed:
                    streamer.acquire(l_idx)
                    nxt = self._next_streamed_in_stage(stage, pos, reverse=False)
                    if nxt is not None:
                        streamer.prefetch(nxt)
                with torch.cuda.device(dev), torch.amp.autocast("cuda", dtype=dt):
                    for m in range(M):
                        out_m = self.adapter.forward_layer(layer, l_idx, h_list[m], st_kwargs[m])
                        if dt == torch.float16:
                            out_m = torch.clamp(out_m, -self.clamp_fp16_hidden, self.clamp_fp16_hidden)
                        h_list[m] = out_m
                if is_streamed:
                    streamer.release(l_idx)

        head_dev = torch.device(f"cuda:{self.plan.head_device_index}")
        head_dt = self.plan.head_dtype
        lm_head = self.adapter.get_lm_head()
        out: list[tuple[float, int]] = []
        with torch.cuda.device(head_dev):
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
