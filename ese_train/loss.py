"""Memory-efficient vocab-tiled online-softmax SFT Cross-Entropy, RPO-DPO, and Async REINFORCE-K losses.

Never materializes the full `[B, T, V]` logit tensor (which would exceed 4 GiB for V=248,320).
Instead tiles across vocabulary rows (`vocab_chunk_size`, default 16,384) using exact FP32 online
logsumexp:
  - Frozen heads (`UnslothGGUFOutputHead`, `INT8FrozenLinear`, frozen `nn.Linear`): computes BOTH
    exact per-token log-probabilities AND exact `d(logp)/dH` in a SINGLE pass over vocab tiles
    (1x decode total for forward + backward combined, instead of 72x-180x token-chunked decodes!).
  - Trainable `nn.Linear` heads: computes exact FP32 forward log-probs in 1 pass and exact `dH`,
    `dW`, `dB` in 1 vocab-tiled backward pass.
  - Arbitrary / LoRA-wrapped heads: automatically falls back to exact token-chunked FP32 execution.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from cut_cross_entropy import linear_cross_entropy as _cce_linear_cross_entropy
except Exception:
    _cce_linear_cross_entropy = None

# Exact power-of-two prescale preventing FP16 subnormal underflow on small softmax probabilities;
# dividing back in FP32 only subtracts 14 from the exponent (bit-exact).
_FP16_PRESCALE = 2.0 ** 14
_MAX_LOGIT_TILE_ELEMS = 64 * 1024 * 1024  # 256 MiB FP32 logit tile ceiling


@dataclass
class ReinforceKStats:
    loss: float
    pg_loss: float
    kl_loss: float
    sft_loss: float
    mean_ratio: float
    clip_frac: float
    n_tokens: int


@functools.cache
def _fp32_out_mm_supported(device_type: str, device_index: int | None, dtype: torch.dtype) -> bool:
    if device_type != "cuda" or dtype not in (torch.float16, torch.bfloat16):
        return False
    dev = torch.device(device_type, device_index) if device_index is not None else torch.device(device_type)
    try:
        a = torch.ones((8, 8), device=dev, dtype=dtype)
        return torch.mm(a, a, out_dtype=torch.float32).dtype == torch.float32
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception:
        return False


def _mm_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute `a @ b` returning FP32 without half-precision output truncation or FP16 overflow."""
    if a.dtype == torch.float32 and b.dtype == torch.float32:
        return torch.mm(a, b)
    if a.is_cuda and a.dtype in (torch.float16, torch.bfloat16) and a.dtype == b.dtype:
        if _fp32_out_mm_supported(a.device.type, a.device.index, a.dtype):
            return torch.mm(a, b, out_dtype=torch.float32)
        if a.dtype == torch.bfloat16:
            return torch.mm(a, b).float()
        return torch.mm(a.float(), b.float())
    return torch.mm(a.float(), b.float())


def _addmm_fp32(acc: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> None:
    """In-place FP32 accumulation `acc += a @ b` using Tensor Cores when available."""
    if acc.dtype == torch.float32 and a.dtype == torch.float32 and b.dtype == torch.float32:
        acc.addmm_(a, b)
        return
    if acc.dtype == torch.float32 and a.is_cuda and a.dtype in (torch.float16, torch.bfloat16) and a.dtype == b.dtype:
        if _fp32_out_mm_supported(a.device.type, a.device.index, a.dtype):
            torch.addmm(acc, a, b, out_dtype=torch.float32, out=acc)
            return
        if a.dtype == torch.bfloat16:
            acc.add_(torch.mm(a, b).float())
            return
        acc.addmm_(a.float(), b.float())
        return
    acc.addmm_(a.float(), b.float())


def _can_vocab_tile(lm_head: nn.Module) -> tuple[bool, int, int]:
    """Return `(supported, vocab_size, hidden_size)` for vocab-tiled online-softmax execution."""
    if type(lm_head) is nn.Linear:
        return True, int(lm_head.out_features), int(lm_head.in_features)
    if callable(getattr(lm_head, "unsloth_decode_rows", None)) and hasattr(lm_head, "out_features") and hasattr(lm_head, "in_features"):
        return True, int(lm_head.out_features), int(lm_head.in_features)
    if callable(getattr(lm_head, "dequantize_rows", None)) and hasattr(lm_head, "out_features") and hasattr(lm_head, "in_features"):
        return True, int(lm_head.out_features), int(lm_head.in_features)
    return False, 0, 0


def _resolve_head_compute_dtype(hidden_2d: torch.Tensor, lm_head: nn.Module) -> torch.dtype:
    dev_type = hidden_2d.device.type
    try:
        if hidden_2d.dtype in (torch.float16, torch.bfloat16, torch.float32) and torch.is_autocast_enabled(dev_type):
            return torch.get_autocast_dtype(dev_type)
    except Exception:
        pass
    if type(lm_head) is nn.Linear and lm_head.weight.dtype in (torch.float16, torch.bfloat16, torch.float32):
        return lm_head.weight.dtype
    return hidden_2d.dtype


def _decode_head_tile(
    lm_head: nn.Module,
    start: int,
    stop: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    bias = getattr(lm_head, "bias", None)
    b_tile = None
    if bias is not None:
        b_tile = bias[start:stop]
        if b_tile.device != device or b_tile.dtype != torch.float32:
            b_tile = b_tile.to(device=device, dtype=torch.float32)

    if type(lm_head) is nn.Linear:
        w = lm_head.weight[start:stop]
        if w.device != device or w.dtype != dtype:
            w = w.to(device=device, dtype=dtype)
        return w, b_tile

    if callable(getattr(lm_head, "unsloth_decode_rows", None)):
        w = lm_head.unsloth_decode_rows(start, stop, dtype)
    else:
        w = lm_head.dequantize_rows(start, stop, dtype)
    if w.device != device or w.dtype != dtype:
        w = w.to(device=device, dtype=dtype)
    return w, b_tile


def _has_fast_row_gather(lm_head: nn.Module) -> bool:
    return (
        type(lm_head) is nn.Linear
        or callable(getattr(lm_head, "unsloth_gather_rows", None))
        or callable(getattr(lm_head, "gather_rows", None))
    )


def _gather_target_rows_fp32(
    lm_head: nn.Module,
    targets: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if type(lm_head) is nn.Linear:
        w = lm_head.weight.index_select(0, targets.to(lm_head.weight.device))
    elif callable(getattr(lm_head, "unsloth_gather_rows", None)):
        w = lm_head.unsloth_gather_rows(targets, dtype)
    else:
        w = lm_head.gather_rows(targets, dtype)
    return w.to(device=device, dtype=torch.float32)


def _effective_vocab_chunk(n_tokens: int, vocab_size: int, vocab_chunk_size: int) -> int:
    max_tile = max(1024, _MAX_LOGIT_TILE_ELEMS // max(1, n_tokens))
    return max(1, min(int(vocab_chunk_size), max_tile, int(vocab_size)))


def _frozen_vocab_tiled_pass(
    hidden_2d: torch.Tensor,
    lm_head: nn.Module,
    targets_1d: torch.Tensor,
    *,
    vocab_chunk_size: int,
    need_dh: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Single-decode online-softmax pass returning `(tok_logp [N] fp32, d_logp_dh [N, H] fp32 | None)`.

    Every vocabulary tile `[v0:v1]` is decoded ONCE total for both forward log-probs and backward
    hidden-state gradients (`d(logp_i)/dh_i = W_{y_i} - sum_v p_{i,v} W_v`), with zero GPU->CPU
    synchronizations inside the vocab loop.
    """
    N, H = hidden_2d.shape
    V = int(lm_head.out_features)
    dev = hidden_2d.device
    compute_dtype = _resolve_head_compute_dtype(hidden_2d, lm_head)
    step = _effective_vocab_chunk(N, V, vocab_chunk_size)

    with torch.autocast(device_type=dev.type, enabled=False):
        h_comp = hidden_2d.detach()
        if h_comp.dtype != compute_dtype:
            h_comp = h_comp.to(compute_dtype)
        h_comp = h_comp.contiguous()

        fast_gather = need_dh and _has_fast_row_gather(lm_head)
        target_logit = torch.zeros((N,), device=dev, dtype=torch.float32)
        acc = torch.zeros((N, H), device=dev, dtype=torch.float32) if need_dh else None
        target_w = (
            torch.zeros((N, H), device=dev, dtype=torch.float32)
            if (need_dh and not fast_gather)
            else None
        )
        m: torch.Tensor | None = None
        s: torch.Tensor | None = None

        for v0 in range(0, V, step):
            v1 = min(v0 + step, V)
            tile_v = v1 - v0
            w_tile, b_tile = _decode_head_tile(lm_head, v0, v1, compute_dtype, dev)
            z_tile = _mm_fp32(h_comp, w_tile.t())
            if b_tile is not None:
                z_tile.add_(b_tile.unsqueeze(0))

            if m is None:
                m = z_tile.amax(dim=-1)
                e_tile = torch.exp(z_tile - m.unsqueeze(1))
                s = e_tile.sum(dim=-1)
                alpha = None
            else:
                tile_m = z_tile.amax(dim=-1)
                new_m = torch.maximum(m, tile_m)
                alpha = torch.exp(m - new_m)
                e_tile = torch.exp(z_tile - new_m.unsqueeze(1))
                s = s * alpha + e_tile.sum(dim=-1)
                m = new_m

            local_y = (targets_1d - v0).clamp(0, tile_v - 1)
            inside = (targets_1d >= v0) & (targets_1d < v1)
            gathered_z = z_tile.gather(1, local_y.unsqueeze(1)).squeeze(1)
            target_logit = torch.where(inside, gathered_z, target_logit)
            del z_tile

            if need_dh:
                assert acc is not None
                if target_w is not None:
                    target_w = torch.where(
                        inside.unsqueeze(1),
                        w_tile.index_select(0, local_y).float(),
                        target_w,
                    )
                if alpha is not None:
                    acc.mul_(alpha.unsqueeze(1))
                if compute_dtype == torch.float16:
                    e_mat = (e_tile * _FP16_PRESCALE).to(torch.float16)
                elif compute_dtype == torch.bfloat16:
                    e_mat = e_tile.to(torch.bfloat16)
                else:
                    e_mat = e_tile
                _addmm_fp32(acc, e_mat, w_tile)
                del e_mat
            del e_tile, w_tile, b_tile

        assert m is not None and s is not None
        lse = m + torch.log(s)
        tok_logp = target_logit - lse

        d_logp_dh = None
        if need_dh:
            assert acc is not None
            if compute_dtype == torch.float16:
                acc.div_(_FP16_PRESCALE)
            if fast_gather:
                target_w = _gather_target_rows_fp32(lm_head, targets_1d, compute_dtype, dev)
            assert target_w is not None
            d_logp_dh = target_w - acc.div_(s.unsqueeze(1))

    return tok_logp, d_logp_dh


class _VocabTiledFrozenLogProbsFn(torch.autograd.Function):
    """Single-decode online-softmax autograd op for frozen LM heads (`d_logp/dH` built in forward)."""

    @staticmethod
    def forward(
        ctx,
        hidden_2d: torch.Tensor,
        lm_head: nn.Module,
        targets_1d: torch.Tensor,
        vocab_chunk_size: int,
    ) -> torch.Tensor:
        need_dh = hidden_2d.requires_grad
        tok_logp, d_logp_dh = _frozen_vocab_tiled_pass(
            hidden_2d, lm_head, targets_1d, vocab_chunk_size=vocab_chunk_size, need_dh=need_dh
        )
        ctx.in_dtype = hidden_2d.dtype
        if need_dh:
            assert d_logp_dh is not None
            ctx.save_for_backward(d_logp_dh)
        else:
            ctx.save_for_backward()
        return tok_logp

    @staticmethod
    def backward(ctx, grad_tok_logp: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        (d_logp_dh,) = ctx.saved_tensors
        grad_h = (grad_tok_logp.float().unsqueeze(1) * d_logp_dh).to(ctx.in_dtype)
        return grad_h, None, None, None


class _VocabTiledTrainableLinearLogProbsFn(torch.autograd.Function):
    """Two-pass vocab-tiled online-softmax autograd op for trainable dense `nn.Linear` LM heads."""

    @staticmethod
    def forward(
        ctx,
        hidden_2d: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets_1d: torch.Tensor,
        vocab_chunk_size: int,
    ) -> torch.Tensor:
        N = hidden_2d.shape[0]
        V = weight.shape[0]
        dev = hidden_2d.device
        compute_dtype = (
            torch.get_autocast_dtype(dev.type)
            if (hidden_2d.dtype in (torch.float16, torch.bfloat16, torch.float32) and torch.is_autocast_enabled(dev.type))
            else (weight.dtype if weight.dtype in (torch.float16, torch.bfloat16, torch.float32) else hidden_2d.dtype)
        )
        step = _effective_vocab_chunk(N, V, vocab_chunk_size)

        with torch.autocast(device_type=dev.type, enabled=False):
            h_comp = hidden_2d.detach().to(compute_dtype).contiguous()
            target_logit = torch.zeros((N,), device=dev, dtype=torch.float32)
            m: torch.Tensor | None = None
            s: torch.Tensor | None = None

            for v0 in range(0, V, step):
                v1 = min(v0 + step, V)
                tile_v = v1 - v0
                w_tile = weight[v0:v1]
                if w_tile.device != dev or w_tile.dtype != compute_dtype:
                    w_tile = w_tile.to(device=dev, dtype=compute_dtype)
                z_tile = _mm_fp32(h_comp, w_tile.t())
                if bias is not None:
                    z_tile.add_(bias[v0:v1].to(device=dev, dtype=torch.float32).unsqueeze(0))

                if m is None:
                    m = z_tile.amax(dim=-1)
                    e_tile = torch.exp(z_tile - m.unsqueeze(1))
                    s = e_tile.sum(dim=-1)
                else:
                    tile_m = z_tile.amax(dim=-1)
                    new_m = torch.maximum(m, tile_m)
                    alpha = torch.exp(m - new_m)
                    e_tile = torch.exp(z_tile - new_m.unsqueeze(1))
                    s = s * alpha + e_tile.sum(dim=-1)
                    m = new_m

                local_y = (targets_1d - v0).clamp(0, tile_v - 1)
                inside = (targets_1d >= v0) & (targets_1d < v1)
                gathered_z = z_tile.gather(1, local_y.unsqueeze(1)).squeeze(1)
                target_logit = torch.where(inside, gathered_z, target_logit)
                del z_tile, e_tile, w_tile

            assert m is not None and s is not None
            lse = m + torch.log(s)
            tok_logp = target_logit - lse

        ctx.save_for_backward(hidden_2d, weight, bias if bias is not None else torch.empty(0, device=dev), targets_1d, lse)
        ctx.has_bias = bias is not None
        ctx.compute_dtype = compute_dtype
        ctx.vocab_chunk_size = step
        return tok_logp

    @staticmethod
    def backward(ctx, grad_tok_logp: torch.Tensor):
        hidden_2d, weight, bias_saved, targets_1d, lse = ctx.saved_tensors
        bias = bias_saved if ctx.has_bias else None
        need_dh, need_dw, need_db = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        N, H = hidden_2d.shape
        V = weight.shape[0]
        dev = hidden_2d.device
        compute_dtype = ctx.compute_dtype
        step = ctx.vocab_chunk_size

        with torch.autocast(device_type=dev.type, enabled=False):
            h_comp = hidden_2d.detach().to(compute_dtype).contiguous()
            h_f32 = hidden_2d.detach().float() if need_dw else None
            g_tok = grad_tok_logp.detach().float()

            grad_h = torch.zeros((N, H), device=dev, dtype=torch.float32) if need_dh else None
            grad_w = torch.empty_like(weight) if need_dw else None
            grad_b = torch.empty_like(bias) if (need_db and bias is not None) else None

            for v0 in range(0, V, step):
                v1 = min(v0 + step, V)
                tile_v = v1 - v0
                w_tile = weight[v0:v1]
                if w_tile.device != dev or w_tile.dtype != compute_dtype:
                    w_tile = w_tile.to(device=dev, dtype=compute_dtype)
                z_tile = _mm_fp32(h_comp, w_tile.t())
                if bias is not None:
                    z_tile.add_(bias[v0:v1].to(device=dev, dtype=torch.float32).unsqueeze(0))

                # d(logp_i)/dz_{i,v} = 1[v == y_i] - softmax(z_i)_v
                g_tile = -torch.exp(z_tile - lse.unsqueeze(1))
                local_y = (targets_1d - v0).clamp(0, tile_v - 1)
                inside = (targets_1d >= v0) & (targets_1d < v1)
                g_tile.scatter_add_(1, local_y.unsqueeze(1), inside.to(torch.float32).unsqueeze(1))
                g_tile.mul_(g_tok.unsqueeze(1))

                if need_dh:
                    assert grad_h is not None
                    grad_h.addmm_(g_tile, w_tile.float())
                if need_dw:
                    assert grad_w is not None and h_f32 is not None
                    grad_w[v0:v1] = torch.mm(g_tile.t(), h_f32).to(weight.dtype)
                if need_db and grad_b is not None:
                    grad_b[v0:v1] = g_tile.sum(dim=0).to(bias.dtype)
                del z_tile, g_tile, w_tile

        return (
            grad_h.to(hidden_2d.dtype) if grad_h is not None else None,
            grad_w,
            grad_b,
            None,
            None,
        )


def vocab_tiled_token_logprobs(
    hidden_2d: torch.Tensor,
    lm_head: nn.Module,
    targets_1d: torch.Tensor,
    *,
    vocab_chunk_size: int = 16384,
) -> torch.Tensor:
    """Compute exact FP32 per-token log-probabilities `[N]` via vocab-tiled online softmax.

    Supports `UnslothGGUFOutputHead`, `INT8FrozenLinear`, and `nn.Linear` (frozen or trainable).
    """
    N = hidden_2d.shape[0]
    if N == 0:
        return hidden_2d.new_zeros((0,), dtype=torch.float32)

    targets_1d = targets_1d.to(device=hidden_2d.device, dtype=torch.long)
    bias = getattr(lm_head, "bias", None)
    weight_trainable = type(lm_head) is nn.Linear and lm_head.weight.requires_grad
    bias_trainable = bias is not None and isinstance(bias, nn.Parameter) and bias.requires_grad

    if weight_trainable or bias_trainable:
        assert type(lm_head) is nn.Linear
        if not torch.is_grad_enabled() or not (hidden_2d.requires_grad or weight_trainable or bias_trainable):
            tok_logp, _ = _frozen_vocab_tiled_pass(
                hidden_2d, lm_head, targets_1d, vocab_chunk_size=vocab_chunk_size, need_dh=False
            )
            return tok_logp
        return _VocabTiledTrainableLinearLogProbsFn.apply(
            hidden_2d, lm_head.weight, lm_head.bias, targets_1d, int(vocab_chunk_size)
        )

    if not torch.is_grad_enabled() or not hidden_2d.requires_grad:
        tok_logp, _ = _frozen_vocab_tiled_pass(
            hidden_2d, lm_head, targets_1d, vocab_chunk_size=vocab_chunk_size, need_dh=False
        )
        return tok_logp
    return _VocabTiledFrozenLogProbsFn.apply(hidden_2d, lm_head, targets_1d, int(vocab_chunk_size))


def _lm_head_logits(lm_head: nn.Module, h_chunk: torch.Tensor) -> torch.Tensor:
    """Project a `[N, H]` hidden chunk through either a standard Linear or packed GGUF head."""
    out = lm_head(h_chunk)
    return out.float()


def chunked_sft_cross_entropy(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    labels: torch.Tensor,
    *,
    chunk_size: int = 512,
    vocab_chunk_size: int = 16384,
    ignore_index: int = -100,
    prefer_cce: bool = True,
) -> tuple[torch.Tensor, int]:
    """Compute exact next-token causal LM cross-entropy without materializing `[B, T, V]` logits.

    Uses Apple Cut Cross-Entropy when available on dense bias-free `nn.Linear`, otherwise uses
    single-decode vocab-tiled online-softmax across `UnslothGGUFOutputHead`, `INT8FrozenLinear`,
    and `nn.Linear`, falling back to token-chunked FP32 for arbitrary custom/LoRA-wrapped heads.
    """
    shift_h = hidden_states[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    flat_h = shift_h.reshape(-1, shift_h.shape[-1])
    flat_labels = shift_labels.reshape(-1).to(flat_h.device)

    valid_mask = flat_labels != ignore_index
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        return (flat_h.sum() * 0.0), 0

    # Fast path 1: Apple Cut Cross-Entropy kernel when lm_head is a plain dense nn.Linear
    if (
        prefer_cce
        and _cce_linear_cross_entropy is not None
        and type(lm_head) is nn.Linear
        and lm_head.bias is None
        and lm_head.weight.dtype in (torch.bfloat16, torch.float16)
    ):
        loss = _cce_linear_cross_entropy(
            shift_h.to(lm_head.weight.dtype),
            lm_head.weight,
            shift_labels.to(shift_h.device),
            ignore_index=ignore_index,
        )
        return loss, n_valid

    valid_idx = valid_mask.nonzero(as_tuple=False).squeeze(-1)
    sel_h = flat_h.index_select(0, valid_idx)
    sel_y = flat_labels.index_select(0, valid_idx)

    # Fast path 2: Single-decode vocab-tiled online-softmax (works on UnslothGGUFOutputHead, INT8FrozenLinear, nn.Linear!)
    can_tile, _, _ = _can_vocab_tile(lm_head)
    if can_tile:
        tok_logp = vocab_tiled_token_logprobs(sel_h, lm_head, sel_y, vocab_chunk_size=vocab_chunk_size)
        return (-tok_logp).sum() / float(n_valid), n_valid

    # Fallback: Universal token-chunked FP32 path (e.g. LoRA-wrapped lm_head)
    total_loss = sel_h.new_zeros((), dtype=torch.float32)
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        logits_f32 = _lm_head_logits(lm_head, sel_h[start:end])
        chunk_loss = F.cross_entropy(logits_f32, sel_y[start:end], reduction="sum")
        total_loss = total_loss + chunk_loss

    return total_loss / float(n_valid), n_valid


def chunked_reinforce_k_loss(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantage: float | torch.Tensor,
    *,
    ref_logprobs: torch.Tensor | None = None,
    kl_beta: float = 0.02,
    clip_eps: float = 0.20,
    sft_anchor_weight: float = 0.0,
    chunk_size: int = 512,
    vocab_chunk_size: int = 16384,
) -> tuple[torch.Tensor, ReinforceKStats]:
    """Exact FP32 Async REINFORCE-K with importance sampling clipping.

    Uses single-decode vocab-tiled online-softmax when `lm_head` is `UnslothGGUFOutputHead`,
    `INT8FrozenLinear`, or `nn.Linear`, avoiding both `[B, T, V]` materialization and repeated
    per-chunk vocab decodes.
    """
    dev = hidden_states.device
    shift_h = hidden_states[:, :-1, :].contiguous()
    shift_ids = input_ids[:, 1:].contiguous().to(dev)
    shift_mask = loss_mask[:, 1:].contiguous().to(dev).bool()
    shift_old = old_logprobs[:, 1:].contiguous().to(dev, dtype=torch.float32)
    shift_ref = (
        ref_logprobs[:, 1:].contiguous().to(dev, dtype=torch.float32)
        if ref_logprobs is not None
        else None
    )

    flat_h = shift_h.reshape(-1, shift_h.shape[-1])
    flat_ids = shift_ids.reshape(-1)
    flat_mask = shift_mask.reshape(-1)
    flat_old = shift_old.reshape(-1)
    flat_ref = shift_ref.reshape(-1) if shift_ref is not None else None

    valid_idx = flat_mask.nonzero(as_tuple=False).squeeze(-1)
    n_valid = int(valid_idx.numel())
    if n_valid == 0:
        zero = flat_h.sum() * 0.0
        return zero, ReinforceKStats(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0)

    adv_val = (
        float(advantage.item())
        if isinstance(advantage, torch.Tensor)
        else float(advantage)
    )

    sel_h = flat_h.index_select(0, valid_idx)
    sel_ids = flat_ids.index_select(0, valid_idx)
    sel_old = flat_old.index_select(0, valid_idx)
    sel_ref = flat_ref.index_select(0, valid_idx) if flat_ref is not None else None

    denom = float(n_valid)
    can_tile, _, _ = _can_vocab_tile(lm_head)
    if can_tile:
        tok_logp = vocab_tiled_token_logprobs(sel_h, lm_head, sel_ids, vocab_chunk_size=vocab_chunk_size)
        log_ratio = torch.clamp(tok_logp - sel_old, min=-10.0, max=10.0)
        ratio = torch.exp(log_ratio)
        ratio_clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

        surr1 = ratio * adv_val
        surr2 = ratio_clipped * adv_val
        pg_mean = -torch.minimum(surr1, surr2).sum() / denom

        base_logp = sel_ref if sel_ref is not None else sel_old
        kl_delta = torch.clamp(base_logp - tok_logp, min=-10.0, max=10.0)
        kl_mean = (torch.exp(kl_delta) - kl_delta - 1.0).sum() / denom

        if sft_anchor_weight > 0.0 and adv_val > 0.0:
            sft_mean = (-tok_logp).sum() / denom
        else:
            sft_mean = sel_h.new_zeros((), dtype=torch.float32)

        loss = pg_mean + kl_beta * kl_mean + sft_anchor_weight * sft_mean
        with torch.no_grad():
            ratio_mean = float(ratio.mean().item())
            clip_frac = float(((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).float().mean().item())
        stats = ReinforceKStats(
            loss=float(loss.detach().item()),
            pg_loss=float(pg_mean.detach().item()),
            kl_loss=float(kl_mean.detach().item()),
            sft_loss=float(sft_mean.detach().item()),
            mean_ratio=ratio_mean,
            clip_frac=clip_frac,
            n_tokens=n_valid,
        )
        return loss, stats

    total_pg = sel_h.new_zeros((), dtype=torch.float32)
    total_kl = sel_h.new_zeros((), dtype=torch.float32)
    total_sft = sel_h.new_zeros((), dtype=torch.float32)
    ratio_sum = 0.0
    clipped_count = 0

    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        logits_f32 = _lm_head_logits(lm_head, sel_h[start:end])
        log_probs_all = F.log_softmax(logits_f32, dim=-1)
        tok_logp = log_probs_all.gather(-1, sel_ids[start:end].unsqueeze(-1)).squeeze(-1)

        log_ratio = torch.clamp(tok_logp - sel_old[start:end], min=-10.0, max=10.0)
        ratio = torch.exp(log_ratio)
        ratio_clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

        surr1 = ratio * adv_val
        surr2 = ratio_clipped * adv_val
        pg_chunk = -torch.minimum(surr1, surr2).sum()
        total_pg = total_pg + pg_chunk

        base_logp = sel_ref[start:end] if sel_ref is not None else sel_old[start:end]
        kl_delta = torch.clamp(base_logp - tok_logp, min=-10.0, max=10.0)
        kl_chunk = (torch.exp(kl_delta) - kl_delta - 1.0).sum()
        total_kl = total_kl + kl_chunk

        if sft_anchor_weight > 0.0 and adv_val > 0.0:
            total_sft = total_sft + (-tok_logp).sum()

        with torch.no_grad():
            ratio_sum += float(ratio.sum().item())
            clipped_count += int(((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).sum().item())

    pg_mean = total_pg / denom
    kl_mean = total_kl / denom
    sft_mean = total_sft / denom
    loss = pg_mean + kl_beta * kl_mean + sft_anchor_weight * sft_mean

    stats = ReinforceKStats(
        loss=float(loss.detach().item()),
        pg_loss=float(pg_mean.detach().item()),
        kl_loss=float(kl_mean.detach().item()),
        sft_loss=float(sft_mean.detach().item()),
        mean_ratio=ratio_sum / denom,
        clip_frac=clipped_count / denom,
        n_tokens=n_valid,
    )
    return loss, stats


@dataclass
class RPODPOStats:
    loss: float
    dpo_loss: float
    sft_loss: float
    margin: float
    reward_acc: float
    n_tokens_chosen: int
    n_tokens_rejected: int


def chunked_sequence_logprob(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    labels: torch.Tensor,
    *,
    chunk_size: int = 256,
    vocab_chunk_size: int = 16384,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, int]:
    """Compute exact FP32 sum of next-token log-probabilities over valid (`labels != ignore_index`) tokens
    without materializing `[B, T, V]` logits. Differentiable wrt `hidden_states` and `lm_head`."""
    shift_h = hidden_states[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    flat_h = shift_h.reshape(-1, shift_h.shape[-1])
    flat_labels = shift_labels.reshape(-1).to(flat_h.device)

    valid_mask = flat_labels != ignore_index
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        return (flat_h.sum() * 0.0), 0

    valid_idx = valid_mask.nonzero(as_tuple=False).squeeze(-1)
    sel_h = flat_h.index_select(0, valid_idx)
    sel_y = flat_labels.index_select(0, valid_idx)

    can_tile, _, _ = _can_vocab_tile(lm_head)
    if can_tile:
        tok_logp = vocab_tiled_token_logprobs(sel_h, lm_head, sel_y, vocab_chunk_size=vocab_chunk_size)
        return tok_logp.sum(), n_valid

    total_logp = sel_h.new_zeros((), dtype=torch.float32)
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        logits_f32 = _lm_head_logits(lm_head, sel_h[start:end])
        total_logp = total_logp - F.cross_entropy(logits_f32, sel_y[start:end], reduction="sum")

    return total_logp, n_valid


def compute_rpo_dpo_pair_weights(
    pol_logp_w: float,
    pol_logp_l: float,
    ref_logp_w: float,
    ref_logp_l: float,
    n_tok_w: int,
    n_tok_l: int,
    *,
    beta: float = 0.10,
    sft_anchor_weight: float = 0.25,
) -> tuple[float, float, RPODPOStats]:
    """Exact chain-rule scalar weights for Pairwise Memory-Constant RPO-DPO (`sigmoid + sft_anchor`).

    Loss:
      L = -log sigmoid(beta * [(pol_w - ref_w) - (pol_l - ref_l)]) + alpha * (-pol_w / n_tok_w)
    Exact derivatives:
      dL / d(pol_w) = -(beta * sigmoid(-beta * margin) + alpha / n_tok_w)
      dL / d(pol_l) = +(beta * sigmoid(-beta * margin))
    """
    margin = (pol_logp_w - ref_logp_w) - (pol_logp_l - ref_logp_l)
    z = beta * margin
    # Numerically stable logsigmoid(z) and sigmoid(-z)
    if z >= 0.0:
        ez = math.exp(-z)
        dpo_loss = math.log1p(ez)
        sig_neg_z = ez / (1.0 + ez)
    else:
        ez = math.exp(z)
        dpo_loss = -z + math.log1p(ez)
        sig_neg_z = 1.0 / (1.0 + ez)

    sft_loss = (-pol_logp_w / float(max(1, n_tok_w))) if n_tok_w > 0 else 0.0
    total_loss = dpo_loss + sft_anchor_weight * sft_loss

    w_chosen = -(beta * sig_neg_z + (sft_anchor_weight / float(max(1, n_tok_w)) if n_tok_w > 0 else 0.0))
    w_rejected = +(beta * sig_neg_z)

    stats = RPODPOStats(
        loss=float(total_loss),
        dpo_loss=float(dpo_loss),
        sft_loss=float(sft_loss),
        margin=float(margin),
        reward_acc=1.0 if margin > 0.0 else 0.0,
        n_tokens_chosen=int(n_tok_w),
        n_tokens_rejected=int(n_tok_l),
    )
    return w_chosen, w_rejected, stats


def batched_wave_sft_head(
    h_wave: list[torch.Tensor],
    lm_head: nn.Module,
    mb_wave: Sequence[dict[str, Any]],
    apply_final_norm,
    head_dev: torch.device,
    head_dt: torch.dtype,
    *,
    chunk_size: int = 512,
    vocab_chunk_size: int = 16384,
    ignore_index: int = -100,
) -> tuple[list[torch.Tensor], float, int, dict[str, Any]]:
    """Wave-batched single-decode SFT head: decodes the 248K `lm_head` ONCE per wave instead of `n_w` times!

    Mathematically identical to averaging per-microbatch SFT cross-entropy (`1 / n_w` across the wave;
    `LayerMajorEngine._run_head_wave` applies global `n_w / total_m` scaling cleanly).
    """
    n_w = len(h_wave)
    can_tile, _, _ = _can_vocab_tile(lm_head)
    if not can_tile or n_w <= 1:
        grad_h: list[torch.Tensor] = []
        loss_sum = 0.0
        tok_sum = 0
        for m in range(n_w):
            hm = h_wave[m].to(device=head_dev, dtype=head_dt).detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=head_dt):
                normed = apply_final_norm(hm)
                loss_m, n_tok_m = chunked_sft_cross_entropy(
                    normed,
                    lm_head,
                    mb_wave[m]["labels"],
                    chunk_size=chunk_size,
                    vocab_chunk_size=vocab_chunk_size,
                    ignore_index=ignore_index,
                )
            (loss_m / float(n_w)).backward()
            assert hm.grad is not None
            grad_h.append(hm.grad.detach())
            loss_sum += float(loss_m.detach().item())
            tok_sum += int(n_tok_m)
            del hm, normed, loss_m
        return grad_h, loss_sum / float(max(1, n_w)), tok_sum, {}

    # Gather ONLY valid supervised token rows across ALL microbatches in the wave -> 1x lm_head decode!
    hms: list[torch.Tensor] = []
    sel_hs: list[torch.Tensor] = []
    sel_ys: list[torch.Tensor] = []
    counts: list[int] = []
    for m in range(n_w):
        hm = h_wave[m].to(device=head_dev, dtype=head_dt).detach().requires_grad_(True)
        hms.append(hm)
        with torch.amp.autocast("cuda", dtype=head_dt, enabled=(head_dev.type == "cuda")):
            normed = apply_final_norm(hm)
        shift_h = normed[:, :-1, :].contiguous()
        shift_y = mb_wave[m]["labels"][:, 1:].contiguous().to(head_dev)
        flat_h = shift_h.reshape(-1, shift_h.shape[-1])
        flat_y = shift_y.reshape(-1)
        valid_idx = (flat_y != ignore_index).nonzero(as_tuple=False).squeeze(-1)
        cnt = int(valid_idx.numel())
        counts.append(cnt)
        if cnt > 0:
            sel_hs.append(flat_h.index_select(0, valid_idx))
            sel_ys.append(flat_y.index_select(0, valid_idx))

    tok_sum = sum(counts)
    if tok_sum == 0:
        return [torch.zeros_like(hm) for hm in hms], 0.0, 0, {}

    cat_h = torch.cat(sel_hs, dim=0)
    cat_y = torch.cat(sel_ys, dim=0)
    with torch.amp.autocast("cuda", dtype=head_dt, enabled=(head_dev.type == "cuda")):
        tok_logp_all = vocab_tiled_token_logprobs(
            cat_h, lm_head, cat_y, vocab_chunk_size=vocab_chunk_size
        )

    pos = 0
    total_loss = tok_logp_all.new_zeros((), dtype=torch.float32)
    loss_sum = 0.0
    for cnt in counts:
        if cnt > 0:
            lp_m = tok_logp_all[pos : pos + cnt]
            loss_m = (-lp_m).sum() / float(cnt)
            total_loss = total_loss + loss_m / float(n_w)
            loss_sum += float(loss_m.detach().item())
            pos += cnt

    total_loss.backward()
    grad_h = [
        hm.grad.detach() if hm.grad is not None else torch.zeros_like(hm)
        for hm in hms
    ]
    return grad_h, loss_sum / float(n_w), tok_sum, {}


def batched_wave_sequence_logprobs(
    h_wave: list[torch.Tensor],
    lm_head: nn.Module,
    labels_wave: Sequence[torch.Tensor],
    apply_final_norm,
    head_dev: torch.device,
    head_dt: torch.dtype,
    *,
    vocab_chunk_size: int = 16384,
    ignore_index: int = -100,
    requires_grad: bool = True,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[int]]:
    """Compute exact differentiable sequence log-prob sums across all sequences in a wave with ONE `lm_head` decode."""
    hms: list[torch.Tensor] = []
    sel_hs: list[torch.Tensor] = []
    sel_ys: list[torch.Tensor] = []
    counts: list[int] = []
    for h_src, lbl in zip(h_wave, labels_wave):
        hm = h_src.to(device=head_dev, dtype=head_dt).detach()
        if requires_grad:
            hm.requires_grad_(True)
        hms.append(hm)
        with torch.amp.autocast("cuda", dtype=head_dt, enabled=(head_dev.type == "cuda")):
            normed = apply_final_norm(hm)
        shift_h = normed[:, :-1, :].contiguous()
        shift_y = lbl[:, 1:].contiguous().to(head_dev)
        flat_h = shift_h.reshape(-1, shift_h.shape[-1])
        flat_y = shift_y.reshape(-1)
        valid_idx = (flat_y != ignore_index).nonzero(as_tuple=False).squeeze(-1)
        cnt = int(valid_idx.numel())
        counts.append(cnt)
        if cnt > 0:
            sel_hs.append(flat_h.index_select(0, valid_idx))
            sel_ys.append(flat_y.index_select(0, valid_idx))

    if sum(counts) == 0:
        zeros = [hm.sum().float() * 0.0 for hm in hms]
        return hms, zeros, counts

    cat_h = torch.cat(sel_hs, dim=0)
    cat_y = torch.cat(sel_ys, dim=0)
    with torch.amp.autocast("cuda", dtype=head_dt, enabled=(head_dev.type == "cuda")):
        tok_logp_all = vocab_tiled_token_logprobs(
            cat_h, lm_head, cat_y, vocab_chunk_size=vocab_chunk_size
        )

    logps: list[torch.Tensor] = []
    pos = 0
    for hm, cnt in zip(hms, counts):
        if cnt > 0:
            logps.append(tok_logp_all[pos : pos + cnt].sum())
            pos += cnt
        else:
            logps.append(hm.sum().float() * 0.0)
    return hms, logps, counts
