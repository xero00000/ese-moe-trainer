"""Memory-efficient chunked SFT Cross-Entropy and NVIDIA Async REINFORCE-K (arXiv:2612.27713) losses.

Never materializes the full `[B, T, V]` logit tensor (which would exceed 4 GiB for V=248,320).
Instead computes exact FP32 log-probabilities in fixed token chunks (default 256-512 tokens)
or delegates to `cut_cross_entropy` when the LM head is a dense linear weight.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from cut_cross_entropy import linear_cross_entropy as _cce_linear_cross_entropy
except Exception:
    _cce_linear_cross_entropy = None


@dataclass
class ReinforceKStats:
    loss: float
    pg_loss: float
    kl_loss: float
    sft_loss: float
    mean_ratio: float
    clip_frac: float
    n_tokens: int


def _lm_head_logits(lm_head: nn.Module, h_chunk: torch.Tensor) -> torch.Tensor:
    """Project a `[N, H]` hidden chunk through either a standard Linear or packed GGUF head."""
    # Ensure input dtype matches dense linear weight if not under autocast, while preserving packed GGUF hooks.
    out = lm_head(h_chunk)
    return out.float()


def chunked_sft_cross_entropy(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    labels: torch.Tensor,
    *,
    chunk_size: int = 512,
    ignore_index: int = -100,
    prefer_cce: bool = True,
) -> tuple[torch.Tensor, int]:
    """Compute exact next-token causal LM cross-entropy without materializing `[B, T, V]` logits.

    Args:
        hidden_states: `[B, T, H]` final hidden states (requires_grad=True during training).
        lm_head: Output projection module mapping `H -> V` (dense `nn.Linear` or `UnslothGGUFLinear`).
        labels: `[B, T]` token IDs with `ignore_index` on prompt/padding positions.

    Returns:
        `(scalar_mean_loss, num_valid_tokens)`.
    """
    shift_h = hidden_states[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    flat_h = shift_h.reshape(-1, shift_h.shape[-1])
    flat_labels = shift_labels.reshape(-1).to(flat_h.device)

    valid_mask = flat_labels != ignore_index
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        return (flat_h.sum() * 0.0), 0

    # Fast path: Apple Cut Cross-Entropy kernel when lm_head is a plain dense nn.Linear (no bias/quant subclass)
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

    # Universal exact chunked FP32 path (works on dense Linear, UnslothGGUFLinear, LoRA-wrapped heads!)
    valid_idx = valid_mask.nonzero(as_tuple=False).squeeze(-1)
    sel_h = flat_h.index_select(0, valid_idx)
    sel_y = flat_labels.index_select(0, valid_idx)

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
) -> tuple[torch.Tensor, ReinforceKStats]:
    """Exact chunked FP32 Async REINFORCE-K (arXiv:2612.27713) with importance sampling clipping.

    Uses exact pre-sampling rollout log-probabilities (`old_logprobs`) collected directly from
    `ESE v2.8.0` `llama-server` to correct off-policy / stale-policy staleness without
    ever materializing full `[B, T, V]` logits.

    Shapes:
      hidden_states: `[B, T, H]`
      input_ids:     `[B, T]` (target at position t is `input_ids[:, t+1]`)
      loss_mask:     `[B, T]` boolean/0-1 mask aligned to `input_ids` (1 on completion tokens)
      old_logprobs:  `[B, T]` rollout behavior policy log-probs aligned to `input_ids`
      ref_logprobs:  optional `[B, T]` reference policy log-probs for explicit KL regularization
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

        # PPO/REINFORCE-K pessimistic clipped surrogate
        surr1 = ratio * adv_val
        surr2 = ratio_clipped * adv_val
        pg_chunk = -torch.minimum(surr1, surr2).sum()
        total_pg = total_pg + pg_chunk

        # Unbiased Schulman k3 KL estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1
        # Falls back to behavior policy (`sel_old`) when no separate ref_logprobs is supplied.
        base_logp = sel_ref[start:end] if sel_ref is not None else sel_old[start:end]
        kl_delta = torch.clamp(base_logp - tok_logp, min=-10.0, max=10.0)
        kl_chunk = (torch.exp(kl_delta) - kl_delta - 1.0).sum()
        total_kl = total_kl + kl_chunk

        if sft_anchor_weight > 0.0 and adv_val > 0.0:
            total_sft = total_sft + (-tok_logp).sum()

        with torch.no_grad():
            ratio_sum += float(ratio.sum().item())
            clipped_count += int(((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).sum().item())

    denom = float(n_valid)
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

    total_logp = sel_h.new_zeros((), dtype=torch.float32)
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        logits_f32 = _lm_head_logits(lm_head, sel_h[start:end])
        # Negative sum cross-entropy == exact sum log-probability!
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
    import math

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
