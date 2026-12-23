"""FuseSpec (arXiv:2612.37709) native PyTorch training & single-file GGUF bundle export.

Implements the exact components of FuseSpec (Single-Pass Row-Gated Self-Speculative Decoding):
  1. RowGatedLoRALinear (Eq. 3-4): zero-FLOP bit-exact verification bypass (h_t = 0)
     and drafting-only LoRA activation (h_t = 1), supporting both nn.Linear and
     UnslothGGUFLinear packed quantized base weights.
  2. FuseSpecBigramHead (Eq. 10, 13, Table 7): top-K candidate bigram correction MLP
     with detached feature/logit training and TV + CE loss weighted by exp(-j/7).
  3. FuseSpecMicroVerifier (Eq. 11, 14, 26, Table 7): 4-layer pre-norm causal Transformer
     with early-layer tap fusion h_tilde = h^(L) + a_0 * LayerNorm(h^(0)) and soft
     acceptance-probability BCE loss.
  4. Soft token embedding carry (Eq. 16) + Latency-aware DP prefix selector (Eq. 9, 19-24).
  5. Algorithm 2 joint two-round self-conditioned training step.
  6. Single-file `.gguf` FuseSpec bundle exporter directly loadable by ESE
     (`--spec-type fusespec --fusespec-adapter <bundle.gguf>`).
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Context-local row gate state:
#   None              -> bypass LoRA completely (teacher / verification pass; 0 FLOPs, bit-exact)
#   "all"             -> activate LoRA on all tokens
#   ("suffix", n_ver) -> skip prefix [0..n_ver-1] (0 FLOPs), activate LoRA on suffix [n_ver..]
#   torch.Tensor      -> float/bool row mask broadcastable to x.shape[:-1]
_FUSESPEC_ROW_GATE: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "fusespec_row_gate", default="__UNSET__"
)
_FUSESPEC_GLOBAL_GATE: Any = None

DEFAULT_FUSESPEC_TARGET_SUFFIXES: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.out_proj",
)


@dataclass
class FuseSpecConfig:
    """Hyperparameters matching arXiv:2612.37709 Table 7 & Appendix B.1.3."""

    hidden_size: int
    lora_rank: int = 64
    lora_alpha: float = 128.0
    block_size: int = 16
    max_branches: int = 5
    tap_layer: int = 0

    # Bigram correction head (Table 7)
    bigram_proj_dim: int = 256
    bigram_mlp_dim: int = 512
    bigram_top_k: int = 256

    # Soft embedding carry (Eq. 16)
    soft_embd_top_k: int = 64

    # Micro-verifier (Table 7, Eq. 11 & 26)
    mv_d_model: int = 176
    mv_n_layers: int = 4
    mv_n_heads: int = 8
    mv_ffn_dim: int = 704
    mv_ctx_window: int = 32

    # Joint training objective weights (Eq. 12-15, Appendix B.1.3)
    lambda_tv: float = 2.7
    lambda_ce: float = 0.3
    pos_decay_tau: float = 7.0
    lora_lr: float = 1e-4
    head_lr: float = 1e-3


@contextlib.contextmanager
def fusespec_row_gate(gate: Any, *, propagate_threads: bool = True) -> Iterator[None]:
    """Activate a FuseSpec row gate within this execution context.

    Args:
        gate:
            - ``None``: strictly bypass draft LoRA (teacher/verification pass, 0 FLOPs).
            - ``"all"``: apply draft LoRA to every token row.
            - ``("suffix", n_verify)``: bypass prefix rows ``[0..n_verify-1]`` (0 FLOPs)
              and apply draft LoRA only to drafting rows ``[n_verify..]``.
            - ``torch.Tensor``: per-token 0/1 mask broadcastable to ``x.shape[:-1]``.
        propagate_threads:
            When True (default), also exposes the gate to child worker threads
            (such as multi-GPU pipeline stage workers in ``LayerMajorEngine``).
    """
    global _FUSESPEC_GLOBAL_GATE
    token = _FUSESPEC_ROW_GATE.set(gate)
    prev_global = _FUSESPEC_GLOBAL_GATE
    if propagate_threads:
        _FUSESPEC_GLOBAL_GATE = gate
    try:
        yield
    finally:
        _FUSESPEC_ROW_GATE.reset(token)
        if propagate_threads:
            _FUSESPEC_GLOBAL_GATE = prev_global


def get_active_fusespec_row_gate() -> Any:
    val = _FUSESPEC_ROW_GATE.get()
    if val != "__UNSET__":
        return val
    return _FUSESPEC_GLOBAL_GATE


def _infer_linear_dims_and_device(base_layer: nn.Module) -> tuple[int, int, torch.device]:
    """Read (in_features, out_features, device) without dequantizing UnslothGGUFLinear."""
    if hasattr(base_layer, "in_features") and hasattr(base_layer, "out_features"):
        in_f = int(base_layer.in_features)
        out_f = int(base_layer.out_features)
    elif hasattr(base_layer, "shape") and len(base_layer.shape) == 2:
        out_f, in_f = int(base_layer.shape[0]), int(base_layer.shape[1])
    else:
        w = getattr(base_layer, "weight", None)
        if w is None or w.ndim != 2:
            raise ValueError(f"Unsupported linear module for RowGatedLoRALinear: {type(base_layer)}")
        out_f, in_f = int(w.shape[0]), int(w.shape[1])

    # Avoid accessing `.weight` property on UnslothGGUFLinear (triggers CPU dequantization!)
    params = getattr(base_layer, "_parameters", {})
    if "weight_packed" in params and params["weight_packed"] is not None:
        dev = params["weight_packed"].device
    elif "weight" in params and params["weight"] is not None:
        dev = params["weight"].device
    else:
        p0 = next(base_layer.parameters(), None)
        dev = p0.device if p0 is not None else torch.device("cpu")
    return in_f, out_f, dev


class RowGatedLoRALinear(nn.Module):
    """Row-Gated LoRA wrapper (FuseSpec Eq. 3-4) for nn.Linear & UnslothGGUFLinear.

    Computes ``y_t = W x_t + h_t * (alpha / r) * B(A x_t)``.
    When the active row gate is ``None`` (or all-zero), the adapter branch is completely
    skipped (0 FLOPs, bit-exact match with the frozen base linear layer).
    """

    def __init__(
        self,
        base_layer: nn.Module,
        rank: int = 64,
        alpha: float = 128.0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        in_f, out_f, dev = _infer_linear_dims_and_device(base_layer)
        self.base_layer = base_layer
        self.in_features = in_f
        self.out_features = out_f
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)

        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        self.lora_A = nn.Parameter(torch.empty((self.rank, in_f), device=dev, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((out_f, self.rank), device=dev, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def _apply_lora(self, x: torch.Tensor) -> torch.Tensor:
        a = self.lora_A.to(device=x.device, dtype=x.dtype)
        b = self.lora_B.to(device=x.device, dtype=x.dtype)
        return F.linear(F.linear(x, a), b) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        gate = get_active_fusespec_row_gate()
        if gate is None:
            return base_out

        if gate == "all":
            return base_out + self._apply_lora(x).to(base_out.dtype)

        if isinstance(gate, tuple) and len(gate) == 2 and gate[0] == "suffix":
            n_verify = int(gate[1])
            seq_dim = -2
            n_tok = x.shape[seq_dim]
            if n_verify >= n_tok:
                return base_out
            if n_verify <= 0:
                return base_out + self._apply_lora(x).to(base_out.dtype)
            x_draft = x.narrow(seq_dim, n_verify, n_tok - n_verify)
            delta = self._apply_lora(x_draft).to(base_out.dtype)
            prefix = base_out.narrow(seq_dim, 0, n_verify)
            suffix = base_out.narrow(seq_dim, n_verify, n_tok - n_verify) + delta
            return torch.cat((prefix, suffix), dim=seq_dim)

        if isinstance(gate, torch.Tensor):
            g = gate.to(device=x.device, dtype=base_out.dtype)
            while g.ndim < base_out.ndim:
                g = g.unsqueeze(-1)
            if not torch.any(g != 0):
                return base_out
            return base_out + g * self._apply_lora(x).to(base_out.dtype)

        raise TypeError(f"Unsupported fusespec_row_gate value: {gate!r}")


def attach_fusespec_row_gated_lora(
    model: nn.Module,
    *,
    rank: int = 64,
    alpha: float = 128.0,
    target_suffixes: Sequence[str] = DEFAULT_FUSESPEC_TARGET_SUFFIXES,
    lora_dtype: torch.dtype = torch.float32,
    freeze_base: bool = True,
) -> dict[str, RowGatedLoRALinear]:
    """Replace matching linear projections in ``model`` with ``RowGatedLoRALinear``.

    Matches modules whose full dotted name ends with one of ``target_suffixes`` (excluding
    vision/expert submodules). Returns a mapping ``module_name -> RowGatedLoRALinear``.
    """
    if freeze_base:
        for p in model.parameters():
            p.requires_grad_(False)

    suffixes = tuple(target_suffixes)
    targets: list[tuple[str, nn.Module, str, nn.Module]] = []

    for full_name, mod in model.named_modules():
        if not full_name:
            continue
        if isinstance(mod, RowGatedLoRALinear):
            continue
        low = full_name.lower()
        if ".visual." in low or ".vision_tower." in low or ".experts." in low:
            continue
        if any(full_name == s or full_name.endswith("." + s) for s in suffixes):
            parts = full_name.rsplit(".", 1)
            if len(parts) == 2:
                parent_name, child_name = parts
                parent = model.get_submodule(parent_name)
            else:
                parent = model
                child_name = parts[0]
            targets.append((full_name, parent, child_name, mod))

    attached: dict[str, RowGatedLoRALinear] = {}
    for full_name, parent, child_name, child in targets:
        wrapped = RowGatedLoRALinear(child, rank=rank, alpha=alpha, dtype=lora_dtype)
        setattr(parent, child_name, wrapped)
        attached[full_name] = wrapped
    return attached


def iter_fusespec_lora_modules(model: nn.Module) -> list[tuple[str, RowGatedLoRALinear]]:
    """Return all ``(name, RowGatedLoRALinear)`` pairs in deterministic order."""
    return [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, RowGatedLoRALinear)
    ]


class FuseSpecBigramHead(nn.Module):
    """Lightweight top-K Bigram Correction Head (arXiv:2612.37709 Eq. 10 & Table 7).

    s_i = lambda * l_i + (O_i W_o^T) MLP(W_h h_i + W_e e_{prev})
    """

    def __init__(
        self,
        hidden_size: int,
        proj_dim: int = 256,
        mlp_dim: int = 512,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.proj_dim = int(proj_dim)
        self.mlp_dim = int(mlp_dim)

        self.w_h = nn.Linear(self.hidden_size, self.proj_dim, bias=False)
        self.w_e = nn.Linear(self.hidden_size, self.proj_dim, bias=False)
        self.w_o = nn.Linear(self.hidden_size, self.proj_dim, bias=False)
        self.mlp_fc1 = nn.Linear(self.proj_dim, self.mlp_dim, bias=True)
        self.mlp_fc2 = nn.Linear(self.mlp_dim, self.proj_dim, bias=True)
        self.lam = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        # Small residual initialization so initial bigram correction stays near draft logits
        nn.init.zeros_(self.mlp_fc2.weight)
        nn.init.zeros_(self.mlp_fc2.bias)

    def forward(
        self,
        draft_hidden: torch.Tensor,
        prev_tok_embd: torch.Tensor,
        cand_out_embds: torch.Tensor,
        cand_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score top-K candidates.

        Args:
            draft_hidden:   ``[..., H]``
            prev_tok_embd:  ``[..., H]``
            cand_out_embds: ``[..., K, H]`` frozen output embeddings for candidate ids
            cand_logits:    ``[..., K]`` raw draft logits for candidate ids

        Returns:
            ``(scores [..., K], probs [..., K])`` in FP32.
        """
        h = draft_hidden.float()
        e = prev_tok_embd.float()
        o = cand_out_embds.float()
        l = cand_logits.float()

        z = self.w_h(h) + self.w_e(e)
        corr = self.mlp_fc2(F.silu(self.mlp_fc1(z)))  # [..., P]
        proj_o = self.w_o(o)  # [..., K, P]
        dot = torch.einsum("...kp,...p->...k", proj_o, corr)
        scores = self.lam * l + dot
        probs = F.softmax(scores, dim=-1)
        return scores, probs

    def compute_loss(
        self,
        draft_hidden: torch.Tensor,
        prev_tok_embd: torch.Tensor,
        cand_out_embds: torch.Tensor,
        cand_logits: torch.Tensor,
        target_probs_topk: torch.Tensor,
        target_pos_in_topk: torch.Tensor,
        *,
        lambda_tv: float = 2.7,
        lambda_ce: float = 0.3,
        pos_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact Eq. (13) bigram loss with detached draft features and candidate logits."""
        scores, probs = self.forward(
            draft_hidden.detach(),
            prev_tok_embd.detach(),
            cand_out_embds.detach(),
            cand_logits.detach(),
        )
        # Re-normalize target probabilities onto the top-K support for TV loss
        t_probs = target_probs_topk.detach().float()
        t_probs = t_probs / t_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        tv = 0.5 * torch.abs(t_probs - probs).sum(dim=-1)

        # Cross-entropy where target token falls inside top-K (ignore_index = -100)
        log_probs = F.log_softmax(scores, dim=-1)
        valid = target_pos_in_topk >= 0
        safe_idx = target_pos_in_topk.clamp_min(0).unsqueeze(-1)
        ce = -log_probs.gather(-1, safe_idx).squeeze(-1) * valid.float()

        per_pos = lambda_tv * tv + lambda_ce * ce
        if pos_weights is not None:
            w = pos_weights.to(device=per_pos.device, dtype=per_pos.dtype)
            return (per_pos * w).sum() / w.sum().clamp_min(1e-8)
        return per_pos.mean()


class _MicroVerifierBlock(nn.Module):
    """Single Pre-Norm Causal Transformer block for FuseSpec Micro-Verifier (Table 7)."""

    def __init__(self, d_model: int = 176, n_heads: int = 8, ffn_dim: int = 704) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"mv_d_model ({d_model}) must be divisible by mv_n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads

        self.attn_norm = nn.LayerNorm(self.d_model, eps=1e-5)
        self.attn_qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=True)
        self.attn_out = nn.Linear(self.d_model, self.d_model, bias=True)
        self.ffn_norm = nn.LayerNorm(self.d_model, eps=1e-5)
        self.ffn_up = nn.Linear(self.d_model, int(ffn_dim), bias=True)
        self.ffn_down = nn.Linear(int(ffn_dim), self.d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, L, D]
        N, L, D = x.shape
        h = self.attn_norm(x)
        qkv = self.attn_qkv(h).view(N, L, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [N, H, L, hd]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(N, L, D)
        x = x + self.attn_out(attn)

        h2 = self.ffn_norm(x)
        x = x + self.ffn_down(F.gelu(self.ffn_up(h2), approximate="none"))
        return x


class FuseSpecMicroVerifier(nn.Module):
    """4-layer Pre-Norm Causal Micro-Verifier (arXiv:2612.37709 Eq. 11, 14, 26 & Table 7)."""

    def __init__(
        self,
        hidden_size: int,
        d_model: int = 176,
        n_layers: int = 4,
        n_heads: int = 8,
        ffn_dim: int = 704,
        ctx_window: int = 32,
        block_size: int = 16,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.ffn_dim = int(ffn_dim)
        self.ctx_window = int(ctx_window)
        self.block_size = int(block_size)

        self.tap_norm = nn.LayerNorm(self.hidden_size, eps=1e-5)
        self.tap_weight = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))  # a_0 init 0 (Eq. 26)
        self.in_proj = nn.Linear(2 * self.hidden_size, self.d_model, bias=True)
        self.pos_embd = nn.Parameter(torch.zeros((self.ctx_window + self.block_size, self.d_model)))
        nn.init.normal_(self.pos_embd, mean=0.0, std=0.02)

        self.layers = nn.ModuleList(
            [_MicroVerifierBlock(self.d_model, self.n_heads, self.ffn_dim) for _ in range(self.n_layers)]
        )
        self.out_norm = nn.LayerNorm(self.d_model, eps=1e-5)
        self.out_head = nn.Linear(self.d_model, 1, bias=True)

    def fuse_tap(self, h_final: torch.Tensor, h_tap0: torch.Tensor | None) -> torch.Tensor:
        """Eq. (26): h_tilde = h^(L) + a_0 * LayerNorm(h^(0))."""
        hf = h_final.float()
        if h_tap0 is None:
            return hf
        return hf + self.tap_weight * self.tap_norm(h_tap0.float())

    def forward(
        self,
        ctx_fused_hidden: torch.Tensor | None,
        ctx_tok_embd: torch.Tensor | None,
        draft_fused_hidden: torch.Tensor,
        draft_tok_embd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict per-position acceptance logits & probabilities for ``draft_*`` rows.

        Inputs may be 2D ``[L, H]`` or 3D ``[N, L, H]``.
        Returns ``(logits, probs)`` of shape ``[B]`` or ``[N, B]``.
        """
        squeeze = draft_fused_hidden.ndim == 2
        if squeeze:
            draft_fused_hidden = draft_fused_hidden.unsqueeze(0)
            draft_tok_embd = draft_tok_embd.unsqueeze(0)
            if ctx_fused_hidden is not None and ctx_tok_embd is not None:
                ctx_fused_hidden = ctx_fused_hidden.unsqueeze(0)
                ctx_tok_embd = ctx_tok_embd.unsqueeze(0)

        dh = draft_fused_hidden.float()
        de = draft_tok_embd.float()
        n_draft = dh.shape[1]

        if ctx_fused_hidden is not None and ctx_tok_embd is not None and ctx_fused_hidden.shape[1] > 0:
            ch = ctx_fused_hidden[:, -self.ctx_window :].float()
            ce = ctx_tok_embd[:, -self.ctx_window :].float()
            n_ctx = ch.shape[1]
            h_all = torch.cat((ch, dh), dim=1)
            e_all = torch.cat((ce, de), dim=1)
        else:
            n_ctx = 0
            h_all = dh
            e_all = de

        feats = torch.cat((h_all, e_all), dim=-1)  # [N, L, 2H]
        x = self.in_proj(feats)
        max_pos = self.pos_embd.shape[0]
        pos_indices: list[int] = list(range(n_ctx)) + [
            min(self.ctx_window + d_idx, max_pos - 1) for d_idx in range(n_draft)
        ]
        pos = self.pos_embd[torch.tensor(pos_indices, device=x.device, dtype=torch.long)]
        x = x + pos.unsqueeze(0)

        for layer in self.layers:
            x = layer(x)

        x_draft = self.out_norm(x[:, n_ctx:, :])
        logits = self.out_head(x_draft).squeeze(-1)  # [N, n_draft]
        probs = torch.sigmoid(logits)
        if squeeze:
            return logits.squeeze(0), probs.squeeze(0)
        return logits, probs

    @staticmethod
    def compute_loss(
        accept_logits: torch.Tensor,
        target_token_probs: torch.Tensor,
        draft_token_probs: torch.Tensor,
    ) -> torch.Tensor:
        """Exact Eq. (14): BCE against soft acceptance probability min(1, p_i(x^i) / r_i(x^i))."""
        soft_target = torch.clamp(
            target_token_probs.detach().float() / draft_token_probs.detach().float().clamp_min(1e-8),
            min=0.0,
            max=1.0,
        )
        return F.binary_cross_entropy_with_logits(accept_logits.float(), soft_target)


class FuseSpecHeads(nn.Module):
    """All FuseSpec sidecar parameters: learned mask embedding, bigram head, and micro-verifier."""

    def __init__(self, config: FuseSpecConfig) -> None:
        super().__init__()
        self.config = config
        self.mask_embd = nn.Parameter(torch.zeros((config.hidden_size,), dtype=torch.float32))
        nn.init.normal_(self.mask_embd, mean=0.0, std=0.02)
        self.bigram = FuseSpecBigramHead(
            hidden_size=config.hidden_size,
            proj_dim=config.bigram_proj_dim,
            mlp_dim=config.bigram_mlp_dim,
        )
        self.micro_verifier = FuseSpecMicroVerifier(
            hidden_size=config.hidden_size,
            d_model=config.mv_d_model,
            n_layers=config.mv_n_layers,
            n_heads=config.mv_n_heads,
            ffn_dim=config.mv_ffn_dim,
            ctx_window=config.mv_ctx_window,
            block_size=config.block_size,
        )


def fusespec_soft_embeddings(
    draft_logits: torch.Tensor,
    tok_embd_weight: torch.Tensor,
    top_m: int = 64,
) -> torch.Tensor:
    """Exact Eq. (16): top-M probability-weighted frozen input token embeddings.

    Args:
        draft_logits:    ``[..., V]`` raw logits from previous drafting round
        tok_embd_weight: ``[V, H]`` frozen input embedding matrix
        top_m:           number of top candidate tokens (default 64)

    Returns:
        ``[..., H]`` soft token embeddings in FP32.
    """
    k = min(int(top_m), int(draft_logits.shape[-1]))
    top_vals, top_ids = torch.topk(draft_logits.float(), k=k, dim=-1)
    weights = F.softmax(top_vals, dim=-1)  # [..., k]
    emb_dev = tok_embd_weight.device
    gathered = F.embedding(top_ids.to(emb_dev), tok_embd_weight).to(
        device=draft_logits.device, dtype=torch.float32
    )  # [..., k, H]
    return torch.einsum("...k,...kh->...h", weights, gathered)


def fusespec_select_prefixes_dp(
    mv_probs: Sequence[float],
    draft_probs: Sequence[float],
    m_max: int,
    gamma_lat: float = 0.12,
    is_reused_tail: bool = False,
) -> tuple[list[int], float, float, float]:
    """Exact Eq. (9, 19-24) & Appendix D.1 DP provisional prefix selector.

    Matches ``llama_fusespec_select_prefixes_dp`` in ``src/llama-fusespec.cpp`` bit-for-bit.
    Returns ``(selected_k, expected_progress, coverage_prob, objective)``.
    """
    B = len(mv_probs)
    if B <= 0:
        return [], 0.0, 0.0, 0.0
    if B == 1:
        return [1], 1.0, 1.0, 2.0 - gamma_lat

    eff_m_max = max(1, min(int(m_max), B))

    def _clamp_p(p: float) -> float:
        return min(max(float(p), 1e-6), 1.0 - 1e-6)

    def _logit(p: float) -> float:
        c = _clamp_p(p)
        return math.log(c / (1.0 - c))

    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x)) if x >= 0.0 else math.exp(x) / (1.0 + math.exp(x))

    v_eff = [1.0] * (B + 1)
    for i in range(2, B + 1):
        vi = _clamp_p(mv_probs[i - 1])
        if is_reused_tail:
            v_eff[i] = vi
        else:
            di = _clamp_p(draft_probs[i - 1]) if i - 1 < len(draft_probs) else vi
            bi = _sigmoid(0.8 * _logit(vi) + 0.2 * _logit(di))
            v_eff[i] = max(vi, bi)

    S = [0.0] * (B + 1)
    w = [0.0] * (B + 1)
    S[1] = 1.0
    for k in range(2, B + 1):
        S[k] = S[k - 1] * v_eff[k]
        w[k - 1] = S[k - 1] - S[k]
    w[B] = S[B]

    P = [0.0] * (B + 1)
    for k in range(1, B + 1):
        P[k] = P[k - 1] + S[k]

    reserve_prefix1 = is_reused_tail and eff_m_max >= 2
    best_obj = -1e30
    best_prog = 0.0
    best_cov = 0.0
    best_ks: list[int] = [min(2, B)]

    for k_last in range(2, B + 1):
        base_prog = P[k_last]
        if not reserve_prefix1:
            obj1 = base_prog + S[k_last] - gamma_lat
            if obj1 > best_obj + 1e-9:
                best_obj = obj1
                best_prog = base_prog
                best_cov = S[k_last]
                best_ks = [k_last]

        if eff_m_max < 2:
            continue

        if reserve_prefix1:
            fixed_k = [1]
            fixed_w = w[1]
            cands = [(w[k], k) for k in range(2, k_last)]
            max_extra = eff_m_max - 2
        else:
            fixed_k = []
            fixed_w = 0.0
            cands = [(w[k], k) for k in range(1, k_last)]
            max_extra = eff_m_max - 1

        cands.sort(key=lambda t: (-t[0], t[1]))
        extra_sum = 0.0
        extra_ks: list[int] = []

        if reserve_prefix1:
            cov = S[k_last] + fixed_w
            obj = base_prog + cov - 2.0 * gamma_lat
            if obj > best_obj + 1e-9:
                best_obj = obj
                best_prog = base_prog
                best_cov = cov
                best_ks = sorted(fixed_k + [k_last])

        for idx in range(min(len(cands), max_extra)):
            extra_sum += cands[idx][0]
            extra_ks.append(cands[idx][1])
            m = len(fixed_k) + len(extra_ks) + 1
            cov = S[k_last] + fixed_w + extra_sum
            obj = base_prog + cov - float(m) * gamma_lat
            if obj > best_obj + 1e-9:
                best_obj = obj
                best_prog = base_prog
                best_cov = cov
                best_ks = sorted(fixed_k + extra_ks + [k_last])

    return best_ks, best_prog, best_cov, best_obj


def build_fusespec_training_attention_mask(
    n_prefix: int,
    block_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build 4D additive attention mask ``[1, 1, L, L]`` for single-branch FuseSpec training.

    Prefix rows ``[0..n_prefix-1]`` are strictly causal; drafting block rows
    ``[n_prefix..n_prefix+block_size-1]`` attend to the full prefix AND bidirectionally
    within the drafting block (arXiv:2612.37709 Fig. 2 / Eq. 25).
    """
    L = n_prefix + block_size
    neg_inf = torch.finfo(dtype).min
    mask = torch.full((L, L), neg_inf, device=device, dtype=dtype)
    # Causal on prefix
    if n_prefix > 0:
        tri = torch.tril(torch.ones((n_prefix, n_prefix), device=device, dtype=torch.bool))
        mask[:n_prefix, :n_prefix] = torch.where(tri, torch.zeros((), device=device, dtype=dtype), mask[:n_prefix, :n_prefix])
    # Draft block sees full prefix + bidirectional within block
    if block_size > 0:
        mask[n_prefix:, :] = 0.0
    return mask.unsqueeze(0).unsqueeze(0)


@dataclass
class FuseSpecStepStats:
    total_loss: float
    draft_loss: float
    bigram_loss: float
    mv_loss: float
    draft_top1_acc: float
    bigram_top1_acc: float
    mean_soft_accept: float


def fusespec_joint_training_step(
    forward_backbone_fn,
    tok_embd_weight: torch.Tensor,
    lm_head_fn,
    heads: FuseSpecHeads,
    input_ids: torch.Tensor,
    *,
    prefix_len: int,
    block_size: int | None = None,
    use_round2_soft_carry: bool = True,
    overlap_shift: int = 2,
    head_device: torch.device | None = None,
) -> tuple[torch.Tensor, FuseSpecStepStats]:
    """Exact Algorithm 2 joint training loss for FuseSpec (LoRA + Bigram + Micro-Verifier).

    Args:
        forward_backbone_fn:
            Callable ``(inputs_embeds, attention_mask, position_ids) -> (h_final, h_tap0)``
            where ``h_final`` and ``h_tap0`` have shape ``[1, L, H]``.
        tok_embd_weight:
            Frozen input token embedding matrix ``[V, H]`` (may reside on CPU or GPU).
        lm_head_fn:
            Callable ``(h_final [1, T, H]) -> logits [1, T, V]``.
        heads:
            ``FuseSpecHeads`` module holding ``mask_embd``, ``bigram``, and ``micro_verifier``.
        input_ids:
            ``[1, L_total]`` token sequence with ``L_total >= prefix_len + block_size``.
        prefix_len:
            Number of verified context tokens preceding the block.
        block_size:
            Draft block length ``B`` (defaults to ``heads.config.block_size``).
        use_round2_soft_carry:
            If True, executes Round 1 (mask-only) -> soft top-64 embeddings (Eq. 16) ->
            Round 2 (self-conditioned overlap) as in Algorithm 2.
        overlap_shift:
            Simulated accepted prefix shift ``k_hat`` between Round 1 and Round 2.

    Returns:
        ``(total_loss, FuseSpecStepStats)`` ready for ``total_loss.backward()``.
    """
    cfg = heads.config
    B = int(block_size if block_size is not None else cfg.block_size)
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    assert input_ids.shape[0] == 1, "fusespec_joint_training_step expects batch size 1 sequence"
    L_total = int(input_ids.shape[1])
    if prefix_len < 1 or prefix_len + B > L_total:
        raise ValueError(f"Need prefix_len >= 1 and prefix_len + B <= L_total ({prefix_len} + {B} > {L_total})")

    hdev = head_device if head_device is not None else heads.mask_embd.device
    emb_dev = tok_embd_weight.device

    def _lookup_emb(ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        return F.embedding(ids.to(emb_dev), tok_embd_weight).to(device=device, dtype=torch.float32)

    def _get_out_emb(ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        # Use lm_head.weight if callable is nn.Linear / module with .weight, else fall back to tok_embd
        w = getattr(lm_head_fn, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim == 2:
            return F.embedding(ids.to(w.device), w).to(device=device, dtype=torch.float32)
        return _lookup_emb(ids, device)

    L = prefix_len + B
    seq_ids = input_ids[:, :L]
    target_ids = seq_ids[:, prefix_len : prefix_len + B]  # [1, B]
    pos_ids = torch.arange(L, device=hdev, dtype=torch.long).unsqueeze(0)

    # 1. Frozen Teacher Pass (row gate = None -> 0 LoRA FLOPs, bit-exact base model)
    with torch.no_grad(), fusespec_row_gate(None):
        causal_mask = build_fusespec_training_attention_mask(L, 0, device=hdev)
        seq_emb = _lookup_emb(seq_ids, hdev)
        t_h_final, t_h_tap0 = forward_backbone_fn(seq_emb, causal_mask, pos_ids)
        # Position (prefix_len - 1 + j) predicts target_ids[:, j]
        t_pred_h = t_h_final[:, prefix_len - 1 : prefix_len - 1 + B, :]
        t_logits = lm_head_fn(t_pred_h).float()  # [1, B, V]
        t_probs = F.softmax(t_logits, dim=-1)

        ctx_slice = slice(max(0, prefix_len - cfg.mv_ctx_window), prefix_len)
        ctx_h_final = t_h_final[:, ctx_slice, :].detach().to(hdev)
        ctx_h_tap0 = (
            t_h_tap0[:, ctx_slice, :].detach().to(hdev) if t_h_tap0 is not None else None
        )
        ctx_emb = seq_emb[:, ctx_slice, :].detach().to(hdev)

    # 2. Construct draft query embeddings (Round 1 mask-only, optionally refined by Round 2 soft carry)
    draft_mask = build_fusespec_training_attention_mask(prefix_len, B, device=hdev)
    prefix_emb = seq_emb[:, :prefix_len, :].detach()
    mask_block = heads.mask_embd.view(1, 1, -1).expand(1, B, -1)

    if use_round2_soft_carry and B >= 2:
        k_hat = max(1, min(int(overlap_shift), B - 1))
        with torch.no_grad(), fusespec_row_gate(("suffix", prefix_len)):
            r1_in = torch.cat((prefix_emb, mask_block), dim=1)
            r1_h, _ = forward_backbone_fn(r1_in, draft_mask, pos_ids)
            r1_logits = lm_head_fn(r1_h[:, prefix_len:, :]).float()  # [1, B, V]
            soft_carry = fusespec_soft_embeddings(
                r1_logits[:, : B - k_hat, :], tok_embd_weight, top_m=cfg.soft_embd_top_k
            ).to(hdev)
        # Round 2 input: soft embeddings on overlap positions + learned mask_embd on tail
        draft_block_in = torch.cat((soft_carry.detach(), heads.mask_embd.view(1, 1, -1).expand(1, k_hat, -1)), dim=1)
    else:
        draft_block_in = mask_block

    # 3. Active Row-Gated Forward Pass (prefix h_t = 0, draft block h_t = 1)
    with fusespec_row_gate(("suffix", prefix_len)):
        fused_in = torch.cat((prefix_emb, draft_block_in), dim=1)
        d_h_all, d_tap0_all = forward_backbone_fn(fused_in, draft_mask, pos_ids)

    d_h_block = d_h_all[:, prefix_len:, :].to(hdev)  # [1, B, H]
    d_tap0_block = d_tap0_all[:, prefix_len:, :].to(hdev) if d_tap0_all is not None else None
    d_logits = lm_head_fn(d_h_block).float()  # [1, B, V]
    d_probs = F.softmax(d_logits, dim=-1)

    # Positional decay weights exp(-j / tau) (Eq. 12-13, Appendix B.1.3)
    pos_idx = torch.arange(B, device=hdev, dtype=torch.float32)
    pos_w = torch.exp(-pos_idx / float(cfg.pos_decay_tau))  # [B]

    # Loss 1: Draft distillation loss (Eq. 12: lambda_TV * TV + lambda_CE * CE)
    tv_draft = 0.5 * torch.abs(t_probs.to(hdev) - d_probs).sum(dim=-1).squeeze(0)  # [B]
    ce_draft = F.cross_entropy(
        d_logits.squeeze(0), target_ids.squeeze(0).to(hdev), reduction="none"
    )  # [B]
    loss_draft = ((cfg.lambda_tv * tv_draft + cfg.lambda_ce * ce_draft) * pos_w).sum() / pos_w.sum()

    # Loss 2: Bigram Correction Head (Eq. 13, detached features & candidate logits)
    K = min(int(cfg.bigram_top_k), int(d_logits.shape[-1]))
    cand_logits, cand_ids = torch.topk(d_logits.detach(), k=K, dim=-1)  # [1, B, K]
    cand_out_embds = _get_out_emb(cand_ids, hdev)  # [1, B, K, H]
    t_probs_topk = t_probs.to(hdev).gather(-1, cand_ids)  # [1, B, K]

    # Locate target_ids inside top-K candidates (-100 if absent)
    tgt_exp = target_ids.to(hdev).unsqueeze(-1)  # [1, B, 1]
    matches = cand_ids == tgt_exp  # [1, B, K]
    has_match = matches.any(dim=-1)
    target_pos_in_topk = torch.where(has_match, matches.float().argmax(dim=-1), torch.full_like(target_ids.to(hdev), -100))

    # Previous tokens for positions [prefix_len .. prefix_len + B - 1] are [prefix_len - 1 .. prefix_len + B - 2]
    prev_ids = seq_ids[:, prefix_len - 1 : prefix_len - 1 + B]
    prev_emb = _lookup_emb(prev_ids, hdev)  # [1, B, H]

    loss_bigram = heads.bigram.compute_loss(
        d_h_block.detach(),
        prev_emb.detach(),
        cand_out_embds.detach(),
        cand_logits.detach(),
        t_probs_topk.detach(),
        target_pos_in_topk.detach(),
        lambda_tv=cfg.lambda_tv,
        lambda_ce=cfg.lambda_ce,
        pos_weights=pos_w.unsqueeze(0),
    )

    with torch.no_grad():
        bg_scores, bg_probs = heads.bigram(
            d_h_block.detach(), prev_emb.detach(), cand_out_embds.detach(), cand_logits.detach()
        )
        bg_pick = bg_scores.argmax(dim=-1)  # [1, B] index into cand_ids
        bg_tok_ids = cand_ids.gather(-1, bg_pick.unsqueeze(-1)).squeeze(-1)  # [1, B]
        bg_tok_probs = bg_probs.gather(-1, bg_pick.unsqueeze(-1)).squeeze(-1)  # [1, B]
        tgt_prob_at_bg = t_probs.to(hdev).gather(-1, bg_tok_ids.unsqueeze(-1)).squeeze(-1)  # [1, B]
        draft_top1 = (d_logits.argmax(dim=-1) == target_ids.to(hdev)).float().mean().item()
        bigram_top1 = (bg_tok_ids == target_ids.to(hdev)).float().mean().item()

    # Loss 3: Micro-Verifier soft acceptance-probability BCE (Eq. 14 & 26)
    mv_ctx_fused = heads.micro_verifier.fuse_tap(ctx_h_final.detach(), ctx_h_tap0.detach() if ctx_h_tap0 is not None else None)
    mv_dft_fused = heads.micro_verifier.fuse_tap(d_h_block.detach(), d_tap0_block.detach() if d_tap0_block is not None else None)
    bg_tok_emb = _lookup_emb(bg_tok_ids, hdev).detach()

    mv_logits, _ = heads.micro_verifier(mv_ctx_fused, ctx_emb.detach(), mv_dft_fused, bg_tok_emb)
    loss_mv = heads.micro_verifier.compute_loss(mv_logits, tgt_prob_at_bg, bg_tok_probs)

    total_loss = loss_draft + loss_bigram + loss_mv
    soft_acc = torch.clamp(tgt_prob_at_bg / bg_tok_probs.clamp_min(1e-8), 0.0, 1.0).mean().item()

    stats = FuseSpecStepStats(
        total_loss=float(total_loss.detach().item()),
        draft_loss=float(loss_draft.detach().item()),
        bigram_loss=float(loss_bigram.detach().item()),
        mv_loss=float(loss_mv.detach().item()),
        draft_top1_acc=float(draft_top1),
        bigram_top1_acc=float(bigram_top1),
        mean_soft_accept=float(soft_acc),
    )
    return total_loss, stats


def _extract_layer_idx(module_name: str) -> int | None:
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", module_name)
    return int(m.group(1)) if m else None


def _read_gguf_tensor_shapes(base_gguf: str | Path) -> tuple[str, dict[str, tuple[int, ...]]]:
    """Read architecture string and GGML tensor shapes ``name -> (ne0, ne1, ...)`` from a base GGUF."""
    import gguf

    reader = gguf.GGUFReader(str(Path(base_gguf).resolve()))
    arch = ""
    arch_field = reader.get_field("general.architecture")
    if arch_field is not None:
        arch = str(bytes(arch_field.parts[arch_field.data[0]]).decode("utf-8"))
    shapes = {t.name: tuple(int(d) for d in t.shape) for t in reader.tensors}
    return arch, shapes


def export_fusespec_to_gguf(
    out_gguf: str | Path,
    heads: FuseSpecHeads,
    lora_modules: Mapping[str, RowGatedLoRALinear] | nn.Module,
    *,
    arch: str | None = None,
    lora_alpha: float | None = None,
    base_gguf: str | Path | None = None,
    lora_outtype: str = "f16",
    head_outtype: str = "f32",
) -> Path:
    """Export Row-Gated LoRA + Bigram Head + Micro-Verifier + Mask Embedding to ONE `.gguf` file.

    The exported bundle is directly loadable by ESE via:
        ``llama-cli -m base.gguf --spec-type fusespec --fusespec-adapter <out_gguf>``
    """
    import gguf

    out_path = Path(out_gguf).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    base_shapes: dict[str, tuple[int, ...]] = {}
    if base_gguf is not None:
        detected_arch, base_shapes = _read_gguf_tensor_shapes(base_gguf)
        if not arch:
            arch = detected_arch
    if not arch:
        arch = "llama"

    if isinstance(lora_modules, nn.Module):
        lora_map = dict(iter_fusespec_lora_modules(lora_modules))
    else:
        lora_map = dict(lora_modules)

    if not lora_map:
        raise ValueError("No RowGatedLoRALinear modules found to export!")

    first_mod = next(iter(lora_map.values()))
    alpha_val = float(lora_alpha if lora_alpha is not None else first_mod.alpha)

    lora_np_dtype = np.float16 if lora_outtype.lower() == "f16" else np.float32
    head_np_dtype = np.float16 if head_outtype.lower() == "f16" else np.float32

    writer = gguf.GGUFWriter(str(out_path), arch)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, alpha_val)

    cfg = heads.config
    writer.add_uint32("fusespec.hidden_size", int(cfg.hidden_size))
    writer.add_uint32("fusespec.block_size", int(cfg.block_size))
    writer.add_uint32("fusespec.top_k", int(cfg.bigram_top_k))
    writer.add_uint32("fusespec.soft_embd_top_k", int(cfg.soft_embd_top_k))
    writer.add_uint32("fusespec.tap_layer", int(cfg.tap_layer))
    writer.add_uint32("fusespec.max_branches", int(cfg.max_branches))
    writer.add_uint32("fusespec.bigram.proj_dim", int(cfg.bigram_proj_dim))
    writer.add_uint32("fusespec.bigram.mlp_dim", int(cfg.bigram_mlp_dim))
    writer.add_uint32("fusespec.mv.d_model", int(cfg.mv_d_model))
    writer.add_uint32("fusespec.mv.n_layers", int(cfg.mv_n_layers))
    writer.add_uint32("fusespec.mv.n_heads", int(cfg.mv_n_heads))
    writer.add_uint32("fusespec.mv.ffn_dim", int(cfg.mv_ffn_dim))
    writer.add_uint32("fusespec.mv.ctx_window", int(cfg.mv_ctx_window))

    # 1. Map & emit Row-Gated LoRA tensors (supporting merged attn_qkv_gate on Qwen4Exp)
    # Group linear_attn.in_proj_qkv + optional linear_attn.in_proj_z by layer index
    qkv_by_layer: dict[int, RowGatedLoRALinear] = {}
    z_by_layer: dict[int, RowGatedLoRALinear] = {}
    direct_suffix_map = {
        "self_attn.q_proj": "attn_q.weight",
        "self_attn.k_proj": "attn_k.weight",
        "self_attn.v_proj": "attn_v.weight",
        "self_attn.o_proj": "attn_output.weight",
        "linear_attn.out_proj": "ssm_out.weight",
    }

    def _add_lora_pair(base_tensor_name: str, a_arr: np.ndarray, b_arr: np.ndarray) -> None:
        # a_arr: [rank, in_dim] -> GGML ne=[in_dim, rank]
        # b_arr: [out_dim, rank] -> GGML ne=[rank, out_dim]
        if base_shapes:
            if base_tensor_name not in base_shapes:
                raise KeyError(
                    f"Exported LoRA target '{base_tensor_name}' not found in base GGUF '{base_gguf}'"
                )
            exp_in, exp_out = base_shapes[base_tensor_name][0], base_shapes[base_tensor_name][1]
            if a_arr.shape[1] != exp_in or b_arr.shape[0] != exp_out:
                raise ValueError(
                    f"Shape mismatch for '{base_tensor_name}': LoRA A={a_arr.shape}, B={b_arr.shape} "
                    f"vs base GGUF ne=({exp_in}, {exp_out})"
                )
        writer.add_tensor(f"{base_tensor_name}.lora_a", np.ascontiguousarray(a_arr, dtype=lora_np_dtype))
        writer.add_tensor(f"{base_tensor_name}.lora_b", np.ascontiguousarray(b_arr, dtype=lora_np_dtype))

    for mod_name, mod in lora_map.items():
        il = _extract_layer_idx(mod_name)
        if il is None:
            raise ValueError(f"Could not extract decoder layer index from module name '{mod_name}'")
        if mod_name.endswith("linear_attn.in_proj_qkv"):
            qkv_by_layer[il] = mod
            continue
        if mod_name.endswith("linear_attn.in_proj_z"):
            z_by_layer[il] = mod
            continue
        matched_gguf = None
        for sfx, gguf_sfx in direct_suffix_map.items():
            if mod_name.endswith(sfx):
                matched_gguf = f"blk.{il}.{gguf_sfx}"
                break
        if matched_gguf is None:
            raise ValueError(f"No GGUF tensor mapping defined for FuseSpec LoRA module '{mod_name}'")
        a_np = mod.lora_A.detach().to("cpu", dtype=torch.float32).numpy()
        b_np = mod.lora_B.detach().to("cpu", dtype=torch.float32).numpy()
        _add_lora_pair(matched_gguf, a_np, b_np)

    for il in sorted(set(qkv_by_layer.keys()) | set(z_by_layer.keys())):
        qkv_mod = qkv_by_layer.get(il)
        z_mod = z_by_layer.get(il)
        merged_name = f"blk.{il}.attn_qkv_gate.weight"
        split_name = f"blk.{il}.attn_qkv.weight"
        use_merged = (merged_name in base_shapes) or (arch == "qwen4exp" and split_name not in base_shapes)

        if use_merged:
            # Qwen4Exp GGUF merges [in_proj_qkv (8192); in_proj_z (4096)] into attn_qkv_gate.weight
            if merged_name in base_shapes:
                total_out = base_shapes[merged_name][1]
            elif qkv_mod is not None and z_mod is not None:
                total_out = qkv_mod.out_features + z_mod.out_features
            elif qkv_mod is not None:
                # Qwen4Exp: qkv = 2*key_dim + value_dim, z = value_dim = qkv/2 -> total = 1.5 * qkv
                total_out = (qkv_mod.out_features * 3) // 2
            else:
                raise ValueError(f"Cannot infer merged attn_qkv_gate width for layer {il}")

            if qkv_mod is not None and z_mod is None:
                a_np = qkv_mod.lora_A.detach().to("cpu", dtype=torch.float32).numpy()
                b_qkv = qkv_mod.lora_B.detach().to("cpu", dtype=torch.float32).numpy()
                b_full = np.zeros((total_out, b_qkv.shape[1]), dtype=np.float32)
                b_full[: b_qkv.shape[0], :] = b_qkv
                _add_lora_pair(merged_name, a_np, b_full)
            elif qkv_mod is not None and z_mod is not None:
                a_q = qkv_mod.lora_A.detach().to("cpu", dtype=torch.float32).numpy()
                b_q = qkv_mod.lora_B.detach().to("cpu", dtype=torch.float32).numpy()
                a_z = z_mod.lora_A.detach().to("cpu", dtype=torch.float32).numpy()
                b_z = z_mod.lora_B.detach().to("cpu", dtype=torch.float32).numpy()
                r_q, r_z = a_q.shape[0], a_z.shape[0]
                r_tot = r_q + r_z
                # ESE computes scale = alpha / r_tot; rescale B blocks to preserve exact per-branch alpha/r!
                a_cat = np.concatenate([a_q, a_z], axis=0)
                b_cat = np.zeros((total_out, r_tot), dtype=np.float32)
                b_cat[: b_q.shape[0], :r_q] = b_q * (float(r_tot) / float(r_q))
                b_cat[b_q.shape[0] : b_q.shape[0] + b_z.shape[0], r_q:] = b_z * (float(r_tot) / float(r_z))
                _add_lora_pair(merged_name, a_cat, b_cat)
            else:
                raise ValueError(f"in_proj_z LoRA without in_proj_qkv is unsupported on merged layer {il}")
        else:
            if qkv_mod is not None:
                _add_lora_pair(
                    split_name,
                    qkv_mod.lora_A.detach().to("cpu", dtype=torch.float32).numpy(),
                    qkv_mod.lora_B.detach().to("cpu", dtype=torch.float32).numpy(),
                )
            if z_mod is not None:
                _add_lora_pair(
                    f"blk.{il}.attn_gate.weight",
                    z_mod.lora_A.detach().to("cpu", dtype=torch.float32).numpy(),
                    z_mod.lora_B.detach().to("cpu", dtype=torch.float32).numpy(),
                )

    # 2. Emit FuseSpec sidecar head tensors (exact names & layouts read by src/llama-fusespec.cpp)
    def _add_head(name: str, t: torch.Tensor) -> None:
        arr = np.ascontiguousarray(t.detach().to("cpu", dtype=torch.float32).numpy(), dtype=head_np_dtype)
        if arr.ndim == 0:
            arr = arr.reshape((1,))
        writer.add_tensor(name, arr)

    _add_head("fusespec.mask_embd", heads.mask_embd)

    bg = heads.bigram
    _add_head("fusespec.bigram.w_h", bg.w_h.weight)
    _add_head("fusespec.bigram.w_e", bg.w_e.weight)
    _add_head("fusespec.bigram.w_o", bg.w_o.weight)
    _add_head("fusespec.bigram.mlp_fc1.weight", bg.mlp_fc1.weight)
    _add_head("fusespec.bigram.mlp_fc1.bias", bg.mlp_fc1.bias)
    _add_head("fusespec.bigram.mlp_fc2.weight", bg.mlp_fc2.weight)
    _add_head("fusespec.bigram.mlp_fc2.bias", bg.mlp_fc2.bias)
    _add_head("fusespec.bigram.lambda", bg.lam)

    mv = heads.micro_verifier
    _add_head("fusespec.mv.tap_norm.weight", mv.tap_norm.weight)
    _add_head("fusespec.mv.tap_norm.bias", mv.tap_norm.bias)
    _add_head("fusespec.mv.tap_weight", mv.tap_weight)
    _add_head("fusespec.mv.in_proj.weight", mv.in_proj.weight)
    _add_head("fusespec.mv.in_proj.bias", mv.in_proj.bias)
    _add_head("fusespec.mv.pos_embd", mv.pos_embd)
    _add_head("fusespec.mv.out_norm.weight", mv.out_norm.weight)
    _add_head("fusespec.mv.out_norm.bias", mv.out_norm.bias)
    _add_head("fusespec.mv.out_head.weight", mv.out_head.weight.squeeze(0))
    _add_head("fusespec.mv.out_head.bias", mv.out_head.bias)

    for l_idx, ly in enumerate(mv.layers):
        pfx = f"fusespec.mv.blk.{l_idx}"
        _add_head(f"{pfx}.attn_norm.weight", ly.attn_norm.weight)
        _add_head(f"{pfx}.attn_norm.bias", ly.attn_norm.bias)
        _add_head(f"{pfx}.attn_qkv.weight", ly.attn_qkv.weight)
        _add_head(f"{pfx}.attn_qkv.bias", ly.attn_qkv.bias)
        _add_head(f"{pfx}.attn_out.weight", ly.attn_out.weight)
        _add_head(f"{pfx}.attn_out.bias", ly.attn_out.bias)
        _add_head(f"{pfx}.ffn_norm.weight", ly.ffn_norm.weight)
        _add_head(f"{pfx}.ffn_norm.bias", ly.ffn_norm.bias)
        _add_head(f"{pfx}.ffn_up.weight", ly.ffn_up.weight)
        _add_head(f"{pfx}.ffn_up.bias", ly.ffn_up.bias)
        _add_head(f"{pfx}.ffn_down.weight", ly.ffn_down.weight)
        _add_head(f"{pfx}.ffn_down.bias", ly.ffn_down.bias)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return out_path


def load_gguf_packed_fusespec_on_cpu(
    gguf_path: str | Path,
    *,
    lora_rank: int = 64,
    lora_alpha: float = 128.0,
    block_size: int = 16,
    max_branches: int = 5,
    tap_layer: int = 0,
    target_suffixes: Sequence[str] = DEFAULT_FUSESPEC_TARGET_SUFFIXES,
    dtype: torch.dtype = torch.bfloat16,
    int8_frozen: bool = False,
) -> tuple[nn.Module, Any, FuseSpecHeads, dict[str, RowGatedLoRALinear]]:
    """Load a packed GGUF MoE on CPU (0 GiB VRAM peak) with Row-Gated FuseSpec LoRA & Heads."""
    from .fast_kernels import ensure_gguf_triton_kernels, get_gguf_kernel_backend_status

    ensure_gguf_triton_kernels()

    import unsloth  # noqa: F401 - registers Unsloth packed GGUF ops
    from unsloth.models.gguf_packed import (
        convert_gguf_packed_model,
        gguf_packed_load,
        gguf_packed_quantization_config,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = Path(gguf_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"GGUF file not found: {p}")

    with gguf_packed_load(str(p)):
        tokenizer = AutoTokenizer.from_pretrained(str(p.parent), gguf_file=p.name)
        model = AutoModelForCausalLM.from_pretrained(
            str(p.parent),
            gguf_file=p.name,
            quantization_config=gguf_packed_quantization_config(),
            dtype=dtype,
            device_map={"": "cpu"},
            low_cpu_mem_usage=True,
        )
        convert_gguf_packed_model(model, dtype=dtype)

    get_gguf_kernel_backend_status(log=True)

    lora_modules = attach_fusespec_row_gated_lora(
        model,
        rank=lora_rank,
        alpha=lora_alpha,
        target_suffixes=target_suffixes,
        lora_dtype=torch.float32,
        freeze_base=True,
    )
    if not lora_modules:
        raise RuntimeError(f"No modules matched FuseSpec target suffixes: {target_suffixes}")

    if int8_frozen:
        from .int8_ops import convert_frozen_linears_to_int8

        convert_frozen_linears_to_int8(model)

    hidden_size = int(getattr(model.config, "hidden_size", 0))
    if hidden_size <= 0:
        raise RuntimeError("Could not determine model.config.hidden_size for FuseSpecHeads")

    cfg = FuseSpecConfig(
        hidden_size=hidden_size,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        block_size=block_size,
        max_branches=max_branches,
        tap_layer=tap_layer,
    )
    heads = FuseSpecHeads(cfg)
    # Initialize mask_embd to match the base model's token embedding manifold (pad/eos row)
    # instead of tiny Gaussian noise, dramatically accelerating Step-1 draft convergence.
    try:
        emb_mod = getattr(getattr(model, "model", model), "embed_tokens", None)
        if emb_mod is not None:
            init_tok = getattr(model.config, "pad_token_id", None)
            if init_tok is None:
                init_tok = getattr(model.config, "eos_token_id", 0)
            if isinstance(init_tok, list):
                init_tok = init_tok[0]
            with torch.no_grad():
                p0 = next(emb_mod.parameters(), None)
                dev = p0.device if p0 is not None else torch.device("cpu")
                e0 = emb_mod(torch.tensor([int(init_tok or 0)], device=dev, dtype=torch.long))[0]
                heads.mask_embd.copy_(e0.to(device=heads.mask_embd.device, dtype=torch.float32))
    except Exception:
        pass
    return model, tokenizer, heads, lora_modules


def _pool_tap_hidden(t: torch.Tensor, hidden_size: int) -> torch.Tensor:
    """Mean-pool Hyper-Connection streams [B, L, hc*H] -> [B, L, H] to match ESE tap capture."""
    if t.shape[-1] == hidden_size:
        return t
    if hidden_size > 0 and t.shape[-1] % hidden_size == 0:
        hc = t.shape[-1] // hidden_size
        return t.view(*t.shape[:-1], hc, hidden_size).mean(dim=-2)
    return t


def _lookup_embed_module(emb_mod: nn.Module, ids: torch.Tensor, out_device: torch.device) -> torch.Tensor:
    p0 = next(emb_mod.parameters(), None)
    dev = p0.device if p0 is not None else torch.device("cpu")
    with torch.no_grad():
        emb = emb_mod(ids.to(dev, dtype=torch.long))
    return emb.to(device=out_device, dtype=torch.float32)


def _lookup_lm_head_rows(
    lm_head: nn.Module,
    ids: torch.Tensor,
    out_device: torch.device,
    cached_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fetch frozen output embedding rows [..., H] for candidate token ids (supports GGUF-packed lm_head)."""
    flat = ids.reshape(-1)
    with torch.no_grad():
        if cached_weight is not None:
            out = F.embedding(flat.to(cached_weight.device), cached_weight).to(
                device=out_device, dtype=torch.float32
            )
            return out.view(*ids.shape, -1)
        params = getattr(lm_head, "_parameters", {})
        if "weight" in params and isinstance(params["weight"], torch.Tensor) and params["weight"].ndim == 2:
            w = params["weight"]
            out = F.embedding(flat.to(w.device), w).to(device=out_device, dtype=torch.float32)
            return out.view(*ids.shape, -1)
        w = getattr(lm_head, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim == 2:
            out = F.embedding(flat.to(w.device), w).to(device=out_device, dtype=torch.float32)
            del w
            return out.view(*ids.shape, -1)
    raise RuntimeError(f"Unsupported lm_head type for FuseSpec output embedding lookup: {type(lm_head)}")


def fusespec_layer_major_step(
    engine: Any,
    heads: FuseSpecHeads,
    sequences: Sequence[torch.Tensor],
    *,
    prefix_len: int,
    block_size: int | None = None,
    use_round2_soft_carry: bool = True,
    overlap_shift: int = 2,
    optimizer_lora: torch.optim.Optimizer | None = None,
    optimizer_heads: torch.optim.Optimizer | None = None,
    max_grad_norm: float = 1.0,
    cached_lm_head_weight: torch.Tensor | None = None,
) -> tuple[Any, FuseSpecStepStats]:
    """Run ONE Algorithm 2 joint FuseSpec training step across asymmetric multi-GPU LayerMajorEngine.

    Works on full 40-layer 256-expert GGUF-packed MoEs (e.g., Qwen4-35B on 3 consumer GPUs):
      1. Teacher pass (row gate = None, 0 LoRA FLOPs) -> authoritative teacher top-K probs & context taps.
      2. Optional Round-1 pass (mask-only) -> soft top-64 carry embeddings (Eq. 16).
      3. Active Row-Gated Forward + Backward pass through LayerMajorEngine (`h_t = 0` on prefix,
         `h_t = 1` on draft block) optimizing LoRA + Bigram Head + 4-layer Micro-Verifier jointly!
    """
    cfg = heads.config
    B = int(block_size if block_size is not None else cfg.block_size)
    L = int(prefix_len) + B
    H = int(cfg.hidden_size)

    adapter = engine.adapter
    embed_dev = torch.device(f"cuda:{engine.plan.embed_device_index}")
    embed_dtype = engine.plan.stages[0].compute_dtype
    head_dev = torch.device(f"cuda:{engine.plan.head_device_index}")
    head_dtype = engine.plan.stages[-1].compute_dtype
    emb_mod = adapter.get_embed_table_module()
    lm_head = adapter.get_lm_head()
    layers = adapter.get_decoder_layers()
    tap_layer_mod = layers[int(cfg.tap_layer)]

    heads.to(head_dev)

    # Helper to run no-grad forward through all stages while capturing tap_layer output
    def _forward_nograd(mbs: list[dict[str, Any]], gate: Any) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        captured_taps: list[torch.Tensor] = []

        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            captured_taps.append(_pool_tap_hidden(t.detach(), H).to("cpu", dtype=torch.float32))

        handle = tap_layer_mod.register_forward_hook(_hook)
        try:
            with torch.no_grad(), fusespec_row_gate(gate):
                h_list: list[torch.Tensor] = []
                kw_list: list[dict[str, Any]] = []
                with torch.cuda.device(embed_dev):
                    for mb in mbs:
                        prep = adapter.prepare_microbatch(mb, embed_dev, embed_dtype)
                        h_list.append(prep.hidden_states)
                        kw_list.append(prep.layer_kwargs)
                for stage in engine.plan.stages:
                    h_list, _, _, _ = engine._run_stage_forward(
                        stage, h_list, kw_list, save_checkpoints=False, expected_live_waves=1
                    )
                for g in engine.plan.rig.gpus:
                    torch.cuda.synchronize(g.device)
                # Split stacked tap captures back into per-microbatch [1, L, H] tensors
                per_mb_taps: list[torch.Tensor] = []
                for ct in captured_taps:
                    for b_i in range(ct.shape[0]):
                        per_mb_taps.append(ct[b_i : b_i + 1])
                h_normed: list[torch.Tensor] = []
                with torch.cuda.device(head_dev):
                    for h_raw in h_list:
                        h_d = h_raw.to(device=head_dev, dtype=head_dtype)
                        h_normed.append(adapter.apply_final_norm(h_d).to(dtype=torch.float32))
                return h_normed, per_mb_taps
        finally:
            handle.remove()

    # Prepare normalized [1, L] sequences & masks
    eos_id = getattr(getattr(adapter, "config", None), "eos_token_id", 0)
    eos_id = eos_id[0] if isinstance(eos_id, list) else int(eos_id or 0)
    seq_list: list[torch.Tensor] = []
    for s in sequences:
        t = s.unsqueeze(0) if s.ndim == 1 else s
        if t.shape[1] < L:
            raise ValueError(f"Sequence length {t.shape[1]} < prefix_len + block_size ({L})")
        seq_list.append(t[:, :L].to(dtype=torch.long))

    causal_mask = build_fusespec_training_attention_mask(L, 0, device=torch.device("cpu"), dtype=torch.float32)
    draft_mask = build_fusespec_training_attention_mask(prefix_len, B, device=torch.device("cpu"), dtype=torch.float32)

    # 1. Teacher pass (zero LoRA FLOPs, bit-exact base model)
    teacher_mbs = [{"input_ids": s, "attention_mask": causal_mask} for s in seq_list]
    t_h_list, t_tap_list = _forward_nograd(teacher_mbs, gate=None)

    # Extract teacher probabilities & verified context slices
    K_bg = int(cfg.bigram_top_k)
    teacher_cache: list[dict[str, torch.Tensor]] = []
    ctx_start = max(0, prefix_len - int(cfg.mv_ctx_window))
    with torch.no_grad(), torch.cuda.device(head_dev):
        for idx, s in enumerate(seq_list):
            t_pred_h = t_h_list[idx][:, prefix_len - 1 : prefix_len - 1 + B, :].to(device=head_dev, dtype=head_dtype)
            t_logits = lm_head(t_pred_h).float()  # [1, B, V]
            t_probs = F.softmax(t_logits, dim=-1)
            k_eff = min(K_bg, int(t_probs.shape[-1]))
            t_top_p, t_top_ids = torch.topk(t_probs, k=k_eff, dim=-1)
            ctx_hf = t_h_list[idx][:, ctx_start:prefix_len, :].to(head_dev, dtype=torch.float32)
            ctx_ht0 = t_tap_list[idx][:, ctx_start:prefix_len, :].to(head_dev, dtype=torch.float32)
            ctx_e = _lookup_embed_module(emb_mod, s[:, ctx_start:prefix_len], head_dev)
            teacher_cache.append(
                {
                    "t_probs": t_probs.to("cpu"),
                    "t_top_p": t_top_p.to("cpu"),
                    "t_top_ids": t_top_ids.to("cpu"),
                    "ctx_hf": ctx_hf.to("cpu"),
                    "ctx_ht0": ctx_ht0.to("cpu"),
                    "ctx_e": ctx_e.to("cpu"),
                }
            )
    del t_h_list, t_tap_list

    # 2. Construct draft embeddings (Round 1 mask-only -> optional Round 2 soft top-64 carry)
    mask_vec_cpu = heads.mask_embd.detach().to("cpu", dtype=torch.float32).view(1, 1, H)
    draft_mbs: list[dict[str, Any]] = []

    def _make_ple_ids(s: torch.Tensor) -> torch.Tensor:
        ple = s.clone()
        ple[:, prefix_len:] = eos_id
        return ple

    if use_round2_soft_carry and B >= 2:
        k_hat = max(1, min(int(overlap_shift), B - 1))
        r1_mbs = []
        for s in seq_list:
            p_emb = _lookup_embed_module(emb_mod, s[:, :prefix_len], torch.device("cpu"))
            r1_emb = torch.cat((p_emb, mask_vec_cpu.expand(1, B, H)), dim=1)
            r1_mbs.append(
                {
                    "input_ids": s,
                    "inputs_embeds": r1_emb,
                    "ple_input_ids": _make_ple_ids(s),
                    "attention_mask": draft_mask,
                }
            )
        r1_h_list, _ = _forward_nograd(r1_mbs, gate=("suffix", prefix_len))
        with torch.no_grad(), torch.cuda.device(head_dev):
            for idx, s in enumerate(seq_list):
                r1_logits = lm_head(r1_h_list[idx][:, prefix_len : prefix_len + (B - k_hat), :].to(head_dtype)).float()
                k_soft = min(int(cfg.soft_embd_top_k), int(r1_logits.shape[-1]))
                top_v, top_ids = torch.topk(r1_logits, k=k_soft, dim=-1)
                w_soft = F.softmax(top_v, dim=-1).to("cpu")
                cand_e = _lookup_embed_module(emb_mod, top_ids.to("cpu"), torch.device("cpu"))
                soft_emb = torch.einsum("...k,...kh->...h", w_soft, cand_e)
                p_emb = _lookup_embed_module(emb_mod, s[:, :prefix_len], torch.device("cpu"))
                r2_emb = torch.cat((p_emb, soft_emb, mask_vec_cpu.expand(1, k_hat, H)), dim=1)
                draft_mbs.append(
                    {
                        "input_ids": s,
                        "inputs_embeds": r2_emb,
                        "ple_input_ids": _make_ple_ids(s),
                        "attention_mask": draft_mask,
                        "_fs_idx": idx,
                    }
                )
        del r1_h_list
    else:
        for idx, s in enumerate(seq_list):
            p_emb = _lookup_embed_module(emb_mod, s[:, :prefix_len], torch.device("cpu"))
            d_emb = torch.cat((p_emb, mask_vec_cpu.expand(1, B, H)), dim=1)
            draft_mbs.append(
                {
                    "input_ids": s,
                    "inputs_embeds": d_emb,
                    "ple_input_ids": _make_ple_ids(s),
                    "attention_mask": draft_mask,
                    "_fs_idx": idx,
                }
            )

    # 3. Active Row-Gated Forward + Backward pass via LayerMajorEngine
    if optimizer_heads is not None:
        optimizer_heads.zero_grad(set_to_none=True)

    # Capture tap0 on forward phase (first call per microbatch before recompute)
    fwd_taps_captured: list[torch.Tensor] = []

    def _tap_capture_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        if not torch.is_grad_enabled():
            t = out[0] if isinstance(out, tuple) else out
            pooled = _pool_tap_hidden(t.detach(), H).to("cpu", dtype=torch.float32)
            for b_i in range(pooled.shape[0]):
                fwd_taps_captured.append(pooled[b_i : b_i + 1])

    pos_idx = torch.arange(B, device=head_dev, dtype=torch.float32)
    pos_w = torch.exp(-pos_idx / float(cfg.pos_decay_tau))
    stats_accum = {"draft_loss": 0.0, "bigram_loss": 0.0, "mv_loss": 0.0, "d_acc": 0.0, "b_acc": 0.0, "soft_acc": 0.0, "n": 0}

    def _fusespec_loss_fn(h_final: torch.Tensor, lm_head_mod: nn.Module, mb: dict[str, Any]):
        idx = int(mb["_fs_idx"])
        tc = teacher_cache[idx]
        s = seq_list[idx]
        target_ids = s[:, prefix_len : prefix_len + B].to(head_dev)

        d_h_block = h_final[:, prefix_len : prefix_len + B, :]  # [1, B, H]
        d_logits = lm_head_mod(d_h_block).float()  # [1, B, V]
        d_probs = F.softmax(d_logits, dim=-1)
        t_probs = tc["t_probs"].to(head_dev, dtype=torch.float32)

        tv_draft = 0.5 * torch.abs(t_probs - d_probs).sum(dim=-1).squeeze(0)
        ce_draft = F.cross_entropy(d_logits.squeeze(0), target_ids.squeeze(0), reduction="none")
        loss_draft = ((cfg.lambda_tv * tv_draft + cfg.lambda_ce * ce_draft) * pos_w).sum() / pos_w.sum()

        # Bigram Head (detached features & logits, Eq. 13)
        k_eff = min(K_bg, int(d_logits.shape[-1]))
        cand_logits, cand_ids = torch.topk(d_logits.detach(), k=k_eff, dim=-1)
        cand_out_embds = _lookup_lm_head_rows(
            lm_head_mod, cand_ids, head_dev, cached_weight=cached_lm_head_weight
        )
        t_probs_topk = t_probs.gather(-1, cand_ids)
        matches = cand_ids == target_ids.unsqueeze(-1)
        target_pos_in_topk = torch.where(
            matches.any(dim=-1),
            matches.float().argmax(dim=-1),
            torch.full_like(target_ids, -100),
        )
        prev_emb = _lookup_embed_module(emb_mod, s[:, prefix_len - 1 : prefix_len - 1 + B], head_dev)
        loss_bigram = heads.bigram.compute_loss(
            d_h_block.detach(),
            prev_emb.detach(),
            cand_out_embds.detach(),
            cand_logits.detach(),
            t_probs_topk.detach(),
            target_pos_in_topk.detach(),
            lambda_tv=cfg.lambda_tv,
            lambda_ce=cfg.lambda_ce,
            pos_weights=pos_w.unsqueeze(0),
        )

        with torch.no_grad():
            bg_scores, bg_probs = heads.bigram(
                d_h_block.detach(), prev_emb.detach(), cand_out_embds.detach(), cand_logits.detach()
            )
            bg_pick = bg_scores.argmax(dim=-1)
            bg_tok_ids = cand_ids.gather(-1, bg_pick.unsqueeze(-1)).squeeze(-1)
            bg_tok_probs = bg_probs.gather(-1, bg_pick.unsqueeze(-1)).squeeze(-1)
            tgt_prob_at_bg = t_probs.gather(-1, bg_tok_ids.unsqueeze(-1)).squeeze(-1)
            d_acc = (d_logits.argmax(dim=-1) == target_ids).float().mean().item()
            b_acc = (bg_tok_ids == target_ids).float().mean().item()
            soft_acc = torch.clamp(tgt_prob_at_bg / bg_tok_probs.clamp_min(1e-8), 0.0, 1.0).mean().item()

        # Micro-Verifier (detached features & tap0, Eq. 14 & 26)
        d_tap0_block = (
            fwd_taps_captured[idx][:, prefix_len : prefix_len + B, :].to(head_dev, dtype=torch.float32)
            if idx < len(fwd_taps_captured)
            else None
        )
        mv_ctx_fused = heads.micro_verifier.fuse_tap(tc["ctx_hf"].to(head_dev), tc["ctx_ht0"].to(head_dev))
        mv_dft_fused = heads.micro_verifier.fuse_tap(d_h_block.detach(), d_tap0_block)
        bg_tok_emb = _lookup_embed_module(emb_mod, bg_tok_ids.to("cpu"), head_dev)
        mv_logits, _ = heads.micro_verifier(mv_ctx_fused, tc["ctx_e"].to(head_dev), mv_dft_fused, bg_tok_emb)
        loss_mv = heads.micro_verifier.compute_loss(mv_logits, tgt_prob_at_bg, bg_tok_probs)

        total_l = loss_draft + loss_bigram + loss_mv
        stats_accum["draft_loss"] += float(loss_draft.detach().item())
        stats_accum["bigram_loss"] += float(loss_bigram.detach().item())
        stats_accum["mv_loss"] += float(loss_mv.detach().item())
        stats_accum["d_acc"] += float(d_acc)
        stats_accum["b_acc"] += float(b_acc)
        stats_accum["soft_acc"] += float(soft_acc)
        stats_accum["n"] += 1
        return total_l, B, {}

    handle = tap_layer_mod.register_forward_hook(_tap_capture_hook)
    try:
        with fusespec_row_gate(("suffix", prefix_len)):
            metrics = engine.forward_backward_step(
                draft_mbs,
                _fusespec_loss_fn,
                optimizer=optimizer_lora,
                max_grad_norm=max_grad_norm,
            )
    finally:
        handle.remove()

    if optimizer_heads is not None:
        torch.nn.utils.clip_grad_norm_(heads.parameters(), max_grad_norm)
        optimizer_heads.step()

    n = max(1, stats_accum["n"])
    fs_stats = FuseSpecStepStats(
        total_loss=float(metrics.loss),
        draft_loss=stats_accum["draft_loss"] / n,
        bigram_loss=stats_accum["bigram_loss"] / n,
        mv_loss=stats_accum["mv_loss"] / n,
        draft_top1_acc=stats_accum["d_acc"] / n,
        bigram_top1_acc=stats_accum["b_acc"] / n,
        mean_soft_accept=stats_accum["soft_acc"] / n,
    )
    return metrics, fs_stats

