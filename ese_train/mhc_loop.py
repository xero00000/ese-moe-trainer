"""ESE mHC-LoopMoE: Zero-KV-Growth 4-Stream Hyper-Connection Looped Latent Refinement.

Matches ESE's native C++ runtime (`src/llama-mhc-loop.{h,cpp}`) bit-for-bit:
  - Zero-init 4-stream mHC residual bridge (guaranteed exact Loop-0 identity at step 0)
  - Per-layer loop-step conditioning embeddings (`attn_embd`, `ffn_embd`) + Loop-Only LoRA
  - Lightweight Oracle Benefit-Gate trained on exact per-token loss gain (`loss_0 - loss_r > delta`)
  - Loop-Advantage Margin Loss preventing loop collapse on hard pivot tokens
  - Portable `general.type = "mhc_loop"` GGUF v3 exporter directly loadable by ESE `--loop-adapter`
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MHC_LOOP_FORMAT_VERSION = 1


@dataclass
class MHCLoopConfig:
    name: str = "alembic-v5-loop"
    start_layer: int = 24
    end_layer: int = 32
    max_loops: int = 1
    hidden_size: int = 2048
    stream_count: int = 4
    bridge_rank: int = 64
    lora_rank: int = 16
    lora_scale: float = 1.0
    gate_threshold: float = 0.50
    rms_eps: float = 1.0e-6
    use_layer_lora: bool = True
    use_benefit_gate: bool = True

    @property
    def stream_width(self) -> int:
        return int(self.hidden_size) * int(self.stream_count)

    @property
    def num_loop_layers(self) -> int:
        return int(self.end_layer) - int(self.start_layer)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (x_f32 * inv_rms * weight.float()).to(x.dtype)


class MHCStreamBridge(nn.Module):
    """Zero-init 4-stream Hyper-Connection residual bridge (1:1 parity with `llama_mhc_loop_build_bridge`).

    Input shapes:
        h_in_0:     [B, T, H * S]
        h_out_prev: [B, T, H * S]
    Output shape:
        h_in_r:     [B, T, H * S]
    """

    def __init__(
        self,
        hidden_size: int,
        stream_count: int = 4,
        bridge_rank: int = 64,
        rms_eps: float = 1.0e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.stream_count = int(stream_count)
        self.bridge_rank = int(bridge_rank)
        self.rms_eps = float(rms_eps)
        stream_width = self.hidden_size * self.stream_count

        self.norm = nn.Parameter(torch.ones(stream_width, dtype=torch.float32))
        self.stream_mix = nn.Parameter(torch.eye(self.stream_count, dtype=torch.float32))
        if self.bridge_rank > 0:
            # PyTorch F.linear(x, W) computes x @ W^T, so W has shape [out, in],
            # which in row-major numpy/GGUF matches GGML [in, out] = [K, M] with ZERO transpose!
            self.down = nn.Parameter(torch.empty(self.bridge_rank, self.hidden_size, dtype=torch.float32))
            self.up = nn.Parameter(torch.zeros(self.hidden_size, self.bridge_rank, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))
        else:
            self.register_parameter("down", None)
            self.register_parameter("up", None)
        # Zero-init per-stream residual gate -> tanh(0) == 0 -> exact Loop-0 identity at step 0!
        self.alpha = nn.Parameter(torch.zeros(self.stream_count, dtype=torch.float32))

    def forward(self, h_in_0: torch.Tensor, h_out_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = h_in_0.dtype
        b, t, w = h_in_0.shape
        h, s = self.hidden_size, self.stream_count
        if w != h * s:
            raise ValueError(f"Expected stream_width={h * s}, got {w}")

        delta = (h_out_prev - h_in_0).float()
        cur = _rms_norm(delta, self.norm, self.rms_eps)
        # Reshape [B, T, S, H] (matches GGML [H, S, T] where H is innermost contiguous dim!)
        cur_4d = cur.view(b, t, s, h)

        if self.down is not None and self.up is not None:
            ch = F.linear(F.silu(F.linear(cur_4d, self.down)), self.up)
            cur_4d = cur_4d + ch

        if s > 1:
            # Cross-stream mix: out[..., s_out, h] = sum_{s_in} stream_mix[s_out, s_in] * cur[..., s_in, h]
            cur_4d = torch.einsum("oi,btih->btoh", self.stream_mix.float(), cur_4d)

        gate = torch.tanh(self.alpha.float()).view(1, 1, s, 1)
        update = (cur_4d * gate).reshape(b, t, w)
        return (h_in_0.float() + update).to(orig_dtype)


class MHCLoopLayerAdapter(nn.Module):
    """Per-layer loop-step conditioning embeddings + Loop-Only LoRA (inactive on Loop-0)."""

    def __init__(
        self,
        hidden_size: int,
        max_loops: int = 1,
        lora_rank: int = 16,
        lora_scale: float = 1.0,
        use_lora: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.max_loops = int(max_loops)
        self.lora_rank = int(lora_rank) if use_lora else 0
        self.lora_scale = float(lora_scale)

        self.attn_embd = nn.Parameter(torch.zeros(max_loops, hidden_size, dtype=torch.float32))
        self.ffn_embd = nn.Parameter(torch.zeros(max_loops, hidden_size, dtype=torch.float32))

        if self.lora_rank > 0:
            self.attn_wo_lora_a = nn.Parameter(torch.empty(self.lora_rank, hidden_size, dtype=torch.float32))
            self.attn_wo_lora_b = nn.Parameter(torch.zeros(hidden_size, self.lora_rank, dtype=torch.float32))
            self.ffn_shexp_down_lora_a = nn.Parameter(torch.empty(self.lora_rank, hidden_size, dtype=torch.float32))
            self.ffn_shexp_down_lora_b = nn.Parameter(torch.zeros(hidden_size, self.lora_rank, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.attn_wo_lora_a, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.ffn_shexp_down_lora_a, a=math.sqrt(5))
        else:
            self.register_parameter("attn_wo_lora_a", None)
            self.register_parameter("attn_wo_lora_b", None)
            self.register_parameter("ffn_shexp_down_lora_a", None)
            self.register_parameter("ffn_shexp_down_lora_b", None)

    def add_attn_embd(self, x: torch.Tensor, loop_idx: int) -> torch.Tensor:
        r = min(int(loop_idx), self.max_loops - 1)
        return x + self.attn_embd[r].to(device=x.device, dtype=x.dtype)

    def add_ffn_embd(self, x: torch.Tensor, loop_idx: int) -> torch.Tensor:
        r = min(int(loop_idx), self.max_loops - 1)
        return x + self.ffn_embd[r].to(device=x.device, dtype=x.dtype)

    def apply_attn_lora(self, base_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if self.attn_wo_lora_a is None or self.attn_wo_lora_b is None:
            return base_out
        delta = F.linear(F.linear(x.float(), self.attn_wo_lora_a), self.attn_wo_lora_b) * self.lora_scale
        return base_out + delta.to(dtype=base_out.dtype)

    def apply_ffn_lora(self, base_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if self.ffn_shexp_down_lora_a is None or self.ffn_shexp_down_lora_b is None:
            return base_out
        delta = F.linear(F.linear(x.float(), self.ffn_shexp_down_lora_a), self.ffn_shexp_down_lora_b) * self.lora_scale
        return base_out + delta.to(dtype=base_out.dtype)


class OracleBenefitGate(nn.Module):
    """Lightweight probe predicting P(looping reduces NLL | H_out^(0)) (1:1 with `llama_mhc_loop_build_benefit_gate`)."""

    def __init__(self, stream_width: int, rms_eps: float = 1.0e-6) -> None:
        super().__init__()
        self.stream_width = int(stream_width)
        self.rms_eps = float(rms_eps)
        self.norm = nn.Parameter(torch.ones(stream_width, dtype=torch.float32))
        self.w = nn.Parameter(torch.zeros(stream_width, dtype=torch.float32))
        self.b = nn.Parameter(torch.tensor([-1.0], dtype=torch.float32))

    def forward_logits(self, h_out_0: torch.Tensor) -> torch.Tensor:
        normed = _rms_norm(h_out_0.float(), self.norm, self.rms_eps)
        return torch.einsum("btw,w->bt", normed, self.w.float()) + self.b.float()

    def forward(self, h_out_0: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(h_out_0))


class MHCLoopModule(nn.Module):
    """Complete trainable mHC-LoopMoE adapter module for `ese-moe-trainer`."""

    def __init__(self, cfg: MHCLoopConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.bridges = nn.ModuleList(
            [
                MHCStreamBridge(
                    hidden_size=cfg.hidden_size,
                    stream_count=cfg.stream_count,
                    bridge_rank=cfg.bridge_rank,
                    rms_eps=cfg.rms_eps,
                )
                for _ in range(cfg.max_loops)
            ]
        )
        self.layers = nn.ModuleDict(
            {
                str(il): MHCLoopLayerAdapter(
                    hidden_size=cfg.hidden_size,
                    max_loops=cfg.max_loops,
                    lora_rank=cfg.lora_rank,
                    lora_scale=cfg.lora_scale,
                    use_lora=cfg.use_layer_lora,
                )
                for il in range(cfg.start_layer, cfg.end_layer)
            }
        )
        self.benefit_gate = (
            OracleBenefitGate(cfg.stream_width, rms_eps=cfg.rms_eps)
            if cfg.use_benefit_gate
            else None
        )

    def bridge_for(self, loop_idx: int) -> MHCStreamBridge:
        idx = min(int(loop_idx), len(self.bridges) - 1)
        return self.bridges[idx]  # type: ignore[return-value]

    def layer_for(self, il: int) -> MHCLoopLayerAdapter | None:
        key = str(int(il))
        return self.layers[key] if key in self.layers else None  # type: ignore[return-value]

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def compute_loop_advantage_loss(
    logits_loop: torch.Tensor,
    loss_loop0_per_tok: torch.Tensor,
    labels: torch.Tensor,
    *,
    gate_logits: torch.Tensor | None = None,
    hard_quantile: float = 0.70,
    advantage_margin: float = 0.05,
    lambda_advantage: float = 0.50,
    lambda_gate: float = 0.25,
    benefit_delta: float = 0.08,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Loop-Advantage Margin Loss + Oracle Benefit-Gate BCE.

    Prevents the classic looped-LLM failure mode where the model ignores Loop-1:
      - Standard CE on all valid assistant tokens (`ce_all`)
      - Margin penalty on hard Loop-0 pivot tokens (top `1 - hard_quantile` by `loss_0`)
        explicitly requiring `loss_loop(t) <= loss_0(t) - margin`
      - Oracle Benefit-Gate BCE trained on `y_t = 1[loss_0(t) - loss_loop(t) > benefit_delta]`
    """
    shift_logits = logits_loop[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid = shift_labels != -100

    loss_r_tok = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)).float(),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(shift_labels)

    n_valid = valid.sum().clamp(min=1)
    ce_all = (loss_r_tok * valid).sum() / n_valid

    loss0_det = loss_loop0_per_tok.detach().float()
    if loss0_det.shape != loss_r_tok.shape:
        loss0_det = loss0_det[:, : loss_r_tok.size(1)]

    # Identify hard pivot tokens (top quantile of Loop-0 loss among valid assistant tokens)
    valid_l0 = loss0_det[valid]
    if valid_l0.numel() >= 4:
        q_thresh = torch.quantile(valid_l0, float(hard_quantile))
        hard_mask = valid & (loss0_det >= q_thresh)
    else:
        hard_mask = valid

    n_hard = hard_mask.sum().clamp(min=1)
    margin_violation = F.relu(loss_r_tok - loss0_det + float(advantage_margin))
    adv_loss = (margin_violation * hard_mask).sum() / n_hard

    total_loss = ce_all + float(lambda_advantage) * adv_loss

    gate_loss_val = 0.0
    oracle_pos_rate = 0.0
    if gate_logits is not None:
        g_shift = gate_logits[:, :-1].float()
        gain = (loss0_det - loss_r_tok.detach())
        oracle_y = (gain > float(benefit_delta)).float()
        oracle_pos_rate = float((oracle_y * valid).sum().item() / n_valid.item())
        gate_bce = F.binary_cross_entropy_with_logits(g_shift, oracle_y, reduction="none")
        gate_loss = (gate_bce * valid).sum() / n_valid
        total_loss = total_loss + float(lambda_gate) * gate_loss
        gate_loss_val = float(gate_loss.item())

    with torch.no_grad():
        mean_l0 = float((loss0_det * valid).sum().item() / n_valid.item())
        mean_lr = float(ce_all.item())
        mean_l0_hard = float((loss0_det * hard_mask).sum().item() / n_hard.item())
        mean_lr_hard = float((loss_r_tok * hard_mask).sum().item() / n_hard.item())

    metrics = {
        "loss_total": float(total_loss.item()),
        "ce_loop0": mean_l0,
        "ce_loopr": mean_lr,
        "ce_delta": mean_lr - mean_l0,
        "ce_hard_loop0": mean_l0_hard,
        "ce_hard_loopr": mean_lr_hard,
        "ce_hard_delta": mean_lr_hard - mean_l0_hard,
        "adv_loss": float(adv_loss.item()),
        "gate_loss": gate_loss_val,
        "oracle_pos_rate": oracle_pos_rate,
    }
    return total_loss, metrics


def export_mhc_loop_gguf(
    module: MHCLoopModule,
    out_path: str | Path,
    *,
    export_dtype: str = "f32",
) -> Path:
    """Export a trained `MHCLoopModule` to a single portable GGUF v3 file for ESE `--loop-adapter`."""
    import gguf

    cfg = module.cfg
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    proj_dtype = np.float16 if export_dtype == "f16" else np.float32

    writer = gguf.GGUFWriter(str(dest), arch="qwen4exp")
    writer.add_type("mhc_loop")
    writer.add_string("mhc_loop.name", str(cfg.name))
    writer.add_uint32("mhc_loop.version", MHC_LOOP_FORMAT_VERSION)
    writer.add_int32("mhc_loop.start_layer", int(cfg.start_layer))
    writer.add_int32("mhc_loop.end_layer", int(cfg.end_layer))
    writer.add_int32("mhc_loop.max_loops", int(cfg.max_loops))
    writer.add_int32("mhc_loop.hidden_size", int(cfg.hidden_size))
    writer.add_int32("mhc_loop.stream_count", int(cfg.stream_count))
    writer.add_int32("mhc_loop.bridge_rank", int(cfg.bridge_rank))
    writer.add_float32("mhc_loop.gate_threshold", float(cfg.gate_threshold))
    writer.add_float32("mhc_loop.rms_eps", float(cfg.rms_eps))
    writer.add_float32("mhc_loop.lora_scale", float(cfg.lora_scale))

    def _np32(t: torch.Tensor) -> np.ndarray:
        return np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype=np.float32)

    def _np_proj(t: torch.Tensor) -> np.ndarray:
        return np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype=proj_dtype)

    for r, br in enumerate(module.bridges):
        pfx = f"mhc_loop.bridge.r{r}."
        writer.add_tensor(pfx + "norm", _np32(br.norm))
        writer.add_tensor(pfx + "stream_mix", _np32(br.stream_mix))
        if br.down is not None and br.up is not None:
            writer.add_tensor(pfx + "down", _np_proj(br.down))
            writer.add_tensor(pfx + "up", _np_proj(br.up))
        writer.add_tensor(pfx + "alpha", _np32(br.alpha))

    for il in range(cfg.start_layer, cfg.end_layer):
        la = module.layer_for(il)
        if la is None:
            continue
        for r in range(cfg.max_loops):
            lpfx = f"mhc_loop.blk.{il}.r{r}."
            writer.add_tensor(lpfx + "attn_embd", _np32(la.attn_embd[r]))
            writer.add_tensor(lpfx + "ffn_embd", _np32(la.ffn_embd[r]))
        bpfx = f"mhc_loop.blk.{il}."
        if la.attn_wo_lora_a is not None and la.attn_wo_lora_b is not None:
            writer.add_tensor(bpfx + "attn_wo.lora_a", _np_proj(la.attn_wo_lora_a))
            writer.add_tensor(bpfx + "attn_wo.lora_b", _np_proj(la.attn_wo_lora_b))
        if la.ffn_shexp_down_lora_a is not None and la.ffn_shexp_down_lora_b is not None:
            writer.add_tensor(bpfx + "ffn_shexp_down.lora_a", _np_proj(la.ffn_shexp_down_lora_a))
            writer.add_tensor(bpfx + "ffn_shexp_down.lora_b", _np_proj(la.ffn_shexp_down_lora_b))

    if module.benefit_gate is not None:
        writer.add_tensor("mhc_loop.gate.norm", _np32(module.benefit_gate.norm))
        writer.add_tensor("mhc_loop.gate.w", _np32(module.benefit_gate.w))
        writer.add_tensor("mhc_loop.gate.b", _np32(module.benefit_gate.b))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return dest
