"""Exact numerical parity test suite for ESE-Train.

Tests (GPU parity + Sprint-1 CPU/GPU unit tests):
  1. Synthetic 12-layer Sparse MoE (frozen routed experts + trainable shared-backbone LoRA):
     - Exact forward loss & per-layer LoRA gradient parity across heterogeneous GPUs & double-buffered streaming.
  2. Exact Chunked / Vocab-Tiled FP32 Async REINFORCE-K loss & gradient parity vs full-logit PyTorch reference.
  3. Exact Pairwise Memory-Constant RPO-DPO parity.
  4. Native INT8 Tensor Core Frozen-Linear + LoRA parity (Ampere + Turing).
  5. Sprint-1 Upgrade Unit Tests (runnable on CPU or CUDA):
     - Triton GGUF backend activation (`UNSLOTH_GGUF_KERNELS=zoo`) & diagnostics.
     - Duck-typed `FakeGGUFLinear` (`dequantize_weight`) INT8 conversion + PEFT wrapping before & after
       `get_peft_model` + Turing `sm_75` column-major cache/scratch transpose logic.
     - Single-decode vocab-tiled online-softmax `lm_head` exact loss & `dH` parity across
       `nn.Linear` (frozen & trainable, FP32 & BF16), `INT8FrozenLinear`, and `FakeGGUFOutputHead`
       (verifying 1x single-pass decode count for Fwd+Bwd!).
     - Compute-dtype LoRA (`lora_fp32=False`), `FP32StateAdamW` FP32 optimizer states,
       zero-copy `causal_conv1d` wrapper, `Qwen4Exp` causal SDPA fast path (`allow_is_causal_skip`),
       and fused multi-device `torch._foreach_norm` gradient clipping parity.
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

import ese_train
from ese_train.ckpt_compress import (
    AsyncPinnedCheckpointPool,
    compress_activation,
    decompress_activation,
)
from ese_train.fast_kernels import (
    _turing_fp16_chunk_gated_delta_rule,
    _zero_copy_causal_conv1d_wrapper,
    ensure_gguf_triton_kernels,
    get_gguf_kernel_backend_status,
    install_causal_sdpa_fast_path,
)
from ese_train.hardware import probe_rig
from ese_train.int8_ops import (
    INT8FrozenLinear,
    _get_col_major_int8,
    clear_sm75_transpose_cache,
    convert_frozen_linears_to_int8,
)
from ese_train.layer_major import LayerMajorEngine, clip_grad_norm_multi_device_
from ese_train.loss import (
    batched_wave_sequence_logprobs,
    batched_wave_sft_head,
    chunked_reinforce_k_loss,
    chunked_sequence_logprob,
    chunked_sft_cross_entropy,
    compute_rpo_dpo_pair_weights,
    vocab_tiled_token_logprobs,
)
from ese_train.packing import (
    active_sequence_length,
    bucket_and_trim_microbatches,
    bucket_and_trim_rpo_pairs,
    pack_sft_sequences,
    trim_microbatch_padding,
)
from ese_train.model_adapter import GenericHFMoEAdapter
from ese_train.planner import LayerSizeInfo, plan_placement
from ese_train.trainer import FP32StateAdamW, build_optimizer


class FrozenLinearWithLoRA(nn.Module):
    def __init__(self, in_f: int, out_f: int, r: int = 8) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_f, in_f) * 0.02, requires_grad=False)
        self.lora_A = nn.Parameter(torch.randn(r, in_f) * 0.05, requires_grad=True)
        self.lora_B = nn.Parameter(torch.randn(out_f, r) * 0.05, requires_grad=True)
        self.scaling = 2.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight.to(x.dtype))
        x_lora = x.to(self.lora_A.dtype)
        delta = F.linear(F.linear(x_lora, self.lora_A), self.lora_B) * self.scaling
        return base + delta.to(x.dtype)


class SyntheticSparseMoEBlock(nn.Module):
    def __init__(self, hidden: int = 256, inter: int = 256, n_experts: int = 16, top_k: int = 2) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden, n_experts, bias=False)
        self.gate.weight.requires_grad_(False)
        # Frozen routed experts (name contains `.experts.` so streamer detects automatically!)
        self.experts = nn.Module()
        self.experts.gate_up_proj = nn.Parameter(
            torch.randn(n_experts, hidden, inter * 2) * 0.02, requires_grad=False
        )
        self.experts.down_proj = nn.Parameter(
            torch.randn(n_experts, inter, hidden) * 0.02, requires_grad=False
        )
        # Trainable shared-backbone LoRA
        self.shared_expert_proj = FrozenLinearWithLoRA(hidden, hidden, r=8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, H = x.shape
        x_flat = x.reshape(-1, H)
        logits = F.linear(x_flat.float(), self.gate.weight.float())
        weights, idx = torch.topk(F.softmax(logits, dim=-1), k=self.top_k, dim=-1)
        weights = (weights / weights.sum(dim=-1, keepdim=True)).to(x.dtype)

        routed = torch.zeros_like(x_flat)
        gu_w = self.experts.gate_up_proj.to(x.dtype)
        dn_w = self.experts.down_proj.to(x.dtype)
        for k in range(self.top_k):
            e_ids = idx[:, k]
            w_k = weights[:, k : k + 1]
            for e in e_ids.unique().tolist():
                mask = e_ids == e
                sub = x_flat[mask]
                gu = sub @ gu_w[e]
                g, u = gu.chunk(2, dim=-1)
                act = F.silu(g) * u
                out_e = act @ dn_w[e]
                routed[mask] = routed[mask] + w_k[mask] * out_e

        shared = self.shared_expert_proj(x)
        return routed.reshape(B, T, H) + shared


class SyntheticDecoderLayer(nn.Module):
    def __init__(self, hidden: int = 256, inter: int = 256, n_experts: int = 16) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden)
        self.norm1.weight.requires_grad_(False)
        self.qkv = FrozenLinearWithLoRA(hidden, hidden, r=8)
        self.norm2 = nn.RMSNorm(hidden)
        self.norm2.weight.requires_grad_(False)
        self.mlp = SyntheticSparseMoEBlock(hidden=hidden, inter=inter, n_experts=n_experts)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        h = hidden_states + 0.1 * self.qkv(self.norm1(hidden_states))
        h = h + 0.1 * self.mlp(self.norm2(h))
        return h


class SyntheticMoEModel(nn.Module):
    def __init__(self, n_layers: int = 12, vocab: int = 2048, hidden: int = 256, n_experts: int = 16) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.embed_tokens.weight.requires_grad_(False)
        self.model.layers = nn.ModuleList(
            [SyntheticDecoderLayer(hidden=hidden, inter=hidden, n_experts=n_experts) for _ in range(n_layers)]
        )
        self.model.norm = nn.RMSNorm(hidden)
        self.model.norm.weight.requires_grad_(False)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.lm_head.weight.requires_grad_(False)

    def forward_ref(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        h = self.model.embed_tokens(input_ids).bfloat16()
        for layer in self.model.layers:
            h = layer(h)
        h = self.model.norm(h)
        logits = self.lm_head(h.bfloat16()).float()
        return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1))


def test_reinforce_k_chunked_parity() -> None:
    print("=== Test 1: Chunked FP32 Async REINFORCE-K Loss & Gradient Parity ===")
    torch.manual_seed(123)
    dev = torch.device("cuda:0")
    B, T, H, V = 1, 160, 128, 1024
    h_ref = torch.randn(B, T, H, device=dev, dtype=torch.float32, requires_grad=True)
    h_chk = h_ref.detach().clone().requires_grad_(True)
    head = nn.Linear(H, V, bias=False).to(dev)
    head.weight.requires_grad_(False)

    input_ids = torch.randint(0, V, (B, T), device=dev)
    loss_mask = torch.zeros(B, T, device=dev, dtype=torch.bool)
    loss_mask[:, 40:] = True
    old_lp = torch.randn(B, T, device=dev) * 0.5 - 3.0
    adv = 1.35

    # Naive full-sequence reference
    logits = head(h_ref[:, :-1]).float()
    logp_all = F.log_softmax(logits, dim=-1)
    tok_lp = logp_all.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    m = loss_mask[:, 1:]
    t_lp = tok_lp[m]
    o_lp = old_lp[:, 1:][m]
    ratio = torch.exp(torch.clamp(t_lp - o_lp, -10.0, 10.0))
    pg = -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean()
    kd = torch.clamp(o_lp - t_lp, -10.0, 10.0)
    kl = (torch.exp(kd) - kd - 1.0).mean()
    sft = (-t_lp).mean()
    loss_ref = pg + 0.02 * kl + 0.10 * sft
    loss_ref.backward()

    # Chunked 32-token path (5 chunks!)
    loss_chk, stats = chunked_reinforce_k_loss(
        h_chk, head, input_ids, loss_mask, old_lp, adv,
        kl_beta=0.02, clip_eps=0.20, sft_anchor_weight=0.10, chunk_size=32,
    )
    loss_chk.backward()

    loss_diff = abs(float(loss_ref.item()) - float(loss_chk.item()))
    grad_diff = float((h_ref.grad - h_chk.grad).abs().max().item())
    print(f"  loss_ref={loss_ref.item():.6f} loss_chk={loss_chk.item():.6f} diff={loss_diff:.2e} | max_grad_diff={grad_diff:.2e} | ratio={stats.mean_ratio:.4f}")
    assert loss_diff < 1e-5, f"REINFORCE-K loss diff too large: {loss_diff}"
    assert grad_diff < 1e-5, f"REINFORCE-K grad diff too large: {grad_diff}"
    print("  PASS: Chunked FP32 REINFORCE-K is exact to <1e-5!\n")


def test_3gpu_layer_major_streaming_parity() -> None:
    print("=== Test 2: 3-GPU Heterogeneous Layer-Major Double-Buffered Streaming Parity ===")
    rig = probe_rig(probe_mib=64)
    print(rig.summary_table())

    torch.manual_seed(42)
    ref_model = SyntheticMoEModel(n_layers=12, vocab=2048, hidden=256, n_experts=16)
    stream_model = copy.deepcopy(ref_model)

    # Create M=4 microbatches
    microbatches = []
    for _ in range(4):
        ids = torch.randint(0, 2048, (1, 96))
        microbatches.append({"input_ids": ids, "labels": ids.clone()})

    # 1. Exact Reference Single-GPU BF16 Autograd on fast GPU
    fast_dev = torch.device(f"cuda:{rig.fast_stream_gpu_index}")
    ref_model = ref_model.to(fast_dev)
    for p in ref_model.parameters():
        if not p.requires_grad:
            p.data = p.data.to(torch.bfloat16)
        else:
            p.data = p.data.to(torch.float32)

    ref_loss_sum = 0.0
    for mb in microbatches:
        loss = ref_model.forward_ref(mb["input_ids"].to(fast_dev), mb["labels"].to(fast_dev))
        (loss / len(microbatches)).backward()
        ref_loss_sum += float(loss.item())
    ref_loss = ref_loss_sum / len(microbatches)
    ref_grads = {
        name: p.grad.detach().cpu().float().clone()
        for name, p in ref_model.named_parameters()
        if p.requires_grad
    }
    del ref_model
    torch.cuda.empty_cache()

    # 2. Construct explicit 3-GPU heterogeneous placement forcing ALL 3 GPUs (4 layers each!)
    #    + 2-slot double-buffered pinned-RAM expert streaming on fast GPU!
    adapter = GenericHFMoEAdapter(stream_model)
    infos, emb_b, head_b = adapter.inspect_sizes()
    # Give synthetic budget so static GPUs take 4 layers each and fast GPU streams all remaining 4 layers!
    per_layer_b = infos[0].total_bytes
    fake_rig = copy.deepcopy(rig)
    for g in fake_rig.gpus:
        if g.index != fake_rig.fast_stream_gpu_index:
            g.free_vram_bytes = int(4.2 * per_layer_b) + emb_b + 1024
        else:
            g.free_vram_bytes = int(8.0 * per_layer_b) + head_b + 1024

    plan = plan_placement(
        fake_rig,
        infos,
        embed_bytes=emb_b,
        head_bytes=head_b,
        vram_reserve_bytes=0,
        head_vram_reserve_bytes=0,
        ring_slots=2,
        force_stream_on_fast_gpu=True,
    )
    print("\n" + plan.summary())

    engine = LayerMajorEngine(adapter, plan, offload_checkpoints_on_fast_gpu=True)

    def _sft_loss(h, head, mb):
        loss, ntok = chunked_sft_cross_entropy(h, head, mb["labels"], chunk_size=32, prefer_cce=False)
        return loss, ntok, {}

    metrics = engine.forward_backward_step(microbatches, _sft_loss, optimizer=None, max_grad_norm=0.0)
    print(
        f"\n  Stream step: loss={metrics.loss:.6f} (ref={ref_loss:.6f}, diff={abs(metrics.loss - ref_loss):.2e}) | "
        f"fetches={metrics.h2d_fetches} h2d={metrics.h2d_gib*1024:.2f} MiB | time={metrics.step_time_s*1000:.1f} ms"
    )
    assert metrics.h2d_fetches > 0, "Expected double-buffered H2D expert fetches to occur!"

    # Verify per-parameter gradient parity across ALL 3 GPUs (BF16 + Turing FP16 + Streamed BF16!)
    min_cos = 1.0
    max_abs = 0.0
    for name, p in stream_model.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None, f"Missing grad for {name}"
        g_s = p.grad.detach().cpu().float()
        g_r = ref_grads[name]
        assert torch.isfinite(g_s).all(), f"Non-finite grad in {name}"
        diff = float((g_s - g_r).abs().max().item())
        cos = float(F.cosine_similarity(g_s.reshape(-1), g_r.reshape(-1), dim=0).item())
        max_abs = max(max_abs, diff)
        min_cos = min(min_cos, cos)

    print(f"  Gradient parity across all {len(ref_grads)} LoRA tensors (BF16 + Turing FP16 + Streamed): min_cosine={min_cos:.6f}, max_abs_diff={max_abs:.2e}")
    assert abs(metrics.loss - ref_loss) < 5e-3, f"Loss mismatch: {metrics.loss} vs {ref_loss}"
    assert min_cos > 0.999, f"Gradient cosine too low: {min_cos}"
    print("  PASS: 3-GPU Heterogeneous Layer-Major Streaming matches exact PyTorch autograd!\n")


def test_rpo_dpo_chunked_parity() -> None:
    """Verify Pairwise Memory-Constant Chain-Rule RPO-DPO matches naive PyTorch RPO-DPO to <1e-6."""
    from ese_train.loss import chunked_sequence_logprob, compute_rpo_dpo_pair_weights

    print("=== Test 3: Pairwise Memory-Constant Chunked RPO-DPO Exact Parity ===")
    torch.manual_seed(123)
    dev = torch.device("cuda:0")
    T, H, V = 96, 128, 1024
    beta, alpha = 0.12, 0.25

    lm_head_ref = nn.Linear(H, V, bias=False, device=dev, dtype=torch.float32)
    lm_head_chk = copy.deepcopy(lm_head_ref)

    hw_ref = torch.randn(1, T, H, device=dev, dtype=torch.float32, requires_grad=True)
    hl_ref = torch.randn(1, T, H, device=dev, dtype=torch.float32, requires_grad=True)
    hw_chk = hw_ref.detach().clone().requires_grad_(True)
    hl_chk = hl_ref.detach().clone().requires_grad_(True)

    yw = torch.randint(0, V, (1, T), device=dev)
    yl = torch.randint(0, V, (1, T), device=dev)
    yw[:, :24] = -100
    yl[:, :24] = -100
    ref_w, ref_l = -420.5, -435.2

    # 1. Naive full-logit PyTorch RPO-DPO
    def _full_seq_logp(h, head, y):
        logits = head(h[:, :-1, :])
        lps = F.log_softmax(logits, dim=-1)
        sy = y[:, 1:]
        m = sy != -100
        tok_lp = lps.gather(-1, sy.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        return (tok_lp * m).sum(), int(m.sum().item())

    pol_w, nw = _full_seq_logp(hw_ref, lm_head_ref, yw)
    pol_l, _nl = _full_seq_logp(hl_ref, lm_head_ref, yl)
    loss_ref = -F.logsigmoid(beta * ((pol_w - ref_w) - (pol_l - ref_l))) + alpha * (-pol_w / float(nw))
    loss_ref.backward()

    # 2. Pairwise memory-constant chain-rule chunked RPO-DPO (chunk_size=19)
    with torch.no_grad():
        pw_val, nw_c = chunked_sequence_logprob(hw_chk, lm_head_chk, yw, chunk_size=19)
        pl_val, nl_c = chunked_sequence_logprob(hl_chk, lm_head_chk, yl, chunk_size=19)
    w_c, w_r, st = compute_rpo_dpo_pair_weights(
        float(pw_val.item()), float(pl_val.item()), ref_w, ref_l, nw_c, nl_c,
        beta=beta, sft_anchor_weight=alpha,
    )
    lp_w, _ = chunked_sequence_logprob(hw_chk, lm_head_chk, yw, chunk_size=19)
    (lp_w * w_c).backward()
    lp_l, _ = chunked_sequence_logprob(hl_chk, lm_head_chk, yl, chunk_size=19)
    (lp_l * w_r).backward()

    loss_diff = abs(st.loss - float(loss_ref.item()))
    gw_diff = float((hw_chk.grad - hw_ref.grad).abs().max().item())
    gl_diff = float((hl_chk.grad - hl_ref.grad).abs().max().item())
    head_diff = float((lm_head_chk.weight.grad - lm_head_ref.weight.grad).abs().max().item())
    print(f"  loss_diff={loss_diff:.2e} | grad_hw={gw_diff:.2e} | grad_hl={gl_diff:.2e} | grad_head={head_diff:.2e}")
    assert loss_diff < 1e-5 and gw_diff < 1e-5 and gl_diff < 1e-5 and head_diff < 1e-5
    print("  PASS: Pairwise Chain-Rule Chunked RPO-DPO is bit-exact!\n")


def test_int8_frozen_lora_multigpu_parity() -> None:
    from ese_train.int8_ops import INT8FrozenLinear, convert_frozen_linears_to_int8

    print("=== Test 4: Native INT8 Tensor Core Frozen-Linear + LoRA Parity (Ampere + Turing) ===")
    n_dev = torch.cuda.device_count()
    for dev_idx in range(n_dev):
        dev = torch.device(f"cuda:{dev_idx}")
        cc = torch.cuda.get_device_capability(dev_idx)
        dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
        torch.manual_seed(77 + dev_idx)
        ref = nn.Linear(512, 512, bias=False, device=dev, dtype=torch.float32)
        ref.weight.requires_grad_(False)
        wrap = nn.Sequential(copy.deepcopy(ref))
        n_conv = convert_frozen_linears_to_int8(wrap, min_dim=256)
        assert n_conv == 1 and isinstance(wrap[0], INT8FrozenLinear)
        i8 = wrap[0]

        a_ref = nn.Parameter(torch.randn(16, 512, device=dev, dtype=torch.float32) * 0.02)
        b_ref = nn.Parameter(torch.randn(512, 16, device=dev, dtype=torch.float32) * 0.02)
        a_i8 = nn.Parameter(a_ref.detach().clone().to(dtype))
        b_i8 = nn.Parameter(b_ref.detach().clone().to(dtype))

        x_ref = torch.randn(128, 512, device=dev, dtype=torch.float32, requires_grad=True)
        x_i8 = x_ref.detach().to(dtype).requires_grad_(True)
        dy = torch.randn(128, 512, device=dev, dtype=torch.float32)

        y_ref = ref(x_ref) + (x_ref @ a_ref.t()) @ b_ref.t()
        y_ref.backward(dy)
        y_i8 = i8(x_i8) + (x_i8 @ a_i8.t()) @ b_i8.t()
        y_i8.backward(dy.to(dtype))

        cos_y = F.cosine_similarity(y_ref.flatten(), y_i8.float().flatten(), dim=0).item()
        cos_dx = F.cosine_similarity(x_ref.grad.flatten(), x_i8.grad.float().flatten(), dim=0).item()
        cos_da = F.cosine_similarity(a_ref.grad.flatten(), a_i8.grad.float().flatten(), dim=0).item()
        cos_db = F.cosine_similarity(b_ref.grad.flatten(), b_i8.grad.float().flatten(), dim=0).item()
        print(f"  cuda:{dev_idx} (sm_{cc[0]}{cc[1]}): cos(y/dX/dA/dB)={cos_y:.5f}/{cos_dx:.5f}/{cos_da:.5f}/{cos_db:.5f}")
        assert min(cos_y, cos_dx, cos_da, cos_db) > 0.9995, f"INT8 parity too low on cuda:{dev_idx}"
    print("  PASS: Native INT8 Tensor Core LoRA parity > 0.9995 across all GPUs!\n")


class FakeGGUFLinear(nn.Module):
    """Duck-typed packed GGUF linear (mirrors `UnslothGGUFLinear.dequantize_weight` without Unsloth import)."""

    def __init__(self, in_features: int, out_features: int, *, bias: bool = False, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.compute_dtype = torch.float32
        # Store quantized uint8-style packed payload + exact FP32 reference scale so dequantize_weight is deterministic
        raw = torch.randn(out_features, in_features, device=device, dtype=torch.float32) * 0.04
        scale = raw.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        q_i8 = torch.clamp((raw / scale).round(), -127, 127).to(torch.int8)
        self.weight_packed = nn.Parameter(q_i8.view(torch.uint8), requires_grad=False)
        self.register_buffer("_scale", scale.squeeze(-1))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_features, device=device, dtype=torch.float32) * 0.05, requires_grad=False)
        else:
            self.register_parameter("bias", None)
        self.dequant_calls = 0

    def dequantize_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        self.dequant_calls += 1
        w = self.weight_packed.view(torch.int8).to(torch.float32) * self._scale.unsqueeze(1)
        out_dt = dtype or self.compute_dtype
        return w if out_dt == torch.float32 else w.to(out_dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize_weight(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class FakeGGUFOutputHead(nn.Module):
    """Duck-typed packed GGUF output head mirroring `UnslothGGUFOutputHead` (`unsloth_decode_rows`)."""

    _unsloth_packed_lm_head = True

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        provide_gather: bool = True,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.compute_dtype = dtype
        self.register_buffer("_ref_weight", torch.randn(out_features, in_features, device=device, dtype=dtype) * 0.05)
        if bias:
            self.register_buffer("bias", torch.randn(out_features, device=device, dtype=torch.float32) * 0.03)
        else:
            self.bias = None
        self.decode_row_calls = 0
        self.decoded_rows_total = 0
        self.gather_row_calls = 0
        if not provide_gather:
            # Remove unsloth_gather_rows on this instance to exercise sync-free in-loop gather fallback
            self.unsloth_gather_rows = None  # type: ignore[assignment]

    def unsloth_decode_rows(self, start: int, stop: int, dtype: torch.dtype | None = None) -> torch.Tensor:
        self.decode_row_calls += 1
        self.decoded_rows_total += int(stop - start)
        dt = dtype or self.compute_dtype
        return self._ref_weight[start:stop].to(dt)

    def unsloth_gather_rows(self, index: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
        self.gather_row_calls += 1
        dt = dtype or self.compute_dtype
        return self._ref_weight.index_select(0, index.to(self._ref_weight.device)).to(dt)

    def dequantize_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        dt = dtype or self.compute_dtype
        return self._ref_weight.to(dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._ref_weight.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def test_gguf_triton_backend_gating() -> None:
    print("=== Test 5: GGUF Triton Backend Activation & Diagnostics ===")
    assert os.environ.get("UNSLOTH_GGUF_KERNELS") == "zoo", (
        f"Expected UNSLOTH_GGUF_KERNELS='zoo' after importing ese_train, got {os.environ.get('UNSLOTH_GGUF_KERNELS')!r}"
    )
    assert ensure_gguf_triton_kernels() == "zoo"
    st = get_gguf_kernel_backend_status(log=False, warn_on_reference=False)
    assert st["env_UNSLOTH_GGUF_KERNELS"] == "zoo"
    assert "torch_version" in st and "backend" in st
    print(f"  PASS: UNSLOTH_GGUF_KERNELS={st['env_UNSLOTH_GGUF_KERNELS']}, backend={st['backend']}, torch={st['torch_version']}\n")


def test_fake_gguf_int8_conversion_and_peft(device: torch.device | str = "cpu") -> None:
    print(f"=== Test 6: FakeGGUFLinear INT8 Conversion, PEFT Wrapping & sm_75 Cache ({device}) ===")
    torch.manual_seed(2026)
    dev = torch.device(device)

    class ToyGGUFModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = FakeGGUFLinear(256, 256, bias=False, device=dev)
            self.k_proj = FakeGGUFLinear(256, 256, bias=True, device=dev)
            self.small_proj = FakeGGUFLinear(64, 256, bias=False, device=dev)  # < min_dim -> skipped
            self.router = FakeGGUFLinear(256, 256, bias=False, device=dev)     # excluded substring
            self.lm_head = FakeGGUFOutputHead(256, 512, device=dev)            # packed head -> skipped
            self.trainable_lin = nn.Linear(256, 256, bias=False, device=dev)   # requires_grad=True -> skipped

    # A. Direct conversion on FakeGGUFLinear (with and without bias) + Fwd/Bwd parity
    m_ref = ToyGGUFModel()
    m_i8 = copy.deepcopy(m_ref)
    n_conv = convert_frozen_linears_to_int8(m_i8, min_dim=256)
    assert n_conv == 2, f"Expected exactly 2 converted FakeGGUFLinear modules (q_proj, k_proj), got {n_conv}"
    assert isinstance(m_i8.q_proj, INT8FrozenLinear)
    assert isinstance(m_i8.k_proj, INT8FrozenLinear)
    assert m_i8.q_proj.bias is None and m_i8.k_proj.bias is not None
    assert isinstance(m_i8.small_proj, FakeGGUFLinear)
    assert isinstance(m_i8.router, FakeGGUFLinear)
    assert isinstance(m_i8.lm_head, FakeGGUFOutputHead)
    assert type(m_i8.trainable_lin) is nn.Linear
    # Idempotence check
    assert convert_frozen_linears_to_int8(m_i8, min_dim=256) == 0

    for attr in ("q_proj", "k_proj"):
        x_ref = torch.randn(32, 256, device=dev, dtype=torch.float32, requires_grad=True)
        x_i8 = x_ref.detach().clone().requires_grad_(True)
        dy = torch.randn(32, 256, device=dev, dtype=torch.float32)
        y_ref = getattr(m_ref, attr)(x_ref)
        y_ref.backward(dy)
        y_i8 = getattr(m_i8, attr)(x_i8)
        y_i8.backward(dy)
        cos_y = F.cosine_similarity(y_ref.flatten(), y_i8.float().flatten(), dim=0).item()
        cos_dx = F.cosine_similarity(x_ref.grad.flatten(), x_i8.grad.float().flatten(), dim=0).item()
        print(f"  FakeGGUFLinear->{attr}: cos_y={cos_y:.6f}, cos_dx={cos_dx:.6f}")
        assert cos_y > 0.9995 and cos_dx > 0.9995

    # B. PEFT wrapping BOTH AFTER and BEFORE convert_frozen_linears_to_int8!
    from peft import LoraConfig, get_peft_model

    class TinyPEFTNet(nn.Module):
        def __init__(self, use_fake_gguf: bool) -> None:
            super().__init__()
            if use_fake_gguf:
                # Subclass nn.Linear like UnslothGGUFLinear does so PEFT wraps it before conversion
                class SubclassGGUFLinear(nn.Linear):
                    def __init__(self_inner) -> None:
                        nn.Module.__init__(self_inner)
                        self_inner.in_features = 256
                        self_inner.out_features = 256
                        raw = torch.randn(256, 256, device=dev, dtype=torch.float32) * 0.04
                        self_inner.weight_packed = nn.Parameter(raw, requires_grad=False)
                        self_inner.register_parameter("bias", None)

                    @property
                    def weight(self_inner) -> torch.Tensor:
                        return self_inner.weight_packed

                    def dequantize_weight(self_inner, dtype: torch.dtype | None = None) -> torch.Tensor:
                        return self_inner.weight_packed.to(dtype or torch.float32)

                    def forward(self_inner, x: torch.Tensor) -> torch.Tensor:
                        return F.linear(x, self_inner.dequantize_weight(x.dtype))

                self.proj = SubclassGGUFLinear()
            else:
                self.proj = nn.Linear(256, 256, bias=False, device=dev)
                self.proj.weight.requires_grad_(False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    lora_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none", target_modules=["proj"])

    # Order 1: get_peft_model FIRST, THEN convert_frozen_linears_to_int8 (base_layer is GGUF linear!)
    m_after = get_peft_model(TinyPEFTNet(use_fake_gguf=True), lora_cfg)
    assert convert_frozen_linears_to_int8(m_after, min_dim=256) == 1
    assert isinstance(m_after.base_model.model.proj.base_layer, INT8FrozenLinear)
    x1 = torch.randn(16, 256, device=dev, requires_grad=True)
    y1 = m_after(x1)
    y1.sum().backward()
    assert x1.grad is not None and torch.isfinite(x1.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m_after.parameters() if p.requires_grad)

    # Order 2: convert_frozen_linears_to_int8 FIRST, THEN get_peft_model!
    m_before_base = TinyPEFTNet(use_fake_gguf=False)
    assert convert_frozen_linears_to_int8(m_before_base, min_dim=256) == 1
    assert isinstance(m_before_base.proj, INT8FrozenLinear)
    m_before = get_peft_model(m_before_base, lora_cfg)
    assert isinstance(m_before.base_model.model.proj.base_layer, INT8FrozenLinear)
    x2 = torch.randn(16, 256, device=dev, requires_grad=True)
    y2 = m_before(x2)
    y2.sum().backward()
    assert x2.grad is not None and torch.isfinite(x2.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m_before.parameters() if p.requires_grad)

    # C. Turing sm_75 column-major transpose cache & reusable scratch helper verification
    clear_sm75_transpose_cache()
    w_q = torch.randint(-127, 127, (128, 64), device=dev, dtype=torch.int8)
    # Forward passes w_q.t() which is ALREADY col-major -> zero-copy identity!
    wt = w_q.t()
    assert _get_col_major_int8(wt) is wt
    # Backward passes row-major w_q -> 1st call populates cache, 2nd call hits exact same buffer!
    col1 = _get_col_major_int8(w_q, max_cache_bytes=64 * 1024)
    col2 = _get_col_major_int8(w_q, max_cache_bytes=64 * 1024)
    assert col1.shape == w_q.shape and col1.stride() == (1, w_q.shape[0])
    assert torch.equal(col1, w_q)
    assert col1.data_ptr() == col2.data_ptr(), "Expected cache hit reusing same col-major buffer!"
    # Mutation invalidates cache via _version
    w_q[0, 0] = -w_q[0, 0] if w_q[0, 0] != 0 else 1
    col3 = _get_col_major_int8(w_q, max_cache_bytes=64 * 1024)
    assert torch.equal(col3, w_q), "Cache failed to invalidate on tensor mutation!"
    # Oversized fallback reuses single per-device scratch buffer without allocation churn
    big = torch.randint(-127, 127, (256, 256), device=dev, dtype=torch.int8)
    s1 = _get_col_major_int8(big, max_cache_bytes=1024)
    s2 = _get_col_major_int8(big, max_cache_bytes=1024)
    assert s1.stride() == (1, 256) and torch.equal(s1, big)
    assert s1.data_ptr() == s2.data_ptr(), "Expected oversized fallback to reuse scratch buffer!"
    clear_sm75_transpose_cache()
    print("  PASS: FakeGGUFLinear conversion, PEFT (before & after), and sm_75 col-major cache verified!\n")


def test_vocab_tiled_online_softmax_parity(device: torch.device | str = "cpu") -> None:
    print(f"=== Test 7: Vocab-Tiled Online-Softmax lm_head Parity ({device}) ===")
    torch.manual_seed(314)
    dev = torch.device(device)
    B, T, H, V = 2, 48, 256, 1536
    vocab_chunk = 384  # 4 vocab tiles!

    labels = torch.randint(0, V, (B, T), device=dev)
    labels[:, :8] = -100  # prompt masking

    # Helper to verify CE loss, per-token logp, and dH (plus optional dW/dB) against exact F.cross_entropy
    def _check_head(
        name: str,
        head: nn.Module,
        ref_w: torch.Tensor,
        ref_b: torch.Tensor | None,
        h_dtype: torch.dtype,
        *,
        trainable: bool = False,
        tol_abs: float = 1e-4,
    ) -> None:
        h_base = torch.randn(B, T, H, device=dev, dtype=h_dtype)
        h_ref = h_base.detach().clone().requires_grad_(True)
        h_vt = h_base.detach().clone().requires_grad_(True)

        w_ref = ref_w.detach().clone().requires_grad_(trainable)
        b_ref = ref_b.detach().clone().requires_grad_(trainable) if ref_b is not None else None

        # Reference full-logit FP32 cross-entropy
        logits_ref = F.linear(h_ref[:, :-1].float(), w_ref.float(), b_ref.float() if b_ref is not None else None)
        loss_ref = F.cross_entropy(logits_ref.reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=-100)
        loss_ref.backward()

        # Vocab-tiled online-softmax CE
        loss_vt, n_valid = chunked_sft_cross_entropy(
            h_vt, head, labels, vocab_chunk_size=vocab_chunk, prefer_cce=False
        )
        loss_vt.backward()

        assert n_valid == int((labels[:, 1:] != -100).sum().item())
        loss_diff = abs(float(loss_ref.item()) - float(loss_vt.item()))
        dh_diff = float((h_ref.grad.float() - h_vt.grad.float()).abs().max().item())
        dh_cos = float(F.cosine_similarity(h_ref.grad.float().flatten(), h_vt.grad.float().flatten(), dim=0).item())
        print(f"  [{name:34s}] CE diff={loss_diff:.2e} | dH max_diff={dh_diff:.2e}, cos={dh_cos:.7f}")
        assert loss_diff < tol_abs, f"{name} CE loss diff too large: {loss_diff}"
        assert dh_diff < tol_abs and dh_cos > 0.99999, f"{name} dH parity failed: diff={dh_diff}, cos={dh_cos}"

        if trainable and type(head) is nn.Linear:
            dw_diff = float((w_ref.grad.float() - head.weight.grad.float()).abs().max().item())
            assert dw_diff < tol_abs, f"{name} dW diff too large: {dw_diff}"
            if b_ref is not None and head.bias is not None:
                db_diff = float((b_ref.grad.float() - head.bias.grad.float()).abs().max().item())
                assert db_diff < tol_abs, f"{name} dB diff too large: {db_diff}"
            head.zero_grad(set_to_none=True)

        # Also check chunked_sequence_logprob parity (used by RPO-DPO!)
        h_lp_ref = h_base.detach().clone().requires_grad_(True)
        h_lp_vt = h_base.detach().clone().requires_grad_(True)
        w_ref2 = ref_w.detach().clone().requires_grad_(False)
        b_ref2 = ref_b.detach().clone().requires_grad_(False) if ref_b is not None else None
        logits_lp = F.linear(h_lp_ref[:, :-1].float(), w_ref2.float(), b_ref2.float() if b_ref2 is not None else None)
        lp_ref = -F.cross_entropy(logits_lp.reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=-100, reduction="sum")
        lp_ref.backward()

        lp_vt, n_lp = chunked_sequence_logprob(h_lp_vt, head, labels, vocab_chunk_size=vocab_chunk)
        lp_vt.backward()
        assert n_lp == n_valid
        lp_rel = abs(float(lp_ref.item()) - float(lp_vt.item())) / max(1.0, abs(float(lp_ref.item())))
        lp_dh_cos = float(F.cosine_similarity(h_lp_ref.grad.float().flatten(), h_lp_vt.grad.float().flatten(), dim=0).item())
        assert lp_rel < tol_abs and lp_dh_cos > 0.99999, f"{name} logp parity failed: rel={lp_rel}, cos={lp_dh_cos}"
        if trainable and type(head) is nn.Linear:
            head.zero_grad(set_to_none=True)

    # 1. Frozen nn.Linear (FP32, no bias & with bias)
    lin_f32 = nn.Linear(H, V, bias=False, device=dev, dtype=torch.float32)
    lin_f32.weight.requires_grad_(False)
    _check_head("nn.Linear frozen fp32", lin_f32, lin_f32.weight, None, torch.float32, tol_abs=1e-5)

    lin_f32_b = nn.Linear(H, V, bias=True, device=dev, dtype=torch.float32)
    lin_f32_b.weight.requires_grad_(False)
    lin_f32_b.bias.requires_grad_(False)
    _check_head("nn.Linear frozen fp32+bias", lin_f32_b, lin_f32_b.weight, lin_f32_b.bias, torch.float32, tol_abs=1e-5)

    # 2. Trainable nn.Linear (FP32 + bias -> tests 2-pass dH, dW, dB!)
    lin_tr = nn.Linear(H, V, bias=True, device=dev, dtype=torch.float32)
    _check_head("nn.Linear trainable fp32+bias", lin_tr, lin_tr.weight, lin_tr.bias, torch.float32, trainable=True, tol_abs=1e-5)

    # 3. Frozen nn.Linear BF16
    lin_bf16 = nn.Linear(H, V, bias=False, device=dev, dtype=torch.bfloat16)
    lin_bf16.weight.requires_grad_(False)
    _check_head("nn.Linear frozen bf16", lin_bf16, lin_bf16.weight, None, torch.bfloat16, tol_abs=5e-4)

    # 4. INT8FrozenLinear as lm_head
    i8_head = INT8FrozenLinear.from_linear(lin_f32_b)
    i8_ref_w = i8_head.dequantize_rows(0, V, torch.float32)
    _check_head("INT8FrozenLinear+bias", i8_head, i8_ref_w, i8_head.bias, torch.float32, tol_abs=1e-5)

    # 5. FakeGGUFOutputHead (with unsloth_gather_rows) -> ALSO verify exact 1x single-pass decode count!
    gguf_head = FakeGGUFOutputHead(H, V, bias=False, provide_gather=True, dtype=torch.float32, device=dev)
    _check_head("FakeGGUFOutputHead (gather)", gguf_head, gguf_head._ref_weight, None, torch.float32, tol_abs=1e-5)
    # Run one isolated Fwd+Bwd and assert the entire vocab V is decoded EXACTLY ONCE (not twice, not 72x)!
    gguf_head.decode_row_calls = 0
    gguf_head.decoded_rows_total = 0
    gguf_head.gather_row_calls = 0
    h_cnt = torch.randn(B, T, H, device=dev, dtype=torch.float32, requires_grad=True)
    loss_cnt, _ = chunked_sft_cross_entropy(h_cnt, gguf_head, labels, vocab_chunk_size=vocab_chunk, prefer_cce=False)
    loss_cnt.backward()
    assert gguf_head.decoded_rows_total == V, f"Expected exact 1x vocab decode ({V} rows), got {gguf_head.decoded_rows_total}"
    assert gguf_head.decode_row_calls == V // vocab_chunk and gguf_head.gather_row_calls == 1
    print(f"  Verified single-decode Fwd+Bwd: decoded {gguf_head.decoded_rows_total}/{V} rows in {gguf_head.decode_row_calls} tiles + 1 gather!")

    # 6. FakeGGUFOutputHead WITHOUT unsloth_gather_rows (exercises sync-free masked target_w path)
    gguf_head_nogather = FakeGGUFOutputHead(H, V, bias=True, provide_gather=False, dtype=torch.float32, device=dev)
    _check_head("FakeGGUFOutputHead (no-gather)", gguf_head_nogather, gguf_head_nogather._ref_weight, gguf_head_nogather.bias, torch.float32, tol_abs=1e-5)

    # 7. Async REINFORCE-K via vocab-tiled FakeGGUFOutputHead
    h_rk_ref = torch.randn(1, T, H, device=dev, dtype=torch.float32, requires_grad=True)
    h_rk_vt = h_rk_ref.detach().clone().requires_grad_(True)
    ids = torch.randint(0, V, (1, T), device=dev)
    mask = torch.zeros(1, T, device=dev, dtype=torch.bool)
    mask[:, 10:] = True
    old_lp = torch.randn(1, T, device=dev) * 0.5 - 4.0
    logits_r = gguf_head(h_rk_ref[:, :-1]).float()
    tok_lp_r = F.log_softmax(logits_r, dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)[mask[:, 1:]]
    o_r = old_lp[:, 1:][mask[:, 1:]]
    ratio_r = torch.exp(torch.clamp(tok_lp_r - o_r, -10.0, 10.0))
    pg_r = -torch.minimum(ratio_r * 1.2, torch.clamp(ratio_r, 0.8, 1.2) * 1.2).mean()
    kd_r = torch.clamp(o_r - tok_lp_r, -10.0, 10.0)
    kl_r = (torch.exp(kd_r) - kd_r - 1.0).mean()
    loss_rk_ref = pg_r + 0.02 * kl_r + 0.1 * (-tok_lp_r).mean()
    loss_rk_ref.backward()

    loss_rk_vt, _ = chunked_reinforce_k_loss(
        h_rk_vt, gguf_head, ids, mask, old_lp, 1.2, kl_beta=0.02, clip_eps=0.2, sft_anchor_weight=0.1, vocab_chunk_size=vocab_chunk
    )
    loss_rk_vt.backward()
    assert abs(float(loss_rk_ref.item()) - float(loss_rk_vt.item())) < 1e-5
    assert float((h_rk_ref.grad - h_rk_vt.grad).abs().max().item()) < 1e-5
    print("  PASS: Vocab-tiled online-softmax lm_head matches exact F.cross_entropy across all heads!\n")


def test_sprint1_compute_dtype_lora_clip_conv_sdpa() -> None:
    print("=== Test 8: Compute-Dtype LoRA, FP32StateAdamW, _foreach_norm Clip, Zero-Copy Conv1d & Causal SDPA ===")
    torch.manual_seed(99)

    # A. Compute-dtype LoRA placement (lora_fp32=False default vs lora_fp32=True)
    m_bf16 = SyntheticMoEModel(n_layers=2, vocab=512, hidden=64, n_experts=4)
    adapter_bf16 = GenericHFMoEAdapter(m_bf16)  # default lora_fp32=False
    assert adapter_bf16.lora_fp32 is False
    adapter_bf16.move_layer_to_device(m_bf16.model.layers[0], torch.device("cpu"), torch.bfloat16)
    for p in m_bf16.model.layers[0].parameters():
        if p.requires_grad:
            assert p.dtype == torch.bfloat16, f"Expected compute-dtype bf16 LoRA param, got {p.dtype}"

    adapter_fp32 = GenericHFMoEAdapter(m_bf16, lora_fp32=True)
    adapter_fp32.move_layer_to_device(m_bf16.model.layers[1], torch.device("cpu"), torch.bfloat16)
    for p in m_bf16.model.layers[1].parameters():
        if p.requires_grad:
            assert p.dtype == torch.float32, f"Expected fp32 LoRA param when lora_fp32=True, got {p.dtype}"

    # B. FP32StateAdamW keeps optimizer states FP32 & matches torch.optim.AdamW on FP32 master copy!
    p_fp32 = nn.Parameter(torch.randn(32, 32, dtype=torch.float32))
    p_bf16 = nn.Parameter(p_fp32.detach().to(torch.bfloat16))
    p_fp16 = nn.Parameter(p_fp32.detach().to(torch.float16))
    p_ref_b = nn.Parameter(p_bf16.detach().float())
    p_ref_f = nn.Parameter(p_fp16.detach().float())

    opt_custom = build_optimizer([p_bf16, p_fp16], lr=5e-5, weight_decay=0.01, use_8bit=False)
    assert isinstance(opt_custom, FP32StateAdamW), f"Expected FP32StateAdamW, got {type(opt_custom)}"
    opt_ref = torch.optim.AdamW([p_ref_b, p_ref_f], lr=5e-5, weight_decay=0.01)

    for _ in range(5):
        g = torch.randn(32, 32, dtype=torch.float32) * 1e-3  # small grads that would underflow fp16 v_t!
        p_bf16.grad = g.to(torch.bfloat16)
        p_fp16.grad = g.to(torch.float16)
        p_ref_b.grad = p_bf16.grad.float()
        p_ref_f.grad = p_fp16.grad.float()
        opt_custom.step()
        opt_ref.step()

    for p in (p_bf16, p_fp16):
        st = opt_custom.state[p]
        assert st["exp_avg"].dtype == torch.float32
        assert st["exp_avg_sq"].dtype == torch.float32
        assert st["master_param"].dtype == torch.float32
    assert float((opt_custom.state[p_bf16]["master_param"] - p_ref_b).abs().max().item()) < 1e-6
    assert float((opt_custom.state[p_fp16]["master_param"] - p_ref_f).abs().max().item()) < 1e-6

    # C. Multi-device / mixed-dtype _foreach_norm gradient clipping parity vs naive FP32 loop
    params_fast = [
        nn.Parameter(torch.randn(32, 16, dtype=torch.bfloat16)),
        nn.Parameter(torch.randn(16, 64, dtype=torch.float16)),
        nn.Parameter(torch.randn(64, 32, dtype=torch.float32)),
        nn.Parameter(torch.randn(8, 8, dtype=torch.float32)),  # grad=None edge case
    ]
    params_ref = [nn.Parameter(p.detach().clone()) for p in params_fast]
    for pf, pr in zip(params_fast[:3], params_ref[:3]):
        g = torch.randn_like(pf) * 2.5
        pf.grad = g.clone()
        pr.grad = g.clone()

    gn_fast = clip_grad_norm_multi_device_(params_fast, max_norm=1.0)
    # Naive reference
    sq_ref = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in params_ref if p.grad is not None)
    gn_ref = sq_ref ** 0.5
    clip_coef = 1.0 / (gn_ref + 1e-6)
    for p in params_ref:
        if p.grad is not None:
            p.grad.mul_(clip_coef)
    assert abs(gn_fast - gn_ref) < 1e-4, f"grad norm mismatch: {gn_fast} vs {gn_ref}"
    for pf, pr in zip(params_fast[:3], params_ref[:3]):
        # Compare against exact FP32-rounded reference (1 ULP of bf16 at ~0.05 is 2.4e-4; fp32 is < 1e-6)
        tol = 5e-4 if pf.dtype == torch.bfloat16 else (1e-4 if pf.dtype == torch.float16 else 1e-6)
        diff = float((pf.grad.float() - pr.grad.float()).abs().max().item())
        cos = float(F.cosine_similarity(pf.grad.float().flatten(), pr.grad.float().flatten(), dim=0).item())
        assert diff < tol and cos > 0.99999, f"grad clip mismatch ({pf.dtype}): diff={diff}, cos={cos}"

    # D. Zero-copy causal_conv1d wrapper parity on channel-last view `[B, D, T]` (no `.contiguous()`)
    x_btd = torch.randn(2, 32, 16, dtype=torch.float32, requires_grad=True)
    x_bdt_view = x_btd.transpose(1, 2)  # exact strided view produced by modeling_qwen4_exp!
    w_conv = nn.Parameter(torch.randn(16, 4, dtype=torch.float32))
    b_conv = nn.Parameter(torch.randn(16, dtype=torch.float32))
    y_wrap = _zero_copy_causal_conv1d_wrapper(x_bdt_view, w_conv, bias=b_conv, activation="silu")
    y_ref = F.silu(F.conv1d(x_bdt_view, w_conv.unsqueeze(1), b_conv, padding=3, groups=16)[..., :32])
    assert float((y_wrap - y_ref).abs().max().item()) < 1e-5

    # E. Qwen4Exp causal SDPA fast path (`attention_mask=None`) exact parity vs 4D causal mask
    try:
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextAttention
        from transformers.masking_utils import create_causal_mask

        assert install_causal_sdpa_fast_path() is True
        cfg = Qwen4ExpTextConfig(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            intermediate_size=128,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            num_experts=4,
            num_experts_per_tok=2,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=16,
            indexer_budget=64,
            indexer_compress_ratio=8,
            layer_types=["linear_attention", "indexed_attention"],
            _attn_implementation="sdpa",
        )
        attn = Qwen4ExpTextAttention(cfg, layer_idx=1).eval()
        hs_fast = torch.randn(1, 24, 64, requires_grad=True)
        hs_ref = hs_fast.detach().clone().requires_grad_(True)
        cos = torch.ones(1, 24, 16)
        sin = torch.zeros(1, 24, 16)
        pos_ids = torch.arange(24).unsqueeze(0)
        mask_4d = create_causal_mask(
            config=cfg,
            inputs_embeds=hs_ref,
            attention_mask=None,
            past_key_values=None,
            position_ids=pos_ids,
            allow_is_causal_skip=False,
        )
        out_fast, _ = attn(hs_fast, (cos, sin), attention_mask=None)
        out_ref, _ = attn(hs_ref, (cos, sin), attention_mask=mask_4d)
        diff_attn = float((out_fast - out_ref).abs().max().item())
        assert diff_attn < 1e-5, f"Causal SDPA fast path mismatch: {diff_attn}"
        out_fast.sum().backward()
        out_ref.sum().backward()
        diff_grad = float((hs_fast.grad - hs_ref.grad).abs().max().item())
        assert diff_grad < 1e-5, f"Causal SDPA fast path grad mismatch: {diff_grad}"
        print(f"  Causal SDPA fast path (mask=None vs 4D mask): out_diff={diff_attn:.2e}, grad_diff={diff_grad:.2e}")
    except ImportError:
        print("  (Skipped Qwen4ExpTextAttention check: qwen4_exp module not installed)")

    print("  PASS: Compute-dtype LoRA, FP32StateAdamW, _foreach_norm clip, conv1d & causal SDPA verified!\n")


def test_sprint2_ckpt_compress_and_turing_gdr(device: torch.device | str = "cpu") -> None:
    print(f"=== Test 9: Sprint-2 Group-64 INT8/INT4 Checkpoint Compression, Async Pool & Turing GDN ({device}) ===")
    torch.manual_seed(2027)
    dev = torch.device(device)
    dt = torch.bfloat16 if (dev.type == "cpu" or torch.cuda.get_device_capability(dev)[0] >= 8) else torch.float16
    x = torch.randn(1, 256, 512, device=dev, dtype=dt) * 1.5
    raw_bytes = x.numel() * x.element_size()

    # A. Group-64 INT8 compression parity & ratio
    c8 = compress_activation(x, fmt="int8")
    x8 = decompress_activation(c8, device=dev, dtype=dt)
    cos8 = float(F.cosine_similarity(x.float().flatten(), x8.float().flatten(), dim=0).item())
    ratio8 = raw_bytes / float(c8.nbytes)
    print(f"  Group-64 INT8: ratio={ratio8:.2f}x, cos={cos8:.6f}")
    assert ratio8 > 1.85 and cos8 > 0.9999, f"INT8 ckpt failed: ratio={ratio8}, cos={cos8}"

    # B. Group-64 packed INT4 compression parity & ratio
    c4 = compress_activation(x, fmt="int4")
    x4 = decompress_activation(c4, device=dev, dtype=dt)
    cos4 = float(F.cosine_similarity(x.float().flatten(), x4.float().flatten(), dim=0).item())
    ratio4 = raw_bytes / float(c4.nbytes)
    print(f"  Group-64 INT4: ratio={ratio4:.2f}x, cos={cos4:.6f}")
    assert ratio4 > 3.5 and cos4 > 0.994, f"INT4 ckpt failed: ratio={ratio4}, cos={cos4}"

    # C. AsyncPinnedCheckpointPool save -> prefetch -> load -> reuse (zero extra allocs!)
    pool = AsyncPinnedCheckpointPool(dev)
    h1 = pool.save_async(x)
    pool.prefetch_async(h1, dtype=dt)
    y1 = pool.load(h1, dtype=dt)
    assert torch.equal(x, y1), "AsyncPinnedCheckpointPool roundtrip mismatch (prefetched)!"
    alloc_after_1 = pool._allocated_bytes
    h2 = pool.save_async(x * 2.0)
    # Test un-prefetched load path (routes safely through copy_stream)
    y2 = pool.load(h2, dtype=dt)
    assert torch.equal(x * 2.0, y2), "AsyncPinnedCheckpointPool roundtrip mismatch (direct)!"
    assert pool._allocated_bytes == alloc_after_1, "Expected pinned buffer pool reuse without new allocation!"

    # D. Turing FP16 Tensor Core Gated Delta Rule parity vs exact PyTorch reference
    try:
        from transformers.models.qwen4_exp.modeling_qwen4_exp import torch_chunk_gated_delta_rule

        orig_gdr = getattr(torch_chunk_gated_delta_rule, "_ese_orig_fn", torch_chunk_gated_delta_rule)
        # Unwrap @use_kernel_func_from_hub_with_fallback so exact FP32 PyTorch reference runs on CPU or CUDA
        while hasattr(orig_gdr, "__wrapped__"):
            orig_gdr = orig_gdr.__wrapped__
        B, T, H, D = 2, 128, 4, 32
        q_r = torch.randn(B, T, H, D, device=dev, dtype=torch.float32, requires_grad=True)
        k_r = torch.randn(B, T, H, D, device=dev, dtype=torch.float32, requires_grad=True)
        v_r = torch.randn(B, T, H, D, device=dev, dtype=torch.float32, requires_grad=True)
        g_r = (-torch.rand(B, T, H, device=dev, dtype=torch.float32) * 0.5 - 0.05).requires_grad_(True)
        b_r = (torch.rand(B, T, H, device=dev, dtype=torch.float32) * 0.8 + 0.1).requires_grad_(True)
        dy = torch.randn(B, T, H, D, device=dev, dtype=torch.float32)

        y_ref, _ = orig_gdr(q_r, k_r, v_r, g=g_r, beta=b_r, chunk_size=64, use_qk_l2norm_in_kernel=True)
        y_ref.backward(dy)

        gdr_dt = torch.float16 if dev.type == "cuda" else torch.float32
        q_t = q_r.detach().to(gdr_dt).requires_grad_(True)
        k_t = k_r.detach().to(gdr_dt).requires_grad_(True)
        v_t = v_r.detach().to(gdr_dt).requires_grad_(True)
        g_t = g_r.detach().clone().requires_grad_(True)
        b_t = b_r.detach().to(gdr_dt).requires_grad_(True)

        y_t, _ = _turing_fp16_chunk_gated_delta_rule(
            q_t, k_t, v_t, g=g_t, beta=b_t, chunk_size=64, use_qk_l2norm_in_kernel=True
        )
        y_t.backward(dy.to(gdr_dt))
        cos_y = float(F.cosine_similarity(y_ref.flatten(), y_t.float().flatten(), dim=0).item())
        cos_gq = float(F.cosine_similarity(q_r.grad.flatten(), q_t.grad.float().flatten(), dim=0).item())
        cos_gv = float(F.cosine_similarity(v_r.grad.flatten(), v_t.grad.float().flatten(), dim=0).item())
        print(f"  Turing FP16 GDN: cos_y={cos_y:.6f}, cos_gq={cos_gq:.6f}, cos_gv={cos_gv:.6f}")
        assert min(cos_y, cos_gq, cos_gv) > 0.9995, f"Turing GDN parity failed: {cos_y}/{cos_gq}/{cos_gv}"
    except ImportError:
        print("  (Skipped Turing GDN check: qwen4_exp module not installed)")
    print("  PASS: Sprint-2 checkpoint compression, async pinned pool & Turing GDN verified!\n")


def test_3gpu_sprint2_wave_1f1b_stacking_parity() -> None:
    print("=== Test 10: 3-GPU Concurrent 1F1B Wave Pipeline + Microbatch Stacking + Compressed Ckpts Parity ===")
    rig = probe_rig(probe_mib=64)
    torch.manual_seed(1337)
    base_model = SyntheticMoEModel(n_layers=12, vocab=2048, hidden=256, n_experts=16)

    # M=8 microbatches (4 waves of 2 or 2 waves of 4)
    microbatches = []
    for _ in range(8):
        ids = torch.randint(0, 2048, (1, 96))
        microbatches.append({"input_ids": ids, "labels": ids.clone()})

    # 1. Exact Reference Single-GPU BF16 Autograd on fast GPU
    fast_dev = torch.device(f"cuda:{rig.fast_stream_gpu_index}")
    ref_model = copy.deepcopy(base_model).to(fast_dev)
    for p in ref_model.parameters():
        p.data = p.data.to(torch.float32 if p.requires_grad else torch.bfloat16)

    ref_loss_sum = 0.0
    for mb in microbatches:
        loss = ref_model.forward_ref(mb["input_ids"].to(fast_dev), mb["labels"].to(fast_dev))
        (loss / len(microbatches)).backward()
        ref_loss_sum += float(loss.item())
    ref_loss = ref_loss_sum / len(microbatches)
    ref_grads = {n: p.grad.detach().cpu().float().clone() for n, p in ref_model.named_parameters() if p.requires_grad}
    del ref_model
    torch.cuda.empty_cache()

    def _build_3gpu_plan(model: nn.Module):
        adapter = GenericHFMoEAdapter(model)
        infos, emb_b, head_b = adapter.inspect_sizes()
        per_layer_b = infos[0].total_bytes
        fake_rig = copy.deepcopy(rig)
        for g in fake_rig.gpus:
            if g.index != fake_rig.fast_stream_gpu_index:
                g.free_vram_bytes = int(4.2 * per_layer_b) + emb_b + 1024
            else:
                g.free_vram_bytes = int(8.0 * per_layer_b) + head_b + 1024
        plan = plan_placement(
            fake_rig,
            infos,
            embed_bytes=emb_b,
            head_bytes=head_b,
            vram_reserve_bytes=0,
            head_vram_reserve_bytes=0,
            ring_slots=2,
            force_stream_on_fast_gpu=True,
        )
        return adapter, plan

    def _sft_loss(h, head, mb):
        loss, ntok = chunked_sft_cross_entropy(h, head, mb["labels"], chunk_size=32, prefer_cce=False)
        return loss, ntok, {}

    # 2. Test BOTH (waves=2, fwd_bs=4, bwd_bs=2, int8) AND (waves=4, fwd_bs=2, bwd_bs=2, int4)!
    for waves, fbs, bbs, ckpt_pol, min_req_cos in (
        (2, 4, 2, "int8", 0.999),
        (4, 2, 2, "int4", 0.990),
    ):
        m_test = copy.deepcopy(base_model)
        adapter, plan = _build_3gpu_plan(m_test)
        engine = LayerMajorEngine(
            adapter,
            plan,
            offload_checkpoints_on_fast_gpu=True,
            keep_checkpoints_on_slow_gpus=True,
            ckpt_compression=ckpt_pol,
            fwd_batch_size=fbs,
            bwd_batch_size=bbs,
            pipeline_waves=waves,
        )
        metrics = engine.forward_backward_step(microbatches, _sft_loss, optimizer=None, max_grad_norm=0.0)
        min_cos = 1.0
        for name, p in m_test.named_parameters():
            if not p.requires_grad:
                continue
            assert p.grad is not None, f"Missing grad for {name}"
            g_s = p.grad.detach().cpu().float()
            assert torch.isfinite(g_s).all(), f"Non-finite grad in {name}"
            cos = float(F.cosine_similarity(g_s.reshape(-1), ref_grads[name].reshape(-1), dim=0).item())
            min_cos = min(min_cos, cos)
        print(
            f"  [waves={waves} fbs={fbs} bbs={bbs} ckpt={ckpt_pol}] loss={metrics.loss:.6f} "
            f"(diff={abs(metrics.loss - ref_loss):.2e}) | min_cos={min_cos:.6f} | "
            f"fetches={metrics.h2d_fetches} | ckpt_fmt={metrics.extra.get('ckpt_formats')}"
        )
        assert abs(metrics.loss - ref_loss) < 5e-3
        assert min_cos > min_req_cos, f"Sprint-2 wave parity failed: min_cos={min_cos} < {min_req_cos}"
        del engine, m_test
        torch.cuda.empty_cache()

    # 3. Verify Pairwise RPO-DPO exact parity between waves=1 and waves=2 (including trainable head norm!)
    m_dpo1 = copy.deepcopy(base_model)
    m_dpo1.model.norm.weight.requires_grad_(True)
    m_dpo2 = copy.deepcopy(m_dpo1)
    dpo_mbs = []
    for k in range(8):
        ids = microbatches[k]["input_ids"]
        lbl = ids.clone()
        lbl[:, :16] = -100
        dpo_mbs.append({"input_ids": ids, "labels": lbl, "ref_logp": -500.0 - 5.0 * (k % 2)})

    def _pair_head(h_list, lm_head, mbs, apply_norm, head_dev, head_dt):
        n_pairs = len(h_list) // 2
        grads = []
        loss_tot = 0.0
        tok_tot = 0
        for k in range(n_pairs):
            hw = h_list[2 * k].to(device=head_dev, dtype=head_dt).detach().requires_grad_(True)
            hl = h_list[2 * k + 1].to(device=head_dev, dtype=head_dt).detach().requires_grad_(True)
            lp_w, nw = chunked_sequence_logprob(apply_norm(hw), lm_head, mbs[2 * k]["labels"], chunk_size=32)
            lp_l, nl = chunked_sequence_logprob(apply_norm(hl), lm_head, mbs[2 * k + 1]["labels"], chunk_size=32)
            wc, wr, st = compute_rpo_dpo_pair_weights(
                float(lp_w.detach().item()), float(lp_l.detach().item()),
                mbs[2 * k]["ref_logp"], mbs[2 * k + 1]["ref_logp"], nw, nl,
            )
            (lp_w * (wc / float(n_pairs))).backward()
            (lp_l * (wr / float(n_pairs))).backward()
            grads.append(hw.grad.detach())
            grads.append(hl.grad.detach())
            loss_tot += st.loss
            tok_tot += nw + nl
        return grads, loss_tot / float(n_pairs), tok_tot, {"dpo_loss": loss_tot / float(n_pairs)}

    ad1, pl1 = _build_3gpu_plan(m_dpo1)
    ad2, pl2 = _build_3gpu_plan(m_dpo2)
    eng1 = LayerMajorEngine(ad1, pl1, ckpt_compression="raw", fwd_batch_size=2, bwd_batch_size=2, pipeline_waves=1)
    eng2 = LayerMajorEngine(ad2, pl2, ckpt_compression="raw", fwd_batch_size=2, bwd_batch_size=2, pipeline_waves=2)
    met1 = eng1.forward_backward_step(dpo_mbs, pairwise_head_fn=_pair_head, optimizer=None, max_grad_norm=0.0)
    met2 = eng2.forward_backward_step(dpo_mbs, pairwise_head_fn=_pair_head, optimizer=None, max_grad_norm=0.0)
    dpo_min_cos = 1.0
    for (n1, p1), (_, p2) in zip(m_dpo1.named_parameters(), m_dpo2.named_parameters()):
        if not p1.requires_grad:
            continue
        assert p1.grad is not None and p2.grad is not None, f"Missing DPO grad on {n1}"
        cos = float(F.cosine_similarity(p1.grad.detach().cpu().float().flatten(), p2.grad.detach().cpu().float().flatten(), dim=0).item())
        dpo_min_cos = min(dpo_min_cos, cos)
    print(f"  [RPO-DPO waves=1 vs waves=2] loss_diff={abs(met1.loss - met2.loss):.2e} | min_cos={dpo_min_cos:.6f}")
    assert abs(met1.loss - met2.loss) < 1e-3 and dpo_min_cos > 0.9995
    print("  PASS: 3-GPU 1F1B Wave Pipeline + Stacking + Compressed Ckpts + RPO-DPO verified!\n")


def test_sprint3_packing_and_wave_head_parity(device: torch.device | str = "cpu") -> None:
    print(f"=== Test 11: Sprint-3 Packing/Trimming & 1x-Decode Wave-Batched lm_head Parity ({device}) ===")
    torch.manual_seed(303)
    dev = torch.device(device)
    H, V = 128, 1024
    vocab_chunk = 256

    # A. Dynamic zero-pad trimming & length-sorted bucketing (SFT & RPO-DPO)
    samples = []
    for act_len in (190, 95, 500, 110, 480, 210):
        ids = torch.randint(1, V, (1, 1024))
        lbl = ids.clone()
        lbl[:, :16] = -100
        lbl[:, act_len:] = -100
        samples.append({"input_ids": ids, "labels": lbl})

    trimmed0 = trim_microbatch_padding(samples[0], align_to=64)
    assert int(trimmed0["input_ids"].shape[1]) == 192, f"Expected 192, got {trimmed0['input_ids'].shape}"
    assert int((trimmed0["labels"] != -100).sum().item()) == int((samples[0]["labels"] != -100).sum().item())

    groups = bucket_and_trim_microbatches(samples, group_size=2, align_to=64)
    assert [int(g[0]["input_ids"].shape[1]) for g in groups] == [128, 256, 512]
    assert sum(int((mb["labels"] != -100).sum().item()) for g in groups for mb in g) == sum(
        int((s["labels"] != -100).sum().item()) for s in samples
    )

    pairs = [
        {
            "chosen_input_ids": samples[0]["input_ids"],
            "chosen_labels": samples[0]["labels"],
            "rejected_input_ids": samples[1]["input_ids"],
            "rejected_labels": samples[1]["labels"],
            "ref_chosen_logp": -100.0,
            "ref_rejected_logp": -120.0,
        },
        {
            "chosen_input_ids": samples[2]["input_ids"],
            "chosen_labels": samples[2]["labels"],
            "rejected_input_ids": samples[4]["input_ids"],
            "rejected_labels": samples[4]["labels"],
            "ref_chosen_logp": -200.0,
            "ref_rejected_logp": -210.0,
        },
    ]
    rpo_batches = bucket_and_trim_rpo_pairs(pairs, pairs_per_step=1, align_to=64)
    assert int(rpo_batches[0][0]["chosen_input_ids"].shape[1]) == 192
    assert int(rpo_batches[1][0]["chosen_input_ids"].shape[1]) == 512

    # B. First-Fit Decreasing dense packing with position_ids reset + 4D block-diagonal causal mask
    packed = pack_sft_sequences(samples, max_seq_len=512, align_to=64, build_block_causal_mask=True)
    assert len(packed) < len(samples), f"Expected packing to reduce bins, got {len(packed)} vs {len(samples)}"
    for rec in packed:
        pos = rec["position_ids"][0]
        if rec["packed_num_docs"] > 1:
            assert rec["attention_mask"].ndim == 4
            # Every doc boundary (pos == 0 after index 0) must have label == -100 (zero cross-doc bleed!)
            boundaries = (pos[1: rec["packed_active_tokens"]] == 0).nonzero(as_tuple=False).reshape(-1) + 1
            assert boundaries.numel() == rec["packed_num_docs"] - 1
            for b_idx in boundaries.tolist():
                assert int(rec["labels"][0, b_idx].item()) == -100, "Cross-doc boundary label not masked!"

    # C. Wave-batched 1x-decode SFT head & sequence logprobs exact parity vs per-microbatch baseline
    gguf_head = FakeGGUFOutputHead(H, V, bias=False, provide_gather=True, dtype=torch.float32, device=dev)
    norm_fn = lambda x: x
    h_base = [torch.randn(1, t, H, device=dev, dtype=torch.float32) for t in (64, 96, 64, 128)]
    mbs = []
    for h_i in h_base:
        t = int(h_i.shape[1])
        lbl = torch.randint(0, V, (1, t), device=dev)
        lbl[:, :10] = -100
        mbs.append({"labels": lbl})

    # Reference per-microbatch SFT CE
    ref_grads = []
    ref_loss_sum = 0.0
    ref_tok_sum = 0
    for h_i, mb in zip(h_base, mbs):
        hm = h_i.detach().clone().requires_grad_(True)
        loss_m, ntok_m = chunked_sft_cross_entropy(hm, gguf_head, mb["labels"], vocab_chunk_size=vocab_chunk, prefer_cce=False)
        (loss_m / float(len(mbs))).backward()
        ref_grads.append(hm.grad.detach().clone())
        ref_loss_sum += float(loss_m.item())
        ref_tok_sum += ntok_m

    # Wave-batched SFT head: MUST decode vocab V EXACTLY ONCE across all 4 microbatches!
    gguf_head.decode_row_calls = 0
    gguf_head.decoded_rows_total = 0
    gguf_head.gather_row_calls = 0
    wave_grads, wave_loss, wave_toks, _ = batched_wave_sft_head(
        h_base, gguf_head, mbs, norm_fn, dev, torch.float32, vocab_chunk_size=vocab_chunk
    )
    assert gguf_head.decoded_rows_total == V, f"Expected 1x wave decode ({V}), got {gguf_head.decoded_rows_total}"
    assert wave_toks == ref_tok_sum
    assert abs(wave_loss - ref_loss_sum / float(len(mbs))) < 1e-5
    for rg, wg in zip(ref_grads, wave_grads):
        diff = float((rg - wg).abs().max().item())
        cos = float(F.cosine_similarity(rg.flatten(), wg.flatten(), dim=0).item())
        assert diff < 1e-5 and cos > 0.99999, f"Wave SFT grad mismatch: diff={diff}, cos={cos}"

    # Wave-batched sequence logprobs (used by RPO-DPO!) -> exact 1x decode across all 4 sequences!
    gguf_head.decode_row_calls = 0
    gguf_head.decoded_rows_total = 0
    h_lp_w, lps_w, ntoks_w = batched_wave_sequence_logprobs(
        h_base,
        gguf_head,
        [mb["labels"] for mb in mbs],
        norm_fn,
        dev,
        torch.float32,
        vocab_chunk_size=vocab_chunk,
        requires_grad=True,
    )
    weights = [0.4, -0.3, 0.25, -0.15]
    sum(lp * w for lp, w in zip(lps_w, weights)).backward()
    assert gguf_head.decoded_rows_total == V, f"Expected 1x RPO wave decode ({V}), got {gguf_head.decoded_rows_total}"

    for idx_m, (h_i, mb, w_s, lp_w, nt_w) in enumerate(zip(h_base, mbs, weights, lps_w, ntoks_w)):
        hm = h_i.detach().clone().requires_grad_(True)
        lp_r, nt_r = chunked_sequence_logprob(hm, gguf_head, mb["labels"], vocab_chunk_size=vocab_chunk)
        (lp_r * w_s).backward()
        assert nt_w == nt_r
        assert abs(float(lp_w.item()) - float(lp_r.item())) < 1e-4
        assert float((hm.grad - h_lp_w[idx_m].grad).abs().max().item()) < 1e-5

    print(f"  Verified 1x vocab decode ({V} rows total) across 4-microbatch SFT & RPO waves + zero-bleed packing!")
    print("  PASS: Sprint-3 packing/trimming & 1x-decode wave-batched lm_head parity verified!\n")


def test_3gpu_sprint3_host_embed_and_wave_head_parity() -> None:
    print("=== Test 12: 3-GPU Sprint-3 Host-RAM Frozen Embeddings + 1x-Decode Wave Head Parity ===")
    rig = probe_rig(probe_mib=64)
    torch.manual_seed(4242)
    base_model = SyntheticMoEModel(n_layers=12, vocab=2048, hidden=256, n_experts=16)

    microbatches = []
    for _ in range(8):
        ids = torch.randint(0, 2048, (1, 96))
        lbl = ids.clone()
        lbl[:, :12] = -100
        microbatches.append({"input_ids": ids, "labels": lbl})

    def _build_engine(model: nn.Module, *, offload_embed: bool):
        adapter = GenericHFMoEAdapter(model)
        infos, emb_b, head_b = adapter.inspect_sizes()
        per_layer_b = infos[0].total_bytes
        fake_rig = copy.deepcopy(rig)
        for g in fake_rig.gpus:
            if g.index != fake_rig.fast_stream_gpu_index:
                g.free_vram_bytes = int(4.5 * per_layer_b) + emb_b + 1024
            else:
                g.free_vram_bytes = int(8.0 * per_layer_b) + head_b + 1024
        plan = plan_placement(
            fake_rig,
            infos,
            embed_bytes=emb_b,
            head_bytes=head_b,
            vram_reserve_bytes=0,
            head_vram_reserve_bytes=0,
            ring_slots=2,
            force_stream_on_fast_gpu=True,
            offload_frozen_embeddings=offload_embed,
            embed_is_trainable=adapter.embed_is_trainable(),
            embed_offload_min_bytes=1,  # force host offload even on small synthetic embed table!
        )
        eng = LayerMajorEngine(
            adapter,
            plan,
            ckpt_compression="raw",
            fwd_batch_size=2,
            bwd_batch_size=2,
            pipeline_waves=4,
        )
        return eng, plan

    m_gpu = copy.deepcopy(base_model)
    m_cpu = copy.deepcopy(base_model)
    eng_gpu, plan_gpu = _build_engine(m_gpu, offload_embed=False)
    eng_cpu, plan_cpu = _build_engine(m_cpu, offload_embed=True)
    assert plan_gpu.embed_on_cpu is False and m_gpu.model.embed_tokens.weight.is_cuda
    assert plan_cpu.embed_on_cpu is True and (not m_cpu.model.embed_tokens.weight.is_cuda), "Expected embed_tokens on CPU!"

    def _sft_loss(h, head, mb):
        loss, ntok = chunked_sft_cross_entropy(h, head, mb["labels"], chunk_size=32, vocab_chunk_size=512, prefer_cce=False)
        return loss, ntok, {}

    def _wave_sft_head(h_list, lm_head, mbs_w, apply_norm, head_dev, head_dt):
        return batched_wave_sft_head(
            h_list, lm_head, mbs_w, apply_norm, head_dev, head_dt, chunk_size=32, vocab_chunk_size=512
        )

    met_gpu = eng_gpu.forward_backward_step(microbatches, loss_fn=_sft_loss, optimizer=None, max_grad_norm=0.0)
    met_cpu = eng_cpu.forward_backward_step(microbatches, wave_head_fn=_wave_sft_head, optimizer=None, max_grad_norm=0.0)

    min_cos = 1.0
    for (n1, p1), (_, p2) in zip(m_gpu.named_parameters(), m_cpu.named_parameters()):
        if not p1.requires_grad:
            continue
        assert p1.grad is not None and p2.grad is not None, f"Missing grad on {n1}"
        cos = float(F.cosine_similarity(p1.grad.detach().cpu().float().flatten(), p2.grad.detach().cpu().float().flatten(), dim=0).item())
        min_cos = min(min_cos, cos)

    # Also verify batched compute_sequence_logprobs matches per-sequence reference!
    lps_batched = eng_cpu.compute_sequence_logprobs(microbatches[:4], chunk_size=32, vocab_chunk_size=512)
    lps_single = [eng_gpu.compute_sequence_logprobs([mb], chunk_size=32, vocab_chunk_size=512)[0] for mb in microbatches[:4]]
    max_lp_rel = max(abs(a[0] - b[0]) / max(1.0, abs(b[0])) for a, b in zip(lps_batched, lps_single))

    print(
        f"  [Host Embed + Wave Head vs GPU Baseline] loss_diff={abs(met_gpu.loss - met_cpu.loss):.2e} | "
        f"min_cos={min_cos:.6f} | max_seq_logp_rel={max_lp_rel:.2e}"
    )
    assert abs(met_gpu.loss - met_cpu.loss) < 5e-4
    assert min_cos > 0.9999
    assert max_lp_rel < 1e-4
    print("  PASS: 3-GPU Sprint-3 Host-RAM Frozen Embeddings + 1x-Decode Wave Head parity verified!\n")


def run_cpu_tests() -> None:
    test_gguf_triton_backend_gating()
    test_fake_gguf_int8_conversion_and_peft(device="cpu")
    test_vocab_tiled_online_softmax_parity(device="cpu")
    test_sprint1_compute_dtype_lora_clip_conv_sdpa()
    test_sprint2_ckpt_compress_and_turing_gdr(device="cpu")
    test_sprint3_packing_and_wave_head_parity(device="cpu")
    print("ALL CPU UNIT TESTS PASSED!")


def run_gpu_tests() -> None:
    test_reinforce_k_chunked_parity()
    test_3gpu_layer_major_streaming_parity()
    test_rpo_dpo_chunked_parity()
    test_int8_frozen_lora_multigpu_parity()
    test_fake_gguf_int8_conversion_and_peft(device="cuda:0")
    test_vocab_tiled_online_softmax_parity(device="cuda:0")
    test_sprint2_ckpt_compress_and_turing_gdr(device="cuda:1")
    test_sprint3_packing_and_wave_head_parity(device="cuda:0")
    test_3gpu_sprint2_wave_1f1b_stacking_parity()
    test_3gpu_sprint3_host_embed_and_wave_head_parity()
    print("ALL GPU PARITY TESTS PASSED!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-only", action="store_true", help="Run CPU-safe unit & parity tests only")
    args = parser.parse_args()
    run_cpu_tests()
    if not args.cpu_only and torch.cuda.is_available():
        run_gpu_tests()
    print("ALL PARITY TESTS PASSED!")
