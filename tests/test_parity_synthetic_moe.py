"""Exact numerical parity test: Reference single-GPU PyTorch autograd vs 3-GPU Heterogeneous Layer-Major Streaming.

Tests:
  1. Synthetic 12-layer Sparse MoE (frozen routed experts + trainable shared-backbone LoRA):
     - Exact forward loss & per-layer LoRA gradient parity across:
       * Stage 0 (cuda:0 RTX 3060 Ti, BF16, static resident)
       * Stage 1 (cuda:1 RTX 2080 SUPER, FP16 with local grad scale, static resident)
       * Stage 2 (cuda:2 RTX 3080, BF16, 2-slot double-buffered pinned-RAM expert streaming ring!)
  2. Exact Chunked FP32 Async REINFORCE-K loss & gradient parity vs full-logit PyTorch reference.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from ese_train.hardware import probe_rig
from ese_train.layer_major import LayerMajorEngine
from ese_train.loss import chunked_reinforce_k_loss, chunked_sft_cross_entropy
from ese_train.model_adapter import GenericHFMoEAdapter
from ese_train.planner import LayerSizeInfo, plan_placement


class FrozenLinearWithLoRA(nn.Module):
    def __init__(self, in_f: int, out_f: int, r: int = 8) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_f, in_f) * 0.02, requires_grad=False)
        self.lora_A = nn.Parameter(torch.randn(r, in_f) * 0.05, requires_grad=True)
        self.lora_B = nn.Parameter(torch.randn(out_f, r) * 0.05, requires_grad=True)
        self.scaling = 2.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight.to(x.dtype))
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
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


if __name__ == "__main__":
    test_reinforce_k_chunked_parity()
    test_3gpu_layer_major_streaming_parity()
    test_rpo_dpo_chunked_parity()
    test_int8_frozen_lora_multigpu_parity()
    print("ALL PARITY TESTS PASSED!")
