"""Unit tests for ESE mHC-LoopMoE trainer module, Loop-Advantage loss, and GGUF export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ese_train.mhc_loop import (
    MHCLoopConfig,
    MHCLoopModule,
    compute_loop_advantage_loss,
    export_mhc_loop_gguf,
)


def test_bridge_zero_init_is_exact_identity() -> None:
    cfg = MHCLoopConfig(start_layer=4, end_layer=8, max_loops=2, hidden_size=16, stream_count=4, bridge_rank=8)
    mod = MHCLoopModule(cfg)
    h_in = torch.randn(2, 5, cfg.stream_width)
    h_out = h_in + 0.75 * torch.randn_like(h_in)

    for r in range(cfg.max_loops):
        out = mod.bridge_for(r)(h_in, h_out)
        assert torch.equal(out, h_in), f"Zero-init bridge r={r} must be bit-exact identity"


def test_loop_advantage_training_reduces_hard_token_loss_and_trains_gate() -> None:
    torch.manual_seed(42)
    cfg = MHCLoopConfig(
        start_layer=0,
        end_layer=2,
        max_loops=1,
        hidden_size=16,
        stream_count=4,
        bridge_rank=8,
        lora_rank=4,
    )
    mod = MHCLoopModule(cfg)
    # Frozen toy backbone & lm_head
    vocab = 32
    head = nn.Linear(cfg.stream_width, vocab, bias=False)
    for p in head.parameters():
        p.requires_grad_(False)

    # Synthetic batch where Loop-0 has high error on tokens [2..7]
    B, T = 2, 10
    h_in_0 = torch.randn(B, T, cfg.stream_width)
    h_out_0 = h_in_0 + 0.5 * torch.randn_like(h_in_0)
    labels = torch.randint(0, vocab, (B, T))
    labels[:, :2] = -100

    with torch.no_grad():
        logits_0 = head(h_out_0)
        loss_0_tok = F.cross_entropy(
            logits_0[:, :-1].reshape(-1, vocab),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view(B, T - 1)

    opt = torch.optim.AdamW(mod.parameters(), lr=5e-2)
    first_hard = None
    last_hard = None
    for _ in range(40):
        opt.zero_grad()
        g_logits = mod.benefit_gate.forward_logits(h_out_0)
        h_r = mod.bridge_for(0)(h_in_0, h_out_0)
        la = mod.layer_for(0)
        h_r = h_r + la.attn_embd[0].repeat(cfg.stream_count).view(1, 1, -1)
        logits_r = head(h_r)
        loss, metrics = compute_loop_advantage_loss(
            logits_r, loss_0_tok, labels, gate_logits=g_logits, advantage_margin=0.05
        )
        loss.backward()
        opt.step()
        if first_hard is None:
            first_hard = metrics["ce_hard_loopr"]
        last_hard = metrics["ce_hard_loopr"]

    assert first_hard is not None and last_hard is not None
    assert last_hard < first_hard - 0.5, f"Expected hard-token CE drop, got {first_hard:.3f} -> {last_hard:.3f}"
    assert mod.bridges[0].alpha.detach().abs().mean().item() > 0.01, "Bridge alpha should become non-zero"


def test_export_mhc_loop_gguf_layout(tmp_path: Path) -> None:
    import gguf

    cfg = MHCLoopConfig(
        name="pytest-loop",
        start_layer=24,
        end_layer=28,
        max_loops=1,
        hidden_size=16,
        stream_count=4,
        bridge_rank=8,
        lora_rank=4,
    )
    mod = MHCLoopModule(cfg)
    with torch.no_grad():
        mod.bridges[0].alpha.fill_(0.25)

    out_path = export_mhc_loop_gguf(mod, tmp_path / "pytest_loop.gguf", export_dtype="f32")
    assert out_path.is_file() and out_path.stat().st_size > 512

    r = gguf.GGUFReader(str(out_path), "r")
    assert r.fields["general.type"].contents() == "mhc_loop"
    assert int(r.fields["mhc_loop.start_layer"].contents()) == 24
    assert int(r.fields["mhc_loop.end_layer"].contents()) == 28
    assert int(r.fields["mhc_loop.hidden_size"].contents()) == 16
    assert int(r.fields["mhc_loop.stream_count"].contents()) == 4

    tnames = {t.name: t for t in r.tensors}
    assert "mhc_loop.bridge.r0.norm" in tnames
    assert "mhc_loop.bridge.r0.stream_mix" in tnames
    assert "mhc_loop.bridge.r0.down" in tnames
    assert "mhc_loop.bridge.r0.up" in tnames
    assert "mhc_loop.bridge.r0.alpha" in tnames
    assert "mhc_loop.gate.norm" in tnames
    assert "mhc_loop.gate.w" in tnames
    assert "mhc_loop.gate.b" in tnames
    assert "mhc_loop.blk.24.r0.attn_embd" in tnames
    assert "mhc_loop.blk.24.attn_wo.lora_a" in tnames

    # Verify GGML dimension order: numpy (R_b, H) -> GGML shape [H, R_b]
    down_shape = tuple(int(x) for x in tnames["mhc_loop.bridge.r0.down"].shape)
    up_shape = tuple(int(x) for x in tnames["mhc_loop.bridge.r0.up"].shape)
    assert down_shape == (16, 8), f"Expected GGML [H=16, R_b=8], got {down_shape}"
    assert up_shape == (8, 16), f"Expected GGML [R_b=8, H=16], got {up_shape}"
    assert np.allclose(tnames["mhc_loop.bridge.r0.alpha"].data, 0.25)
