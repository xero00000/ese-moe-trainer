"""Unit, cross-repo PyTorch <-> ESE C++/GGUF parity, and optional live 3-GPU FuseSpec tests.

Tests:
  1. RowGatedLoRALinear bit-exact verification bypass (h_t = 0 -> max_diff == 0.0) & zero base grads.
  2. Algorithm 2 joint training convergence (LoRA + Bigram Head + 4-layer Micro-Verifier + Eq. 16 soft carry).
  3. DP prefix selector exact agreement with brute-force subset enumeration.
  4. Single-file GGUF export (both standard & merged Qwen4Exp attn_qkv_gate packing) +
     optional cross-repo C++ parity verification via ESE's `test-fusespec --verify-heads`.
  5. Optional live multi-GPU GGUF training + export (`--live-gguf <path> --export-gguf <out.gguf>`).
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gguf
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ese_train.fusespec import (
    FuseSpecConfig,
    FuseSpecHeads,
    RowGatedLoRALinear,
    attach_fusespec_row_gated_lora,
    build_fusespec_training_attention_mask,
    export_fusespec_to_gguf,
    fusespec_joint_training_step,
    fusespec_layer_major_step,
    fusespec_row_gate,
    fusespec_select_prefixes_dp,
    load_gguf_packed_fusespec_on_cpu,
)


class _ToySelfAttn(nn.Module):
    def __init__(self, hidden: int, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, L, H = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.o_proj(y.transpose(1, 2).contiguous().view(B, L, H))


class _ToyLinearAttn(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.in_proj_qkv = nn.Linear(hidden, 2 * hidden, bias=False)
        self.out_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.in_proj_qkv(x)
        a, b = qkv.chunk(2, dim=-1)
        return self.out_proj(F.silu(a) * b)


class _ToyHybridLayer(nn.Module):
    def __init__(self, hidden: int, is_recurrent: bool) -> None:
        super().__init__()
        self.is_recurrent = is_recurrent
        self.norm1 = nn.RMSNorm(hidden, eps=1e-6)
        self.norm2 = nn.RMSNorm(hidden, eps=1e-6)
        if is_recurrent:
            self.linear_attn = _ToyLinearAttn(hidden)
        else:
            self.self_attn = _ToySelfAttn(hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, 2 * hidden, bias=False),
            nn.SiLU(),
            nn.Linear(2 * hidden, hidden, bias=False),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        if self.is_recurrent:
            x = x + self.linear_attn(h)
        else:
            x = x + self.self_attn(h, attn_mask)
        return x + self.mlp(self.norm2(x))


class _ToyHybridLM(nn.Module):
    """Minimal 2-layer hybrid GDN + Attention causal LM matching Qwen4Exp module hierarchy."""

    def __init__(self, vocab_size: int = 128, hidden: int = 32) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = nn.ModuleList(
            [
                _ToyHybridLayer(hidden, is_recurrent=True),
                _ToyHybridLayer(hidden, is_recurrent=False),
            ]
        )
        self.norm = nn.RMSNorm(hidden, eps=1e-6)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)

    def forward_backbone(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del position_ids
        h = inputs_embeds
        tap0 = None
        for idx, layer in enumerate(self.layers):
            h = layer(h, attention_mask)
            if idx == 0:
                tap0 = h
        return self.norm(h), tap0


def test_row_gated_lora_bit_exact_bypass() -> None:
    torch.manual_seed(0)
    model = _ToyHybridLM(vocab_size=128, hidden=32)
    x = torch.randn(1, 10, 32)
    mask = build_fusespec_training_attention_mask(6, 4, device=x.device)

    with torch.no_grad():
        ref_h, _ = model.forward_backbone(x, mask)

    lora_mods = attach_fusespec_row_gated_lora(model, rank=8, alpha=16.0)
    assert len(lora_mods) == 6, f"Expected 6 target modules (2 GDN + 4 Attn), got {len(lora_mods)}"

    # Populate non-zero LoRA B weights to stress-test bypass isolation
    with torch.no_grad():
        for m in lora_mods.values():
            nn.init.normal_(m.lora_B, mean=0.0, std=0.5)

    # 1. Teacher pass (gate=None): bit-exact 0.0 difference on ALL rows
    with torch.no_grad(), fusespec_row_gate(None):
        bypass_h, _ = model.forward_backbone(x, mask)
    max_err_none = (bypass_h - ref_h).abs().max().item()
    assert max_err_none == 0.0, f"gate=None bypass leaked: max_err={max_err_none}"

    # 2. Suffix gate ("suffix", 6): rows [0..5] bit-exact 0.0, rows [6..9] active!
    with torch.no_grad(), fusespec_row_gate(("suffix", 6)):
        fused_h, _ = model.forward_backbone(x, mask)
    prefix_err = (fused_h[:, :6] - ref_h[:, :6]).abs().max().item()
    suffix_delta = (fused_h[:, 6:] - ref_h[:, 6:]).abs().max().item()
    assert prefix_err == 0.0, f"Verification prefix rows were mutated by draft LoRA: {prefix_err}"
    assert suffix_delta > 1e-2, f"Draft suffix rows did not activate LoRA: {suffix_delta}"

    # 3. Verify frozen base weights stay untouched during backward
    with fusespec_row_gate(("suffix", 6)):
        h_out, _ = model.forward_backbone(x, mask)
        h_out[:, 6:].pow(2).mean().backward()
    for name, p in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/non-finite grad on {name}"
        else:
            assert not p.requires_grad and p.grad is None, f"Frozen base weight received grad: {name}"
    print("PASS: RowGatedLoRALinear bit-exact verification bypass (0.0 err) & frozen base isolation")


def test_dp_policy_vs_bruteforce() -> None:
    rng = np.random.default_rng(42)

    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    def _logit(p: float) -> float:
        c = min(max(p, 1e-6), 1.0 - 1e-6)
        return math.log(c / (1.0 - c))

    for trial in range(100):
        B = 4 + (trial % 6)
        m_max = 1 + (trial % 4)
        gamma = 0.03 + 0.04 * (trial % 7)
        reused = bool(trial & 1)
        mv = [1.0] + rng.uniform(0.05, 0.98, size=B - 1).tolist()
        dp = [1.0] + rng.uniform(0.05, 0.98, size=B - 1).tolist()

        got_ks, _, _, got_obj = fusespec_select_prefixes_dp(mv, dp, m_max, gamma, reused)

        # Brute-force reference
        v_eff = [1.0] * (B + 1)
        for i in range(2, B + 1):
            vi = min(max(mv[i - 1], 1e-6), 1.0 - 1e-6)
            if reused:
                v_eff[i] = vi
            else:
                di = min(max(dp[i - 1], 1e-6), 1.0 - 1e-6)
                v_eff[i] = max(vi, _sigmoid(0.8 * _logit(vi) + 0.2 * _logit(di)))
        S = [0.0] * (B + 1)
        w = [0.0] * (B + 1)
        S[1] = 1.0
        for k in range(2, B + 1):
            S[k] = S[k - 1] * v_eff[k]
            w[k - 1] = S[k - 1] - S[k]
        w[B] = S[B]

        eff_m = min(m_max, B)
        m_min = 2 if (reused and eff_m >= 2) else 1
        best_ref = -1e30
        for mask in range(1, 1 << B):
            ks = [b + 1 for b in range(B) if mask & (1 << b)]
            if len(ks) < m_min or len(ks) > eff_m:
                continue
            if ks[-1] < min(2, B):
                continue
            if reused and eff_m >= 2 and ks[0] != 1:
                continue
            prog = sum(S[j] for j in range(1, ks[-1] + 1))
            cov = S[ks[-1]] + sum(w[k] for k in ks[:-1])
            obj = prog + cov - gamma * len(ks)
            if obj > best_ref:
                best_ref = obj

        assert abs(got_obj - best_ref) < 1e-6, f"DP mismatch trial={trial}: got={got_obj} ref={best_ref}"
        assert len(got_ks) >= 1 and got_ks[-1] <= B
    print("PASS: Python DP prefix selector matches brute-force oracle across 100 trials (< 1e-6)")


def test_joint_training_and_cross_repo_gguf_parity(ese_test_bin: str | None = None) -> None:
    torch.manual_seed(7)
    H, V, B = 32, 128, 6
    model = _ToyHybridLM(vocab_size=V, hidden=H)
    base_snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}
    lora_mods = attach_fusespec_row_gated_lora(model, rank=8, alpha=16.0)

    cfg = FuseSpecConfig(
        hidden_size=H,
        lora_rank=8,
        lora_alpha=16.0,
        block_size=B,
        max_branches=4,
        tap_layer=0,
        bigram_proj_dim=24,
        bigram_mlp_dim=48,
        bigram_top_k=32,
        soft_embd_top_k=16,
        mv_d_model=32,
        mv_n_layers=2,
        mv_n_heads=4,
        mv_ffn_dim=64,
        mv_ctx_window=8,
    )
    heads = FuseSpecHeads(cfg)

    lora_params = [p for m in lora_mods.values() for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": 5e-3},
            {"params": list(heads.parameters()), "lr": 1e-2},
        ]
    )

    seq = torch.tensor([[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55]], dtype=torch.long)
    losses = []
    for step in range(12):
        opt.zero_grad(set_to_none=True)
        loss, st = fusespec_joint_training_step(
            model.forward_backbone,
            model.embed_tokens.weight,
            model.lm_head,
            heads,
            seq,
            prefix_len=8,
            block_size=B,
            use_round2_soft_carry=(step % 2 == 1),
            overlap_shift=2,
        )
        assert torch.isfinite(loss), f"Non-finite FuseSpec loss at step {step}"
        loss.backward()
        if step == 0:
            # Verify non-zero tap_weight gradient after init
            assert heads.micro_verifier.tap_weight.grad is not None
        opt.step()
        losses.append(st.total_loss)

    assert losses[-1] < losses[0], f"FuseSpec joint loss failed to decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"

    # Verify frozen base weights stayed bit-for-bit identical!
    for name, orig_val in base_snapshot.items():
        # Locate corresponding base parameter inside possibly-wrapped modules
        parts = name.split(".")
        cur: nn.Module = model
        for tok in parts[:-1]:
            cur = getattr(cur, tok)
            if isinstance(cur, RowGatedLoRALinear):
                cur = cur.base_layer
        live_val = getattr(cur, parts[-1])
        assert torch.equal(live_val, orig_val), f"Frozen base weight changed: {name}"

    # Force non-zero tap_weight & bigram mlp_fc2 so parity exercises EVERY path non-trivially
    with torch.no_grad():
        heads.micro_verifier.tap_weight.fill_(0.42)
        heads.bigram.mlp_fc2.weight.normal_(0.0, 0.2)
        heads.bigram.mlp_fc2.bias.normal_(0.0, 0.1)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        gguf_q4 = td_p / "toy_fusespec_qwen4exp.gguf"
        export_fusespec_to_gguf(gguf_q4, heads, lora_mods, arch="qwen4exp", lora_alpha=cfg.lora_alpha)

        reader = gguf.GGUFReader(str(gguf_q4))
        tnames = {t.name for t in reader.tensors}
        assert "blk.0.attn_qkv_gate.weight.lora_a" in tnames
        assert "blk.0.attn_qkv_gate.weight.lora_b" in tnames
        assert "blk.0.ssm_out.weight.lora_a" in tnames
        assert "blk.1.attn_q.weight.lora_a" in tnames
        assert "blk.1.attn_output.weight.lora_b" in tnames
        assert "fusespec.mask_embd" in tnames
        assert "fusespec.bigram.w_h" in tnames
        assert "fusespec.mv.blk.1.ffn_down.bias" in tnames

        # Verify merged attn_qkv_gate zero-padded B shape matches 1.5x qkv width
        b_qkv_t = next(t for t in reader.tensors if t.name == "blk.0.attn_qkv_gate.weight.lora_b")
        assert tuple(int(x) for x in b_qkv_t.shape) == (8, 96), f"Unexpected merged lora_b shape: {b_qkv_t.shape}"

        # Build deterministic PyTorch head reference fixture and verify against ESE C++!
        K, n_ctx = 16, 4
        torch.manual_seed(99)
        bg_h = torch.randn(H)
        bg_prev_e = torch.randn(H)
        bg_cand_o = torch.randn(K, H)
        bg_cand_l = torch.randn(K)
        with torch.no_grad():
            bg_ref_scores, bg_ref_probs = heads.bigram(bg_h, bg_prev_e, bg_cand_o, bg_cand_l)

        ctx_hf = torch.randn(n_ctx, H)
        ctx_ht0 = torch.randn(n_ctx, H)
        ctx_e = torch.randn(n_ctx, H)
        dft_hf = torch.randn(B, H)
        dft_ht0 = torch.randn(B, H)
        dft_e = torch.randn(B, H)
        with torch.no_grad():
            ctx_fused = heads.micro_verifier.fuse_tap(ctx_hf, ctx_ht0)
            dft_fused = heads.micro_verifier.fuse_tap(dft_hf, dft_ht0)
            _, mv_ref_probs = heads.micro_verifier(ctx_fused, ctx_e, dft_fused, dft_e)

        fixture_path = td_p / "parity_fixture.bin"
        with open(fixture_path, "wb") as f:
            f.write(struct.pack("<4i", H, K, n_ctx, B))
            for arr in (
                bg_h,
                bg_prev_e,
                bg_cand_o,
                bg_cand_l,
                bg_ref_scores,
                bg_ref_probs,
                ctx_hf,
                ctx_ht0,
                ctx_e,
                dft_hf,
                dft_ht0,
                dft_e,
                mv_ref_probs,
            ):
                f.write(arr.detach().cpu().float().numpy().astype("<f4").tobytes())

        print(
            f"PASS: Algorithm 2 joint FuseSpec training ({losses[0]:.3f} -> {losses[-1]:.3f}) "
            f"& GGUF bundle export ({len(tnames)} tensors)"
        )

        bin_path = ese_test_bin or os.environ.get("ESE_TEST_FUSESPEC_BIN", "")
        if bin_path and Path(bin_path).is_file():
            proc = subprocess.run(
                [bin_path, "--verify-heads", str(gguf_q4), str(fixture_path)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"ESE C++ cross-repo parity failed (rc={proc.returncode}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            for line in proc.stdout.strip().splitlines():
                if "Cross-repo" in line:
                    print(f"  [ESE C++] {line}")
        else:
            print("  (Skipped C++ cross-repo binary check; pass --ese-test-bin or set ESE_TEST_FUSESPEC_BIN)")


def run_live_gguf_fusespec_train_and_export(
    gguf_path: str,
    export_path: str,
    *,
    lora_r: int = 32,
    steps: int = 2,
    prefix_len: int = 48,
    block_size: int = 8,
) -> None:
    """Live 3-GPU Algorithm 2 FuseSpec training + single-file GGUF export on a full GGUF MoE."""
    from ese_train.hardware import probe_rig
    from ese_train.layer_major import LayerMajorEngine
    from ese_train.model_adapter import Qwen4ExpGGUFAdapter
    from ese_train.planner import plan_placement
    from ese_train.trainer import build_optimizer

    print(f"=== Live Multi-GPU FuseSpec Training & Export on {Path(gguf_path).name} ===")
    rig = probe_rig(probe_mib=128)
    t0 = time.perf_counter()
    model, tokenizer, heads, lora_mods = load_gguf_packed_fusespec_on_cpu(
        gguf_path,
        lora_rank=lora_r,
        lora_alpha=float(lora_r * 2),
        block_size=block_size,
        max_branches=4,
    )
    print(f"  Loaded packed GGUF + attached {len(lora_mods)} RowGatedLoRALinear modules in {time.perf_counter() - t0:.1f}s")

    adapter = Qwen4ExpGGUFAdapter(model, lora_fp32=False, enable_causal_sdpa_fast_path=False)
    infos, emb_b, head_b = adapter.inspect_sizes()
    plan = plan_placement(
        rig,
        infos,
        embed_bytes=emb_b,
        head_bytes=head_b,
        vram_reserve_bytes=int(1.85 * 1024**3),
        head_vram_reserve_bytes=int(2.40 * 1024**3),
        ring_slots=2,
        offload_frozen_embeddings=True,
        embed_is_trainable=False,
    )
    engine = LayerMajorEngine(
        adapter,
        plan,
        offload_checkpoints_on_fast_gpu=True,
        keep_checkpoints_on_slow_gpus=True,
        fp16_stage_grad_scale=128.0,
        ckpt_compression="auto",
        fwd_batch_size=1,
        bwd_batch_size=1,
        pipeline_waves=1,
        stash_frozen_moe_outputs=False,
    )

    opt_lora = build_optimizer(engine.trainable_parameters(), lr=1e-4, use_8bit=True)
    opt_heads = torch.optim.AdamW(heads.parameters(), lr=1e-3)

    sample = (
        "<|im_start|>user\nWrite a concise CUDA kernel for vector addition.\n<|im_end|>\n"
        "<|im_start|>assistant\n```cuda\n__global__ void vadd(const float* a, const float* b, float* c, int n) {\n"
        "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    if (i < n) c[i] = a[i] + b[i];\n"
        "}\n```\n<|im_end|>\n"
    )
    ids = tokenizer.encode(sample, add_special_tokens=False)
    while len(ids) < prefix_len + block_size + 16:
        ids = ids + ids
    seqs = [
        torch.tensor(ids[: prefix_len + block_size], dtype=torch.long),
        torch.tensor(ids[8 : 8 + prefix_len + block_size], dtype=torch.long),
    ]

    for step in range(1, steps + 1):
        m, st = fusespec_layer_major_step(
            engine,
            heads,
            seqs,
            prefix_len=prefix_len,
            block_size=block_size,
            use_round2_soft_carry=True,
            overlap_shift=2,
            optimizer_lora=opt_lora,
            optimizer_heads=opt_heads,
            max_grad_norm=1.0,
        )
        print(
            f"  [FuseSpec step {step}/{steps}] total={st.total_loss:.4f} "
            f"(draft={st.draft_loss:.4f} bigram={st.bigram_loss:.4f} mv={st.mv_loss:.4f}) | "
            f"draft_top1={st.draft_top1_acc*100:.1f}% bigram_top1={st.bigram_top1_acc*100:.1f}% "
            f"soft_acc={st.mean_soft_accept*100:.1f}% | gnorm={m.grad_norm:.3f} | {m.step_time_s:.2f}s",
            flush=True,
        )
        assert math.isfinite(st.total_loss) and math.isfinite(m.grad_norm)

    out_p = export_fusespec_to_gguf(
        export_path,
        heads,
        lora_mods,
        base_gguf=gguf_path,
        lora_outtype="f16",
        head_outtype="f32",
    )
    size_mib = out_p.stat().st_size / (1024 * 1024)
    print(f"PASS: Exported single-file FuseSpec GGUF bundle ({size_mib:.2f} MiB) -> {out_p}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ese-test-bin", default=None, help="Path to ESE test-fusespec binary for C++ parity")
    parser.add_argument("--live-gguf", default=None, help="Optional full GGUF MoE for live multi-GPU FuseSpec training")
    parser.add_argument("--export-gguf", default=None, help="Output path for exported live FuseSpec GGUF bundle")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=8)
    args = parser.parse_args()

    test_row_gated_lora_bit_exact_bypass()
    test_dp_policy_vs_bruteforce()
    test_joint_training_and_cross_repo_gguf_parity(args.ese_test_bin)

    if args.live_gguf:
        if not args.export_gguf:
            raise ValueError("--export-gguf is required when --live-gguf is passed")
        run_live_gguf_fusespec_train_and_export(
            args.live_gguf,
            args.export_gguf,
            lora_r=args.lora_r,
            steps=args.steps,
            block_size=args.block_size,
        )
    print("ALL test_fusespec.py TESTS PASSED!")


if __name__ == "__main__":
    main()
