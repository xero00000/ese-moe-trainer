"""CPU-only unit tests for ESE-Train ReiShI-adapted telemetry probes."""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from ese_train.telemetry import (
    LoRASpectralProbe,
    LossSpikeDetector,
    OptimizerHealthProbe,
    TrainingTelemetry,
    analyze_tensor_precision,
    check_capability_regression,
    estimate_gns_b_simple,
    excess_kurtosis,
    lora_exact_singular_values,
    nll_to_bpb,
    spearman_correlation,
)
from ese_train.trainer import FP32StateAdamW


class _MockPeftLoRA(nn.Module):
    def __init__(self, d_in: int, d_out: int, r: int, alpha: float = 32.0) -> None:
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})
        self.scaling = {"default": alpha / float(r)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lora_B["default"](self.lora_A["default"](x)) * self.scaling["default"]


class _MockRowGatedLoRA(nn.Module):
    def __init__(self, d_in: int, d_out: int, r: int, scale: float = 2.0) -> None:
        super().__init__()
        self.lora_a = nn.Parameter(torch.randn(r, d_in) * 0.05)
        self.lora_b = nn.Parameter(torch.randn(d_out, r) * 0.05)
        self.scaling = scale


def test_nll_to_bpb_and_kurtosis() -> None:
    # 1 nat/token at 4 bytes/token => (1 / ln 2) / 4 bpb
    bpb = nll_to_bpb(1.0, total_tokens=100, total_bytes=400)
    assert math.isclose(bpb, 1.0 / (4.0 * math.log(2.0)), rel_tol=1e-9)

    torch.manual_seed(0)
    g = torch.randn(50_000)
    k_g = excess_kurtosis(g)
    assert k_g is not None and abs(k_g) < 0.15

    # Heavy outlier spike -> large positive excess kurtosis
    heavy = g.clone()
    heavy[0] = 50.0
    k_h = excess_kurtosis(heavy)
    assert k_h is not None and k_h > 100.0


def test_loss_spike_detector_baseline_protection_and_recovery() -> None:
    det = LossSpikeDetector(window_size=16, z_threshold=3.5, min_warmup_steps=8)
    for s in range(1, 13):
        ev = det.update(s, 1.0 + 0.01 * ((s % 3) - 1))
        assert ev is None

    mean_before = det.baseline_mean
    std_before = det.baseline_std

    # Inject spike: must trigger and must NOT pollute rolling baseline
    sp = det.update(13, 3.5)
    assert sp is not None
    assert sp.anomaly_type == "loss_spike"
    assert sp.z_score is not None and sp.z_score > 10.0
    assert sp.recovery_steps is None
    assert det.baseline_mean == mean_before
    assert det.baseline_std == std_before

    # Second consecutive spike still open
    sp2 = det.update(14, 3.2)
    assert sp2 is not None and sp2.anomaly_type == "loss_spike"

    # Healthy recovery on step 16 closes both active spikes
    ok = det.update(16, 1.0)
    assert ok is None
    assert sp.recovery_steps == 3
    assert sp2.recovery_steps == 2

    # NaN/Inf detection
    nan_ev = det.update(17, float("nan"))
    assert nan_ev is not None and nan_ev.anomaly_type == "nan_inf"


def test_lora_exact_singular_values_parity_and_rank_collapse() -> None:
    torch.manual_seed(42)
    r, d_in, d_out = 16, 128, 192
    A = torch.randn(r, d_in)
    B = torch.randn(d_out, r)
    scale = 2.0

    sv_fast = lora_exact_singular_values(A, B, scale=scale)
    sv_full = torch.linalg.svdvals((B.double() @ A.double()) * scale)[:r]
    max_diff = float((sv_fast - sv_full).abs().max().item())
    assert max_diff < 1e-10, f"QR-SVD parity drift: {max_diff}"

    # Verify rank-1 collapse vs full-rank detection in LoRASpectralProbe
    m_full = nn.Sequential(_MockPeftLoRA(64, 96, r=8), _MockRowGatedLoRA(64, 96, r=8))
    with torch.no_grad():
        # Force orthonormal rows/cols -> effective rank == 8.0
        q_a, _ = torch.linalg.qr(torch.randn(64, 8), mode="reduced")
        q_b, _ = torch.linalg.qr(torch.randn(96, 8), mode="reduced")
        m_full[0].lora_A["default"].weight.copy_(q_a.T)
        m_full[0].lora_B["default"].weight.copy_(q_b)

    probe = LoRASpectralProbe(max_pairs=8)
    s1 = probe.observe(1, m_full)
    assert s1.n_pairs_sampled == 2
    assert s1.per_module[0]["effective_rank"] is not None
    assert abs(s1.per_module[0]["effective_rank"] - 8.0) < 0.05

    # Now collapse PEFT module to pure rank 1
    with torch.no_grad():
        u = torch.randn(96, 1)
        v = torch.randn(1, 64)
        m_full[0].lora_A["default"].weight.zero_()
        m_full[0].lora_A["default"].weight[0].copy_(v[0])
        m_full[0].lora_B["default"].weight.zero_()
        m_full[0].lora_B["default"].weight[:, 0].copy_(u[:, 0])
    s2 = probe.observe(2, m_full)
    assert s2.per_module[0]["effective_rank"] is not None
    assert s2.per_module[0]["effective_rank"] < 1.05

    # Step 3 in same direction -> positive update_cos_sim
    with torch.no_grad():
        m_full[0].lora_A["default"].weight.add_(0.1)
        m_full[1].lora_a.add_(0.1)
    probe.observe(3, m_full)
    with torch.no_grad():
        m_full[0].lora_A["default"].weight.add_(0.1)
        m_full[1].lora_a.add_(0.1)
    s4 = probe.observe(4, m_full)
    assert s4.mean_update_cos_sim is not None and s4.mean_update_cos_sim > 0.99


def test_precision_probe_sqnr_and_update_swamping() -> None:
    torch.manual_seed(7)
    w = torch.randn(128, 256)
    snap_int8 = analyze_tensor_precision(w, numeric_format="int8_rowwise")
    snap_bf16 = analyze_tensor_precision(w, numeric_format="bf16")
    snap_fp16 = analyze_tensor_precision(w, numeric_format="fp16")

    assert snap_int8.sqnr_db is not None and snap_int8.sqnr_db > 35.0
    assert snap_bf16.sqnr_db is not None and snap_bf16.sqnr_db > 45.0
    assert snap_fp16.sqnr_db is not None and snap_fp16.sqnr_db > 65.0

    # Tiny update below BF16 ULP (~1/256 of 1.0) gets swamped!
    prev = torch.ones(256, dtype=torch.float32)
    upd_ref = prev + 1e-4
    upd_bf16 = upd_ref.to(torch.bfloat16).float()
    snap_swamp = analyze_tensor_precision(
        upd_ref,
        numeric_format="bf16",
        prev_weights=prev,
        updated_weights_ref=upd_ref,
        updated_weights_quant=upd_bf16,
    )
    assert snap_swamp.update_swamping_frac is not None and snap_swamp.update_swamping_frac > 0.99


def test_gns_and_optimizer_health_with_fp32_state_adamw() -> None:
    # McCandlish GNS: known true gradient g_true + isotropic noise
    torch.manual_seed(123)
    d = 1024
    g_true = torch.ones(d)
    # Per-coord noise std=2.0 -> Var trace = d * 4.0, ||g_true||^2 = d -> B_simple ~ 4.0 * mb_toks
    grads = [g_true + 2.0 * torch.randn(d) for _ in range(32)]
    b_simple = estimate_gns_b_simple(grads, microbatch_tokens=100)
    assert b_simple is not None and 250.0 < b_simple < 550.0

    # Test FP32StateAdamW swamping detection on BF16 weights with ultra-tiny LR
    p = nn.Parameter(torch.ones(64, 64, dtype=torch.bfloat16))
    opt = FP32StateAdamW([p], lr=1e-6, weight_decay=0.0)
    probe = OptimizerHealthProbe(max_params=8)

    p.grad = torch.ones_like(p)
    opt.step()
    h1 = probe.observe(1, opt)
    assert h1.mean_momentum_sign_agreement == 1.0

    p.grad = torch.ones_like(p)
    opt.step()
    h2 = probe.observe(2, opt)
    # 1e-6 step on BF16 ~1.0 is below BF16 ULP -> 100% swamped in BF16 cast while FP32 master moved!
    assert h2.update_swamping_frac is not None and h2.update_swamping_frac > 0.99


def test_training_telemetry_end_to_end_jsonl() -> None:
    with tempfile.TemporaryDirectory() as td:
        model = nn.Sequential(_MockPeftLoRA(32, 48, r=4))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        telem = TrainingTelemetry(td, probe_every=5, spike_window=12, spike_z=3.5)

        for step in range(1, 16):
            opt.zero_grad(set_to_none=True)
            x = torch.randn(4, 32)
            y = model(x).pow(2).mean()
            y.backward()
            opt.step()
            loss_val = 5.0 if step == 12 else 1.0 + 0.01 * (step % 2)
            rec = telem.on_step(step, loss_val, model, opt)
            if step == 12:
                assert "anomaly" in rec
                assert "SPIKE(" in TrainingTelemetry.format_brief(rec)

        lines = (Path(td) / "telemetry_probes.jsonl").read_text(encoding="utf-8").strip().splitlines()
        # Probes on steps 1, 5, 10, 15 + spike on step 12 => 5 JSONL records
        steps = [json.loads(line)["step"] for line in lines]
        assert steps == [1, 5, 10, 12, 15], f"Unexpected JSONL steps: {steps}"


def test_anti_goodhart_spearman_and_regression_matrix() -> None:
    # Perfect anti-correlation (lower loss -> higher eval score)
    r = spearman_correlation([2.0, 1.8, 1.5, 1.2, 1.0], [0.40, 0.52, 0.61, 0.75, 0.88])
    assert r is not None and math.isclose(r, -1.0, abs_tol=1e-9)

    base = {"kernelbench_l1": 0.72, "antt68": 0.85, "humaneval": 0.90}
    cand_ok = {"kernelbench_l1": 0.80, "antt68": 0.845, "humaneval": 0.90}
    rep_ok = check_capability_regression(base, cand_ok, default_max_regression=0.01)
    assert rep_ok.passed and rep_ok.regressed_domains == []

    cand_bad = {"kernelbench_l1": 0.85, "antt68": 0.78, "humaneval": 0.90}
    rep_bad = check_capability_regression(base, cand_bad, default_max_regression=0.01)
    assert (not rep_bad.passed) and rep_bad.regressed_domains == ["antt68"]


if __name__ == "__main__":
    test_nll_to_bpb_and_kurtosis()
    test_loss_spike_detector_baseline_protection_and_recovery()
    test_lora_exact_singular_values_parity_and_rank_collapse()
    test_precision_probe_sqnr_and_update_swamping()
    test_gns_and_optimizer_health_with_fp32_state_adamw()
    test_training_telemetry_end_to_end_jsonl()
    test_anti_goodhart_spearman_and_regression_matrix()
    print("ALL 7 TELEMETRY PROBE TESTS PASSED!")
