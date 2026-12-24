"""Lightweight Training Telemetry Probes for ESE-Train (LoRA Spectral, Precision, Optimizer & Spike Detection).

Adapted from open-source algorithms in `osailabs/ReiShI` (Apache-2.0) and tailored
for heterogeneous multi-GPU LoRA + INT8/FP16/BF16 MoE training with zero extra
dependencies (pure PyTorch + NumPy):

  1. `LossSpikeDetector` — rolling z-score spike & NaN/Inf detector with baseline
     protection (excludes spikes from corrupting rolling mean/std) & recovery tracking.
  2. `LoRASpectralProbe` — exact rank-r QR-reduced SVD on LoRA `(B, A)` pairs in <1ms
     (never materializes full d_out x d_in deltas!): tracks effective rank, stable rank,
     spectral norm, sigma1/sigma2 dominance, step-to-step update cosine similarity, and
     update-to-weight Frobenius ratio.
  3. `PrecisionHealthProbe` — computes SQNR (dB), relative L2 error, excess outlier
     kurtosis, underflow fraction, and update-swamping fraction (critical for detecting
     FP16/BF16 small-LR rounding stalls on Turing RTX 2080 SUPER & INT8/FP8 quantization).
  4. `OptimizerHealthProbe` — computes momentum sign agreement, Adam second-moment
     preconditioner spread (p99/p50), and McCandlish et al. unbiased Gradient Noise
     Scale (`B_simple`) across microbatches.
  5. `check_capability_regression` & `spearman_correlation` — Anti-Goodhart multi-domain
     regression gate & transfer-drift correlation (prevents single-domain cannibalization).
  6. `nll_to_bpb` — canonical bits-per-byte conversion for cross-tokenizer comparison.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

_EPS = 1e-12
_LN2 = math.log(2.0)


def nll_to_bpb(mean_nll_nats: float, total_tokens: int, total_bytes: int) -> float:
    """Convert mean token NLL (nats) into canonical Bits-Per-Byte (BPB)."""
    if total_tokens <= 0 or total_bytes <= 0:
        raise ValueError("total_tokens and total_bytes must be positive")
    return float((mean_nll_nats / _LN2) * (float(total_tokens) / float(total_bytes)))


def excess_kurtosis(x: torch.Tensor) -> float | None:
    """Compute excess kurtosis E[(x-mu)^4]/sigma^4 - 3 (heavy-tail outlier detector)."""
    arr = x.detach().float().reshape(-1)
    if arr.numel() < 4:
        return None
    mu = arr.mean()
    centered = arr - mu
    var = float((centered * centered).mean().item())
    if not math.isfinite(var) or var <= _EPS:
        return None
    m4 = float((centered.pow(4)).mean().item())
    val = m4 / (var * var) - 3.0
    return val if math.isfinite(val) else None


# ---------------------------------------------------------------------------
# 1. Baseline-Protected Rolling Loss-Spike & NaN/Inf Detector
# ---------------------------------------------------------------------------

@dataclass
class LossAnomaly:
    step: int
    anomaly_type: str  # "nan_inf" | "loss_spike"
    loss: float | None
    baseline_mean: float | None
    baseline_std: float | None
    z_score: float | None
    delta_loss: float | None
    recovery_steps: int | None = None
    note: str = ""


class LossSpikeDetector:
    """Rolling z-score spike detector that protects its baseline from spike pollution."""

    def __init__(
        self,
        window_size: int = 32,
        z_threshold: float = 3.5,
        min_warmup_steps: int = 8,
    ) -> None:
        if window_size < 2:
            raise ValueError("window_size must be >= 2")
        if z_threshold <= 0.0:
            raise ValueError("z_threshold must be > 0")
        if not (2 <= min_warmup_steps <= window_size):
            raise ValueError("min_warmup_steps must be in [2, window_size]")
        self.window_size = window_size
        self.z_threshold = z_threshold
        self.min_warmup_steps = min_warmup_steps
        self._window: deque[float] = deque(maxlen=window_size)
        self._active_spikes: list[LossAnomaly] = []
        self.anomalies: list[LossAnomaly] = []

    @property
    def baseline_mean(self) -> float | None:
        return float(sum(self._window) / len(self._window)) if self._window else None

    @property
    def baseline_std(self) -> float | None:
        if len(self._window) < 2:
            return None
        mu = sum(self._window) / len(self._window)
        var = sum((v - mu) ** 2 for v in self._window) / len(self._window)
        return float(math.sqrt(var))

    def update(self, step: int, loss: float, note: str = "") -> LossAnomaly | None:
        if not math.isfinite(loss):
            ev = LossAnomaly(
                step=step,
                anomaly_type="nan_inf",
                loss=None,
                baseline_mean=self.baseline_mean,
                baseline_std=self.baseline_std,
                z_score=None,
                delta_loss=None,
                note=note,
            )
            self.anomalies.append(ev)
            return ev

        loss_f = float(loss)
        if len(self._window) < self.min_warmup_steps:
            self._window.append(loss_f)
            return None

        mu = sum(self._window) / len(self._window)
        var = sum((v - mu) ** 2 for v in self._window) / len(self._window)
        std = math.sqrt(var)
        eff_std = max(std, abs(mu) * 1e-4, 1e-6)
        delta = loss_f - mu
        z = delta / eff_std

        if z > self.z_threshold:
            ev = LossAnomaly(
                step=step,
                anomaly_type="loss_spike",
                loss=loss_f,
                baseline_mean=mu,
                baseline_std=std,
                z_score=float(z),
                delta_loss=float(delta),
                note=note,
            )
            self._active_spikes.append(ev)
            self.anomalies.append(ev)
            return ev

        # Healthy step: close any active spikes with recovery step count
        if self._active_spikes:
            for sp in self._active_spikes:
                sp.recovery_steps = max(0, step - sp.step)
            self._active_spikes.clear()

        self._window.append(loss_f)
        return None


# ---------------------------------------------------------------------------
# 2. Exact Rank-r QR-Reduced LoRA Spectral Probe (Grokking / Rank-Collapse Radar)
# ---------------------------------------------------------------------------

@dataclass
class LoRASpectralSummary:
    step: int
    n_pairs_sampled: int
    mean_effective_rank: float | None
    min_effective_rank: float | None
    mean_stable_rank: float | None
    max_spectral_norm: float | None
    mean_sigma1_to_sigma2: float | None
    mean_delta_frob: float | None
    mean_update_cos_sim: float | None
    per_module: list[dict[str, Any]] = field(default_factory=list)


def lora_exact_singular_values(lora_a: torch.Tensor, lora_b: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Compute exact non-zero singular values of `scale * (B @ A)` via thin QR + (r x r) SVD.

    Never materializes the full `(d_out, d_in)` delta matrix: O((d_out + d_in) * r^2) instead of
    O(d_out * d_in * min(d_out, d_in)). Computed in FP64 so ill-conditioned LoRA factors keep full
    accuracy on small singular values.
    """
    with torch.no_grad():
        a = lora_a.detach().to(dtype=torch.float64)  # (r, d_in)
        b = lora_b.detach().to(dtype=torch.float64)  # (d_out, r)
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise ValueError(f"Invalid LoRA shapes: A={tuple(a.shape)}, B={tuple(b.shape)}")
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            return torch.full((a.shape[0],), float("nan"), dtype=torch.float64)
        _, rb = torch.linalg.qr(b, mode="reduced")        # (r, r)
        _, ra = torch.linalg.qr(a.T, mode="reduced")      # (r, r)
        core = (rb @ ra.T) * float(scale)                 # (r, r)
        return torch.linalg.svdvals(core)


def _find_lora_pairs(model: nn.Module, max_pairs: int = 16) -> list[tuple[str, torch.Tensor, torch.Tensor, float]]:
    """Discover PEFT or RowGatedLoRALinear `(lora_A, lora_B, scaling)` triples evenly across depth."""
    pairs: list[tuple[str, torch.Tensor, torch.Tensor, float]] = []
    for name, mod in model.named_modules():
        # Standard PEFT LoraLayer: mod.lora_A["default"].weight, mod.lora_B["default"].weight
        la = getattr(mod, "lora_A", None)
        lb = getattr(mod, "lora_B", None)
        if isinstance(la, nn.ModuleDict) and isinstance(lb, nn.ModuleDict):
            for adapter_name in la.keys():
                if adapter_name in lb and hasattr(la[adapter_name], "weight") and hasattr(lb[adapter_name], "weight"):
                    wa = la[adapter_name].weight
                    wb = lb[adapter_name].weight
                    if wa.requires_grad or wb.requires_grad:
                        sc_map = getattr(mod, "scaling", None)
                        sc = float(sc_map[adapter_name]) if isinstance(sc_map, Mapping) and adapter_name in sc_map else 1.0
                        pairs.append((f"{name}.{adapter_name}", wa, wb, sc))
        # Custom ESE RowGatedLoRALinear (`lora_a`, `lora_b`, `scaling`)
        elif hasattr(mod, "lora_a") and hasattr(mod, "lora_b"):
            wa = getattr(mod.lora_a, "weight", mod.lora_a)
            wb = getattr(mod.lora_b, "weight", mod.lora_b)
            if isinstance(wa, torch.Tensor) and isinstance(wb, torch.Tensor) and (wa.requires_grad or wb.requires_grad):
                sc = float(getattr(mod, "scaling", 1.0))
                pairs.append((name, wa, wb, sc))

    if len(pairs) <= max_pairs or max_pairs <= 0:
        return pairs
    stride = len(pairs) / float(max_pairs)
    return [pairs[int(i * stride)] for i in range(max_pairs)]


class LoRASpectralProbe:
    """Stateful spectral + update-direction tracker across sampled LoRA layers."""

    def __init__(self, max_pairs: int = 16) -> None:
        self.max_pairs = max_pairs
        self._prev_flat: dict[str, torch.Tensor] = {}
        self._prev_step_dir: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def observe(self, step: int, model: nn.Module) -> LoRASpectralSummary:
        pairs = _find_lora_pairs(model, max_pairs=self.max_pairs)
        eff_ranks: list[float] = []
        stable_ranks: list[float] = []
        spec_norms: list[float] = []
        s12_ratios: list[float] = []
        delta_frobs: list[float] = []
        cos_sims: list[float] = []
        per_mod: list[dict[str, Any]] = []

        for name, wa, wb, scale in pairs:
            # Move tiny (r, d) matrices to CPU FP32 to avoid touching tight GPU VRAM
            a_cpu = wa.detach().float().cpu()
            b_cpu = wb.detach().float().cpu()
            sv = lora_exact_singular_values(a_cpu, b_cpu, scale=scale)
            eig = sv * sv
            eig_sum = float(eig.sum().item())
            frob = math.sqrt(eig_sum)
            s1 = float(sv[0].item()) if sv.numel() > 0 else 0.0
            s2 = float(sv[1].item()) if sv.numel() > 1 else 0.0

            eff_rank: float | None = None
            stable_rank: float | None = None
            s12: float | None = None
            if eig_sum > _EPS:
                p = eig / eig_sum
                mask = p > 0
                ent = float(-(p[mask] * torch.log(p[mask])).sum().item())
                eff_rank = math.exp(max(0.0, ent))
                eff_ranks.append(eff_rank)
            if s1 > _EPS:
                stable_rank = eig_sum / (s1 * s1)
                stable_ranks.append(stable_rank)
                spec_norms.append(s1)
            if s2 > _EPS:
                s12 = s1 / s2
                s12_ratios.append(s12)
            delta_frobs.append(frob)

            # Track step-to-step parameter update cosine similarity (low-memory: flattened [A, B])
            cur_flat = torch.cat([a_cpu.reshape(-1), b_cpu.reshape(-1)], dim=0)
            cos_val: float | None = None
            prev = self._prev_flat.get(name)
            if prev is not None and prev.shape == cur_flat.shape:
                step_dir = cur_flat - prev
                prev_dir = self._prev_step_dir.get(name)
                if prev_dir is not None:
                    n1 = float(step_dir.norm().item())
                    n2 = float(prev_dir.norm().item())
                    if n1 > _EPS and n2 > _EPS:
                        cos_val = float(torch.dot(step_dir, prev_dir).item() / (n1 * n2))
                        cos_sims.append(cos_val)
                self._prev_step_dir[name] = step_dir
            self._prev_flat[name] = cur_flat

            per_mod.append({
                "name": name,
                "frob": round(frob, 5),
                "spectral_norm": round(s1, 5),
                "effective_rank": round(eff_rank, 2) if eff_rank is not None else None,
                "stable_rank": round(stable_rank, 2) if stable_rank is not None else None,
                "sigma1_to_sigma2": round(s12, 3) if s12 is not None else None,
                "update_cos_sim": round(cos_val, 4) if cos_val is not None else None,
            })

        return LoRASpectralSummary(
            step=step,
            n_pairs_sampled=len(pairs),
            mean_effective_rank=round(float(np.mean(eff_ranks)), 2) if eff_ranks else None,
            min_effective_rank=round(float(np.min(eff_ranks)), 2) if eff_ranks else None,
            mean_stable_rank=round(float(np.mean(stable_ranks)), 2) if stable_ranks else None,
            max_spectral_norm=round(float(np.max(spec_norms)), 5) if spec_norms else None,
            mean_sigma1_to_sigma2=round(float(np.mean(s12_ratios)), 3) if s12_ratios else None,
            mean_delta_frob=round(float(np.mean(delta_frobs)), 5) if delta_frobs else None,
            mean_update_cos_sim=round(float(np.mean(cos_sims)), 4) if cos_sims else None,
            per_module=per_mod,
        )


# ---------------------------------------------------------------------------
# 3. Precision & Update-Swamping Health Probe (BF16 / FP16 / Row-wise INT8)
# ---------------------------------------------------------------------------

@dataclass
class PrecisionSnapshot:
    numeric_format: str
    sqnr_db: float | None
    rel_l2_error: float
    underflow_zero_frac: float
    outlier_kurtosis: float | None
    update_swamping_frac: float | None = None


def analyze_tensor_precision(
    ref_tensor: torch.Tensor,
    numeric_format: str = "int8_rowwise",
    *,
    quant_tensor: torch.Tensor | None = None,
    prev_weights: torch.Tensor | None = None,
    updated_weights_ref: torch.Tensor | None = None,
    updated_weights_quant: torch.Tensor | None = None,
    max_sqnr_db: float = 120.0,
) -> PrecisionSnapshot:
    """Measure SQNR, rel L2 quant error, outlier kurtosis, underflow, and update swamping."""
    with torch.no_grad():
        ref = ref_tensor.detach().float()
        if ref.numel() == 0:
            raise ValueError("ref_tensor must be non-empty")

        if quant_tensor is not None:
            q = quant_tensor.detach().float()
        elif numeric_format == "bf16":
            q = ref.to(torch.bfloat16).float()
        elif numeric_format == "fp16":
            q = ref.to(torch.float16).float()
        elif numeric_format == "int8_rowwise":
            if ref.ndim >= 2:
                w2d = ref.reshape(-1, ref.shape[-1])
                scale = (w2d.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-12)
                q = (torch.round(w2d / scale).clamp(-127.0, 127.0) * scale).reshape_as(ref)
            else:
                scale = (ref.abs().amax() / 127.0).clamp(min=1e-12)
                q = torch.round(ref / scale).clamp(-127.0, 127.0) * scale
        else:
            raise ValueError(f"Unsupported numeric_format: {numeric_format!r}")

        err = ref - q
        sig_pow = float((ref * ref).sum().item())
        noise_pow = float((err * err).sum().item())

        if noise_pow == 0.0:
            sqnr_db = float(max_sqnr_db) if sig_pow > 0.0 else None
        elif sig_pow == 0.0:
            sqnr_db = 0.0
        else:
            sqnr_db = float(min(10.0 * math.log10(sig_pow / noise_pow), max_sqnr_db))

        rel_l2 = math.sqrt(noise_pow) / math.sqrt(sig_pow) if sig_pow > 0.0 else 0.0
        nz = ref != 0.0
        underflow = float((q[nz] == 0.0).float().mean().item()) if bool(nz.any().item()) else 0.0
        kurt = excess_kurtosis(ref)

        swamping: float | None = None
        if prev_weights is not None and updated_weights_ref is not None and updated_weights_quant is not None:
            pw = prev_weights.detach().float()
            d_ref = updated_weights_ref.detach().float() - pw
            d_q = updated_weights_quant.detach().float() - pw
            active = d_ref != 0.0
            swamping = float((d_q[active] == 0.0).float().mean().item()) if bool(active.any().item()) else 0.0

        return PrecisionSnapshot(
            numeric_format=numeric_format,
            sqnr_db=round(sqnr_db, 3) if sqnr_db is not None else None,
            rel_l2_error=round(rel_l2, 6),
            underflow_zero_frac=round(underflow, 6),
            outlier_kurtosis=round(kurt, 3) if kurt is not None else None,
            update_swamping_frac=round(swamping, 6) if swamping is not None else None,
        )


# ---------------------------------------------------------------------------
# 4. Optimizer Conditioning & Gradient Noise Scale (McCandlish B_simple) Probe
# ---------------------------------------------------------------------------

@dataclass
class OptimizerHealthSnapshot:
    step: int
    n_params_sampled: int
    mean_update_to_weight_ratio: float | None
    mean_momentum_sign_agreement: float | None
    precond_cond_p99_p50: float | None
    update_swamping_frac: float | None
    gns_b_simple: float | None = None


def estimate_gns_b_simple(
    microbatch_grads: Sequence[torch.Tensor],
    microbatch_tokens: int = 1,
) -> float | None:
    """Unbiased McCandlish et al. Gradient Noise Scale estimator `B_simple` across M >= 2 microbatches."""
    m = len(microbatch_grads)
    if m < 2 or microbatch_tokens <= 0:
        return None
    flat = torch.stack([g.detach().float().cpu().reshape(-1) for g in microbatch_grads], dim=0)
    g_bar = flat.mean(dim=0)
    diffs = flat - g_bar.unsqueeze(0)
    sum_sq_dev = float((diffs * diffs).sum().item())
    var_trace = sum_sq_dev / float(m - 1)
    g_bar_sq = float((g_bar * g_bar).sum().item())
    g_true_sq = g_bar_sq - var_trace / float(m)
    if not math.isfinite(g_true_sq) or g_true_sq <= _EPS:
        return None
    b_simple = (var_trace * float(microbatch_tokens)) / g_true_sq
    return float(b_simple) if (math.isfinite(b_simple) and b_simple >= 0.0) else None


class OptimizerHealthProbe:
    """Samples AdamW/FP32StateAdamW optimizer states to detect swamping, noise, and bad LR."""

    def __init__(self, max_params: int = 24) -> None:
        self.max_params = max_params
        self._prev_param_cpu: dict[int, torch.Tensor] = {}
        self._prev_master_cpu: dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def observe(self, step: int, optimizer: torch.optim.Optimizer) -> OptimizerHealthSnapshot:
        all_params: list[torch.nn.Parameter] = []
        for g in optimizer.param_groups:
            for p in g["params"]:
                if p.requires_grad:
                    all_params.append(p)
        if not all_params:
            return OptimizerHealthSnapshot(step=step, n_params_sampled=0, mean_update_to_weight_ratio=None,
                                           mean_momentum_sign_agreement=None, precond_cond_p99_p50=None,
                                           update_swamping_frac=None)

        if len(all_params) > self.max_params:
            stride = len(all_params) / float(self.max_params)
            sampled = [all_params[int(i * stride)] for i in range(self.max_params)]
        else:
            sampled = all_params

        u2w_ratios: list[float] = []
        sign_agrees: list[float] = []
        cond_ratios: list[float] = []
        swamp_fracs: list[float] = []

        for p in sampled:
            pid = id(p)
            w_cur = p.detach().to(device="cpu", dtype=torch.float32, copy=True)
            st = optimizer.state.get(p, {})
            master = st.get("master_param")
            m_cur = (
                master.detach().to(device="cpu", dtype=torch.float32, copy=True)
                if isinstance(master, torch.Tensor)
                else None
            )

            prev_w = self._prev_param_cpu.get(pid)
            prev_m = self._prev_master_cpu.get(pid)
            if prev_w is not None and prev_w.shape == w_cur.shape:
                upd_w = w_cur - prev_w
                w_norm = float(prev_w.norm().item())
                if w_norm > _EPS:
                    u2w_ratios.append(float(upd_w.norm().item()) / w_norm)
                # Detect FP16/BF16 cast swamping whenever FP32 master changed but cast weight didn't!
                if m_cur is not None and prev_m is not None and prev_m.shape == m_cur.shape:
                    upd_m = m_cur - prev_m
                    active = upd_m.abs() > 1e-12
                    if bool(active.any().item()):
                        swamp_fracs.append(float((upd_w[active] == 0.0).float().mean().item()))

            self._prev_param_cpu[pid] = w_cur
            if m_cur is not None:
                self._prev_master_cpu[pid] = m_cur

            exp_avg = st.get("exp_avg")
            if (
                isinstance(exp_avg, torch.Tensor)
                and exp_avg.is_floating_point()
                and p.grad is not None
                and exp_avg.shape == p.grad.shape
            ):
                g_c = p.grad.detach().float().cpu()
                m_c = exp_avg.detach().float().cpu()
                active = (g_c != 0.0) & (m_c != 0.0)
                if bool(active.any().item()):
                    sign_agrees.append(float((torch.sign(g_c[active]) == torch.sign(m_c[active])).float().mean().item()))

            exp_avg_sq = st.get("exp_avg_sq")
            if isinstance(exp_avg_sq, torch.Tensor) and exp_avg_sq.is_floating_point():
                v = exp_avg_sq.detach().float().cpu().reshape(-1)
                v = v[torch.isfinite(v) & (v > 0.0)]
                if v.numel() >= 16:
                    # Subsample if huge to stay sub-millisecond
                    if v.numel() > 16384:
                        v = v[:: v.numel() // 16384]
                    q50, q99 = torch.quantile(v, torch.tensor([0.50, 0.99])).tolist()
                    cond_ratios.append(float(q99 / max(q50, _EPS)))

        return OptimizerHealthSnapshot(
            step=step,
            n_params_sampled=len(sampled),
            mean_update_to_weight_ratio=round(float(np.mean(u2w_ratios)), 6) if u2w_ratios else None,
            mean_momentum_sign_agreement=round(float(np.mean(sign_agrees)), 4) if sign_agrees else None,
            precond_cond_p99_p50=round(float(np.mean(cond_ratios)), 2) if cond_ratios else None,
            update_swamping_frac=round(float(np.mean(swamp_fracs)), 6) if swamp_fracs else None,
        )


# ---------------------------------------------------------------------------
# 5. Unified Training Telemetry Coordinator
# ---------------------------------------------------------------------------

class TrainingTelemetry:
    """Drop-in telemetry coordinator for `LayerMajorTrainer` (JSONL persistence + console summary)."""

    def __init__(
        self,
        out_dir: str | Path,
        *,
        probe_every: int = 10,
        spike_window: int = 32,
        spike_z: float = 3.5,
        max_lora_pairs: int = 16,
        max_opt_params: int = 24,
    ) -> None:
        self.out_path = Path(out_dir) / "telemetry_probes.jsonl"
        self.probe_every = max(1, int(probe_every))
        self.spike_detector = LossSpikeDetector(
            window_size=spike_window,
            z_threshold=spike_z,
            min_warmup_steps=min(8, max(2, spike_window // 4)),
        )
        self.lora_probe = LoRASpectralProbe(max_pairs=max_lora_pairs)
        self.opt_probe = OptimizerHealthProbe(max_params=max_opt_params)

    def on_step(
        self,
        step: int,
        loss: float,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        force_probe: bool = False,
    ) -> dict[str, Any]:
        """Record loss spike check every step and full LoRA/optimizer probe every `probe_every` steps."""
        out: dict[str, Any] = {"step": step}
        anomaly = self.spike_detector.update(step, loss)
        if anomaly is not None:
            out["anomaly"] = asdict(anomaly)

        if force_probe or step == 1 or (step % self.probe_every == 0):
            lora_snap = self.lora_probe.observe(step, model)
            opt_snap = self.opt_probe.observe(step, optimizer)
            out["lora_spectral"] = {
                k: v for k, v in asdict(lora_snap).items() if k != "per_module"
            }
            out["optimizer_health"] = asdict(opt_snap)
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            with self.out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(out, ensure_ascii=False) + "\n")
        elif anomaly is not None:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            with self.out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(out, ensure_ascii=False) + "\n")
        return out

    @staticmethod
    def format_brief(probe_rec: dict[str, Any]) -> str:
        parts: list[str] = []
        if "anomaly" in probe_rec:
            a = probe_rec["anomaly"]
            if a["anomaly_type"] == "nan_inf":
                parts.append("ANOMALY=NaN/Inf")
            else:
                parts.append(f"SPIKE(z={a['z_score']:.1f},d={a['delta_loss']:+.3f})")
        ls = probe_rec.get("lora_spectral")
        if ls and ls.get("mean_effective_rank") is not None:
            s = f"r_eff={ls['mean_effective_rank']:.1f}"
            if ls.get("mean_update_cos_sim") is not None:
                s += f" cos={ls['mean_update_cos_sim']:+.2f}"
            parts.append(s)
        oh = probe_rec.get("optimizer_health")
        if oh:
            if oh.get("mean_update_to_weight_ratio") is not None:
                parts.append(f"u/w={oh['mean_update_to_weight_ratio']:.2e}")
            if oh.get("update_swamping_frac") is not None and oh["update_swamping_frac"] > 0.01:
                parts.append(f"swamp={oh['update_swamping_frac']*100:.1f}%")
            if oh.get("mean_momentum_sign_agreement") is not None:
                parts.append(f"msign={oh['mean_momentum_sign_agreement']*100:.0f}%")
        return " | ".join(parts)


# ---------------------------------------------------------------------------
# 6. Anti-Goodhart Regression Matrix & Transfer-Drift Correlation
# ---------------------------------------------------------------------------

def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute 1-based fractional ranks using average rank for ties."""
    n = values.size
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + (j - 1)) + 1.0
        i = j
    return ranks


def spearman_correlation(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Exact tie-aware Spearman rank correlation in float64 (returns None on <3 pts or 0 variance)."""
    if len(xs) != len(ys):
        raise ValueError(f"Sequence lengths must match ({len(xs)} != {len(ys)})")
    if len(xs) < 3:
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return None
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    dx = rx - float(np.mean(rx))
    dy = ry - float(np.mean(ry))
    ss_x = float(np.sum(dx * dx))
    ss_y = float(np.sum(dy * dy))
    if ss_x <= 0.0 or ss_y <= 0.0:
        return None
    return float(np.clip(float(np.sum(dx * dy)) / math.sqrt(ss_x * ss_y), -1.0, 1.0))


@dataclass
class DomainRegressionResult:
    domain: str
    baseline_score: float
    candidate_score: float
    delta: float
    max_allowed_regression: float
    passed: bool


@dataclass
class CapabilityRegressionReport:
    passed: bool
    checks: list[DomainRegressionResult]
    regressed_domains: list[str]


def check_capability_regression(
    baseline_scores: Mapping[str, float],
    candidate_scores: Mapping[str, float],
    *,
    max_regression_by_domain: Mapping[str, float] | None = None,
    default_max_regression: float = 0.01,
    higher_is_better: bool = True,
) -> CapabilityRegressionReport:
    """Multi-domain non-regression gate preventing single-domain capability cannibalization."""
    if default_max_regression < 0.0:
        raise ValueError("default_max_regression must be non-negative")
    overrides = max_regression_by_domain or {}
    checks: list[DomainRegressionResult] = []
    regressed: list[str] = []

    for domain in sorted(baseline_scores):
        if domain not in candidate_scores:
            raise ValueError(f"Candidate scores missing baseline domain {domain!r}")
        base_v = float(baseline_scores[domain])
        cand_v = float(candidate_scores[domain])
        if not (math.isfinite(base_v) and math.isfinite(cand_v)):
            raise ValueError(f"Non-finite score for domain {domain!r}")
        max_reg = float(overrides.get(domain, default_max_regression))
        if max_reg < 0.0:
            raise ValueError(f"max_allowed_regression for {domain!r} must be non-negative")
        delta = cand_v - base_v
        ok = (delta >= -(max_reg + _EPS)) if higher_is_better else (delta <= (max_reg + _EPS))
        if not ok:
            regressed.append(domain)
        checks.append(
            DomainRegressionResult(
                domain=domain,
                baseline_score=base_v,
                candidate_score=cand_v,
                delta=round(delta, 6),
                max_allowed_regression=max_reg,
                passed=ok,
            )
        )

    return CapabilityRegressionReport(
        passed=(len(regressed) == 0),
        checks=checks,
        regressed_domains=regressed,
    )
