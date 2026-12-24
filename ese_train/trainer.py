"""High-level SFT & Async REINFORCE-K training loops built on LayerMajorEngine."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from .fast_kernels import ensure_gguf_triton_kernels
from .layer_major import LayerMajorEngine, StepMetrics
from .loss import (
    _can_vocab_tile,
    batched_wave_sequence_logprobs,
    batched_wave_sft_head,
    chunked_reinforce_k_loss,
    chunked_sequence_logprob,
    chunked_sft_cross_entropy,
    compute_rpo_dpo_pair_weights,
)
from .packing import bucket_and_trim_microbatches, bucket_and_trim_rpo_pairs
from .telemetry import TrainingTelemetry


@dataclass
class TrainConfig:
    output_dir: str
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    grad_accum_steps: int = 8
    max_grad_norm: float = 1.0
    max_steps: int = -1
    epochs: int = 1
    chunk_size: int = 512
    vocab_chunk_size: int = 16384
    use_8bit_adam: bool = True
    kl_beta: float = 0.02
    dpo_beta: float = 0.10
    clip_eps: float = 0.20
    sft_anchor_weight: float = 0.10
    trim_padding: bool = True
    trim_align_to: int = 64
    log_every: int = 1
    save_every: int = 50
    enable_telemetry: bool = True
    telemetry_probe_every: int = 10
    telemetry_spike_z: float = 3.5
    ple_cartridge_lr_mult: float = 8.0
    ple_cartridge_weight_decay: float = 0.01


class FP32StateAdamW(torch.optim.Optimizer):
    """Decoupled AdamW maintaining FP32 master weights and FP32 moments for BF16/FP16 LoRA params.

    Keeps forward/backward parameters in native compute dtype (`bf16`/`fp16` Tensor Cores, zero
    FP32 activation cast storms) while guaranteeing FP32 optimizer precision and preventing FP16
    second-moment underflow or small-LR rounding stalls.
    """

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.detach().float()
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(grad, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(grad, dtype=torch.float32)
                    if p.dtype != torch.float32:
                        state["master_param"] = p.detach().float().clone()

                state["step"] += 1
                step = state["step"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                master = state.get("master_param", p.data)

                if wd != 0.0:
                    master.mul_(1.0 - lr * wd)

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bias_correction1 = 1.0 - beta1 ** step
                bias_correction2 = 1.0 - beta2 ** step
                step_size = lr / bias_correction1
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                master.addcdiv_(exp_avg, denom, value=-step_size)

                if p.dtype != torch.float32:
                    p.data.copy_(master.to(p.dtype))
        return loss


def build_optimizer(
    params: Sequence[nn.Parameter] | Sequence[dict[str, Any]],
    lr: float,
    weight_decay: float = 0.01,
    use_8bit: bool = True,
) -> torch.optim.Optimizer:
    if params and isinstance(params[0], dict):
        groups: list[dict[str, Any]] = []
        flat_params: list[nn.Parameter] = []
        for g in params:  # type: ignore[union-attr]
            gp = [p for p in g["params"] if p.requires_grad]
            if not gp:
                continue
            gd = dict(g)
            gd["params"] = gp
            groups.append(gd)
            flat_params.extend(gp)
        opt_arg: Any = groups
    else:
        flat_params = [p for p in params if p.requires_grad]  # type: ignore[arg-type]
        opt_arg = flat_params

    if use_8bit and flat_params and all(p.is_cuda for p in flat_params):
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(opt_arg, lr=lr, weight_decay=weight_decay)
        except Exception:
            pass
    if any(p.dtype in (torch.float16, torch.bfloat16) for p in flat_params):
        return FP32StateAdamW(opt_arg, lr=lr, weight_decay=weight_decay)
    return torch.optim.AdamW(opt_arg, lr=lr, weight_decay=weight_decay)


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr_ratio: float = 0.1) -> float:
    if total_steps <= 1:
        return base_lr
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


class ESETrainer:
    """Unified SFT and Async REINFORCE-K trainer over `LayerMajorEngine`."""

    def __init__(self, engine: LayerMajorEngine, cfg: TrainConfig) -> None:
        ensure_gguf_triton_kernels()
        self.engine = engine
        self.cfg = cfg
        self.out_dir = Path(cfg.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        trainable = engine.trainable_parameters()
        cart_ids: set[int] = set()
        for _m_name, mod in engine.adapter.model.named_modules():
            if type(mod).__name__ == "SparsePLECartridgeEmbedding" and hasattr(mod, "delta_weight"):
                cart_ids.add(id(mod.delta_weight))
        cart_params = [p for p in trainable if id(p) in cart_ids]
        base_params = [p for p in trainable if id(p) not in cart_ids]
        if cart_params and cfg.ple_cartridge_lr_mult != 1.0:
            opt_groups: Any = []
            if base_params:
                opt_groups.append(
                    {"params": base_params, "lr": cfg.learning_rate, "weight_decay": cfg.weight_decay, "lr_mult": 1.0}
                )
            opt_groups.append(
                {
                    "params": cart_params,
                    "lr": cfg.learning_rate * cfg.ple_cartridge_lr_mult,
                    "weight_decay": cfg.ple_cartridge_weight_decay,
                    "lr_mult": cfg.ple_cartridge_lr_mult,
                }
            )
            self.optimizer = build_optimizer(
                opt_groups,
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay,
                use_8bit=cfg.use_8bit_adam,
            )
        else:
            self.optimizer = build_optimizer(
                trainable,
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay,
                use_8bit=cfg.use_8bit_adam,
            )
        self.history: list[dict[str, Any]] = []
        self.telemetry: TrainingTelemetry | None = (
            TrainingTelemetry(
                self.out_dir,
                probe_every=cfg.telemetry_probe_every,
                spike_z=cfg.telemetry_spike_z,
            )
            if cfg.enable_telemetry
            else None
        )

    def _observe_telemetry(self, step: int, total_steps: int, loss: float, rec: dict[str, Any]) -> str:
        if self.telemetry is None:
            return ""
        probe_rec = self.telemetry.on_step(
            step,
            loss,
            self.engine.adapter.model,
            self.optimizer,
            force_probe=(step == total_steps),
        )
        if len(probe_rec) > 1:
            rec["telemetry"] = {k: v for k, v in probe_rec.items() if k != "step"}
        return TrainingTelemetry.format_brief(probe_rec)

    def _set_lr(self, lr: float) -> None:
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

    def _save_adapter(self, tag: str) -> Path:
        ckpt_dir = self.out_dir / tag
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model = self.engine.adapter.model
        if hasattr(model, "save_pretrained"):
            model.save_pretrained(str(ckpt_dir))
            # Sanitize local filesystem paths in adapter_config.json so checkpoints are portable
            cfg_p = ckpt_dir / "adapter_config.json"
            if cfg_p.is_file():
                try:
                    ac = json.loads(cfg_p.read_text(encoding="utf-8"))
                    bm = str(ac.get("base_model_name_or_path") or "")
                    if bm.startswith("/") and "qwen4" in bm.lower():
                        ac["base_model_name_or_path"] = "Qwen/Qwen4-35B-A3B"
                        cfg_p.write_text(json.dumps(ac, indent=2), encoding="utf-8")
                except Exception:
                    pass
        else:
            sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if v.requires_grad}
            torch.save(sd, ckpt_dir / "trainable_weights.pt")
        # Also checkpoint any attached SparsePLECartridgeEmbedding wrappers cleanly as GGUF v3
        try:
            from .ple_cartridge import SparsePLECartridgeEmbedding, export_ple_cartridge_gguf

            c_idx = 0
            for _m_name, mod in model.named_modules():
                if isinstance(mod, SparsePLECartridgeEmbedding):
                    suf = "" if c_idx == 0 else f"_L{c_idx}"
                    export_ple_cartridge_gguf(
                        mod,
                        ckpt_dir / f"ple_cartridge_{mod.cartridge_domain}{suf}.gguf",
                        export_dtype="f16",
                    )
                    c_idx += 1
        except Exception:
            pass
        return ckpt_dir

    def train_sft(self, samples: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run Layer-Major SFT over pre-tokenized samples (`input_ids`, `labels`)."""
        M = self.cfg.grad_accum_steps
        if self.cfg.trim_padding:
            batches = bucket_and_trim_microbatches(
                samples, M, align_to=self.cfg.trim_align_to, sort_by_length=True
            )
        else:
            batches = [samples[i : i + M] for i in range(0, len(samples), M) if len(samples[i : i + M]) > 0]
        total_steps = len(batches) * self.cfg.epochs
        if self.cfg.max_steps > 0:
            total_steps = min(total_steps, self.cfg.max_steps)
        warmup_steps = max(1, int(total_steps * self.cfg.warmup_ratio))

        def _sft_wave_head(h_wave, head, mb_wave, apply_final_norm, head_dev, head_dt):
            return batched_wave_sft_head(
                h_wave,
                head,
                mb_wave,
                apply_final_norm,
                head_dev,
                head_dt,
                chunk_size=self.cfg.chunk_size,
                vocab_chunk_size=self.cfg.vocab_chunk_size,
            )

        step = 0
        for epoch in range(self.cfg.epochs):
            for mb_group in batches:
                if self.cfg.max_steps > 0 and step >= self.cfg.max_steps:
                    break
                lr = _cosine_lr(step, total_steps, warmup_steps, self.cfg.learning_rate)
                self._set_lr(lr)

                m: StepMetrics = self.engine.forward_backward_step(
                    mb_group,
                    wave_head_fn=_sft_wave_head,
                    optimizer=self.optimizer,
                    max_grad_norm=self.cfg.max_grad_norm,
                )
                step += 1
                rec = {"step": step, "epoch": epoch, "lr": lr, **asdict(m)}
                telem_brief = self._observe_telemetry(step, total_steps, m.loss, rec)
                self.history.append(rec)
                if step % self.cfg.log_every == 0 or step == total_steps:
                    vram_str = " ".join(f"g{k}:{v:.2f}G" for k, v in sorted(m.peak_vram_gib_by_gpu.items()))
                    telem_suffix = f" | {telem_brief}" if telem_brief else ""
                    print(
                        f"[ESE-Train SFT] step {step}/{total_steps} | loss={m.loss:.4f} | "
                        f"gnorm={m.grad_norm:.3f} | {m.tokens_per_sec:.1f} tok/s ({m.step_time_s:.2f}s) | "
                        f"H2D={m.h2d_gib:.2f}GiB ({m.h2d_fetches}f) | {vram_str}{telem_suffix}",
                        flush=True,
                    )
                elif "telemetry" in rec and "anomaly" in rec["telemetry"]:
                    print(f"[ESE-Train TELEMETRY] step {step}/{total_steps} | {telem_brief}", flush=True)
                if self.cfg.save_every > 0 and step % self.cfg.save_every == 0:
                    self._save_adapter(f"checkpoint-{step}")

        self._save_adapter("final")
        (self.out_dir / "train_history.json").write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        return self.history
    def train_reinforce_k(self, trajectories: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run Layer-Major Async REINFORCE-K over trajectories (`input_ids`, `loss_mask`, `old_logprobs`, `advantage`)."""
        M = self.cfg.grad_accum_steps
        batches = [trajectories[i : i + M] for i in range(0, len(trajectories), M) if len(trajectories[i : i + M]) > 0]
        total_steps = len(batches) * self.cfg.epochs
        if self.cfg.max_steps > 0:
            total_steps = min(total_steps, self.cfg.max_steps)
        warmup_steps = max(1, int(total_steps * self.cfg.warmup_ratio))

        def _rk_loss(h: torch.Tensor, head: nn.Module, mb: dict[str, Any]):
            loss, st = chunked_reinforce_k_loss(
                h,
                head,
                input_ids=mb["input_ids"],
                loss_mask=mb["loss_mask"],
                old_logprobs=mb["old_logprobs"],
                advantage=mb["advantage"],
                ref_logprobs=mb.get("ref_logprobs"),
                kl_beta=self.cfg.kl_beta,
                clip_eps=self.cfg.clip_eps,
                sft_anchor_weight=self.cfg.sft_anchor_weight,
                chunk_size=self.cfg.chunk_size,
                vocab_chunk_size=self.cfg.vocab_chunk_size,
            )
            return loss, st.n_tokens, {
                "pg_loss": st.pg_loss,
                "kl_loss": st.kl_loss,
                "mean_ratio": st.mean_ratio,
                "clip_frac": st.clip_frac,
            }

        step = 0
        for epoch in range(self.cfg.epochs):
            for mb_group in batches:
                if self.cfg.max_steps > 0 and step >= self.cfg.max_steps:
                    break
                lr = _cosine_lr(step, total_steps, warmup_steps, self.cfg.learning_rate)
                self._set_lr(lr)

                m: StepMetrics = self.engine.forward_backward_step(
                    mb_group,
                    _rk_loss,
                    optimizer=self.optimizer,
                    max_grad_norm=self.cfg.max_grad_norm,
                )
                step += 1
                rec = {"step": step, "epoch": epoch, "lr": lr, **asdict(m)}
                telem_brief = self._observe_telemetry(step, total_steps, m.loss, rec)
                self.history.append(rec)
                if step % self.cfg.log_every == 0 or step == total_steps:
                    vram_str = " ".join(f"g{k}:{v:.2f}G" for k, v in sorted(m.peak_vram_gib_by_gpu.items()))
                    telem_suffix = f" | {telem_brief}" if telem_brief else ""
                    print(
                        f"[ESE-Train RK] step {step}/{total_steps} | loss={m.loss:.4f} | "
                        f"kl={m.extra.get('kl_loss', 0):.4f} ratio={m.extra.get('mean_ratio', 1):.3f} "
                        f"clip={m.extra.get('clip_frac', 0)*100:.1f}% | "
                        f"{m.tokens_per_sec:.1f} tok/s ({m.step_time_s:.2f}s) | {vram_str}{telem_suffix}",
                        flush=True,
                    )
                elif "telemetry" in rec and "anomaly" in rec["telemetry"]:
                    print(f"[ESE-Train TELEMETRY] step {step}/{total_steps} | {telem_brief}", flush=True)
                if self.cfg.save_every > 0 and step % self.cfg.save_every == 0:
                    self._save_adapter(f"checkpoint-{step}")

        self._save_adapter("final")
        (self.out_dir / "train_history.json").write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        return self.history

    def train_rpo_dpo(self, pairs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run exact Memory-Constant Layer-Major Chunked RPO-DPO (`sigmoid + sft_anchor`).

        Each pair in `pairs` must have:
          - `chosen_input_ids`: `[1, T]`
          - `chosen_labels`:    `[1, T]` (`-100` on prompt/pad tokens)
          - `rejected_input_ids`: `[1, T]`
          - `rejected_labels`:    `[1, T]` (`-100` on prompt/pad tokens)
          - optional `ref_chosen_logp`, `ref_rejected_logp` (auto-precomputed on this exact
            3-GPU engine in one fast no-grad Layer-Major pass if absent!).
        """
        # 1. Precompute exact reference log-probabilities if not supplied (zero quant drift!)
        need_ref = any("ref_chosen_logp" not in p or "ref_rejected_logp" not in p for p in pairs)
        pair_list = [dict(p) for p in pairs]
        if need_ref:
            t_ref0 = time.perf_counter()
            ref_mbs: list[dict[str, Any]] = []
            for p in pair_list:
                ref_mbs.append({"input_ids": p["chosen_input_ids"], "labels": p["chosen_labels"]})
                ref_mbs.append({"input_ids": p["rejected_input_ids"], "labels": p["rejected_labels"]})
            ref_batch_size = max(2, self.cfg.grad_accum_steps)
            ref_vals: list[tuple[float, int]] = []
            for i in range(0, len(ref_mbs), ref_batch_size):
                ref_vals.extend(
                    self.engine.compute_sequence_logprobs(
                        ref_mbs[i : i + ref_batch_size],
                        chunk_size=self.cfg.chunk_size,
                        vocab_chunk_size=self.cfg.vocab_chunk_size,
                    )
                )
            for idx, p in enumerate(pair_list):
                p["ref_chosen_logp"] = ref_vals[2 * idx][0]
                p["ref_rejected_logp"] = ref_vals[2 * idx + 1][0]
            print(
                f"[ESE-Train RPO-DPO] Precomputed exact reference logprobs for {len(pair_list)} pairs "
                f"in {time.perf_counter()-t_ref0:.1f}s",
                flush=True,
            )

        # 2. Group pairs into Layer-Major steps (P pairs = 2*P microbatches per H2D weight sweep!)
        pairs_per_step = max(1, self.cfg.grad_accum_steps // 2)
        if self.cfg.trim_padding:
            batches = bucket_and_trim_rpo_pairs(
                pair_list, pairs_per_step, align_to=self.cfg.trim_align_to, sort_by_length=True
            )
        else:
            batches = [
                pair_list[i : i + pairs_per_step]
                for i in range(0, len(pair_list), pairs_per_step)
                if len(pair_list[i : i + pairs_per_step]) > 0
            ]
        total_steps = len(batches) * self.cfg.epochs
        if self.cfg.max_steps > 0:
            total_steps = min(total_steps, self.cfg.max_steps)
        warmup_steps = max(1, int(total_steps * self.cfg.warmup_ratio))

        def _pairwise_rpo_dpo_head(
            h_list: list[torch.Tensor],
            lm_head: nn.Module,
            mbs: Sequence[dict[str, Any]],
            apply_final_norm,
            head_dev: torch.device,
            head_dt: torch.dtype,
        ) -> tuple[list[torch.Tensor], float, int, dict[str, Any]]:
            assert len(h_list) % 2 == 0
            n_pairs = len(h_list) // 2
            grad_h: list[torch.Tensor] = []
            loss_tot = dpo_tot = sft_tot = margin_tot = acc_tot = 0.0
            tok_tot = 0

            can_single_pass = _can_vocab_tile(lm_head)[0]
            if can_single_pass:
                # Wave-batched single-decode RPO-DPO head: decodes the 248K lm_head ONCE across ALL
                # chosen + rejected sequences in the wave instead of 2*n_pairs times!
                hms, logps, n_toks = batched_wave_sequence_logprobs(
                    h_list,
                    lm_head,
                    [mb["labels"] for mb in mbs],
                    apply_final_norm,
                    head_dev,
                    head_dt,
                    vocab_chunk_size=self.cfg.vocab_chunk_size,
                    requires_grad=True,
                )
                total_obj = logps[0].new_zeros((), dtype=torch.float32)
                for k in range(n_pairs):
                    logp_w, logp_l = logps[2 * k], logps[2 * k + 1]
                    n_w, n_l = n_toks[2 * k], n_toks[2 * k + 1]
                    mb_w, mb_l = mbs[2 * k], mbs[2 * k + 1]
                    w_chosen, w_rejected, st = compute_rpo_dpo_pair_weights(
                        float(logp_w.detach().item()),
                        float(logp_l.detach().item()),
                        float(mb_w["ref_logp"]),
                        float(mb_l["ref_logp"]),
                        n_w,
                        n_l,
                        beta=self.cfg.dpo_beta,
                        sft_anchor_weight=self.cfg.sft_anchor_weight,
                    )
                    total_obj = total_obj + logp_w * (w_chosen / float(n_pairs)) + logp_l * (w_rejected / float(n_pairs))
                    loss_tot += st.loss
                    dpo_tot += st.dpo_loss
                    sft_tot += st.sft_loss
                    margin_tot += st.margin
                    acc_tot += st.reward_acc
                    tok_tot += st.n_tokens_chosen + st.n_tokens_rejected

                total_obj.backward()
                grad_h = [
                    hm.grad.detach() if hm.grad is not None else torch.zeros_like(hm)
                    for hm in hms
                ]
                inv_p = 1.0 / float(max(1, n_pairs))
                return (
                    grad_h,
                    loss_tot * inv_p,
                    tok_tot,
                    {
                        "dpo_loss": dpo_tot * inv_p,
                        "sft_loss": sft_tot * inv_p,
                        "margin": margin_tot * inv_p,
                        "reward_acc": acc_tot * inv_p,
                    },
                )

            for k in range(n_pairs):
                hw_src, hl_src = h_list[2 * k], h_list[2 * k + 1]
                mb_w, mb_l = mbs[2 * k], mbs[2 * k + 1]
                # Pass A (no_grad): compute exact scalar policy logprobs for chosen & rejected
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=head_dt):
                    nw0 = apply_final_norm(hw_src.to(device=head_dev, dtype=head_dt))
                    pol_w_val, n_w = chunked_sequence_logprob(
                        nw0,
                        lm_head,
                        mb_w["labels"],
                        chunk_size=self.cfg.chunk_size,
                        vocab_chunk_size=self.cfg.vocab_chunk_size,
                    )
                    del nw0
                    nl0 = apply_final_norm(hl_src.to(device=head_dev, dtype=head_dt))
                    pol_l_val, n_l = chunked_sequence_logprob(
                        nl0,
                        lm_head,
                        mb_l["labels"],
                        chunk_size=self.cfg.chunk_size,
                        vocab_chunk_size=self.cfg.vocab_chunk_size,
                    )
                    del nl0

                w_chosen, w_rejected, st = compute_rpo_dpo_pair_weights(
                    float(pol_w_val.item()),
                    float(pol_l_val.item()),
                    float(mb_w["ref_logp"]),
                    float(mb_l["ref_logp"]),
                    n_w,
                    n_l,
                    beta=self.cfg.dpo_beta,
                    sft_anchor_weight=self.cfg.sft_anchor_weight,
                )

                # Pass B: exact chain-rule chunked backward one microbatch at a time (O(1) VRAM!)
                for h_src, mb_cur, scalar_w in ((hw_src, mb_w, w_chosen), (hl_src, mb_l, w_rejected)):
                    hm = h_src.to(device=head_dev, dtype=head_dt).detach().requires_grad_(True)
                    with torch.amp.autocast("cuda", dtype=head_dt):
                        normed = apply_final_norm(hm)
                        logp_cur, _ = chunked_sequence_logprob(
                            normed,
                            lm_head,
                            mb_cur["labels"],
                            chunk_size=self.cfg.chunk_size,
                            vocab_chunk_size=self.cfg.vocab_chunk_size,
                        )
                    obj = logp_cur * (scalar_w / float(n_pairs))
                    obj.backward()
                    assert hm.grad is not None, "RPO-DPO head backward produced None gradient."
                    grad_h.append(hm.grad.detach())
                    del hm, normed, logp_cur, obj

                loss_tot += st.loss
                dpo_tot += st.dpo_loss
                sft_tot += st.sft_loss
                margin_tot += st.margin
                acc_tot += st.reward_acc
                tok_tot += st.n_tokens_chosen + st.n_tokens_rejected

            inv_p = 1.0 / float(max(1, n_pairs))
            return (
                grad_h,
                loss_tot * inv_p,
                tok_tot,
                {
                    "dpo_loss": dpo_tot * inv_p,
                    "sft_loss": sft_tot * inv_p,
                    "margin": margin_tot * inv_p,
                    "reward_acc": acc_tot * inv_p,
                },
            )

        step = 0
        for epoch in range(self.cfg.epochs):
            for pair_batch in batches:
                if self.cfg.max_steps > 0 and step >= self.cfg.max_steps:
                    break
                lr = _cosine_lr(step, total_steps, warmup_steps, self.cfg.learning_rate)
                self._set_lr(lr)

                mbs: list[dict[str, Any]] = []
                for p in pair_batch:
                    mbs.append({
                        "input_ids": p["chosen_input_ids"],
                        "labels": p["chosen_labels"],
                        "ref_logp": p["ref_chosen_logp"],
                    })
                    mbs.append({
                        "input_ids": p["rejected_input_ids"],
                        "labels": p["rejected_labels"],
                        "ref_logp": p["ref_rejected_logp"],
                    })

                m: StepMetrics = self.engine.forward_backward_step(
                    mbs,
                    pairwise_head_fn=_pairwise_rpo_dpo_head,
                    optimizer=self.optimizer,
                    max_grad_norm=self.cfg.max_grad_norm,
                )
                step += 1
                rec = {"step": step, "epoch": epoch, "lr": lr, **asdict(m)}
                telem_brief = self._observe_telemetry(step, total_steps, m.loss, rec)
                self.history.append(rec)
                if step % self.cfg.log_every == 0 or step == total_steps:
                    vram_str = " ".join(f"g{k}:{v:.2f}G" for k, v in sorted(m.peak_vram_gib_by_gpu.items()))
                    telem_suffix = f" | {telem_brief}" if telem_brief else ""
                    print(
                        f"[ESE-Train RPO-DPO] step {step}/{total_steps} | loss={m.loss:.4f} "
                        f"(dpo={m.extra.get('dpo_loss', 0):.4f} sft={m.extra.get('sft_loss', 0):.4f} "
                        f"margin={m.extra.get('margin', 0):+.2f} acc={m.extra.get('reward_acc', 0)*100:.0f}%) | "
                        f"gnorm={m.grad_norm:.3f} | {m.tokens_per_sec:.1f} tok/s ({m.step_time_s:.2f}s) | {vram_str}{telem_suffix}",
                        flush=True,
                    )
                elif "telemetry" in rec and "anomaly" in rec["telemetry"]:
                    print(f"[ESE-Train TELEMETRY] step {step}/{total_steps} | {telem_brief}", flush=True)
                if self.cfg.save_every > 0 and step % self.cfg.save_every == 0:
                    self._save_adapter(f"checkpoint-{step}")

        self._save_adapter("final")
        (self.out_dir / "train_history.json").write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        return self.history
