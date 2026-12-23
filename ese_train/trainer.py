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

from .layer_major import LayerMajorEngine, StepMetrics
from .loss import (
    chunked_reinforce_k_loss,
    chunked_sequence_logprob,
    chunked_sft_cross_entropy,
    compute_rpo_dpo_pair_weights,
)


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
    use_8bit_adam: bool = True
    kl_beta: float = 0.02
    dpo_beta: float = 0.10
    clip_eps: float = 0.20
    sft_anchor_weight: float = 0.10
    log_every: int = 1
    save_every: int = 50


def build_optimizer(
    params: Sequence[nn.Parameter],
    lr: float,
    weight_decay: float = 0.01,
    use_8bit: bool = True,
) -> torch.optim.Optimizer:
    plist = [p for p in params if p.requires_grad]
    if use_8bit:
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(plist, lr=lr, weight_decay=weight_decay)
        except Exception:
            pass
    return torch.optim.AdamW(plist, lr=lr, weight_decay=weight_decay)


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
        self.engine = engine
        self.cfg = cfg
        self.out_dir = Path(cfg.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.optimizer = build_optimizer(
            engine.trainable_parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            use_8bit=cfg.use_8bit_adam,
        )
        self.history: list[dict[str, Any]] = []

    def _set_lr(self, lr: float) -> None:
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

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
        return ckpt_dir

    def train_sft(self, samples: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run Layer-Major SFT over pre-tokenized samples (`input_ids`, `labels`)."""
        M = self.cfg.grad_accum_steps
        batches = [samples[i : i + M] for i in range(0, len(samples), M) if len(samples[i : i + M]) > 0]
        total_steps = len(batches) * self.cfg.epochs
        if self.cfg.max_steps > 0:
            total_steps = min(total_steps, self.cfg.max_steps)
        warmup_steps = max(1, int(total_steps * self.cfg.warmup_ratio))

        def _sft_loss(h: torch.Tensor, head: nn.Module, mb: dict[str, Any]):
            loss, ntok = chunked_sft_cross_entropy(
                h, head, mb["labels"], chunk_size=self.cfg.chunk_size
            )
            return loss, ntok, {}

        step = 0
        for epoch in range(self.cfg.epochs):
            for mb_group in batches:
                if self.cfg.max_steps > 0 and step >= self.cfg.max_steps:
                    break
                lr = _cosine_lr(step, total_steps, warmup_steps, self.cfg.learning_rate)
                self._set_lr(lr)

                m: StepMetrics = self.engine.forward_backward_step(
                    mb_group,
                    _sft_loss,
                    optimizer=self.optimizer,
                    max_grad_norm=self.cfg.max_grad_norm,
                )
                step += 1
                rec = {"step": step, "epoch": epoch, "lr": lr, **asdict(m)}
                self.history.append(rec)
                if step % self.cfg.log_every == 0 or step == total_steps:
                    vram_str = " ".join(f"g{k}:{v:.2f}G" for k, v in sorted(m.peak_vram_gib_by_gpu.items()))
                    print(
                        f"[ESE-Train SFT] step {step}/{total_steps} | loss={m.loss:.4f} | "
                        f"gnorm={m.grad_norm:.3f} | {m.tokens_per_sec:.1f} tok/s ({m.step_time_s:.2f}s) | "
                        f"H2D={m.h2d_gib:.2f}GiB ({m.h2d_fetches}f) | {vram_str}",
                        flush=True,
                    )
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
                self.history.append(rec)
                if step % self.cfg.log_every == 0 or step == total_steps:
                    vram_str = " ".join(f"g{k}:{v:.2f}G" for k, v in sorted(m.peak_vram_gib_by_gpu.items()))
                    print(
                        f"[ESE-Train RK] step {step}/{total_steps} | loss={m.loss:.4f} | "
                        f"kl={m.extra.get('kl_loss', 0):.4f} ratio={m.extra.get('mean_ratio', 1):.3f} "
                        f"clip={m.extra.get('clip_frac', 0)*100:.1f}% | "
                        f"{m.tokens_per_sec:.1f} tok/s ({m.step_time_s:.2f}s) | {vram_str}",
                        flush=True,
                    )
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
                        ref_mbs[i : i + ref_batch_size], chunk_size=self.cfg.chunk_size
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

            for k in range(n_pairs):
                hw_src, hl_src = h_list[2 * k], h_list[2 * k + 1]
                mb_w, mb_l = mbs[2 * k], mbs[2 * k + 1]

                # Pass A (no_grad): compute exact scalar policy logprobs for chosen & rejected
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=head_dt):
                    nw0 = apply_final_norm(hw_src.to(device=head_dev, dtype=head_dt))
                    pol_w_val, n_w = chunked_sequence_logprob(
                        nw0, lm_head, mb_w["labels"], chunk_size=self.cfg.chunk_size
                    )
                    del nw0
                    nl0 = apply_final_norm(hl_src.to(device=head_dev, dtype=head_dt))
                    pol_l_val, n_l = chunked_sequence_logprob(
                        nl0, lm_head, mb_l["labels"], chunk_size=self.cfg.chunk_size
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
                            normed, lm_head, mb_cur["labels"], chunk_size=self.cfg.chunk_size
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
                self.history.append(rec)
                if step % self.cfg.log_every == 0 or step == total_steps:
                    vram_str = " ".join(f"g{k}:{v:.2f}G" for k, v in sorted(m.peak_vram_gib_by_gpu.items()))
                    print(
                        f"[ESE-Train RPO-DPO] step {step}/{total_steps} | loss={m.loss:.4f} "
                        f"(dpo={m.extra.get('dpo_loss', 0):.4f} sft={m.extra.get('sft_loss', 0):.4f} "
                        f"margin={m.extra.get('margin', 0):+.2f} acc={m.extra.get('reward_acc', 0)*100:.0f}%) | "
                        f"gnorm={m.grad_norm:.3f} | {m.tokens_per_sec:.1f} tok/s ({m.step_time_s:.2f}s) | {vram_str}",
                        flush=True,
                    )
                if self.cfg.save_every > 0 and step % self.cfg.save_every == 0:
                    self._save_adapter(f"checkpoint-{step}")

        self._save_adapter("final")
        (self.out_dir / "train_history.json").write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        return self.history
