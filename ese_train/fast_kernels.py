"""Zero-build Triton fast-kernel patches and GGUF backend activation for hybrid MoE models.

Provides:
  1. `ensure_gguf_triton_kernels` & `get_gguf_kernel_backend_status`: activates real Triton
     GGUF kernels (`UNSLOTH_GGUF_KERNELS=zoo`) and verifies no silent fallback to pure-PyTorch
     reference dequantization occurs on PyTorch < 2.14.
  2. Zero-copy channel-first `causal_conv1d_fn` patch (prefers Unsloth's zero-copy Triton
     `triton_causal_conv1d`, falling back to FLA's stride-aware `causal_conv1d` without
     redundant `.transpose(1, 2).contiguous()` copies).
  3. `install_causal_sdpa_fast_path`: enables `is_causal=True` GQA SDPA (`attention_mask=None`)
     on Qwen4Exp attention layers whenever sequences fit within the QSA indexer budget.
  4. Optional `chunk_gated_delta_rule` -> FLA Triton kernel on Ampere+ (cc >= 8.0).
"""

from __future__ import annotations

import os
import sys
import threading
import warnings
from typing import Any

import torch
import torch.nn as nn


def ensure_gguf_triton_kernels(*, force_zoo: bool = False) -> str:
    """Ensure `UNSLOTH_GGUF_KERNELS=zoo` is set so Unsloth uses real Triton GGUF kernels.

    On PyTorch < 2.14, `unsloth_zoo.gguf_kernels.COMPILE_TRACED_DEQUANTIZE` defaults to
    `False`, causing Unsloth's `"auto"` mode to silently fall back to pure-PyTorch reference
    dequantization (and disable fused Triton `grouped_mm` for MoE experts).

    If `unsloth.models.gguf_packed` was already imported and cached `"reference"`, setting
    `force_zoo=True` clears its resolved-ops cache so the next call resolves `"zoo"`.
    """
    if force_zoo:
        os.environ["UNSLOTH_GGUF_KERNELS"] = "zoo"
    else:
        os.environ.setdefault("UNSLOTH_GGUF_KERNELS", "zoo")

    choice = os.environ.get("UNSLOTH_GGUF_KERNELS", "auto").strip().lower()
    gp = sys.modules.get("unsloth.models.gguf_packed")
    if gp is not None:
        cached = getattr(gp, "_OPS", None)
        if isinstance(cached, list) and cached:
            active_name = getattr(cached[0], "name", "unknown")
            if choice == "zoo" and active_name == "reference":
                if force_zoo:
                    cached.clear()
                    eager = getattr(gp, "_EAGER_OPS", None)
                    if isinstance(eager, list):
                        eager.clear()
                    gp.gguf_ops()
                else:
                    warnings.warn(
                        "ESE-Train: unsloth.models.gguf_packed resolved 'reference' GGUF backend "
                        "before UNSLOTH_GGUF_KERNELS=zoo took effect. Call "
                        "ensure_gguf_triton_kernels(force_zoo=True) or import ese_train before unsloth.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
    return choice


def get_gguf_kernel_backend_status(*, log: bool = False, warn_on_reference: bool = True) -> dict[str, Any]:
    """Inspect active Unsloth GGUF kernel backend (`unsloth_zoo.gguf_kernels` Triton vs `reference`)."""
    env_choice = os.environ.get("UNSLOTH_GGUF_KERNELS", "auto").strip().lower()
    status: dict[str, Any] = {
        "env_UNSLOTH_GGUF_KERNELS": env_choice,
        "torch_version": torch.__version__,
        "gguf_packed_loaded": False,
        "backend": "unloaded",
        "is_triton_zoo": False,
        "has_grouped_mm": False,
        "compile_traced_dequantize": None,
        "triton_gguf_available": None,
    }

    zk = sys.modules.get("unsloth_zoo.gguf_kernels")
    if zk is not None:
        status["compile_traced_dequantize"] = bool(getattr(zk, "COMPILE_TRACED_DEQUANTIZE", False))
        avail_fn = getattr(zk, "gguf_kernels_available", None)
        if callable(avail_fn):
            try:
                status["triton_gguf_available"] = bool(avail_fn())
            except Exception:
                status["triton_gguf_available"] = False

    gp = sys.modules.get("unsloth.models.gguf_packed")
    if gp is not None:
        status["gguf_packed_loaded"] = True
        try:
            ops = gp.gguf_ops()
            name = str(getattr(ops, "name", "unknown"))
            status["backend"] = name
            status["is_triton_zoo"] = name != "reference"
            status["has_grouped_mm"] = getattr(ops, "grouped_mm", None) is not None
        except Exception as exc:
            status["backend"] = f"error:{type(exc).__name__}"

    if log:
        if status["gguf_packed_loaded"]:
            if status["is_triton_zoo"]:
                print(
                    f"[ESE-Train] GGUF backend: {status['backend']} "
                    f"(Triton fused/dequant active, grouped_mm={status['has_grouped_mm']}, "
                    f"UNSLOTH_GGUF_KERNELS={env_choice}, torch={status['torch_version']})",
                    flush=True,
                )
            else:
                msg = (
                    f"[ESE-Train] WARNING: GGUF backend fell back to '{status['backend']}' "
                    f"(pure-PyTorch reference dequant, grouped_mm={status['has_grouped_mm']}, "
                    f"UNSLOTH_GGUF_KERNELS={env_choice}, torch={status['torch_version']})!"
                )
                print(msg, flush=True)
                if warn_on_reference:
                    warnings.warn(msg, RuntimeWarning, stacklevel=2)
        else:
            print(
                f"[ESE-Train] GGUF backend pre-configured: UNSLOTH_GGUF_KERNELS={env_choice} "
                f"(unsloth.models.gguf_packed not yet imported, torch={status['torch_version']})",
                flush=True,
            )
    elif warn_on_reference and status["gguf_packed_loaded"] and not status["is_triton_zoo"]:
        warnings.warn(
            f"ESE-Train: Unsloth GGUF backend is '{status['backend']}' instead of Triton zoo "
            f"(UNSLOTH_GGUF_KERNELS={env_choice}).",
            RuntimeWarning,
            stacklevel=2,
        )
    return status


def install_causal_sdpa_fast_path() -> bool:
    """Enable standard `is_causal=True` GQA SDPA (`attention_mask=None`) on Qwen4Exp attention layers.

    When `attention_mask is None`, `past_key_values is None`, `_attn_implementation != "eager"`,
    and `seq_len < indexer.token_budget + indexer.compress_ratio`, QSA selects 100% of causal
    tokens. Skipping the 4D mask & indexer allows PyTorch SDPA to dispatch directly to
    FlashAttention / cuDNN causal GQA without allocating `[B, 1, T, T]` masks or repeating KV heads.
    """
    try:
        import transformers.models.qwen4_exp.modeling_qwen4_exp as q4m
    except Exception:
        return False

    attn_cls = getattr(q4m, "Qwen4ExpTextAttention", None)
    if attn_cls is None:
        return False
    if getattr(attn_cls.forward, "_ese_causal_sdpa_patched", False):
        return True

    orig_forward = attn_cls.forward

    def _causal_sdpa_attention_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        **kwargs,
    ):
        output_attentions = kwargs.get("output_attentions")
        if output_attentions is None:
            output_attentions = getattr(self.config, "output_attentions", False)
        attn_impl = getattr(self.config, "_attn_implementation", "sdpa") or "sdpa"
        indexer = getattr(self, "indexer", None)
        seq_len = hidden_states.shape[1]
        within_budget = (
            indexer is None
            or seq_len < int(indexer.token_budget) + int(indexer.compress_ratio)
        )

        if (
            attention_mask is None
            and past_key_values is None
            and not output_attentions
            and attn_impl != "eager"
            and within_budget
        ):
            cos, sin = (x[:, -seq_len:, :] for x in position_embeddings)
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)

            query_states, gate = torch.chunk(
                self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
            )
            gate = gate.reshape(*input_shape, -1)

            query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
            key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            if query_states.dtype in (torch.float16, torch.bfloat16) and cos.dtype != query_states.dtype:
                cos = cos.to(query_states.dtype)
                sin = sin.to(query_states.dtype)
            query_states, key_states = q4m.apply_rotary_pos_emb(query_states, key_states, cos, sin)
            if query_states.dtype != value_states.dtype:
                query_states = query_states.to(value_states.dtype)
                key_states = key_states.to(value_states.dtype)

            attention_interface = q4m.ALL_ATTENTION_FUNCTIONS.get_interface(
                attn_impl, q4m.eager_attention_forward
            )
            attn_kwargs = {**kwargs, "is_causal": True}
            # Turing (sm_75) lacks FlashAttention-2; PyTorch SDPA with enable_gqa=True falls back
            # to O(T^2) math attention (~15.5 ms), whereas explicit KV repeat dispatches CUTLASS
            # Memory-Efficient FP16 Tensor Core attention (~3.1 ms, 5.0x faster + 10x less VRAM).
            if (
                query_states.is_cuda
                and torch.cuda.get_device_capability(query_states.device)[0] < 8
                and key_states.shape[1] != query_states.shape[1]
            ):
                n_rep = query_states.shape[1] // key_states.shape[1]
                key_states = key_states.repeat_interleave(n_rep, dim=1)
                value_states = value_states.repeat_interleave(n_rep, dim=1)
                attn_kwargs["enable_gqa"] = False
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                None,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                **attn_kwargs,
            )
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = (attn_output * torch.sigmoid(gate)).to(value_states.dtype)
            return self.o_proj(attn_output), attn_weights

        return orig_forward(
            self,
            hidden_states,
            position_embeddings,
            attention_mask,
            past_key_values=past_key_values,
            **kwargs,
        )

    _causal_sdpa_attention_forward._ese_causal_sdpa_patched = True  # type: ignore[attr-defined]
    _causal_sdpa_attention_forward._ese_orig_forward = orig_forward  # type: ignore[attr-defined]
    attn_cls.forward = _causal_sdpa_attention_forward
    return True


def _zero_copy_causal_conv1d_wrapper(
    hidden_states: torch.Tensor,
    weight: nn.Parameter,
    bias: nn.Parameter | None = None,
    activation: str | None = None,
    *,
    unsloth_triton_conv=None,
    fla_causal_conv1d=None,
    fallback_fn=None,
    act2fn=None,
    **kwargs,
) -> torch.Tensor:
    """Channel-first `[B, D, T]` causal depthwise conv1d without redundant transpose-contiguous copies."""
    act = activation if activation in ("silu", "swish", None) else None
    seq_idx = kwargs.get("seq_idx")

    # Fast path 1: Unsloth's zero-copy channel-first Triton kernel (takes [B, D, T] view directly,
    # reads/writes channel-last without copying, handles mixed weight/bias dtypes natively!).
    if (
        unsloth_triton_conv is not None
        and hidden_states.is_cuda
        and hidden_states.ndim == 3
        and weight.ndim == 2
        and 1 <= weight.shape[1] <= 8
        and weight.is_contiguous()
        and (bias is None or bias.is_contiguous())
        and activation in (None, "silu", "swish")
    ):
        w = weight if weight.device == hidden_states.device else weight.to(hidden_states.device)
        b = (
            None
            if bias is None
            else (bias if bias.device == hidden_states.device else bias.to(hidden_states.device))
        )
        out = unsloth_triton_conv(hidden_states, w, b, activation=act, seq_idx=seq_idx)
        return out if out.dtype == hidden_states.dtype else out.to(hidden_states.dtype)

    # Fast path 2: FLA's stride-aware Triton causal_conv1d (`@input_guard(no_guard_contiguous=["x"])`).
    # Pass zero-copy `hidden_states.transpose(1, 2)` view directly (NO `.contiguous()` copy!).
    if fla_causal_conv1d is not None and hidden_states.is_cuda:
        x_btd = hidden_states.transpose(1, 2)
        w = (
            weight
            if (weight.dtype == x_btd.dtype and weight.device == x_btd.device)
            else weight.to(dtype=x_btd.dtype, device=x_btd.device)
        )
        b = (
            None
            if bias is None
            else (
                bias
                if (bias.dtype == x_btd.dtype and bias.device == x_btd.device)
                else bias.to(dtype=x_btd.dtype, device=x_btd.device)
            )
        )
        out_btd, _ = fla_causal_conv1d(x_btd, weight=w, bias=b, activation=act)
        out = out_btd.transpose(1, 2)
        if activation is not None and act is None and act2fn is not None:
            out = act2fn[activation](out)
        return out if out.dtype == hidden_states.dtype else out.to(hidden_states.dtype)

    if fallback_fn is not None:
        return fallback_fn(hidden_states, weight, bias=bias, activation=activation, **kwargs)

    # Pure PyTorch reference fallback (exact [B, D, T] channel-first causal conv1d)
    _, hidden_size, seq_len = hidden_states.shape
    padding = weight.shape[-1] - 1
    out = torch.nn.functional.conv1d(
        hidden_states.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=padding,
        groups=hidden_size,
    )[..., :seq_len]
    if activation is not None:
        if act2fn is not None and activation in act2fn:
            out = act2fn[activation](out)
        elif activation in ("silu", "swish"):
            out = torch.nn.functional.silu(out)
        else:
            raise ValueError(f"Unsupported activation: {activation}")
    return out.to(hidden_states.dtype)


def _turing_fp16_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """FP16 Tensor Core chunked Gated Delta Rule for pre-Ampere (Turing sm_75) GPUs.

    On Turing (no TF32 Tensor Cores, scalar FMA for Triton `tl.dot`), keeping intra/inter-chunk
    GEMMs on cuBLAS FP16 Tensor Cores while solving the small 64x64 unit-triangular system and
    exp-decays in FP32 achieves ~1.52x faster Fwd+Bwd with 1.000000 output & grad cosine parity.
    """
    import torch.nn.functional as F

    initial_dtype = query.dtype
    B, T, Hk, Dk = key.shape
    Hv, Dv = value.shape[-2:]
    dt = query.dtype if query.dtype in (torch.float16, torch.bfloat16) else torch.float16

    q = query.transpose(1, 2).contiguous()
    k = key.transpose(1, 2).contiguous()
    v = value.transpose(1, 2).contiguous()
    if Hk != Hv:
        n_rep = Hv // Hk
        q = q.repeat_interleave(n_rep, dim=1)
        k = k.repeat_interleave(n_rep, dim=1)
    beta_f = beta.transpose(1, 2).float().contiguous()
    decay = g.transpose(1, 2).float().contiguous()

    if use_qk_l2norm_in_kernel:
        q = F.normalize(q.float(), dim=-1, eps=1e-6).to(dt)
        k = F.normalize(k.float(), dim=-1, eps=1e-6).to(dt)
    else:
        q = q.to(dt)
        k = k.to(dt)
    v = v.to(dt)
    q = q * (Dk**-0.5)

    pad = (chunk_size - T % chunk_size) % chunk_size
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        beta_f, decay = (F.pad(x, (0, pad)) for x in (beta_f, decay))
    num_chunks = (T + pad) // chunk_size

    vb = (v.float() * beta_f.unsqueeze(-1)).to(dt)
    kb = (k.float() * beta_f.unsqueeze(-1)).to(dt)
    q, k, kb, vb = [x.reshape(B, Hv, num_chunks, chunk_size, x.shape[-1]) for x in (q, k, kb, vb)]
    decay = decay.reshape(B, Hv, num_chunks, chunk_size)

    cum = decay.cumsum(dim=3)
    mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    pw = (cum.unsqueeze(4) - cum.unsqueeze(3)).masked_fill(mask, float("-inf")).exp()

    ut = (kb @ k.transpose(-1, -2)).float() * pw
    intra = ((q @ k.transpose(-1, -2)).float() * pw).to(dt)
    del pw, mask

    cum_exp = cum.exp()
    rhs = torch.cat([vb.float(), kb.float() * cum_exp.unsqueeze(-1)], dim=-1)
    del vb, kb
    solved = torch.linalg.solve_triangular(ut, rhs, upper=False, unitriangular=True)
    del ut, rhs
    new_v = solved[..., :Dv].to(dt)
    k_cum = solved[..., Dv:].to(dt)
    del solved

    q_dec = (q.float() * cum_exp.unsqueeze(-1)).to(dt)
    k_dec = (k.float() * (cum[..., -1:] - cum).exp().unsqueeze(-1)).to(dt)
    c_dec = cum_exp[..., -1][..., None, None].to(dt)
    del q, k, cum, cum_exp, decay, beta_f

    state = (
        torch.zeros((B, Hv, Dk, Dv), dtype=dt, device=new_v.device)
        if initial_state is None
        else initial_state.to(device=new_v.device, dtype=dt)
    )
    out = torch.empty_like(new_v)
    for i in range(num_chunks):
        v_new = new_v[:, :, i] - k_cum[:, :, i] @ state
        out[:, :, i] = q_dec[:, :, i] @ state + intra[:, :, i] @ v_new
        state = state * c_dec[:, :, i] + k_dec[:, :, i].transpose(-1, -2) @ v_new

    out = out.reshape(B, Hv, -1, Dv)[:, :, :T].transpose(1, 2).contiguous()
    return out.to(initial_dtype), (state if output_final_state else None)


def install_fla_fast_kernels(
    enable_fla_gdr: bool = False,
    enable_turing_fp16_gdr: bool = True,
) -> dict[str, bool]:
    """Patch `transformers.models.qwen4_exp.modeling_qwen4_exp` with zero-copy Triton fast kernels.

    Enables:
      - Zero-copy channel-first Triton `causal_conv1d` (Unsloth Triton kernel or stride-aware FLA
        kernel without redundant `.transpose(1, 2).contiguous()` copies).
      - Safe `is_causal=True` GQA SDPA fast path within QSA budget (`causal_sdpa_fast_path`).
      - Optional FLA pure-Triton `chunk_gated_delta_rule` on Ampere+ (cc >= 8.0) when
        `enable_fla_gdr=True`.
    """
    ensure_gguf_triton_kernels()
    status = {
        "causal_conv1d": False,
        "causal_sdpa_fast_path": False,
        "chunk_gated_delta_rule": False,
    }
    try:
        import transformers.models.qwen4_exp.modeling_qwen4_exp as q4m
    except Exception:
        return status

    # 1. Zero-copy channel-first Triton causal_conv1d (prefers Unsloth's zero-copy Triton kernel,
    #    falls back to FLA's stride-aware causal_conv1d without `.contiguous()` copies).
    unsloth_triton_conv = None
    try:
        from unsloth_zoo.temporary_patches.gdn_causal_conv1d import triton_causal_conv1d as _u_conv

        unsloth_triton_conv = _u_conv
    except Exception:
        pass

    fla_causal_conv1d = None
    try:
        from fla.modules.causal_conv1d.ops import causal_conv1d as _fla_causal_conv1d

        fla_causal_conv1d = _fla_causal_conv1d
    except Exception:
        pass

    if unsloth_triton_conv is not None or fla_causal_conv1d is not None:
        orig_conv_fn = getattr(q4m.causal_conv1d_fn, "_ese_orig_fn", q4m.causal_conv1d_fn)

        def _triton_causal_conv1d_fn(
            hidden_states: torch.Tensor,
            weight: nn.Parameter,
            bias: nn.Parameter | None = None,
            activation: str | None = None,
            **kwargs,
        ) -> torch.Tensor:
            return _zero_copy_causal_conv1d_wrapper(
                hidden_states,
                weight,
                bias=bias,
                activation=activation,
                unsloth_triton_conv=unsloth_triton_conv,
                fla_causal_conv1d=fla_causal_conv1d,
                fallback_fn=orig_conv_fn,
                act2fn=q4m.ACT2FN,
                **kwargs,
            )

        _triton_causal_conv1d_fn._ese_orig_fn = orig_conv_fn  # type: ignore[attr-defined]
        q4m.causal_conv1d_fn = _triton_causal_conv1d_fn
        status["causal_conv1d"] = True

    # 2. Safe causal SDPA fast path (eliminates 4D mask & KV repeat within QSA budget)
    status["causal_sdpa_fast_path"] = install_causal_sdpa_fast_path()

    # 3. Pre-Ampere (Turing sm_75) FP16 Tensor Core GDN + optional Ampere FLA Triton GDN
    if enable_fla_gdr or enable_turing_fp16_gdr:
        _fla_chunk_gdr = None
        if enable_fla_gdr:
            try:
                from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_fn

                _fla_chunk_gdr = _fla_fn
            except Exception:
                _fla_chunk_gdr = None

        _orig_chunk_gdr = getattr(
            q4m.torch_chunk_gated_delta_rule, "_ese_orig_fn", q4m.torch_chunk_gated_delta_rule
        )

        def _triton_chunk_gdr(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            g: torch.Tensor,
            beta: torch.Tensor,
            chunk_size: int = 64,
            initial_state: torch.Tensor | None = None,
            output_final_state: bool = False,
            use_qk_l2norm_in_kernel: bool = False,
            cu_seqlens: torch.Tensor | None = None,
            **kwargs,
        ):
            if query.is_cuda:
                major, _ = torch.cuda.get_device_capability(query.device)
                if major >= 8 and _fla_chunk_gdr is not None:
                    return _fla_chunk_gdr(
                        q=query,
                        k=key,
                        v=value,
                        g=g,
                        beta=beta,
                        initial_state=initial_state,
                        output_final_state=output_final_state,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                        cu_seqlens=cu_seqlens,
                    )
                if major < 8 and enable_turing_fp16_gdr and cu_seqlens is None and query.dtype == torch.float16:
                    return _turing_fp16_chunk_gated_delta_rule(
                        query,
                        key,
                        value,
                        g,
                        beta,
                        chunk_size=chunk_size,
                        initial_state=initial_state,
                        output_final_state=output_final_state,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    )
            return _orig_chunk_gdr(
                query,
                key,
                value,
                g=g,
                beta=beta,
                chunk_size=chunk_size,
                initial_state=initial_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                **kwargs,
            )

        _triton_chunk_gdr._ese_orig_fn = _orig_chunk_gdr  # type: ignore[attr-defined]
        q4m.torch_chunk_gated_delta_rule = _triton_chunk_gdr
        status["chunk_gated_delta_rule"] = (_fla_chunk_gdr is not None) or enable_turing_fp16_gdr

    # 4. Sprint-3 native torch._grouped_mm GGUF MoE dispatch & fused frozen-MoE recompute-skip
    status["fast_gguf_grouped_mm"] = install_fast_gguf_grouped_mm()
    status["fused_frozen_moe_recompute_skip"] = install_fused_frozen_moe_recompute_skip()

    return status


# =============================================================================
# Sprint-3 MoE Multipliers:
#   1. Native `torch._grouped_mm` chunked dispatch for Unsloth GGUF MoE stacks
#      (1.35x-1.47x faster FWD on sm_86 at M>=16K; eliminates 256-iter Python loop on sm_75!)
#   2. Thread-local MoE output stash + 1x-decode FusedFrozenGGUFExpertsReplayFn
#      (0.00 ms MoE recompute + eliminates down_proj recompute & 2nd gate_up dequant -> 1.30x-1.50x BWD!)
# =============================================================================

_MOE_STASH_TLS = threading.local()
_MOE_STASH_LOCK = threading.Lock()
_MOE_STASH_STATS: dict[str, int] = {
    "recorded": 0,
    "replayed": 0,
    "grouped_mm_fast": 0,
}


def get_moe_stash_stats() -> dict[str, int]:
    """Return cumulative Sprint-3 MoE kernel counters (`recorded`, `replayed`, `grouped_mm_fast`)."""
    with _MOE_STASH_LOCK:
        return dict(_MOE_STASH_STATS)


def reset_moe_stash_stats() -> None:
    with _MOE_STASH_LOCK:
        for k in _MOE_STASH_STATS:
            _MOE_STASH_STATS[k] = 0


def set_moe_stash_mode(
    mode: str | None,
    *,
    sink: list[torch.Tensor] | None = None,
    stashed_out: torch.Tensor | None = None,
) -> None:
    """Configure thread-local frozen-MoE output stashing (`'record'`, `'replay'`, or `None`)."""
    _MOE_STASH_TLS.mode = mode
    _MOE_STASH_TLS.sink = sink
    _MOE_STASH_TLS.stashed_out = stashed_out


def clear_moe_stash_mode() -> None:
    _MOE_STASH_TLS.mode = None
    _MOE_STASH_TLS.sink = None
    _MOE_STASH_TLS.stashed_out = None


def _chunked_deq_grouped_mm(
    x: torch.Tensor,
    packed: torch.Tensor,
    ggml_type: int,
    shape: tuple[int, int, int],
    counts: torch.Tensor,
    trans_b: bool,
    dequantize_impl,
    chunk_e: int = 64,
) -> torch.Tensor:
    """Chunked 64-expert GGUF dequantization + native `torch._grouped_mm` (0 inner Python loop!)."""
    E, N, K = shape
    outer = N if trans_b else K
    M = int(x.shape[0])
    out = torch.empty((M, outer), dtype=x.dtype, device=x.device)
    if M == 0:
        return out
    p3 = packed.reshape(E, N, -1)
    offs = torch.cumsum(counts.to(device=x.device, dtype=torch.int32), 0, dtype=torch.int32)
    ends = offs.tolist()
    for e0 in range(0, E, chunk_e):
        e1 = min(E, e0 + chunk_e)
        s0 = ends[e0 - 1] if e0 > 0 else 0
        s1 = ends[e1 - 1]
        if s1 <= s0:
            continue
        w = dequantize_impl(p3[e0:e1], ggml_type, (e1 - e0, N, K), x.dtype)
        sub_offs = offs[e0:e1] - s0
        w_arg = w.transpose(-2, -1) if trans_b else w
        out[s0:s1] = torch._grouped_mm(x[s0:s1], w_arg, offs=sub_offs)
        del w
    return out


def install_fast_gguf_grouped_mm(*, chunk_e: int = 64) -> bool:
    """Upgrade `unsloth_zoo.gguf_kernels.ops._grouped_impl` to use chunked `torch._grouped_mm`
    on Turing (`sm_75`, killing the 256-iter Python matmul loop) and Ampere consumer (`sm_86`,
    beating repeated-decode Triton `mm_kernel` by 1.35x-1.47x on stacked FWD `M >= 16384`).
    """
    if not hasattr(torch, "_grouped_mm"):
        return False
    uops = sys.modules.get("unsloth_zoo.gguf_kernels.ops")
    if uops is None:
        try:
            import unsloth_zoo.gguf_kernels.ops as uops  # type: ignore[no-redef]
        except Exception:
            return False

    cur_fn = getattr(uops, "_grouped_impl", None)
    if cur_fn is None:
        return False
    if getattr(cur_fn, "_ese_fast_grouped_mm_patched", False):
        return True

    orig_grouped_impl = cur_fn
    deq_impl = getattr(uops, "_dequantize_impl", None)
    no_host_sync = getattr(uops, "_no_host_sync", None)
    if deq_impl is None:
        return False

    _failed_devs: set[int] = set()

    def _ese_grouped_impl(x, packed, ggml_type, shape, counts, trans_b):
        if (
            x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and x.shape[0] > 0
            and (no_host_sync is None or not no_host_sync(x.device))
        ):
            dev_idx = x.device.index or 0
            if dev_idx not in _failed_devs:
                cc_major, cc_minor = torch.cuda.get_device_capability(x.device)
                M = int(x.shape[0])
                E = int(shape[0])
                use_chunked = False
                if cc_major < 8 and M >= 4096:
                    # Turing sm_75: replaces 256-iter Python torch.mm loop for both FWD and BWD!
                    use_chunked = True
                elif cc_major == 8 and cc_minor >= 6 and trans_b and M >= max(16384, 48 * E):
                    # Ampere consumer sm_86 (3080/3060 Ti): chunked _grouped_mm beats fused Triton FWD by 1.35x-1.47x!
                    use_chunked = True
                if use_chunked:
                    try:
                        tot_gib = torch.cuda.get_device_properties(x.device).total_memory / float(1024**3)
                        eff_ce = min(chunk_e, 16) if tot_gib < 9.0 else chunk_e
                        with torch.cuda.device(x.device):
                            res = _chunked_deq_grouped_mm(
                                x.contiguous(),
                                packed,
                                ggml_type,
                                tuple(shape),
                                counts,
                                bool(trans_b),
                                deq_impl,
                                chunk_e=eff_ce,
                            )
                        with _MOE_STASH_LOCK:
                            _MOE_STASH_STATS["grouped_mm_fast"] += 1
                        return res
                    except torch.cuda.OutOfMemoryError:
                        raise
                    except Exception:
                        _failed_devs.add(dev_idx)
        return orig_grouped_impl(x, packed, ggml_type, shape, counts, trans_b)

    _ese_grouped_impl._ese_fast_grouped_mm_patched = True  # type: ignore[attr-defined]
    _ese_grouped_impl._ese_orig_fn = orig_grouped_impl  # type: ignore[attr-defined]
    uops._grouped_impl = _ese_grouped_impl
    return True


def _fused_frozen_gguf_experts_backward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    grad_output: torch.Tensor,
    gate_up_proj: nn.Parameter,
    down_proj: nn.Parameter,
    *,
    need_h_grad: bool = True,
    need_w_grad: bool = True,
    chunk_e: int = 64,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Exact 1x-decode frozen-MoE backward for BOTH `hidden_states` and `top_k_weights`!

    Eliminates 100% of MoE forward recompute and 50% of `gate_up` & `down_proj` GGUF decodes:
    For each 64-expert chunk (with per-chunk L2-friendly gather/scatter, zero 256 MiB upfront copies):
      1. Decode `W_gu[e0:e1]` ONCE -> `gu = x_sub @ W_gu^T` -> SiLU activations.
      2. Decode `W_dn[e0:e1]` ONCE -> `d_act = dy_w @ W_dn` AND (if `need_w_grad`)
         `exp_out = act @ W_dn^T` reusing the exact same already-decoded `W_dn` -> exact `d(top_k_weights)`.
      3. Finish SwiGLU backward -> `dx_sub = d_gu @ W_gu` reusing the exact same already-decoded `W_gu`!
    """
    dev = hidden_states.device
    dt = hidden_states.dtype
    E = int(gate_up_proj.data.shape[0])
    M_tok, H = hidden_states.shape
    K_top = int(top_k_index.shape[1])

    with torch.no_grad(), torch.cuda.device(dev):
        flat_exp = top_k_index.reshape(-1)
        order = torch.argsort(flat_exp, stable=False)
        sorted_exp = flat_exp.index_select(0, order)
        counts = torch.bincount(sorted_exp, minlength=E)[:E].to(torch.int32)
        tok_idx = torch.div(order, K_top, rounding_mode="floor")
        w_sorted = top_k_weights.reshape(-1).index_select(0, order).to(dt)

        uops = sys.modules.get("unsloth_zoo.gguf_kernels.ops")
        deq_impl = getattr(uops, "_dequantize_impl", None) if uops is not None else None

        gu_scales = getattr(gate_up_proj, "packed_scales", None)
        dn_scales = getattr(down_proj, "packed_scales", None)
        gu_has_scales = isinstance(gu_scales, torch.Tensor) and gu_scales.numel() > 0
        dn_has_scales = isinstance(dn_scales, torch.Tensor) and dn_scales.numel() > 0
        can_fused_chunk = (
            deq_impl is not None
            and hasattr(torch, "_grouped_mm")
            and hidden_states.is_cuda
            and dt in (torch.bfloat16, torch.float16)
            and hasattr(gate_up_proj, "ggml_type")
            and hasattr(down_proj, "ggml_type")
            and not getattr(gate_up_proj, "packed_transposed", False)
            and not getattr(down_proj, "packed_transposed", False)
            and not gu_has_scales
            and not dn_has_scales
        )

        grad_h_f32 = torch.zeros((M_tok, H), dtype=torch.float32, device=dev) if need_h_grad else None
        dw_sorted = torch.empty(tok_idx.shape[0], dtype=torch.float32, device=dev) if need_w_grad else None

        if can_fused_chunk:
            N_gu = int(gate_up_proj.data.shape[1])
            K_gu = int(gate_up_proj.packed_cols)
            N_dn = int(down_proj.data.shape[1])
            K_dn = int(down_proj.packed_cols)
            gu_type = int(gate_up_proj.ggml_type)
            dn_type = int(down_proj.ggml_type)
            p_gu3 = gate_up_proj.as_subclass(torch.Tensor).reshape(E, N_gu, -1)
            p_dn3 = down_proj.as_subclass(torch.Tensor).reshape(E, N_dn, -1)

            offs = torch.cumsum(counts, 0, dtype=torch.int32)
            ends = offs.tolist()
            use_fp32_swiglu = (dt == torch.float16)
            tot_gib = torch.cuda.get_device_properties(dev).total_memory / float(1024**3)
            eff_chunk_e = min(chunk_e, 16) if tot_gib < 9.0 else chunk_e

            for e0 in range(0, E, eff_chunk_e):
                e1 = min(E, e0 + eff_chunk_e)
                s0 = ends[e0 - 1] if e0 > 0 else 0
                s1 = ends[e1 - 1]
                if s1 <= s0:
                    continue
                sub_offs = offs[e0:e1] - s0
                tok_sub = tok_idx[s0:s1]
                x_sub = hidden_states.index_select(0, tok_sub)
                dy_unw = grad_output.index_select(0, tok_sub)

                # 1. Decode W_gu ONCE -> recompute gu & SiLU activations
                w_gu = deq_impl(p_gu3[e0:e1], gu_type, (e1 - e0, N_gu, K_gu), dt)
                gu = torch._grouped_mm(x_sub, w_gu.transpose(-2, -1), offs=sub_offs)
                del x_sub
                g, u = gu.chunk(2, dim=-1)
                if use_fp32_swiglu:
                    gf, uf = g.float(), u.float()
                    sig = torch.sigmoid(gf)
                    silu_g = gf * sig
                    act = (silu_g * uf).to(dt) if need_w_grad else None
                else:
                    sig = torch.sigmoid(g)
                    silu_g = g * sig
                    act = (silu_g * u) if need_w_grad else None

                # 2. Decode W_dn ONCE -> d_act (if need_h_grad) AND exp_out -> dw (if need_w_grad)
                w_dn = deq_impl(p_dn3[e0:e1], dn_type, (e1 - e0, N_dn, K_dn), dt)
                d_act = None
                if need_h_grad:
                    dy_w = dy_unw * w_sorted[s0:s1].unsqueeze(1)
                    d_act = torch._grouped_mm(dy_w, w_dn, offs=sub_offs)
                    del dy_w
                if need_w_grad and act is not None and dw_sorted is not None:
                    exp_out = torch._grouped_mm(act, w_dn.transpose(-2, -1), offs=sub_offs)
                    dw_sorted[s0:s1] = (exp_out * dy_unw).sum(dim=-1, dtype=torch.float32)
                    del exp_out, act
                del dy_unw, w_dn

                # 3. Finish SwiGLU bwd & dx = d_gu @ W_gu reusing exact same decoded W_gu!
                if need_h_grad and d_act is not None and grad_h_f32 is not None:
                    if use_fp32_swiglu:
                        daf = d_act.float()
                        du = (daf * silu_g).to(dt)
                        dg = (daf * uf * (sig * (1.0 + gf * (1.0 - sig)))).to(dt)
                        del gf, uf, daf
                    else:
                        du = d_act * silu_g
                        dg = d_act * u * (sig * (1.0 + g * (1.0 - sig)))
                    del gu, g, u, sig, silu_g, d_act
                    d_gu = torch.cat([dg, du], dim=-1)
                    del dg, du
                    dx_sub = torch._grouped_mm(d_gu, w_gu, offs=sub_offs)
                    del d_gu, w_gu
                    grad_h_f32.index_add_(0, tok_sub, dx_sub.float())
                    del dx_sub
                else:
                    del gu, g, u, sig, silu_g, w_gu
                    if use_fp32_swiglu:
                        del gf, uf
        else:
            # Universal fallback for non-standard GGUF layouts
            x_sorted = hidden_states.index_select(0, tok_idx).contiguous()
            dy_unw = grad_output.index_select(0, tok_idx).contiguous()
            gu = gate_up_proj.packed_grouped_mm(x_sorted, counts, True)
            del x_sorted
            g, u = gu.chunk(2, dim=-1)
            gf, uf = g.float(), u.float()
            sig = torch.sigmoid(gf)
            silu_g = gf * sig
            if need_w_grad and dw_sorted is not None:
                act = (silu_g * uf).to(dt)
                exp_out = down_proj.packed_grouped_mm(act, counts, True)
                dw_sorted[:] = (exp_out.float() * dy_unw.float()).sum(dim=-1)
                del act, exp_out
            if need_h_grad and grad_h_f32 is not None:
                dy_w = (dy_unw.float() * w_sorted.float().unsqueeze(1)).to(dt).contiguous()
                d_act = down_proj.packed_grouped_mm(dy_w, counts, False)
                del dy_w
                daf = d_act.float()
                du = (daf * silu_g).to(dt)
                dg = (daf * uf * (sig * (1.0 + gf * (1.0 - sig)))).to(dt)
                del daf, d_act
                d_gu = torch.cat([dg, du], dim=-1)
                del dg, du
                dx_sorted = gate_up_proj.packed_grouped_mm(d_gu, counts, False)
                del d_gu
                grad_h_f32.index_add_(0, tok_idx, dx_sorted.float())
                del dx_sorted
            del dy_unw, gu, g, u, gf, uf, sig, silu_g

        grad_h = grad_h_f32.to(dt) if grad_h_f32 is not None else None
        grad_w = None
        if need_w_grad and dw_sorted is not None:
            grad_w_flat = torch.empty(M_tok * K_top, dtype=torch.float32, device=dev)
            grad_w_flat.scatter_(0, order, dw_sorted)
            grad_w = grad_w_flat.view(M_tok, K_top).to(top_k_weights.dtype)
        return grad_h, grad_w


class _FusedFrozenGGUFExpertsReplayFn(torch.autograd.Function):
    """Returns stashed forward MoE output in 0.00 ms during recompute and executes exact 1x-decode backward."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        stashed_out: torch.Tensor,
        gate_up_proj: nn.Parameter,
        down_proj: nn.Parameter,
    ) -> torch.Tensor:
        ctx.save_for_backward(hidden_states, top_k_index, top_k_weights)
        ctx.gate_up_proj = gate_up_proj
        ctx.down_proj = down_proj
        return stashed_out.to(device=hidden_states.device, dtype=hidden_states.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        need_h = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[2])
        if not (need_h or need_w):
            return None, None, None, None, None, None
        hidden_states, top_k_index, top_k_weights = ctx.saved_tensors
        grad_h, grad_w = _fused_frozen_gguf_experts_backward(
            hidden_states,
            top_k_index,
            top_k_weights,
            grad_output,
            ctx.gate_up_proj,
            ctx.down_proj,
            need_h_grad=need_h,
            need_w_grad=need_w,
        )
        return grad_h, None, grad_w, None, None, None


def install_fused_frozen_moe_recompute_skip() -> bool:
    """Install thread-local frozen-MoE output stashing & exact 1x-decode recompute-skip on `Qwen4ExpTextExperts`."""
    try:
        import transformers.models.qwen4_exp.modeling_qwen4_exp as q4m
    except Exception:
        return False

    experts_cls = getattr(q4m, "Qwen4ExpTextExperts", None)
    if experts_cls is None:
        return False
    cur_fwd = experts_cls.forward
    if getattr(cur_fwd, "_ese_moe_recompute_skip_patched", False):
        return True

    def _is_eligible_frozen_gguf_experts(self: nn.Module) -> bool:
        gu = self._parameters.get("gate_up_proj")
        dn = self._parameters.get("down_proj")
        if gu is None or dn is None:
            return False
        if gu.requires_grad or dn.requires_grad:
            return False
        if not (hasattr(gu, "packed_grouped_mm") and hasattr(dn, "packed_grouped_mm")):
            return False
        act_fn = getattr(self, "act_fn", None)
        return isinstance(act_fn, nn.SiLU) or (
            act_fn is not None and type(act_fn).__name__.lower().startswith("silu")
        )

    def _ese_experts_forward(
        self: nn.Module,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        mode = getattr(_MOE_STASH_TLS, "mode", None)
        if mode == "record" and not torch.is_grad_enabled():
            out = cur_fwd(self, hidden_states, top_k_index, top_k_weights)
            sink = getattr(_MOE_STASH_TLS, "sink", None)
            if sink is not None and _is_eligible_frozen_gguf_experts(self):
                sink.append(out.detach())
                with _MOE_STASH_LOCK:
                    _MOE_STASH_STATS["recorded"] += 1
            return out

        if mode == "replay" and torch.is_grad_enabled() and (hidden_states.requires_grad or top_k_weights.requires_grad):
            stashed = getattr(_MOE_STASH_TLS, "stashed_out", None)
            if (
                stashed is not None
                and stashed.shape == hidden_states.shape
                and _is_eligible_frozen_gguf_experts(self)
            ):
                _MOE_STASH_TLS.stashed_out = None
                with _MOE_STASH_LOCK:
                    _MOE_STASH_STATS["replayed"] += 1
                return _FusedFrozenGGUFExpertsReplayFn.apply(
                    hidden_states,
                    top_k_index,
                    top_k_weights,
                    stashed,
                    self._parameters["gate_up_proj"],
                    self._parameters["down_proj"],
                )

        return cur_fwd(self, hidden_states, top_k_index, top_k_weights)

    _ese_experts_forward._ese_moe_recompute_skip_patched = True  # type: ignore[attr-defined]
    _ese_experts_forward._ese_orig_fn = cur_fwd  # type: ignore[attr-defined]
    experts_cls.forward = _ese_experts_forward
    return True
