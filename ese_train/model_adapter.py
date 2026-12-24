"""Model-agnostic MoE adapters for ESE-Train (works with HF Sparse MoEs & Qwen4Exp GGUF-packed)."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

from .planner import LayerSizeInfo


@dataclass
class PreparedMicrobatch:
    """Immutable per-microbatch context passed across decoder layers."""
    hidden_states: torch.Tensor
    layer_kwargs: dict[str, Any]
    batch: dict[str, Any]


def _param_bytes(p: torch.Tensor) -> int:
    return int(p.numel()) * int(p.element_size())


def _is_expert_param_name(name: str) -> bool:
    """Heuristic matching routed MoE expert weights across HF & GGUF-packed architectures."""
    low = name.lower()
    if "shared_expert" in low or "shared_experts" in low or "shexp" in low:
        return False
    # Match `.experts.`, `block_sparse_moe.experts`, `moe.experts`, `ffn_*_exps`, `gate_up_proj` inside experts
    return (
        ".experts." in low
        or low.startswith("experts.")
        or "experts." in low
        or "_exps." in low
    )


class BaseMoEAdapter(abc.ABC):
    """Abstract interface decoupling ESE-Train's streaming engine from specific model classes."""

    def __init__(self, model: nn.Module, *, lora_fp32: bool = False) -> None:
        self.model = model
        self.lora_fp32 = bool(lora_fp32)

    @abc.abstractmethod
    def get_decoder_layers(self) -> nn.ModuleList:
        """Return the ordered list of transformer/hybrid decoder layers."""

    @abc.abstractmethod
    def get_embed_modules(self) -> list[nn.Module]:
        """Return input embedding / rotary modules pinned to Stage 0."""

    def get_embed_table_module(self) -> nn.Module | None:
        """Return the token embedding lookup table (eligible for CPU host-RAM offload when frozen)."""
        mods = self.get_embed_modules()
        return mods[0] if mods else None

    def embed_is_trainable(self) -> bool:
        """Return True if any parameter inside the token embedding table requires gradients."""
        tbl = self.get_embed_table_module()
        if tbl is None:
            return False
        return any(p.requires_grad for p in tbl.parameters())

    @abc.abstractmethod
    def get_head_modules(self) -> list[nn.Module]:
        """Return final norm / mixer / lm_head modules pinned to the Head Stage."""

    @abc.abstractmethod
    def get_lm_head(self) -> nn.Module:
        """Return the output vocabulary projection module."""

    @abc.abstractmethod
    def prepare_microbatch(
        self,
        batch: dict[str, Any],
        embed_device: torch.device,
        embed_dtype: torch.dtype,
    ) -> PreparedMicrobatch:
        """Run embeddings, RoPE, masks, and return initial hidden state + per-layer kwargs."""

    @abc.abstractmethod
    def forward_layer(
        self,
        layer: nn.Module,
        layer_idx: int,
        hidden_states: torch.Tensor,
        layer_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        """Run one decoder layer cleanly on `hidden_states.device`."""

    @abc.abstractmethod
    def apply_final_norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply final RMSNorm / Hyper-Connection mixer before `lm_head`."""

    def get_frozen_expert_params(self, layer: nn.Module) -> list[tuple[nn.Module, str, nn.Parameter]]:
        """Discover all frozen routed expert parameters inside `layer`."""
        out: list[tuple[nn.Module, str, nn.Parameter]] = []
        for mod_name, mod in layer.named_modules():
            for pname, p in mod.named_parameters(recurse=False):
                full = f"{mod_name}.{pname}" if mod_name else pname
                if not p.requires_grad and _is_expert_param_name(full):
                    out.append((mod, pname, p))
        return out

    def move_layer_to_device(
        self,
        layer: nn.Module,
        device: torch.device,
        compute_dtype: torch.dtype,
        *,
        skip_params: set[int] | None = None,
        lora_fp32: bool | None = None,
    ) -> None:
        """Move non-skipped layer parameters/buffers onto `device`.

        By default (`lora_fp32=False`), trainable LoRA weights stay in `compute_dtype`
        (`bf16` on Ampere+, `fp16` on Turing) so PEFT adapters run natively on Tensor Cores
        without per-layer FP32 input/output cast storms while optimizer states remain FP32.
        """
        skip = skip_params or set()
        keep_lora_fp32 = self.lora_fp32 if lora_fp32 is None else bool(lora_fp32)
        for mod_name, mod in layer.named_modules():
            # Skip mmap'd frozen tables (e.g., UnslothFrozenTableEmbedding) that live in host mmap,
            # but keep their output decode dtype aligned with this stage's compute_dtype (e.g. Turing FP16).
            if "FrozenTable" in type(mod).__name__:
                if hasattr(mod, "table_dtype"):
                    mod.table_dtype = compute_dtype
                continue
            for pname, p in mod.named_parameters(recurse=False):
                if id(p) in skip:
                    continue
                if p.data.numel() == 0:
                    continue
                if p.requires_grad:
                    if keep_lora_fp32:
                        p.data = p.data.to(device=device, dtype=torch.float32)
                    elif p.is_floating_point():
                        p.data = p.data.to(device=device, dtype=compute_dtype)
                    else:
                        p.data = p.data.to(device=device)
                elif p.dtype in (torch.float16, torch.bfloat16):
                    p.data = p.data.to(device=device, dtype=compute_dtype)
                else:
                    # Preserve uint8 packed GGUF blocks, FP32 norms/routers/SSM params, int buffers!
                    p.data = p.data.to(device=device)
                # Keep Unsloth GGUF companion tensors synced to the same GPU
                for attr in ("packed_scales", "_ggml_tag"):
                    c = getattr(p, attr, None)
                    if isinstance(c, torch.Tensor) and c.device != device:
                        setattr(p, attr, c.to(device))
                # Also sync UnslothGGUFLinear internal packed buffers if present
                st = getattr(mod, "_gguf_state", None)
                if st is not None:
                    for k, v in vars(st).items():
                        if isinstance(v, torch.Tensor) and v.device != device:
                            setattr(st, k, v.to(device))
            for bname, buf in mod.named_buffers(recurse=False):
                if buf is None or buf.numel() == 0:
                    continue
                if buf.dtype in (torch.float16, torch.bfloat16):
                    mod._buffers[bname] = buf.to(device=device, dtype=compute_dtype)
                else:
                    mod._buffers[bname] = buf.to(device=device)

    def inspect_sizes(self) -> tuple[list[LayerSizeInfo], int, int]:
        """Compute exact `(layer_sizes, embed_bytes, head_bytes)` from the live model."""
        layers = self.get_decoder_layers()
        infos: list[LayerSizeInfo] = []
        for idx, layer in enumerate(layers):
            exp_ids = {id(p) for _, _, p in self.get_frozen_expert_params(layer)}
            dense_b = 0
            exp_b = 0
            lora_b = 0
            for mod_name, mod in layer.named_modules():
                if "FrozenTable" in type(mod).__name__:
                    continue
                for pname, p in mod.named_parameters(recurse=False):
                    b = _param_bytes(p)
                    if id(p) in exp_ids:
                        exp_b += b
                    elif p.requires_grad:
                        lora_b += b
                    else:
                        dense_b += b
                for _, buf in mod.named_buffers(recurse=False):
                    if buf is not None:
                        dense_b += _param_bytes(buf)
            infos.append(LayerSizeInfo(idx, dense_b, exp_b, lora_b))

        embed_b = sum(
            _param_bytes(p)
            for m in self.get_embed_modules()
            for p in m.parameters()
        )
        head_b = sum(
            _param_bytes(p)
            for m in self.get_head_modules()
            for p in m.parameters()
        )
        return infos, embed_b, head_b


class GenericHFMoEAdapter(BaseMoEAdapter):
    """Generic adapter for standard Hugging Face causal MoE models (`model.layers`, `model.norm`, `lm_head`)."""

    def __init__(self, model: nn.Module, *, lora_fp32: bool = False) -> None:
        super().__init__(model, lora_fp32=lora_fp32)
        # Unwrap PeftModel cleanly if present
        root = model
        if hasattr(root, "base_model") and hasattr(root.base_model, "model"):
            root = root.base_model.model
        if hasattr(root, "language_model"):
            root = root.language_model
        self._root = root
        self._backbone = getattr(root, "model", root)

    def get_decoder_layers(self) -> nn.ModuleList:
        return self._backbone.layers

    def get_embed_modules(self) -> list[nn.Module]:
        mods = [self._backbone.embed_tokens]
        if hasattr(self._backbone, "rotary_emb") and self._backbone.rotary_emb is not None:
            mods.append(self._backbone.rotary_emb)
        return mods

    def get_head_modules(self) -> list[nn.Module]:
        mods = []
        if hasattr(self._backbone, "norm") and self._backbone.norm is not None:
            mods.append(self._backbone.norm)
        mods.append(self.get_lm_head())
        return mods

    def get_lm_head(self) -> nn.Module:
        return self._root.lm_head

    def prepare_microbatch(
        self,
        batch: dict[str, Any],
        embed_device: torch.device,
        embed_dtype: torch.dtype,
    ) -> PreparedMicrobatch:
        raw_ids = batch["input_ids"]
        if raw_ids.ndim == 1:
            raw_ids = raw_ids.unsqueeze(0)
        B, T = raw_ids.shape
        emb_mod = self._backbone.embed_tokens
        emb_param = next(emb_mod.parameters(), None)
        if emb_param is not None and emb_param.device.type == "cpu":
            # Host-RAM frozen embedding lookup (0 GiB GPU VRAM, ~0.3 ms for T=2048!)
            hidden = emb_mod(raw_ids.to("cpu", dtype=torch.long)).to(
                device=embed_device, dtype=embed_dtype, non_blocking=False
            )
        else:
            input_ids = raw_ids.to(embed_device)
            hidden = emb_mod(input_ids).to(embed_dtype)
        position_ids = batch.get("position_ids")
        if position_ids is None:
            position_ids = torch.arange(T, device=embed_device).unsqueeze(0).expand(B, T)
        else:
            position_ids = position_ids.to(embed_device)

        kwargs: dict[str, Any] = {"position_ids": position_ids}
        if hasattr(self._backbone, "rotary_emb") and self._backbone.rotary_emb is not None:
            kwargs["position_embeddings"] = self._backbone.rotary_emb(hidden, position_ids)
        if "attention_mask" in batch and batch["attention_mask"] is not None:
            kwargs["attention_mask"] = batch["attention_mask"].to(embed_device)
        return PreparedMicrobatch(hidden_states=hidden, layer_kwargs=kwargs, batch=batch)

    def forward_layer(
        self,
        layer: nn.Module,
        layer_idx: int,
        hidden_states: torch.Tensor,
        layer_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        out = layer(hidden_states, **layer_kwargs)
        return out[0] if isinstance(out, tuple) else out

    def apply_final_norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hasattr(self._backbone, "norm") and self._backbone.norm is not None:
            return self._backbone.norm(hidden_states)
        return hidden_states


class Qwen4ExpGGUFAdapter(BaseMoEAdapter):
    """Exact adapter for `Qwen4ExpForCausalLM` (hyper-connections `hc_count=4`, PLE n-gram lookup, QSA + GDN)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        lora_fp32: bool = False,
        enable_causal_sdpa_fast_path: bool = True,
    ) -> None:
        super().__init__(model, lora_fp32=lora_fp32)
        root = model
        if hasattr(root, "base_model") and hasattr(root.base_model, "model"):
            root = root.base_model.model
        if hasattr(root, "language_model"):
            root = root.language_model
        self._root = root
        self._backbone = getattr(root, "model", root)
        self.config = self._backbone.config
        if enable_causal_sdpa_fast_path:
            from .fast_kernels import install_fla_fast_kernels

            _fk = install_fla_fast_kernels(enable_fla_gdr=False)
            self._causal_sdpa_fast_path = bool(_fk.get("causal_sdpa_fast_path", False))
            self._fast_causal_conv1d = bool(_fk.get("causal_conv1d", False))
        else:
            self._causal_sdpa_fast_path = False
            self._fast_causal_conv1d = False

    def get_decoder_layers(self) -> nn.ModuleList:
        return self._backbone.layers

    def get_embed_modules(self) -> list[nn.Module]:
        return [self._backbone.embed_tokens, self._backbone.rotary_emb]

    def get_head_modules(self) -> list[nn.Module]:
        return [self._backbone.hyper_connection_mixer, self.get_lm_head()]

    def get_lm_head(self) -> nn.Module:
        return self._root.lm_head

    def prepare_microbatch(
        self,
        batch: dict[str, Any],
        embed_device: torch.device,
        embed_dtype: torch.dtype,
    ) -> PreparedMicrobatch:
        from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

        raw_ids = batch.get("input_ids")
        custom_embeds = batch.get("inputs_embeds")
        if raw_ids is not None:
            if raw_ids.ndim == 1:
                raw_ids = raw_ids.unsqueeze(0)
            input_ids = raw_ids.to(embed_device)
        else:
            input_ids = None
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(embed_device)
            if attention_mask.ndim == 1:
                attention_mask = attention_mask.unsqueeze(0)

        if custom_embeds is not None:
            inputs_embeds = custom_embeds.to(device=embed_device, dtype=embed_dtype)
        else:
            emb_mod = self._backbone.embed_tokens
            emb_param = next(emb_mod.parameters(), None)
            if emb_param is not None and emb_param.device.type == "cpu":
                # Host-RAM frozen embedding lookup (frees ~1.02 GiB VRAM on Stage 0!)
                inputs_embeds = emb_mod(raw_ids.to("cpu", dtype=torch.long)).to(
                    device=embed_device, dtype=embed_dtype, non_blocking=False
                )
            else:
                inputs_embeds = emb_mod(input_ids).to(embed_dtype)
        ple_input_ids = batch.get("ple_input_ids", input_ids)
        if ple_input_ids is not None:
            ple_input_ids = ple_input_ids.to(embed_device)

        custom_pos = batch.get("position_ids")
        if custom_pos is not None:
            p1d = custom_pos.to(embed_device)
            if p1d.ndim == 1:
                p1d = p1d.unsqueeze(0)
            text_position_ids = p1d
            rope_position_ids = p1d.unsqueeze(0).expand(3, -1, -1)
        else:
            position_ids = torch.arange(inputs_embeds.shape[1], device=embed_device)
            position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
            text_position_ids = position_ids[0]
            rope_position_ids = position_ids[1:]

        seq_len = int(inputs_embeds.shape[1])
        idx_budget = getattr(self.config, "indexer_budget", None)
        idx_ratio = getattr(self.config, "indexer_compress_ratio", None) or 1
        within_qsa_budget = (idx_budget is None) or (seq_len < int(idx_budget) + int(idx_ratio))
        attn_impl = getattr(self.config, "_attn_implementation", "sdpa") or "sdpa"
        # Enable causal SDPA fast-path (`is_causal=True`, avoiding 4D mask allocation & KV repeat)
        # whenever the sequence fits within QSA budget and has standard causal masking (no custom 4D mask).
        standard_mask = attention_mask is None or attention_mask.ndim == 2
        allow_causal_skip = bool(
            self._causal_sdpa_fast_path
            and within_qsa_budget
            and attn_impl != "eager"
            and standard_mask
        )

        if attention_mask is not None and attention_mask.ndim == 4:
            # Explicit 4D structured mask (e.g., FuseSpec prefix-causal + block-bidirectional)
            indexed_mask = attention_mask.to(device=embed_device, dtype=embed_dtype)
            conv_mask = None
        else:
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "past_key_values": None,
                "position_ids": text_position_ids,
                "allow_is_causal_skip": allow_causal_skip,
            }
            indexed_mask = create_causal_mask(**mask_kwargs)
            conv_mask = create_recurrent_attention_mask(**mask_kwargs)

        if getattr(self.config, "ple_layer_ids", None) and conv_mask is not None:
            eos_id = self.config.eos_token_id
            eos_id = eos_id[0] if isinstance(eos_id, list) else eos_id
            ple_input_ids = torch.where(conv_mask.bool(), ple_input_ids, eos_id)

        position_embeddings = self._backbone.rotary_emb(inputs_embeds, rope_position_ids)
        hidden_states = inputs_embeds.repeat(1, 1, self.config.hc_count)

        layer_kwargs = {
            "position_embeddings": position_embeddings,
            "attention_mask": indexed_mask,
            "conv_mask": conv_mask,
            "past_key_values": None,
            "ple_input_ids": ple_input_ids,
        }
        return PreparedMicrobatch(hidden_states=hidden_states, layer_kwargs=layer_kwargs, batch=batch)

    def forward_layer(
        self,
        layer: nn.Module,
        layer_idx: int,
        hidden_states: torch.Tensor,
        layer_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        return layer(
            hidden_states,
            position_embeddings=layer_kwargs["position_embeddings"],
            attention_mask=layer_kwargs["attention_mask"],
            conv_mask=layer_kwargs["conv_mask"],
            past_key_values=None,
            ple_input_ids=layer_kwargs["ple_input_ids"] if getattr(layer, "ple", None) is not None else None,
        )

    def apply_final_norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._backbone.hyper_connection_mixer(hidden_states)


QWEN4_SHARED_BACKBONE_LORA_REGEX = (
    r"^(?!.*\.visual\.)(?!.*\.vision_tower\.)(?!.*\.experts\.).*\.(?:"
    r"self_attn\.q_proj|self_attn\.k_proj|self_attn\.v_proj|self_attn\.o_proj|"
    r"self_attn\.indexer\.index_qk_proj|"
    r"linear_attn\.in_proj_qkv|linear_attn\.in_proj_z|linear_attn\.in_proj_a|"
    r"linear_attn\.in_proj_b|linear_attn\.out_proj|"
    r"mlp\.shared_expert\.gate_proj|mlp\.shared_expert\.up_proj|"
    r"mlp\.shared_expert\.down_proj|mlp\.shared_expert_gate|"
    r"attn_hyper_connection\.block_inject_weight|attn_hyper_connection\.input_mix_weight_down|"
    r"attn_hyper_connection\.input_mix_weight_up|"
    r"mlp_hyper_connection\.block_inject_weight|mlp_hyper_connection\.input_mix_weight_down|"
    r"mlp_hyper_connection\.input_mix_weight_up|"
    r"hyper_connection_mixer\.input_mix_weight_down|hyper_connection_mixer\.input_mix_weight_up|"
    r"ple\.key_proj|ple\.value_proj)$"
)


def load_gguf_packed_on_cpu(
    gguf_path: str,
    *,
    lora_r: int = 64,
    lora_alpha: int = 128,
    target_modules: str | list[str] = QWEN4_SHARED_BACKBONE_LORA_REGEX,
    adapter_checkpoint: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    int8_frozen: bool = False,
) -> tuple[nn.Module, Any]:
    """Load a packed GGUF MoE cleanly on CPU (0 GiB VRAM peak) and attach frozen-expert
    shared-backbone LoRA ready for ESE-Train multi-GPU asymmetric placement."""
    from pathlib import Path
    from .fast_kernels import ensure_gguf_triton_kernels, get_gguf_kernel_backend_status

    ensure_gguf_triton_kernels()

    import unsloth  # noqa: F401 - registers Unsloth packed GGUF ops
    from unsloth.models.gguf_packed import (
        convert_gguf_packed_model,
        gguf_packed_load,
        gguf_packed_quantization_config,
        patch_peft_for_gguf_packed_linears,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel, get_peft_model

    p = Path(gguf_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"GGUF file not found: {p}")

    with gguf_packed_load(str(p)):
        tokenizer = AutoTokenizer.from_pretrained(str(p.parent), gguf_file=p.name)
        model = AutoModelForCausalLM.from_pretrained(
            str(p.parent),
            gguf_file=p.name,
            quantization_config=gguf_packed_quantization_config(),
            dtype=dtype,
            device_map={"": "cpu"},
            low_cpu_mem_usage=True,
        )
        convert_gguf_packed_model(model, dtype=dtype)

    get_gguf_kernel_backend_status(log=True)

    # Freeze every base weight (including all 256 routed experts & routers)
    for param in model.parameters():
        param.requires_grad_(False)

    patch_peft_for_gguf_packed_linears()
    # PEFT's _replace_module reads `child.weight.device` for every adapter submodule (~1,800x).
    # On UnslothGGUFLinear, `.weight` is a property that dequantizes the full packed matrix on CPU!
    # Temporarily serve a 2-byte strided view with exact (shape, dtype, device) during PEFT injection.
    from unsloth.models.gguf_packed import UnslothGGUFLinear

    orig_weight_prop = UnslothGGUFLinear.weight

    @property
    def _fast_peft_weight_meta(self):
        dev = self._parameters["weight_packed"].device
        return torch.empty((1,), dtype=self.compute_dtype, device=dev).expand(self.shape)

    UnslothGGUFLinear.weight = _fast_peft_weight_meta
    try:
        if adapter_checkpoint is not None:
            model = PeftModel.from_pretrained(model, adapter_checkpoint, is_trainable=True)
        else:
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                bias="none",
                target_modules=target_modules,
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_cfg)
    finally:
        UnslothGGUFLinear.weight = orig_weight_prop

    if int8_frozen:
        from .int8_ops import convert_frozen_linears_to_int8

        convert_frozen_linears_to_int8(model)

    return model, tokenizer
