"""ESE-Train: Asymmetric Multi-GPU Double-Buffered Frozen-Expert Streaming MoE Trainer."""

import os

# Activate real Triton GGUF dequant/fused/grouped_mm kernels BEFORE Unsloth is ever imported
# (prevents silent fallback to pure-PyTorch reference dequantization on PyTorch < 2.14).
os.environ.setdefault("UNSLOTH_GGUF_KERNELS", "zoo")
# Prevent CUDA caching allocator fragmentation on tight 8 GiB consumer GPUs
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

from .hardware import DEFAULT_PROFILE_CACHE, GPUProfile, RigProfile, check_storage_tier, probe_rig, save_rig_profile
from .planner import LayerAssignment, PlacementPlan, StagePlan, plan_placement
from .streamer import FrozenExpertStreamer, StreamStats
from .ckpt_compress import (
    AsyncPinnedCheckpointPool,
    CompressedActivation,
    PinnedOffloadHandle,
    compress_activation,
    decompress_activation,
)
from .layer_major import LayerMajorEngine, StepMetrics, clip_grad_norm_multi_device_
from .loss import (
    RPODPOStats,
    batched_wave_sequence_logprobs,
    batched_wave_sft_head,
    chunked_reinforce_k_loss,
    chunked_sequence_logprob,
    chunked_sft_cross_entropy,
    compute_rpo_dpo_pair_weights,
    vocab_tiled_token_logprobs,
)
from .packing import (
    active_sequence_length,
    bucket_and_trim_microbatches,
    bucket_and_trim_rpo_pairs,
    pack_sft_sequences,
    slice_microbatch_to_len,
    trim_microbatch_padding,
)
from .model_adapter import BaseMoEAdapter, GenericHFMoEAdapter, Qwen4ExpGGUFAdapter
from .fast_kernels import (
    ensure_gguf_triton_kernels,
    get_gguf_kernel_backend_status,
    install_causal_sdpa_fast_path,
    install_fast_gguf_grouped_mm,
    install_fla_fast_kernels,
    install_fused_frozen_moe_recompute_skip,
)
from .int8_ops import (
    INT8FrozenLinear,
    clear_sm75_transpose_cache,
    convert_frozen_linears_to_int8,
    int8_gemm_dequant_triton,
    quantize_rowwise_int8_triton,
)
from .trainer import FP32StateAdamW
from .fusespec import (
    DEFAULT_FUSESPEC_TARGET_SUFFIXES,
    FuseSpecBigramHead,
    FuseSpecConfig,
    FuseSpecHeads,
    FuseSpecMicroVerifier,
    FuseSpecStepStats,
    RowGatedLoRALinear,
    attach_fusespec_row_gated_lora,
    build_fusespec_training_attention_mask,
    export_fusespec_to_gguf,
    fusespec_joint_training_step,
    fusespec_layer_major_step,
    fusespec_row_gate,
    fusespec_select_prefixes_dp,
    fusespec_soft_embeddings,
    iter_fusespec_lora_modules,
    load_gguf_packed_fusespec_on_cpu,
)

__all__ = [
    "DEFAULT_PROFILE_CACHE",
    "GPUProfile",
    "RigProfile",
    "check_storage_tier",
    "probe_rig",
    "save_rig_profile",
    "LayerAssignment",
    "StagePlan",
    "PlacementPlan",
    "plan_placement",
    "FrozenExpertStreamer",
    "StreamStats",
    "AsyncPinnedCheckpointPool",
    "CompressedActivation",
    "PinnedOffloadHandle",
    "compress_activation",
    "decompress_activation",
    "LayerMajorEngine",
    "StepMetrics",
    "clip_grad_norm_multi_device_",
    "RPODPOStats",
    "batched_wave_sft_head",
    "batched_wave_sequence_logprobs",
    "chunked_sft_cross_entropy",
    "chunked_sequence_logprob",
    "chunked_reinforce_k_loss",
    "compute_rpo_dpo_pair_weights",
    "vocab_tiled_token_logprobs",
    "active_sequence_length",
    "slice_microbatch_to_len",
    "trim_microbatch_padding",
    "bucket_and_trim_microbatches",
    "bucket_and_trim_rpo_pairs",
    "pack_sft_sequences",
    "BaseMoEAdapter",
    "GenericHFMoEAdapter",
    "Qwen4ExpGGUFAdapter",
    "ensure_gguf_triton_kernels",
    "get_gguf_kernel_backend_status",
    "install_causal_sdpa_fast_path",
    "install_fast_gguf_grouped_mm",
    "install_fla_fast_kernels",
    "install_fused_frozen_moe_recompute_skip",
    "INT8FrozenLinear",
    "clear_sm75_transpose_cache",
    "convert_frozen_linears_to_int8",
    "quantize_rowwise_int8_triton",
    "int8_gemm_dequant_triton",
    "FP32StateAdamW",
    "DEFAULT_FUSESPEC_TARGET_SUFFIXES",
    "FuseSpecConfig",
    "RowGatedLoRALinear",
    "attach_fusespec_row_gated_lora",
    "iter_fusespec_lora_modules",
    "fusespec_row_gate",
    "FuseSpecBigramHead",
    "FuseSpecMicroVerifier",
    "FuseSpecHeads",
    "FuseSpecStepStats",
    "fusespec_soft_embeddings",
    "fusespec_select_prefixes_dp",
    "build_fusespec_training_attention_mask",
    "fusespec_joint_training_step",
    "fusespec_layer_major_step",
    "export_fusespec_to_gguf",
    "load_gguf_packed_fusespec_on_cpu",
]
