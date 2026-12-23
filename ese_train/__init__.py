"""ESE-Train: Asymmetric Multi-GPU Double-Buffered Frozen-Expert Streaming MoE Trainer."""

import os

# Activate real Triton GGUF dequant/fused/grouped_mm kernels BEFORE Unsloth is ever imported
# (prevents silent fallback to pure-PyTorch reference dequantization on PyTorch < 2.14).
os.environ.setdefault("UNSLOTH_GGUF_KERNELS", "zoo")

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
    chunked_reinforce_k_loss,
    chunked_sequence_logprob,
    chunked_sft_cross_entropy,
    compute_rpo_dpo_pair_weights,
    vocab_tiled_token_logprobs,
)
from .model_adapter import BaseMoEAdapter, GenericHFMoEAdapter, Qwen4ExpGGUFAdapter
from .fast_kernels import (
    ensure_gguf_triton_kernels,
    get_gguf_kernel_backend_status,
    install_causal_sdpa_fast_path,
    install_fla_fast_kernels,
)
from .int8_ops import (
    INT8FrozenLinear,
    clear_sm75_transpose_cache,
    convert_frozen_linears_to_int8,
    int8_gemm_dequant_triton,
    quantize_rowwise_int8_triton,
)
from .trainer import FP32StateAdamW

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
    "chunked_sft_cross_entropy",
    "chunked_sequence_logprob",
    "chunked_reinforce_k_loss",
    "compute_rpo_dpo_pair_weights",
    "vocab_tiled_token_logprobs",
    "BaseMoEAdapter",
    "GenericHFMoEAdapter",
    "Qwen4ExpGGUFAdapter",
    "ensure_gguf_triton_kernels",
    "get_gguf_kernel_backend_status",
    "install_causal_sdpa_fast_path",
    "install_fla_fast_kernels",
    "INT8FrozenLinear",
    "clear_sm75_transpose_cache",
    "convert_frozen_linears_to_int8",
    "quantize_rowwise_int8_triton",
    "int8_gemm_dequant_triton",
    "FP32StateAdamW",
]
