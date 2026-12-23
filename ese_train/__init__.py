"""ESE-Train: Asymmetric Multi-GPU Double-Buffered Frozen-Expert Streaming MoE Trainer."""

from .hardware import DEFAULT_PROFILE_CACHE, GPUProfile, RigProfile, check_storage_tier, probe_rig, save_rig_profile
from .planner import LayerAssignment, PlacementPlan, StagePlan, plan_placement
from .streamer import FrozenExpertStreamer, StreamStats
from .layer_major import LayerMajorEngine, StepMetrics
from .loss import (
    RPODPOStats,
    chunked_reinforce_k_loss,
    chunked_sequence_logprob,
    chunked_sft_cross_entropy,
    compute_rpo_dpo_pair_weights,
)
from .model_adapter import BaseMoEAdapter, GenericHFMoEAdapter, Qwen4ExpGGUFAdapter
from .fast_kernels import install_fla_fast_kernels
from .int8_ops import (
    INT8FrozenLinear,
    convert_frozen_linears_to_int8,
    int8_gemm_dequant_triton,
    quantize_rowwise_int8_triton,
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
    "LayerMajorEngine",
    "StepMetrics",
    "chunked_sft_cross_entropy",
    "chunked_reinforce_k_loss",
    "BaseMoEAdapter",
    "GenericHFMoEAdapter",
    "Qwen4ExpGGUFAdapter",
    "install_fla_fast_kernels",
    "INT8FrozenLinear",
    "convert_frozen_linears_to_int8",
    "quantize_rowwise_int8_triton",
    "int8_gemm_dequant_triton",
]
