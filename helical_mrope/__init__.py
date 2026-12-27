"""Helical M-RoPE 2D+T multimodal synthetic kill-gate package."""

from .layers import (
    ALL_ARMS,
    CausalMultimodalAttentionArm,
    SlotEMANoveltyGate,
    apply_rotary,
    build_2dt_coords,
    flash_spiral_sdpa,
    parallel_ema_scan,
    sequential_ema_reference,
)
from .models import ToyMultimodalTransformer
from .mrope_gqa import (
    DEKKER_CONSTANTS,
    HelicalMRoPECache,
    HelicalMRoPEGQA,
    build_block_causal_video_mask,
    build_mrope_axis_indices,
    chunked_ema_prev_scan,
)
from .tasks import (
    BANDPASS_N_CLASSES,
    BANDPASS_VOCAB,
    GRID_H,
    GRID_W,
    OVERWRITE_N_CLASSES,
    OVERWRITE_VOCAB,
    VisualBandpassBatch,
    VisualOverwriteBatch,
    generate_visual_bandpass_batch,
    generate_visual_kv_overwrite_batch,
    generate_visual_skewed_dilution_batch,
)

__all__ = [
    "ALL_ARMS",
    "BANDPASS_N_CLASSES",
    "BANDPASS_VOCAB",
    "CausalMultimodalAttentionArm",
    "DEKKER_CONSTANTS",
    "GRID_H",
    "GRID_W",
    "HelicalMRoPECache",
    "HelicalMRoPEGQA",
    "OVERWRITE_N_CLASSES",
    "OVERWRITE_VOCAB",
    "SlotEMANoveltyGate",
    "ToyMultimodalTransformer",
    "VisualBandpassBatch",
    "VisualOverwriteBatch",
    "apply_rotary",
    "build_2dt_coords",
    "build_block_causal_video_mask",
    "build_mrope_axis_indices",
    "chunked_ema_prev_scan",
    "flash_spiral_sdpa",
    "generate_visual_bandpass_batch",
    "generate_visual_kv_overwrite_batch",
    "generate_visual_skewed_dilution_batch",
    "parallel_ema_scan",
    "sequential_ema_reference",
]
