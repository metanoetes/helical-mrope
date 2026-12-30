"""Production-ready `HelicalMRoPEGQA` reference module for temporal multimodal VLMs & audio LMs.

Synthesizes all findings from the `$0` local M1 54-model `2D+T` kill-gate and real-stream
camera-jitter audit into a clean, unmodified-FlashAttention (`is_causal=True, enable_gqa=True`)
reference module supporting both `d_head = 128` (Qwen2.5-VL / Qwen3-VL / Llama-3 GQA) and
`d_head = 64` (GLM-5.4 MLA decoupled RoPE slice):

1. **Coarse-Grid (`4×4`) Slot-EMA + Learnable Per-Group Dead-Zone (`tau_k = softplus(beta_k)`):**
   - Spatially pools projected patch probes to `coarse_grid` (default `4×4 = 16` slots; `1×1` for
     1D audio/text) before running causal linear EMA along the frame axis, then pools per-slot
     cosine novelty via smooth RMS to a single frame scalar `g_{f,k}` broadcast to all patches in
     frame `f`.
   - Guarantees **Intra-Frame Identity** (`Delta C == 0` within every frame: undistorted 2D `(H,W)`
     RoPE + exact `R(0) = I` Value identity) and **Global Causal Monotonicity** (`C_m >= C_n`,
     strictly non-positive helical damping everywhere).
   - Immune to H.264 compression, blinking GUI cursors, noisy speech floors, `±6px` handheld shake,
     and smooth camera pan, while retaining sensitivity to localized object moves (`16×` smaller
     recurrent EMA state than fine `16×16` patch slots).
2. **Role-Split KV-Group Floor (from `state_gated_rope/gqa_v21.py`):**
   - Hard-masks `eps_0 == 0.0` (`lambda_0 = 5e-4`) on vault group `hk = 0` so idle frames never
     leak unconditional floor ticks across long horizons, while optionally initializing the last
     KV group as a high-floor wall-clock ruler (`init_eps = 0.85`).
3. **14-Bit Dekker Double-`bf16` Helical Split (`124+4 = 128` or `60+4 = 64`, `0` dead weights):**
   - Preserves all `(H, W)` spatial planes intact, trims only 2 temporal planes for Dekker `(z_hi, z_lo)`
     coordinates (`|Delta logit| <= 2^-15 * lambda_k * C_T`, `~0.02`-nat error at `64k`), with
     `_apply`-preserved `fp32` `inv_freq` and optional shift-invariant `z_anchor` rebasing.
4. **Validated Multimodal Value Modes (`value_mode`):**
   - `"tslice"` (canonical GQA VLM): rotates ONLY the `T` channels of `V` by temporal phase
     `R(Phi_m - Phi_n)`, leaving spatial/content `(H, W)` channels of `V` distortion-free.
   - `"none"` (canonical MLA / GLM-5.4 & step-0 VLM retrofit): unrotated `V`—compatible with MLA
     matrix absorption and zero-disruption pretrained VLM `T`-axis retrofits.
   - `"full"` (optional ablation / 1D audio): rotates all `d_head` Value channels.
5. **Exact Streaming Cache (`HelicalMRoPECache`):**
   - Write-once immutable `(K, V)` cache supporting both live frame-by-frame video/GUI ingestion
     (`step_frame`) and `T = 1` autoregressive text generation (`step_token`), bit/numerically
     equivalent to parallel multi-frame prefill.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    F.scaled_dot_product_attention(
        torch.zeros(1, 2, 1, 4),
        torch.zeros(1, 1, 1, 4),
        torch.zeros(1, 1, 1, 4),
        enable_gqa=True,
    )
    HAS_SDPA_GQA = True
except TypeError:
    HAS_SDPA_GQA = False

try:
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention
    HAS_FLEX_ATTENTION = True
except Exception:
    BlockMask = Any  # type: ignore[misc,assignment]
    create_block_mask = None  # type: ignore[assignment]
    flex_attention = None  # type: ignore[assignment]
    HAS_FLEX_ATTENTION = False

_FLEX_BLOCK_MASK_CACHE: Dict[Tuple[str, Optional[int], int, int, int, int], Any] = {}
_COMPILED_FLEX_ATTN: Optional[Any] = None
USE_FLEX_ATTENTION: bool = True
FORCE_REPEAT_KV_FOR_SDPA: bool = False


def _parse_torch_version_xy(version_str: str) -> Tuple[int, int]:
    parts = version_str.split("+", 1)[0].split(".")
    try:
        return int(parts[0]), int(parts[1])
    except Exception:
        return (0, 0)


# PyTorch 2.5.x Inductor `flex_attention(..., enable_gqa=True)` backward silently
# corrupts gradients (~2.3x norm blowup and sign flips) when fused with 0 graph breaks.
_TORCH_VERSION_XY: Tuple[int, int] = _parse_torch_version_xy(torch.__version__)
_FLEX_BACKWARD_GQA_SAFE: bool = _TORCH_VERSION_XY >= (2, 6)


def _flex_attn_safe_for_qkv(q: torch.Tensor, k: torch.Tensor) -> bool:
    if torch.is_grad_enabled() and (q.shape[1] != k.shape[1]) and (not _FLEX_BACKWARD_GQA_SAFE):
        return False
    return True


@torch.compiler.disable
def _build_flex_block_mask_eager(
    T: int,
    P: int,
    w_frames: int,
    sink_frames: int,
    device: torch.device,
) -> Any:
    p_i = int(P)
    w_i = int(w_frames)
    s_i = int(sink_frames)
    if s_i > 0:
        def mask_mod(b, h, q_idx, kv_idx):
            q_f = q_idx // p_i
            k_f = kv_idx // p_i
            return (q_idx >= kv_idx) & ((k_f < s_i) | ((q_f - k_f) < w_i))
    else:
        def mask_mod(b, h, q_idx, kv_idx):
            q_f = q_idx // p_i
            k_f = kv_idx // p_i
            return (q_idx >= kv_idx) & ((q_f - k_f) < w_i)
    return create_block_mask(mask_mod, B=None, H=None, Q_LEN=int(T), KV_LEN=int(T), device=device)


def prewarm_flex_block_masks(
    n_frames: int,
    P: int,
    window_specs: Tuple[Tuple[int, int], ...],
    device: torch.device,
) -> None:
    """Pre-build FlexAttention BlockMasks outside torch.compile for zero-graph-break compiled execution."""
    if not (USE_FLEX_ATTENTION and HAS_FLEX_ATTENTION and device.type == "cuda"):
        return
    T = int(n_frames) * int(P)
    if T < 128 or (T % 128 != 0):
        return
    for w_frames, sink_frames in window_specs:
        _get_flex_block_mask(T, P, w_frames, sink_frames, device)


def _get_flex_block_mask(
    T: int,
    P: int,
    w_frames: int,
    sink_frames: int,
    device: torch.device,
) -> Any:
    dev_idx = (
        torch.cuda.current_device()
        if (device.type == "cuda" and device.index is None)
        else device.index
    )
    key = (device.type, dev_idx, int(T), int(P), int(w_frames), int(sink_frames))
    bm = _FLEX_BLOCK_MASK_CACHE.get(key)
    if bm is None:
        bm = _build_flex_block_mask_eager(T, P, w_frames, sink_frames, device)
        _FLEX_BLOCK_MASK_CACHE[key] = bm
    return bm


def _gqa_frame_window_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    n_frames: int,
    P: int,
    w_frames: int,
    sink_frames: int = 0,
    fallback_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused O(T*W) FlexAttention sliding-window / Sink+Window on CUDA (exact fallback on CPU/MPS)."""
    global _COMPILED_FLEX_ATTN
    T = q.shape[2]
    # FlexAttention requires CUDA + multiples-friendly sequence lengths (T >= 128 on H100)
    if (
        USE_FLEX_ATTENTION
        and HAS_FLEX_ATTENTION
        and q.is_cuda
        and T >= 128
        and (T % 128 == 0)
        and _flex_attn_safe_for_qkv(q, k)
    ):
        # Inside torch.compile(model) (all Phase 1-3 training runs): fuse flex_attention directly into the graph!
        if torch.compiler.is_compiling():
            bm = _get_flex_block_mask(T, P, w_frames, sink_frames, q.device)
            return flex_attention(q, k, v, block_mask=bm, enable_gqa=(q.shape[1] != k.shape[1]))
        # In eager mode, use FlexAttention only at very long T (>= 16384, e.g. 256x256 96f/144f) with dynamic=False
        # to avoid PyTorch 2.5.1 symbolic-batch lowering crashes across varying eval batch sizes; for T < 16384,
        # CUTLASS EfficientAttention via _gqa_sdpa is O(1)-memory and zero-compile-latency!
        if T >= 16384:
            bm = _get_flex_block_mask(T, P, w_frames, sink_frames, q.device)
            if _COMPILED_FLEX_ATTN is None:
                _COMPILED_FLEX_ATTN = torch.compile(flex_attention, dynamic=False)
            return _COMPILED_FLEX_ATTN(q, k, v, block_mask=bm, enable_gqa=(q.shape[1] != k.shape[1]))

    if fallback_mask is None:
        idx = torch.arange(T, device=q.device)
        fid = torch.arange(n_frames, device=q.device).repeat_interleave(P)
        causal = idx.unsqueeze(1) >= idx.unsqueeze(0)
        f_diff = fid.unsqueeze(1) - fid.unsqueeze(0)
        if sink_frames > 0:
            fallback_mask = causal & ((fid.unsqueeze(0) < sink_frames) | (f_diff < w_frames))
        else:
            fallback_mask = causal & (f_diff < w_frames)
    return _gqa_sdpa(q, k, v, is_causal=False, attn_mask=fallback_mask)


# Exact bf16 anchors matching state_gated_rope/gqa_v21.py and 60+4 Dekker formulation
DEKKER_CONSTANTS: Dict[int, Tuple[float, float, float]] = {
    # d_head: (s_bf16, z_scale = sqrt(d_head)/s_bf16, q_scale = sqrt(d_head / (d_head - 4)))
    128: (4.0, math.sqrt(128.0) / 4.0, math.sqrt(128.0 / 124.0)),
    64: (181.0 / 64.0, 8.0 / (181.0 / 64.0), math.sqrt(64.0 / 60.0)),
}

# Decay-free (lambda=0) 2-channel key-only bias layout (reclaims 1 full temporal RoPE plane!)
DEKKER_2CH_CONSTANTS: Dict[int, Tuple[float, float, float]] = {
    # d_head: (s_bf16, z_scale = sqrt(d_head)/s_bf16, q_scale = sqrt(d_head / (d_head - 2)))
    128: (4.0, math.sqrt(128.0) / 4.0, math.sqrt(128.0 / 126.0)),
    64: (181.0 / 64.0, 8.0 / (181.0 / 64.0), math.sqrt(64.0 / 62.0)),
}


def _gqa_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # On PyTorch 2.5.1 CUDA, enable_gqa=True + attn_mask!=None disables CUTLASS EfficientAttention
    # and falls back to O(Q*KV) Math SDPA. Only use enable_gqa=True on maskless Flash/SDPA paths!
    if HAS_SDPA_GQA and (not FORCE_REPEAT_KV_FOR_SDPA) and (attn_mask is None):
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, is_causal=is_causal, enable_gqa=True
        )
    g = q.shape[1] // k.shape[1]
    if g == 1:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
    return F.scaled_dot_product_attention(
        q,
        k.repeat_interleave(g, dim=1),
        v.repeat_interleave(g, dim=1),
        attn_mask=attn_mask,
        is_causal=is_causal,
    )


def _apply_rotary_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 2D planar rotations across interleaved pairs (2j, 2j+1) in float32, returning x.dtype."""
    orig_dtype = x.dtype
    xf = x.float()
    x_even = xf[..., 0::2]
    x_odd = xf[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack([out_even, out_odd], dim=-1).flatten(-2).to(orig_dtype)


def chunked_ema_prev_scan(
    u: torch.Tensor,
    gammas: torch.Tensor,
    prev_state: Optional[torch.Tensor] = None,
    chunk_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strict causal linear EMA `S_{f-1}` along dim=-2 for `u: (B, Hk, S, F, Dg)` in O(F) memory.

    Supports arbitrary initial `prev_state: (B, Hk, S, Dg)` via exact linear superposition:
      S_{f-1}(u; S_init) = S_{f-1}(u; 0) + gamma^f * S_init.
    """
    B, Hk, S, F_len, Dg = u.shape
    device = u.device
    g_f = gammas.float()  # (Hk,)
    u_f = u.float()

    if F_len == 0:
        last = prev_state.float() if prev_state is not None else torch.zeros((B, Hk, S, Dg), device=device)
        return torch.empty((B, Hk, S, 0, Dg), device=device, dtype=torch.float32), last

    if F_len == 1:
        s0 = prev_state.float() if prev_state is not None else torch.zeros((B, Hk, S, Dg), device=device)
        s_prev = s0.unsqueeze(3)
        g_b = g_f.view(1, Hk, 1, 1)
        last = g_b * s0 + (1.0 - g_b) * u_f[:, :, :, 0, :]
        return s_prev, last

    # Fast 1-chunk path (covers all training horizons F <= chunk_size with a single matmul!)
    if F_len <= chunk_size:
        idx = torch.arange(F_len, device=device, dtype=torch.float32)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        log_g = torch.log(g_f.clamp(min=1e-7))
        strict_mask = (diff > 0).unsqueeze(0)
        intra_L = torch.where(
            strict_mask,
            (1.0 - g_f).view(Hk, 1, 1) * torch.exp(log_g.view(Hk, 1, 1) * (diff - 1.0).clamp(min=0.0).unsqueeze(0)),
            torch.zeros((Hk, F_len, F_len), device=device, dtype=torch.float32),
        )
        # Single batched GEMM: (Hk, F, F) x (B, Hk, S, F, Dg) -> (B, Hk, S, F, Dg)
        u_flat = u_f.permute(1, 0, 2, 3, 4).reshape(Hk, B * S, F_len, Dg)
        s_prev_zero = torch.matmul(intra_L.unsqueeze(1), u_flat).reshape(Hk, B, S, F_len, Dg).permute(1, 0, 2, 3, 4)
        if prev_state is not None:
            init_decay = torch.exp(log_g.view(1, Hk, 1, 1, 1) * idx.view(1, 1, 1, F_len, 1))
            s_prev = s_prev_zero + init_decay * prev_state.float().unsqueeze(3)
        else:
            s_prev = s_prev_zero
        g_b = g_f.view(1, Hk, 1, 1)
        last_state = g_b * s_prev[:, :, :, F_len - 1, :] + (1.0 - g_b) * u_f[:, :, :, F_len - 1, :]
        return s_prev, last_state

    C = min(chunk_size, F_len)
    n_chunks = (F_len + C - 1) // C
    F_pad = n_chunks * C
    u_pad = F.pad(u_f, (0, 0, 0, F_pad - F_len)) if F_pad > F_len else u_f
    u_chunks = u_pad.view(B, Hk, S, n_chunks, C, Dg)

    idx = torch.arange(C, device=device, dtype=torch.float32)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    end_off = (C - 1.0) - idx
    log_g = torch.log(g_f.clamp(min=1e-7))

    w_end = (1.0 - g_f).view(Hk, 1) * torch.exp(log_g.view(Hk, 1) * end_off.view(1, C))
    chunk_ends = torch.einsum("hc,bhsncd->bhsnd", w_end, u_chunks)

    if n_chunks > 1:
        n_idx = torch.arange(n_chunks, device=device, dtype=torch.float32)
        n_diff = n_idx.unsqueeze(1) - n_idx.unsqueeze(0) - 1.0
        inter_mask = (n_idx.unsqueeze(1) > n_idx.unsqueeze(0)).unsqueeze(0)
        g_chunk = (g_f ** C).clamp(min=1e-12)
        inter_L = torch.where(
            inter_mask,
            torch.exp(torch.log(g_chunk).view(Hk, 1, 1) * n_diff.clamp(min=0.0).unsqueeze(0)),
            torch.zeros((Hk, n_chunks, n_chunks), device=device, dtype=torch.float32),
        )
        chunk_init = torch.einsum("hmn,bhsnd->bhsmd", inter_L, chunk_ends)
    else:
        chunk_init = torch.zeros((B, Hk, S, 1, Dg), device=device, dtype=torch.float32)

    strict_mask = (diff > 0).unsqueeze(0)
    intra_L = torch.where(
        strict_mask,
        (1.0 - g_f).view(Hk, 1, 1) * torch.exp(log_g.view(Hk, 1, 1) * (diff - 1.0).clamp(min=0.0).unsqueeze(0)),
        torch.zeros((Hk, C, C), device=device, dtype=torch.float32),
    )
    intra_prev = torch.einsum("hij,bhsnjd->bhsnid", intra_L, u_chunks)

    decay_in = torch.exp(log_g.view(1, Hk, 1, 1, 1, 1) * idx.view(1, 1, 1, 1, C, 1))
    s_prev_zero = (intra_prev + decay_in * chunk_init.unsqueeze(4)).reshape(B, Hk, S, F_pad, Dg)[:, :, :, :F_len, :]

    if prev_state is not None:
        f_idx = torch.arange(F_len, device=device, dtype=torch.float32)
        init_decay = torch.exp(log_g.view(1, Hk, 1, 1, 1) * f_idx.view(1, 1, 1, F_len, 1))
        s_prev = s_prev_zero + init_decay * prev_state.float().unsqueeze(3)
    else:
        s_prev = s_prev_zero

    g_b = g_f.view(1, Hk, 1, 1)
    last_state = g_b * s_prev[:, :, :, F_len - 1, :] + (1.0 - g_b) * u_f[:, :, :, F_len - 1, :]
    return s_prev, last_state


def build_mrope_axis_indices(
    mrope_section: Tuple[int, int, int],
    interleaved: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return pair indices `(t_idx, h_idx, w_idx)` partitioning `0 .. sum(mrope_section) - 1`.

    - `interleaved=True` (Qwen3-VL / GLM-5.4): cycles `(T, H, W)` across the frequency ladder
      until each axis exhausts its quota, distributing high & low frequencies across all 3 axes.
    - `interleaved=False` (Qwen2 / Qwen2.5-VL): contiguous `[T..., H..., W...]`.
    """
    n_t, n_h, n_w = mrope_section
    total = n_t + n_h + n_w
    if not interleaved:
        t_idx = torch.arange(0, n_t, dtype=torch.long)
        h_idx = torch.arange(n_t, n_t + n_h, dtype=torch.long)
        w_idx = torch.arange(n_t + n_h, total, dtype=torch.long)
        return t_idx, h_idx, w_idx

    rem = [n_t, n_h, n_w]
    buckets: Tuple[list[int], list[int], list[int]] = ([], [], [])
    p = 0
    while p < total:
        for ax in (0, 1, 2):
            if rem[ax] > 0:
                buckets[ax].append(p)
                rem[ax] -= 1
                p += 1
    return (
        torch.tensor(buckets[0], dtype=torch.long),
        torch.tensor(buckets[1], dtype=torch.long),
        torch.tensor(buckets[2], dtype=torch.long),
    )


def build_block_causal_video_mask(
    n_frames: int,
    patches_per_frame: int,
    prefix_len: int = 0,
    suffix_len: int = 0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Boolean `(T, T)` mask: causal on text, bidirectional within each video frame, causal across frames."""
    vis_len = n_frames * patches_per_frame
    total = prefix_len + vis_len + suffix_len
    parts = []
    cur = 0
    if prefix_len > 0:
        parts.append(torch.arange(cur, cur + prefix_len, device=device))
        cur += prefix_len
    if n_frames > 0:
        parts.append(torch.arange(cur, cur + n_frames, device=device).repeat_interleave(patches_per_frame))
        cur += n_frames
    if suffix_len > 0:
        parts.append(torch.arange(cur, cur + suffix_len, device=device))
    group_id = torch.cat(parts, dim=0)
    assert group_id.shape[0] == total
    return group_id.unsqueeze(1) >= group_id.unsqueeze(0)


@dataclass
class HelicalMRoPECache:
    """Write-once immutable KV cache + compact O(1) recurrent coarse-slot EMA clock state."""

    k_cache: torch.Tensor       # (B, H_kv, max_seq_len, d_head)
    v_cache: torch.Tensor       # (B, H_kv, max_seq_len, d_head)
    ema_state: torch.Tensor     # (B, H_kv, G_h * G_w, d_gate) float32 (visual coarse slots)
    text_ema_state: torch.Tensor  # (B, H_kv, 1, d_gate) float32 (isolated 1D text/audio EMA state)
    clock_state: torch.Tensor   # (B, H_kv) float32
    seq_len: int = 0
    text_pos: int = 0           # logical 1D M-RoPE position counter (+1/text token, +1/frame)
    z_anchor: Optional[torch.Tensor] = None  # optional (B, H_kv) shift-invariant Dekker rebase anchor

    @classmethod
    def allocate(
        cls,
        batch_size: int,
        max_seq_len: int,
        n_kv_heads: int,
        d_head: int,
        coarse_slots: int,
        d_gate: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "HelicalMRoPECache":
        return cls(
            k_cache=torch.zeros((batch_size, n_kv_heads, max_seq_len, d_head), device=device, dtype=dtype),
            v_cache=torch.zeros((batch_size, n_kv_heads, max_seq_len, d_head), device=device, dtype=dtype),
            ema_state=torch.zeros((batch_size, n_kv_heads, coarse_slots, d_gate), device=device, dtype=torch.float32),
            text_ema_state=torch.zeros((batch_size, n_kv_heads, 1, d_gate), device=device, dtype=torch.float32),
            clock_state=torch.zeros((batch_size, n_kv_heads), device=device, dtype=torch.float32),
            seq_len=0,
            text_pos=0,
            z_anchor=None,
        )


class _HeadRMSNorm(nn.Module):
    """Per-head RMSNorm matching Qwen3-VL `q_norm` / `k_norm` on the `(d_head - 4)` content slice."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms * self.weight.float()).to(orig_dtype)


class HelicalMRoPEGQA(nn.Module):
    """Production reference Grouped-Query Attention with Helical M-RoPE (`coarse4 + per-slot deadzone`).

    Supports:
      - `d_head = 128` (`124 + 4` Dekker double-`bf16`, default `mrope_section=(14, 24, 24)` for Qwen2.5-VL
        or `(22, 20, 20)` with `qk_norm=True` for Qwen3-VL)
      - `d_head = 64`  (`60 + 4`  Dekker double-`bf16`, default `mrope_section=(6, 12, 12)`)
      - `value_mode`: `'tslice'` (canonical GQA), `'none'` (zero-step VLM retrofit), or `'full'` (1D audio)
      - `slot_pool_mode`: `'lse'` (per-slot deadzone before Boltzmann smooth-max, catches localized moves)
        or `'rms'` (legacy post-RMS deadzone ablation)
      - `text_spatial_mode`: `'diagonal'` (Qwen2.5/3-VL `(t,h,w)=(p,p,p)` 1D text parity) or `'center'`
      - `text_clock_mode`: `'fixed'` (+1.0/text token for pretrained VLM parity) or `'ema'` (1D audio/stateful text)
      - `qk_norm`: `True` (Qwen3-VL per-head RMSNorm on `d_head - 4` content channels prior to RoPE & Dekker)
      - `qkv_bias`: `True` (Qwen2.5-VL) or `False` (Qwen3-VL / Llama-3)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_head: int = 128,
        d_gate: int = 32,
        mrope_section: Optional[Tuple[int, int, int]] = None,
        mrope_interleaved: bool = True,
        coarse_grid: Tuple[int, int] = (4, 4),
        rope_base: float = 1_000_000.0,
        value_mode: str = "tslice",
        slot_pool_mode: str = "lse",
        slot_lse_beta: float = 12.0,
        text_spatial_mode: str = "diagonal",
        text_clock_mode: str = "fixed",
        qk_norm: bool = False,
        qk_norm_eps: float = 1e-6,
        qkv_bias: bool = False,
        n_zero_floor_groups: Optional[int] = None,
        has_ruler_group: Optional[bool] = None,
        ruler_window_frames: Optional[int | Tuple[int, ...]] = None,
        max_gamma: float = 0.95,
        init_deadzone: float = 0.06,
        init_ruler_eps: float = 0.85,
        vault_mscale_a: float = 0.1,
        enable_jacobian: bool = False,
        jacobian_eps: float = 1e-4,
        init_jacobian_beta: float = 1.0,
        jacobian_beta_mode: str = "fixed",
        ar_raster_causal: bool = False,
        vault_t_nope: bool = False,
        mem_t_nope: bool = False,
        wallclock_t_coord: bool = False,
        disable_dekker_decay: bool = False,
        dekker_mode: str = "dekker_4ch",
        nope_content_pairs: int = 0,
        multiscale_jacobian_group: Optional[int] = None,
    ) -> None:
        super().__init__()
        if d_head not in DEKKER_CONSTANTS:
            raise ValueError(f"d_head must be in {tuple(DEKKER_CONSTANTS)}, got {d_head}")
        if dekker_mode not in ("dekker_4ch", "key_bias_2ch"):
            raise ValueError(f"dekker_mode must be 'dekker_4ch' or 'key_bias_2ch', got {dekker_mode!r}")
        if dekker_mode == "key_bias_2ch" and not disable_dekker_decay:
            raise ValueError("dekker_mode='key_bias_2ch' requires disable_dekker_decay=True (lambda=0)")
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
        if value_mode not in ("tslice", "none", "full"):
            raise ValueError(f"value_mode must be 'tslice', 'none', or 'full', got {value_mode!r}")
        if slot_pool_mode not in ("lse", "rms", "multiscale_bg", "mean"):
            raise ValueError(f"slot_pool_mode must be 'lse', 'rms', 'multiscale_bg', or 'mean', got {slot_pool_mode!r}")
        if text_spatial_mode not in ("diagonal", "center"):
            raise ValueError(f"text_spatial_mode must be 'diagonal' or 'center', got {text_spatial_mode!r}")
        if text_clock_mode not in ("fixed", "ema"):
            raise ValueError(f"text_clock_mode must be 'fixed' or 'ema', got {text_clock_mode!r}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.gqa_groups = n_heads // n_kv_heads
        self.d_head = d_head
        self.dekker_mode = dekker_mode
        self.dekker_channels = 2 if dekker_mode == "key_bias_2ch" else 4
        self.dekker_sentinel_idx = -2 if self.dekker_channels == 2 else -3
        self.d_qk_content = d_head - self.dekker_channels
        self.n_pairs_content = self.d_qk_content // 2
        self.nope_content_pairs = int(nope_content_pairs)
        if not (0 <= self.nope_content_pairs < self.n_pairs_content):
            raise ValueError(
                f"nope_content_pairs={self.nope_content_pairs} must be in [0, {self.n_pairs_content})"
            )
        self.n_rot_pairs = self.n_pairs_content - self.nope_content_pairs
        self.d_qk_rot = 2 * self.n_rot_pairs
        self.d_gate = d_gate
        self.coarse_grid = coarse_grid
        self.coarse_slots = coarse_grid[0] * coarse_grid[1]
        self.rope_base = rope_base
        self.mrope_interleaved = mrope_interleaved
        self.value_mode = value_mode
        self.slot_pool_mode = slot_pool_mode
        self.slot_lse_beta = float(slot_lse_beta)
        self.text_spatial_mode = text_spatial_mode
        self.text_clock_mode = text_clock_mode
        self.qk_norm = bool(qk_norm)
        self.qkv_bias = qkv_bias
        self.max_gamma = max_gamma
        self.vault_mscale_a = vault_mscale_a
        self.enable_jacobian = bool(enable_jacobian)
        self.jacobian_eps = float(jacobian_eps)
        if jacobian_beta_mode not in ("fixed", "learnable"):
            raise ValueError(f"jacobian_beta_mode must be 'fixed' or 'learnable', got {jacobian_beta_mode!r}")
        self.jacobian_beta_mode = jacobian_beta_mode
        self.init_jacobian_beta = float(init_jacobian_beta)
        self.ar_raster_causal = bool(ar_raster_causal)
        self.vault_t_nope = bool(vault_t_nope)
        self.mem_t_nope = bool(mem_t_nope)
        self.wallclock_t_coord = bool(wallclock_t_coord)
        self.disable_dekker_decay = bool(disable_dekker_decay)
        if multiscale_jacobian_group is not None:
            mg = int(multiscale_jacobian_group)
            if not (0 <= mg < n_kv_heads):
                raise ValueError(f"multiscale_jacobian_group={mg} out of [0, {n_kv_heads})")
            self.multiscale_jacobian_group: Optional[int] = mg
        else:
            self.multiscale_jacobian_group = None

        if mrope_section is None:
            if self.dekker_channels == 2 and self.nope_content_pairs == 1:
                mrope_section = (14, 24, 24) if d_head == 128 else (6, 12, 12)
            elif self.dekker_channels == 2:
                mrope_section = (15, 24, 24) if d_head == 128 else (7, 12, 12)
            else:
                mrope_section = (14, 24, 24) if d_head == 128 else (6, 12, 12)
        if sum(mrope_section) != self.n_rot_pairs:
            raise ValueError(
                f"sum(mrope_section)={sum(mrope_section)} must equal n_rot_pairs={self.n_rot_pairs}"
            )
        self.mrope_section = mrope_section

        consts = DEKKER_2CH_CONSTANTS if self.dekker_channels == 2 else DEKKER_CONSTANTS
        self.s_bf16, self.z_scale, self.q_scale = consts[d_head]

        # Single fused W_qkvu projection (0 dead weights: Q=d_head-4, K=d_head-4, V=d_head, U=d_gate)
        self.q_dim = n_heads * self.d_qk_content
        self.k_dim = n_kv_heads * self.d_qk_content
        self.v_dim = n_kv_heads * d_head
        self.u_dim = n_kv_heads * d_gate
        self.qkvu = nn.Linear(d_model, self.q_dim + self.k_dim + self.v_dim + self.u_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(n_heads * d_head, d_model, bias=False)

        if self.qk_norm:
            self.q_norm: Optional[_HeadRMSNorm] = _HeadRMSNorm(self.d_qk_content, eps=qk_norm_eps)
            self.k_norm: Optional[_HeadRMSNorm] = _HeadRMSNorm(self.d_qk_content, eps=qk_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        # Frequency buffers (strictly preserved in fp32 across .to(bf16) via _apply override)
        inv_freq_content = 1.0 / (
            rope_base ** (torch.arange(0, self.n_rot_pairs, dtype=torch.float32) / float(self.n_rot_pairs))
        )
        inv_freq_full = 1.0 / (
            rope_base ** (torch.arange(0, d_head // 2, dtype=torch.float32) / float(d_head // 2))
        )
        t_idx, h_idx, w_idx = build_mrope_axis_indices(mrope_section, interleaved=mrope_interleaved)

        self.register_buffer("inv_freq_content", inv_freq_content, persistent=False)
        self.register_buffer("inv_freq_full", inv_freq_full, persistent=False)
        self.register_buffer("t_pair_idx", t_idx, persistent=False)
        self.register_buffer("h_pair_idx", h_idx, persistent=False)
        self.register_buffer("w_pair_idx", w_idx, persistent=False)
        # Contiguous inverse permutation for scatter-free Inductor-fused M-RoPE angle assembly
        concat_order = torch.cat([t_idx, h_idx, w_idx], dim=0)
        self.register_buffer("mrope_inv_perm", torch.argsort(concat_order), persistent=False)
        vt_mask = torch.ones((1, n_kv_heads, 1), dtype=torch.float32)
        if self.mem_t_nope:
            n_rul_init = (
                len(ruler_window_frames)
                if isinstance(ruler_window_frames, (tuple, list))
                else (1 if ruler_window_frames is not None else 0)
            )
            n_mem_init = max(0, n_kv_heads - n_rul_init)
            if n_mem_init > 0:
                vt_mask[0, :n_mem_init, 0] = 0.0
        elif self.vault_t_nope:
            vt_mask[0, 0, 0] = 0.0
        self.register_buffer("vault_t_mask", vt_mask, persistent=False)
        # Zero-recompile fp32 buffer for log-linear Jacobian epsilon annealing under torch.compile
        self.register_buffer("jacobian_eps_buf", torch.tensor(float(jacobian_eps), dtype=torch.float32), persistent=False)
        # Channel indices (2j, 2j+1) for T-slice Value rotation
        t_ch = torch.stack([2 * t_idx, 2 * t_idx + 1], dim=-1).reshape(-1)
        self.register_buffer("t_val_ch_idx", t_ch, persistent=False)

        # Causal EMA decay gamma_k per KV group (multi-timescale)
        if n_kv_heads == 1:
            init_g = torch.tensor([0.65], dtype=torch.float32)
        else:
            init_g = torch.linspace(0.35, min(0.90, max_gamma * 0.95), steps=n_kv_heads, dtype=torch.float32)
        scaled_g = (init_g / max_gamma).clamp(1e-3, 1.0 - 1e-3)
        self.gamma_logit = nn.Parameter(torch.log(scaled_g / (1.0 - scaled_g)))

        # Sensitivity kappa_k = softplus(alpha_k)
        target_kappa = math.atanh(0.65) / 0.50
        init_alpha = math.log(math.exp(target_kappa) - 1.0)
        self.alpha = nn.Parameter(torch.full((n_kv_heads,), init_alpha, dtype=torch.float32))

        # Audit-discovered learnable per-KV-group dead-zone tau_k = softplus(deadzone_beta_k)
        dz_clamped = max(1e-4, float(init_deadzone))
        init_dz_beta = math.log(math.expm1(dz_clamped))
        self.deadzone_beta = nn.Parameter(torch.full((n_kv_heads,), init_dz_beta, dtype=torch.float32))

        # Role-split per-KV-group floor: hard-mask eps_0.. == 0 on vault/memory groups
        if n_zero_floor_groups is None:
            n_zero_floor_groups = 1 if n_kv_heads >= 2 else 0
        if not (0 <= n_zero_floor_groups <= n_kv_heads):
            raise ValueError(f"n_zero_floor_groups={n_zero_floor_groups} out of [0, {n_kv_heads}]")
        self.n_zero_floor_groups = n_zero_floor_groups
        n_active_floor = n_kv_heads - n_zero_floor_groups

        if has_ruler_group is None:
            self.has_ruler_group = n_active_floor >= 2
        else:
            self.has_ruler_group = bool(has_ruler_group)
            if self.has_ruler_group and n_active_floor < 1:
                raise ValueError("has_ruler_group=True requires at least 1 active-floor KV group (n_zero_floor_groups < n_kv_heads)")

        if ruler_window_frames is not None:
            if isinstance(ruler_window_frames, (tuple, list)):
                rw_tuple = tuple(int(w) for w in ruler_window_frames)
            else:
                rw_tuple = (int(ruler_window_frames),)
            if len(rw_tuple) == 0 or any(w < 1 for w in rw_tuple):
                raise ValueError(f"ruler_window_frames entries must be >= 1, got {ruler_window_frames}")
            if not self.has_ruler_group:
                raise ValueError("ruler_window_frames requires has_ruler_group=True")
            if len(rw_tuple) > n_active_floor:
                raise ValueError(
                    f"len(ruler_window_frames)={len(rw_tuple)} exceeds active floor groups {n_active_floor}"
                )
            self.ruler_window_tuple: Optional[Tuple[int, ...]] = rw_tuple
            self.ruler_window_frames: Optional[int] = rw_tuple[-1]
            self.n_ruler_groups = len(rw_tuple)
        else:
            self.ruler_window_tuple = None
            self.ruler_window_frames = None
            self.n_ruler_groups = 1 if self.has_ruler_group else 0

        if n_active_floor > 0:
            eps_init = torch.full((n_active_floor,), 0.05, dtype=torch.float32)
            if self.has_ruler_group and self.n_ruler_groups > 0:
                eps_init[-self.n_ruler_groups :] = min(0.98, max(0.05, init_ruler_eps))
            self.eps_logit = nn.Parameter(torch.log(eps_init / (1.0 - eps_init)))
        else:
            self.register_parameter("eps_logit", None)

        # Helical damping lambda_k = softplus(spiral_eta_k): vault group starts ultra-gentle (5e-4)
        if self.disable_dekker_decay:
            self.register_parameter("spiral_eta", None)
        else:
            if n_kv_heads == 1:
                init_lams = torch.tensor([5e-4], dtype=torch.float32)
            else:
                init_lams = torch.logspace(math.log10(5e-4), math.log10(3e-2), steps=n_kv_heads, dtype=torch.float32)
                if n_zero_floor_groups > 0:
                    init_lams[:1] = 5e-4
            self.spiral_eta = nn.Parameter(torch.log(torch.expm1(init_lams)))

        # Optional Change-of-Variables Jacobian Measure `b_n = beta_k * log(g_n + eps)` absorbed
        # FREE into the existing 4 Dekker channels (0 extra dims, 0 extra FLOPs, unmodified FA3!).
        # Dedicated local ruler KV group (last KV group when has_ruler_group=True) stays beta=0.
        if self.enable_jacobian and self.jacobian_beta_mode == "learnable":
            # Parameterize beta_k = 2.0 * sigmoid(jac_logit_k) in (0, 2), init at init_jacobian_beta
            p_j = min(max(float(init_jacobian_beta) / 2.0, 1e-3), 1.0 - 1e-3)
            self.jac_logit = nn.Parameter(torch.full((n_kv_heads,), math.log(p_j / (1.0 - p_j)), dtype=torch.float32))
        else:
            self.register_parameter("jac_logit", None)

        # Optional zero-retrain causal vault_mscale (off by default; power=1.0 unsquared, power=2.0 YaRN-squared)
        self._vault_mscale_enabled = False
        self._vault_mscale_orig_len = 4096
        self._vault_mscale_power = 1.0

    def _apply(self, fn):
        super()._apply(fn)
        # Preserve fp32 rotary frequency & Jacobian eps buffer precision across .to(torch.bfloat16)
        self.inv_freq_content = self.inv_freq_content.float()
        self.inv_freq_full = self.inv_freq_full.float()
        self.vault_t_mask = self.vault_t_mask.float()
        self.jacobian_eps_buf = self.jacobian_eps_buf.float()
        return self

    def set_vault_mscale(
        self,
        enabled: bool,
        orig_max_len: int = 4096,
        coeff: Optional[float] = None,
        power: float = 1.0,
    ) -> None:
        self._vault_mscale_enabled = bool(enabled)
        self._vault_mscale_orig_len = max(1, int(orig_max_len))
        if coeff is not None:
            self.vault_mscale_a = float(coeff)
        if float(power) <= 0.0:
            raise ValueError(f"power must be > 0, got {power}")
        self._vault_mscale_power = float(power)

    def get_gammas(self) -> torch.Tensor:
        return self.max_gamma * torch.sigmoid(self.gamma_logit.float())

    def get_deadzones(self) -> torch.Tensor:
        return F.softplus(self.deadzone_beta.float())

    def get_floors(self) -> torch.Tensor:
        if self.n_zero_floor_groups == self.n_kv_heads:
            return torch.zeros(self.n_kv_heads, device=self.gamma_logit.device, dtype=torch.float32)
        assert self.eps_logit is not None
        active = torch.sigmoid(self.eps_logit.float())
        if self.n_zero_floor_groups == 0:
            return active
        zeros = torch.zeros(self.n_zero_floor_groups, device=active.device, dtype=torch.float32)
        return torch.cat([zeros, active], dim=0)

    def get_lambdas(self) -> torch.Tensor:
        if self.disable_dekker_decay or self.spiral_eta is None:
            return torch.zeros(self.n_kv_heads, device=self.gamma_logit.device, dtype=torch.float32)
        return F.softplus(self.spiral_eta.float())

    def set_jacobian_eps(self, eps: float) -> None:
        """Update Jacobian smoothing epsilon in-place (zero torch.compile recompiles during annealing)."""
        if float(eps) <= 0.0:
            raise ValueError(f"jacobian_eps must be > 0, got {eps}")
        self.jacobian_eps = float(eps)
        self.jacobian_eps_buf.fill_(float(eps))

    def get_jacobian_betas(self) -> torch.Tensor:
        """Per-KV-group Jacobian strength `beta_k` (exact Riemannian `1.0` when fixed; 0 on ruler)."""
        if not self.enable_jacobian:
            return torch.zeros(self.n_kv_heads, device=self.gamma_logit.device, dtype=torch.float32)
        if self.jacobian_beta_mode == "fixed" or self.jac_logit is None:
            betas = torch.full(
                (self.n_kv_heads,), self.init_jacobian_beta, device=self.gamma_logit.device, dtype=torch.float32
            )
        else:
            betas = 2.0 * torch.sigmoid(self.jac_logit.float())
        if self.has_ruler_group and self.n_ruler_groups > 0:
            mask = torch.ones_like(betas)
            mask[-self.n_ruler_groups :] = 0.0
            betas = betas * mask
        return betas

    def allocate_cache(
        self,
        batch_size: int,
        max_seq_len: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> HelicalMRoPECache:
        dev = device or self.qkvu.weight.device
        dt = dtype or self.qkvu.weight.dtype
        return HelicalMRoPECache.allocate(
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            n_kv_heads=self.n_kv_heads,
            d_head=self.d_head,
            coarse_slots=self.coarse_slots,
            d_gate=self.d_gate,
            device=dev,
            dtype=dt,
        )

    def _pool_visual_u_to_coarse(
        self,
        u_vis: torch.Tensor,
        n_frames: int,
        grid_hw: Tuple[int, int],
    ) -> torch.Tensor:
        """Pool visual probe vectors `(B, F*H_p*W_p, H_kv*D_g)` -> `(B, H_kv, G_h*G_w, F, D_g)` L2-normalized."""
        B = u_vis.shape[0]
        H_p, W_p = grid_hw
        G_h, G_w = self.coarse_grid
        Hk, Dg = self.n_kv_heads, self.d_gate
        # (B, F, H_p, W_p, Hk*Dg) -> (B*F, Hk*Dg, H_p, W_p)
        uf = u_vis.reshape(B * n_frames, H_p, W_p, Hk * Dg).permute(0, 3, 1, 2).float()
        if (H_p, W_p) != (G_h, G_w):
            uf = F.adaptive_avg_pool2d(uf, (G_h, G_w))
        # (B, F, Hk, Dg, S) -> (B, Hk, S, F, Dg)
        u_coarse = uf.reshape(B, n_frames, Hk, Dg, self.coarse_slots).permute(0, 2, 4, 1, 3).contiguous()
        return F.normalize(u_coarse, p=2.0, dim=-1, eps=1e-8)

    def _compute_frame_ticks(
        self,
        u_vis: torch.Tensor,
        n_frames: int,
        grid_hw: Tuple[int, int],
        prev_ema: Optional[torch.Tensor] = None,
        return_patch_g: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Compute frame-level ticks `g_frame: (B, H_kv, F)`, `last_ema: (B, H_kv, S, D_g)`, and
        optionally strictly patch-causal `g_patch: (B, H_kv, F*P)` comparing each token ONLY against
        the completed prior-frame EMA state `S_{f-1, slot(p)}` (zero intra-frame future leak!)."""
        B = u_vis.shape[0]
        H_p, W_p = grid_hw
        G_h, G_w = self.coarse_grid
        Hk, Dg = self.n_kv_heads, self.d_gate
        u_coarse = self._pool_visual_u_to_coarse(u_vis, n_frames, grid_hw)
        gammas = self.get_gammas()
        s_prev, last_ema = chunked_ema_prev_scan(u_coarse, gammas, prev_state=prev_ema)

        # Smooth soft-norm cosine novelty per coarse slot
        s_norm = torch.sqrt(s_prev.pow(2).sum(dim=-1) + 1e-6)
        cos_sim = (u_coarse * s_prev).sum(dim=-1) / s_norm  # (B, Hk, S, F)
        nu_slot = (1.0 - cos_sim).clamp(min=0.0, max=2.0)

        tau = self.get_deadzones().view(1, self.n_kv_heads, 1)
        kappa = F.softplus(self.alpha.float()).view(1, self.n_kv_heads, 1)
        if self.slot_pool_mode == "multiscale_bg":
            # Max-shifted exact zero-excluded Boltzmann smooth-max (algebraically identical to expm1, overflow-free)
            excess = F.relu(nu_slot - tau.unsqueeze(2))  # (B, Hk, S, F)
            z = self.slot_lse_beta * excess
            m = z.max(dim=2, keepdim=True).values
            w = torch.exp(z - m) - torch.exp(-m)  # strictly in [0, 1], exact 0 at excess == 0
            eff_frame = (w * excess).sum(dim=2) / (w.sum(dim=2) + 1e-6)
        elif self.slot_pool_mode == "lse":
            excess = F.relu(nu_slot - tau.unsqueeze(2))  # (B, Hk, S, F)
            weights = F.softmax(self.slot_lse_beta * excess, dim=2)
            eff_frame = (weights * excess).sum(dim=2)  # (B, Hk, F)
        elif self.slot_pool_mode == "mean":
            # Exact 1/K FPS-linear pooling: scales linearly with changed_frac instead of sqrt(changed_frac)
            eff_frame = F.relu(nu_slot - tau.unsqueeze(2)).mean(dim=2)  # (B, Hk, F)
        else:
            eps_rms = 1e-4
            nu_frame = torch.sqrt(nu_slot.pow(2).mean(dim=2) + eps_rms * eps_rms) - eps_rms  # (B, Hk, F)
            eff_frame = F.relu(nu_frame - tau)

        g_raw = torch.tanh(kappa * eff_frame)
        floors = self.get_floors().view(1, self.n_kv_heads, 1)
        g_frame = floors + (1.0 - floors) * g_raw

        g_patch: Optional[torch.Tensor] = None
        if return_patch_g:
            if (H_p, W_p) == (G_h, G_w):
                # Exact patch-matched EMA (zero coarse-to-fine mismatch on static textured patches!)
                nu_p = nu_slot.transpose(2, 3).reshape(B, Hk, n_frames * H_p * W_p)
            else:
                # Fallback when coarse_grid != grid_hw (note: set coarse_grid == grid_hw for exact static zero!)
                u_tok = u_vis.reshape(B, n_frames, H_p, W_p, Hk, Dg).permute(0, 4, 1, 2, 3, 5).float()
                u_tok = F.normalize(u_tok, p=2.0, dim=-1, eps=1e-8)
                s_hat = s_prev / torch.sqrt(s_prev.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                s_grid = s_hat.view(B * Hk, G_h, G_w, n_frames, Dg).permute(0, 3, 4, 1, 2).reshape(B * Hk * n_frames, Dg, G_h, G_w)
                s_up = F.interpolate(s_grid, size=(H_p, W_p), mode="nearest")
                s_up = s_up.view(B, Hk, n_frames, Dg, H_p, W_p).permute(0, 1, 2, 4, 5, 3)
                cos_p = (u_tok * s_up).sum(dim=-1)
                nu_p = (1.0 - cos_p).clamp(min=0.0, max=2.0).reshape(B, Hk, n_frames * H_p * W_p)
            ex_p = F.relu(nu_p - tau)
            g_p_raw = torch.tanh(kappa * ex_p)
            g_patch = floors + (1.0 - floors) * g_p_raw

        return g_frame, last_ema, g_patch

    def _compute_1d_text_ticks(
        self,
        u_txt: torch.Tensor,
        prev_text_ema: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute per-token ticks `(B, H_kv, T_txt)` using isolated 1D `text_ema_state` `(B, H_kv, 1, D_g)`."""
        B, T_txt, _ = u_txt.shape
        Hk, Dg = self.n_kv_heads, self.d_gate
        if self.text_clock_mode == "fixed":
            g = torch.ones((B, Hk, T_txt), device=u_txt.device, dtype=torch.float32)
            last_ema = (
                prev_text_ema.float()
                if prev_text_ema is not None
                else torch.zeros((B, Hk, 1, Dg), device=u_txt.device, dtype=torch.float32)
            )
            return g, last_ema

        # `ema` mode (1D streaming speech audio or stateful text): strictly isolated from visual slots!
        u_1d = F.normalize(u_txt.reshape(B, T_txt, Hk, Dg).permute(0, 2, 1, 3).float(), p=2.0, dim=-1, eps=1e-8)
        u_s = u_1d.unsqueeze(2)  # (B, Hk, 1, T_txt, Dg)
        gammas = self.get_gammas()
        s_prev, last_s0 = chunked_ema_prev_scan(u_s, gammas, prev_state=prev_text_ema)
        s_norm = torch.sqrt(s_prev.pow(2).sum(dim=-1) + 1e-6)
        cos_sim = (u_s * s_prev).sum(dim=-1) / s_norm
        nu = (1.0 - cos_sim).clamp(min=0.0, max=2.0).squeeze(2)  # (B, Hk, T_txt)

        tau = self.get_deadzones().view(1, Hk, 1)
        kappa = F.softplus(self.alpha.float()).view(1, Hk, 1)
        g_raw = torch.tanh(kappa * F.relu(nu - tau))
        floors = self.get_floors().view(1, Hk, 1)
        g = floors + (1.0 - floors) * g_raw
        return g, last_s0

    def _assemble_mrope_cos_sin(
        self,
        clock_t: torch.Tensor,
        h_pos: torch.Tensor,
        w_pos: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build `(cos, sin)` of shape `(B, H_kv, T, n_pairs_content)` using scatter-free Inductor-friendly ops.

        Computes spatial `(H, W)` cosines/sines ONCE on `(1, 1, T, n_hw)` (when 1D `h_pos`/`w_pos`)
        instead of redundantly across `B * H_kv`!
        """
        B, Hk, T = clock_t.shape
        ct = clock_t * self.vault_t_mask if (self.vault_t_nope or self.mem_t_nope) else clock_t
        freq_t = self.inv_freq_content.index_select(0, self.t_pair_idx).view(1, 1, 1, -1)
        freq_h = self.inv_freq_content.index_select(0, self.h_pair_idx).view(1, 1, 1, -1)
        freq_w = self.inv_freq_content.index_select(0, self.w_pair_idx).view(1, 1, 1, -1)

        ang_t = ct.unsqueeze(-1) * freq_t
        cos_t, sin_t = torch.cos(ang_t), torch.sin(ang_t)

        if h_pos.dim() == 1 and w_pos.dim() == 1:
            ang_h = h_pos.float().view(1, 1, T, 1) * freq_h
            ang_w = w_pos.float().view(1, 1, T, 1) * freq_w
            cos_h = torch.cos(ang_h).expand(B, Hk, T, -1)
            sin_h = torch.sin(ang_h).expand(B, Hk, T, -1)
            cos_w = torch.cos(ang_w).expand(B, Hk, T, -1)
            sin_w = torch.sin(ang_w).expand(B, Hk, T, -1)
        else:
            hp = h_pos.unsqueeze(0).expand(B, -1) if h_pos.dim() == 1 else h_pos
            wp = w_pos.unsqueeze(0).expand(B, -1) if w_pos.dim() == 1 else w_pos
            ang_h = hp.float().view(B, 1, T, 1) * freq_h
            ang_w = wp.float().view(B, 1, T, 1) * freq_w
            cos_h = torch.cos(ang_h).expand(B, Hk, T, -1)
            sin_h = torch.sin(ang_h).expand(B, Hk, T, -1)
            cos_w = torch.cos(ang_w).expand(B, Hk, T, -1)
            sin_w = torch.sin(ang_w).expand(B, Hk, T, -1)

        cos = torch.cat([cos_t, cos_h, cos_w], dim=-1).index_select(-1, self.mrope_inv_perm)
        sin = torch.cat([sin_t, sin_h, sin_w], dim=-1).index_select(-1, self.mrope_inv_perm)
        return cos, sin

    def _assemble_dekker_qk_and_rotate_v(
        self,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        clock_kv: torch.Tensor,
        h_pos: torch.Tensor,
        w_pos: torch.Tensor,
        z_anchor: Optional[torch.Tensor] = None,
        token_positions: Optional[torch.Tensor] = None,
        key_jacobian_bias: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Rotate Q/K with M-RoPE, append 4-ch 14-bit Dekker helical coords (+ optional free key-only
        Jacobian dwell-measure bias `b_n = beta_k * log(g_n + eps)`), and rotate V per `value_mode`."""
        B, T = q_raw.shape[0], q_raw.shape[2]
        dtype = q_raw.dtype
        Hk = self.n_kv_heads
        G = self.gqa_groups

        cos_kv, sin_kv = self._assemble_mrope_cos_sin(clock_kv, h_pos, w_pos)
        # Broadcast cos_kv/sin_kv across G query heads without materializing repeat_interleave copies!
        if self.nope_content_pairs == 0:
            q_rot = (
                _apply_rotary_interleaved(
                    q_raw.view(B, Hk, G, T, self.d_qk_content),
                    cos_kv.unsqueeze(2),
                    sin_kv.unsqueeze(2),
                ).reshape(B, self.n_heads, T, self.d_qk_content)
                * self.q_scale
            )
            k_rot = _apply_rotary_interleaved(k_raw, cos_kv, sin_kv)
        else:
            d_r = self.d_qk_rot
            q_r_in = q_raw[..., :d_r].view(B, Hk, G, T, d_r)
            q_r_out = _apply_rotary_interleaved(q_r_in, cos_kv.unsqueeze(2), sin_kv.unsqueeze(2)).reshape(
                B, self.n_heads, T, d_r
            )
            q_rot = torch.cat([q_r_out, q_raw[..., d_r:]], dim=-1) * self.q_scale
            k_r_out = _apply_rotary_interleaved(k_raw[..., :d_r], cos_kv, sin_kv)
            k_rot = torch.cat([k_r_out, k_raw[..., d_r:]], dim=-1)

        # Optional zero-retrain causal vault_mscale on vault group rotary Q channels only
        if self._vault_mscale_enabled and self.n_zero_floor_groups > 0 and token_positions is not None:
            pos_f = token_positions.float().to(q_rot.device)
            ratio = (pos_f + 1.0) / float(self._vault_mscale_orig_len)
            mscale = (1.0 + self.vault_mscale_a * torch.log(ratio.clamp(min=1.0))).pow(self._vault_mscale_power).view(1, 1, T, 1)
            q_rot = q_rot.clone()
            q_rot[:, : self.n_zero_floor_groups * G, :, :] = (
                q_rot[:, : self.n_zero_floor_groups * G, :, :].float() * mscale
            ).to(dtype)

        if self.dekker_channels == 2:
            # Decay-free (lambda=0) 2-channel 14-bit Dekker key-only bias on channels [d_head-2 : d_head]:
            #   q: [s, s],   k: [bk_hi, bk_lo]  where bk = b_n * z_scale
            # Exact dot product / sqrt(D) = b_n with ZERO dead query channels (+1 temporal RoPE plane reclaimed!)
            if key_jacobian_bias is not None:
                bk_full = key_jacobian_bias.float() * self.z_scale
            else:
                bk_full = torch.zeros_like(clock_kv)
            if dtype == torch.bfloat16:
                bk_det = bk_full.detach()
                bk_hi_val = bk_det.to(torch.bfloat16)
                bk_lo = (bk_det - bk_hi_val.float()).to(torch.bfloat16)
                bk_hi = (bk_hi_val.float() + (bk_full - bk_det)).to(torch.bfloat16)
            else:
                bk_hi = bk_full.to(dtype)
                bk_lo = (bk_full.detach() - bk_hi.detach().float()).to(dtype)
            s_const = torch.full_like(bk_hi, self.s_bf16)
            k_dek = torch.stack([bk_hi, bk_lo], dim=-1)  # (B, Hk, T, 2)
            q_dek = torch.stack([s_const, s_const], dim=-1).unsqueeze(2).expand(B, Hk, G, T, 2).reshape(
                B, self.n_heads, T, 2
            )
        else:
            # 14-bit Dekker double-bf16 helical coordinate split on channels [d_head-4 : d_head]:
            #   q: [-zq_hi, s, -zq_lo, s]  where zq = (lam * (C_m - anchor)) * z_scale
            #   k: [s, zk_hi, s, zk_lo]    where zk = (lam * (C_n - anchor) + b_n) * z_scale
            # Exact dot product / sqrt(D) = -lam * (C_m - C_n) + b_n with ZERO extra channels or FLOPs!
            lam = self.get_lambdas().view(1, Hk, 1)
            c_shifted = clock_kv if z_anchor is None else (clock_kv - z_anchor.view(B, Hk, 1))
            zq_full = (lam * c_shifted) * self.z_scale  # (B, Hk, T) fp32
            if key_jacobian_bias is not None:
                zk_full = (lam * c_shifted + key_jacobian_bias.float()) * self.z_scale
            else:
                zk_full = zq_full

            if dtype == torch.bfloat16:
                zq_det = zq_full.detach()
                zq_hi_val = zq_det.to(torch.bfloat16)
                zq_lo = (zq_det - zq_hi_val.float()).to(torch.bfloat16)
                zq_hi = (zq_hi_val.float() + (zq_full - zq_det)).to(torch.bfloat16)

                zk_det = zk_full.detach()
                zk_hi_val = zk_det.to(torch.bfloat16)
                zk_lo = (zk_det - zk_hi_val.float()).to(torch.bfloat16)
                zk_hi = (zk_hi_val.float() + (zk_full - zk_det)).to(torch.bfloat16)
            else:
                zq_hi = zq_full.to(dtype)
                zq_lo = (zq_full.detach() - zq_hi.detach().float()).to(dtype)
                zk_hi = zk_full.to(dtype)
                zk_lo = (zk_full.detach() - zk_hi.detach().float()).to(dtype)

            s_const = torch.full_like(zq_hi, self.s_bf16)
            k_dek = torch.stack([s_const, zk_hi, s_const, zk_lo], dim=-1)  # (B, Hk, T, 4)
            q_dek_kv = torch.stack([-zq_hi, s_const, -zq_lo, s_const], dim=-1)  # (B, Hk, T, 4)
            q_dek = q_dek_kv.unsqueeze(2).expand(B, Hk, G, T, 4).reshape(B, self.n_heads, T, 4)

        q_full = torch.cat([q_rot, q_dek], dim=-1)  # (B, H_q, T, d_head)
        k_full = torch.cat([k_rot, k_dek], dim=-1)  # (B, H_kv, T, d_head)

        # Temporal Value rotation per `value_mode`
        if self.value_mode == "none":
            return q_full, k_full, v_raw, None

        if self.value_mode == "tslice":
            t_freq = self.inv_freq_content[self.t_pair_idx].view(1, 1, 1, -1)
            ang_vt = clock_kv.unsqueeze(-1) * t_freq  # (B, Hk, T, n_t)
            cos_vt, sin_vt = torch.cos(ang_vt), torch.sin(ang_vt)
            v_out = v_raw.clone()
            v_t = v_raw.index_select(-1, self.t_val_ch_idx)
            v_t_rot = _apply_rotary_interleaved(v_t, cos_vt, -sin_vt)
            v_out.index_copy_(-1, self.t_val_ch_idx, v_t_rot)
            return q_full, k_full, v_out, (cos_vt.repeat_interleave(G, dim=1), sin_vt.repeat_interleave(G, dim=1))

        # value_mode == "full"
        ang_vf = clock_kv.unsqueeze(-1) * self.inv_freq_full.view(1, 1, 1, -1)
        cos_vf, sin_vf = torch.cos(ang_vf), torch.sin(ang_vf)
        v_rot = _apply_rotary_interleaved(v_raw, cos_vf, -sin_vf)
        return q_full, k_full, v_rot, (cos_vf.repeat_interleave(G, dim=1), sin_vf.repeat_interleave(G, dim=1))

    def _unrotate_attn_out(
        self,
        attn_out: torch.Tensor,
        v_rot_trig: Optional[Tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        if v_rot_trig is None:
            return attn_out
        cos_q, sin_q = v_rot_trig
        if self.value_mode == "tslice":
            out = attn_out.clone()
            o_t = attn_out.index_select(-1, self.t_val_ch_idx)
            o_t_rot = _apply_rotary_interleaved(o_t, cos_q, sin_q)
            out.index_copy_(-1, self.t_val_ch_idx, o_t_rot)
            return out
        return _apply_rotary_interleaved(attn_out, cos_q, sin_q)

    def _project_qkvu(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        proj = self.qkvu(x)
        q_flat, k_flat, v_flat, u_flat = torch.split(
            proj, [self.q_dim, self.k_dim, self.v_dim, self.u_dim], dim=-1
        )
        q = q_flat.reshape(B, T, self.n_heads, self.d_qk_content).transpose(1, 2)
        k = k_flat.reshape(B, T, self.n_kv_heads, self.d_qk_content).transpose(1, 2)
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        v = v_flat.reshape(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        return q, k, v, u_flat

    def forward(
        self,
        x: torch.Tensor,
        n_frames: int = 0,
        grid_hw: Tuple[int, int] = (16, 16),
        prefix_len: int = 0,
        h_pos: Optional[torch.Tensor] = None,
        w_pos: Optional[torch.Tensor] = None,
        block_causal_frames: bool = False,
        cache: Optional[HelicalMRoPECache] = None,
        return_diagnostics: bool = False,
        evict_gate_threshold: Optional[float] = None,
        evict_protect_recent_frames: int = 0,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """Parallel forward pass over `[prefix_text, n_frames * H_p * W_p visual patches, suffix_text]`.

        Also works seamlessly for pure 1D streams (speech audio / text) by setting `n_frames = 0`.
        If `cache` is provided, writes immutable rotated `(K, V)` and updates `(ema_state, clock_state)`
        in place so subsequent `step_frame(...)` and `step_token(...)` calls continue identically.
        """
        B, T, _ = x.shape
        device = x.device
        H_p, W_p = grid_hw
        P = H_p * W_p
        vis_len = n_frames * P
        suffix_len = T - prefix_len - vis_len
        if suffix_len < 0:
            raise ValueError(f"T={T} < prefix_len ({prefix_len}) + n_frames*P ({vis_len})")

        q_raw, k_raw, v_raw, u_flat = self._project_qkvu(x)

        start_pos = cache.seq_len if cache is not None else 0
        start_text_pos = cache.text_pos if cache is not None else 0
        next_text_pos = start_text_pos + prefix_len + n_frames + suffix_len

        # Build default 2D spatial coords if not supplied
        if h_pos is None or w_pos is None:
            r_grid = torch.arange(H_p, device=device, dtype=torch.float32).repeat_interleave(W_p)
            c_grid = torch.arange(W_p, device=device, dtype=torch.float32).repeat(H_p)
            ch = 0.5 * (H_p - 1) if n_frames > 0 else 0.0
            cw = 0.5 * (W_p - 1) if n_frames > 0 else 0.0
            h_parts, w_parts = [], []
            cur_tp = start_text_pos
            if prefix_len > 0:
                if self.text_spatial_mode == "diagonal":
                    tp = torch.arange(cur_tp + 1, cur_tp + prefix_len + 1, device=device, dtype=torch.float32)
                    h_parts.append(tp)
                    w_parts.append(tp)
                else:
                    h_parts.append(torch.full((prefix_len,), ch, device=device))
                    w_parts.append(torch.full((prefix_len,), cw, device=device))
                cur_tp += prefix_len
            if n_frames > 0:
                h_parts.append(r_grid.repeat(n_frames))
                w_parts.append(c_grid.repeat(n_frames))
                cur_tp += n_frames
            if suffix_len > 0:
                if self.text_spatial_mode == "diagonal":
                    tp = torch.arange(cur_tp + 1, cur_tp + suffix_len + 1, device=device, dtype=torch.float32)
                    h_parts.append(tp)
                    w_parts.append(tp)
                else:
                    h_parts.append(torch.full((suffix_len,), ch, device=device))
                    w_parts.append(torch.full((suffix_len,), cw, device=device))
            h_pos = torch.cat(h_parts, dim=0)
            w_pos = torch.cat(w_parts, dim=0)

        # Build causal temporal clock across [prefix_text, video_frames, suffix_text]
        prev_vis_ema = cache.ema_state if cache is not None else None
        prev_txt_ema = cache.text_ema_state if cache is not None else None
        cur_clock = (
            cache.clock_state.float()
            if cache is not None
            else torch.zeros((B, self.n_kv_heads), device=device, dtype=torch.float32)
        )
        clock_parts = []
        g_mass_parts = []
        g_frame_diag: Optional[torch.Tensor] = None

        if prefix_len > 0:
            g_pre, prev_txt_ema = self._compute_1d_text_ticks(
                u_flat[:, :prefix_len, :], prev_text_ema=prev_txt_ema
            )
            c_pre = cur_clock.unsqueeze(-1) + torch.cumsum(g_pre, dim=-1)
            cur_clock = c_pre[:, :, -1]
            clock_parts.append(c_pre)
            g_mass_parts.append(g_pre)

        if n_frames > 0:
            u_vis = u_flat[:, prefix_len : prefix_len + vis_len, :]
            g_frame, prev_vis_ema, g_patch = self._compute_frame_ticks(
                u_vis,
                n_frames,
                grid_hw,
                prev_ema=prev_vis_ema,
                return_patch_g=self.ar_raster_causal,
            )
            g_frame_diag = g_frame
            if self.wallclock_t_coord:
                # Wall-clock temporal coordinate ablation: advance position by ordinary frame index t=0..F-1
                # while keeping the identical causal EMA novelty detector g_patch for key weighting & eviction.
                c_frame_wc = cur_clock.unsqueeze(-1) + torch.arange(
                    n_frames, device=device, dtype=torch.float32
                ).view(1, 1, n_frames)
                cur_clock = c_frame_wc[:, :, -1] + 1.0
                clock_parts.append(c_frame_wc.repeat_interleave(P, dim=-1))
                if self.ar_raster_causal:
                    assert g_patch is not None
                    g_mass_parts.append(g_patch)
                else:
                    g_mass_parts.append(g_frame.repeat_interleave(P, dim=-1))
            elif self.ar_raster_causal:
                # 1-frame-lagged strictly raster-causal frame clock:
                # frame f uses C_f = cur_clock + sum_{tau < f} g_tau (0.000000 intra-frame future leak!)
                zero_pad = torch.zeros_like(g_frame[:, :, :1])
                c_frame_lag = cur_clock.unsqueeze(-1) + torch.cumsum(
                    torch.cat([zero_pad, g_frame[:, :, :-1]], dim=-1), dim=-1
                )
                cur_clock = c_frame_lag[:, :, -1] + g_frame[:, :, -1]
                clock_parts.append(c_frame_lag.repeat_interleave(P, dim=-1))
                assert g_patch is not None
                if self.multiscale_jacobian_group is not None:
                    # Strictly causal frame-level mass on KV group `mg`:
                    #   g_frame_causal[f, p] = max(g_patch[f, p], g_frame[f - 1])  (g_frame[-1] = 1.0)
                    # Un-blinds static spatial neighbors during active motion with 0.000000 future-patch leak,
                    # while dropping to exact 0.000 during static pauses (f_prev and f both idle)!
                    mg = self.multiscale_jacobian_group
                    ones_f0 = torch.ones_like(g_frame[:, mg : mg + 1, :1])
                    g_prev_f = torch.cat([ones_f0, g_frame[:, mg : mg + 1, :-1]], dim=-1).repeat_interleave(P, dim=-1)
                    g_mg_new = torch.maximum(g_patch[:, mg : mg + 1, :], g_prev_f)
                    parts_mg = []
                    if mg > 0:
                        parts_mg.append(g_patch[:, :mg, :])
                    parts_mg.append(g_mg_new)
                    if mg + 1 < g_patch.shape[1]:
                        parts_mg.append(g_patch[:, mg + 1 :, :])
                    g_patch = torch.cat(parts_mg, dim=1)
                g_mass_parts.append(g_patch)
            else:
                c_frame = cur_clock.unsqueeze(-1) + torch.cumsum(g_frame, dim=-1)  # (B, Hk, F)
                cur_clock = c_frame[:, :, -1]
                clock_parts.append(c_frame.repeat_interleave(P, dim=-1))
                g_mass_parts.append(g_frame.repeat_interleave(P, dim=-1))

        if suffix_len > 0:
            u_suf = u_flat[:, prefix_len + vis_len :, :]
            g_suf, prev_txt_ema = self._compute_1d_text_ticks(u_suf, prev_text_ema=prev_txt_ema)
            c_suf = cur_clock.unsqueeze(-1) + torch.cumsum(g_suf, dim=-1)
            cur_clock = c_suf[:, :, -1]
            clock_parts.append(c_suf)
            g_mass_parts.append(g_suf)

        clock_kv = torch.cat(clock_parts, dim=-1)  # (B, Hk, T) fp32
        g_mass = torch.cat(g_mass_parts, dim=-1)  # (B, Hk, T) fp32 in [0, 1]
        key_jac_bias: Optional[torch.Tensor] = None
        if self.enable_jacobian:
            jac_betas = self.get_jacobian_betas().view(1, self.n_kv_heads, 1)
            key_jac_bias = jac_betas * torch.log(g_mass.clamp(min=0.0) + self.jacobian_eps_buf)

        tok_pos = torch.arange(start_pos, start_pos + T, device=device)
        z_anchor = cache.z_anchor if cache is not None else None
        q_full, k_full, v_in, v_trig = self._assemble_dekker_qk_and_rotate_v(
            q_raw,
            k_raw,
            v_raw,
            clock_kv,
            h_pos,
            w_pos,
            z_anchor=z_anchor,
            token_positions=tok_pos,
            key_jacobian_bias=key_jac_bias,
        )

        kv_ret_per_group: Optional[torch.Tensor] = None
        if cache is not None:
            end_pos = start_pos + T
            if end_pos > cache.k_cache.shape[2]:
                raise ValueError(f"Cache overflow: end_pos={end_pos} > max_seq_len={cache.k_cache.shape[2]}")
            cache.k_cache[:, :, start_pos:end_pos, :] = k_full
            cache.v_cache[:, :, start_pos:end_pos, :] = v_in
            if prev_vis_ema is not None:
                cache.ema_state.copy_(prev_vis_ema)
            if prev_txt_ema is not None:
                cache.text_ema_state.copy_(prev_txt_ema)
            cache.clock_state.copy_(cur_clock)
            cache.seq_len = end_pos
            cache.text_pos = next_text_pos

            k_att = cache.k_cache[:, :, :end_pos, :]
            v_att = cache.v_cache[:, :, :end_pos, :]
            if block_causal_frames and n_frames > 0:
                local_mask = build_block_causal_video_mask(n_frames, P, prefix_len, suffix_len, device=device)
                if start_pos > 0:
                    past_ok = torch.ones((T, start_pos), dtype=torch.bool, device=device)
                    full_mask = torch.cat([past_ok, local_mask], dim=1)
                else:
                    full_mask = local_mask
                attn_out = _gqa_sdpa(q_full, k_att, v_att, is_causal=False, attn_mask=full_mask)
            elif T == 1:
                attn_out = _gqa_sdpa(q_full, k_att, v_att, is_causal=False)
            elif start_pos == 0:
                attn_out = _gqa_sdpa(q_full, k_att, v_att, is_causal=True)
            else:
                q_idx = torch.arange(start_pos, end_pos, device=device).unsqueeze(1)
                k_idx = torch.arange(0, end_pos, device=device).unsqueeze(0)
                attn_out = _gqa_sdpa(q_full, k_att, v_att, is_causal=False, attn_mask=(q_idx >= k_idx))
        else:
            use_split_ruler = (self.ruler_window_tuple is not None) and self.has_ruler_group and (n_frames > 0)
            use_evict = (evict_gate_threshold is not None) and (n_frames > 0)

            if not use_split_ruler and not use_evict:
                if block_causal_frames and n_frames > 0:
                    mask = build_block_causal_video_mask(n_frames, P, prefix_len, suffix_len, device=device)
                    attn_out = _gqa_sdpa(q_full, k_full, v_in, is_causal=False, attn_mask=mask)
                else:
                    attn_out = _gqa_sdpa(q_full, k_full, v_in, is_causal=True)
            else:
                # Build token frame IDs: prefix gets -1, visual frame f gets f, suffix gets n_frames
                tok_fid = torch.full((T,), n_frames, device=device, dtype=torch.long)
                if prefix_len > 0:
                    tok_fid[:prefix_len] = -1
                tok_fid[prefix_len : prefix_len + vis_len] = torch.arange(n_frames, device=device).repeat_interleave(P)

                if block_causal_frames:
                    base_causal = build_block_causal_video_mask(n_frames, P, prefix_len, suffix_len, device=device)
                else:
                    idx_t = torch.arange(T, device=device)
                    base_causal = idx_t.unsqueeze(1) >= idx_t.unsqueeze(0)  # (T, T)

                n_rul = len(self.ruler_window_tuple) if (use_split_ruler and self.ruler_window_tuple is not None) else 0
                n_mem_kv = self.n_kv_heads - n_rul
                G = self.gqa_groups
                out_parts = []
                ret_list = []

                if n_mem_kv > 0:
                    q_mem = q_full[:, : n_mem_kv * G]
                    k_mem = k_full[:, :n_mem_kv]
                    v_mem = v_in[:, :n_mem_kv]
                    if not use_evict:
                        if block_causal_frames:
                            out_mem = _gqa_sdpa(q_mem, k_mem, v_mem, is_causal=False, attn_mask=base_causal)
                        else:
                            out_mem = _gqa_sdpa(q_mem, k_mem, v_mem, is_causal=True)
                        for _ in range(n_mem_kv):
                            ret_list.append(torch.tensor(1.0, device=device))
                    else:
                        assert evict_gate_threshold is not None
                        # Strictly past visual tokens (f_query - f_key > protect_recent, f_key >= 1) with g <= tau evicted
                        strictly_past = (tok_fid.unsqueeze(1) - tok_fid.unsqueeze(0)) > int(evict_protect_recent_frames)
                        vis_evictable = torch.zeros((T,), device=device, dtype=torch.bool)
                        if n_frames > 1:
                            vis_evictable[prefix_len + P : prefix_len + vis_len] = True  # protect frame 0!
                        ev_tok = (g_mass[:, :n_mem_kv, :] <= float(evict_gate_threshold)) & vis_evictable.view(1, 1, T)
                        prot_frac = min(1.0, float(evict_protect_recent_frames) / max(1, n_frames))
                        for hk in range(n_mem_kv):
                            raw_ret = 1.0 - ev_tok[:, hk, prefix_len : prefix_len + vis_len].float().mean()
                            # Exact upper-bound steady-state cache retention when also holding W_protect recent frames
                            ret_list.append(torch.clamp(raw_ret + prot_frac * (1.0 - raw_ret), max=1.0))
                        ev_q = ev_tok.repeat_interleave(G, dim=1).unsqueeze(2)  # (B, Hq_mem, 1, T)
                        allowed_mem = base_causal.view(1, 1, T, T) & (~(ev_q & strictly_past.view(1, 1, T, T)))
                        out_mem = _gqa_sdpa(q_mem, k_mem, v_mem, is_causal=False, attn_mask=allowed_mem)
                    out_parts.append(out_mem)

                if use_split_ruler and self.ruler_window_tuple is not None:
                    can_flex_rul = (
                        (prefix_len == 0)
                        and (suffix_len == 0)
                        and (not block_causal_frames)
                        and (not torch.is_grad_enabled() or G == 1 or _FLEX_BACKWARD_GQA_SAFE)
                    )
                    f_diff = None if (can_flex_rul and USE_FLEX_ATTENTION and HAS_FLEX_ATTENTION and q_full.is_cuda and T >= 128 and T % 128 == 0) else (tok_fid.unsqueeze(1) - tok_fid.unsqueeze(0))
                    for r_off, w_frames in enumerate(self.ruler_window_tuple):
                        kv_i = n_mem_kv + r_off
                        q_rul = q_full[:, kv_i * G : (kv_i + 1) * G]
                        k_rul = k_full[:, kv_i : kv_i + 1]
                        v_rul = v_in[:, kv_i : kv_i + 1]
                        if can_flex_rul:
                            fb_mask = None if f_diff is None else (base_causal & (f_diff < w_frames))
                            out_rul = _gqa_frame_window_sdpa(
                                q_rul, k_rul, v_rul, n_frames=n_frames, P=P, w_frames=w_frames, sink_frames=0, fallback_mask=fb_mask
                            )
                        else:
                            assert f_diff is not None
                            in_window = (f_diff < w_frames) | (tok_fid.unsqueeze(0) < 0)
                            rul_mask = base_causal & in_window
                            out_rul = _gqa_sdpa(q_rul, k_rul, v_rul, is_causal=False, attn_mask=rul_mask)
                        out_parts.append(out_rul)
                        ret_list.append(torch.tensor(min(1.0, float(w_frames) / max(1, n_frames)), device=device))

                attn_out = torch.cat(out_parts, dim=1) if len(out_parts) > 1 else out_parts[0]
                kv_ret_per_group = torch.stack(ret_list).detach()

        attn_out = self._unrotate_attn_out(attn_out, v_trig)
        out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_head))

        diag: Optional[Dict[str, torch.Tensor]] = None
        if return_diagnostics:
            diag = {
                "clock_kv": clock_kv.detach(),
                "g_mass": g_mass.detach(),
                "lambdas": self.get_lambdas().detach(),
                "deadzones": self.get_deadzones().detach(),
                "floors": self.get_floors().detach(),
                "jacobian_betas": self.get_jacobian_betas().detach(),
            }
            if g_frame_diag is not None:
                diag["g_frame"] = g_frame_diag.detach()
            if key_jac_bias is not None:
                diag["key_jacobian_bias"] = key_jac_bias.detach()
            if kv_ret_per_group is not None:
                diag["kv_retention_per_group"] = kv_ret_per_group
                diag["kv_retention_frac"] = kv_ret_per_group.mean()
        return out, diag

    def step_frame(
        self,
        x_frame: torch.Tensor,
        cache: HelicalMRoPECache,
        grid_hw: Tuple[int, int] = (16, 16),
        block_causal_frames: bool = False,
    ) -> torch.Tensor:
        """Live streaming single-frame ingestion (`x_frame: (B, H_p * W_p, d_model)`)."""
        out, _ = self.forward(
            x_frame,
            n_frames=1,
            grid_hw=grid_hw,
            prefix_len=0,
            block_causal_frames=block_causal_frames,
            cache=cache,
        )
        return out

    def step_token(
        self,
        x_tok: torch.Tensor,
        cache: HelicalMRoPECache,
        h_coord: Optional[float] = None,
        w_coord: Optional[float] = None,
    ) -> torch.Tensor:
        """Autoregressive `T = 1` text (or 1D audio) streaming decode step (`x_tok: (B, 1, d_model)`).

        When `h_coord`/`w_coord` are omitted:
          - `text_spatial_mode='diagonal'`: uses `(cache.text_pos + 1, cache.text_pos + 1)` matching
            parallel prefill and Qwen2.5-VL / Qwen3-VL 1D text `(t, h, w) = (p, p, p)` positions.
          - `text_spatial_mode='center'`: uses `(0.0, 0.0)` unless explicit coordinates are supplied.
        """
        if x_tok.shape[1] != 1:
            raise ValueError(f"step_token expects T == 1, got T={x_tok.shape[1]}")
        device = x_tok.device
        h_pos: Optional[torch.Tensor] = None
        w_pos: Optional[torch.Tensor] = None
        if h_coord is not None and w_coord is not None:
            h_pos = torch.tensor([float(h_coord)], device=device, dtype=torch.float32)
            w_pos = torch.tensor([float(w_coord)], device=device, dtype=torch.float32)
        out, _ = self.forward(
            x_tok,
            n_frames=0,
            grid_hw=(1, 1),
            prefix_len=0,
            h_pos=h_pos,
            w_pos=w_pos,
            cache=cache,
        )
        return out
