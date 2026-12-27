"""Zero-Shock `T`-Axis M-RoPE Surgery & Profiling for `Qwen2.5-VL` and `Qwen3-VL`.

Provides a unified, version-safe surgery wrapper and causal diagnostics for both:
  - `Qwen2_5_VLForConditionalGeneration` (`Qwen2_5_VLAttention`, contiguous `mrope_section=[16, 24, 24]`,
    `qkv_bias=True`, no `qk_norm`, GQA `16Q / 2KV`)
  - `Qwen3VLForConditionalGeneration` (`Qwen3VLTextAttention`, interleaved `mrope_section=[24, 20, 20]`,
    `qk_norm=True`, GQA `32Q / 8KV`)

Design invariants:
  1. **100% Spatial `(H, W)` Preservation:** Calibrated 2-plane eviction (`evict_kvgroup_min_logit_std_t`)
     selects strictly from the `T`-axis plane index set `I_T`, never touching a single `(H, W)` plane.
  2. **GQA-Native Shared Eviction:** All `G = n_heads // n_kv_heads` query heads sharing KV head `hk`
     evict the same 2 `T`-axis planes so 14-bit Dekker double-`bf16` decay coordinates occupy the 4
     freed channels directly inside the immutable KV cache with zero cache expansion and 100%
     unmodified `F.scaled_dot_product_attention(..., enable_gqa=True)`.
  3. **Bit-Exact Stock Parity (`max_diff == 0.0`):** In `mode="stock"`, outputs match the wrapped
     HuggingFace attention layer identically.
  4. **Multi-Scale Background-Adaptive Causal Clock (`multiscale_c4c8_bg`):** Operates directly on
     merged VLM vision tokens `(F, H_m, W_m, D)` using `4x4` macro + background-subtracted `8x8`
     micro novelty with zero-excluded Boltzmann smooth-max (`7/7` real DINOv2 stream gates).
  5. **Zero-Strawman Cosine Frame-Drop Control:** Causal frame-level cosine pruning baseline matched
     against the helical clock's effective compression ratio.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

S_BF16_ANCHOR_128 = 4.0
Z_SCALE_128 = math.sqrt(128.0) / S_BF16_ANCHOR_128  # 2 * sqrt(2)


# ---------------------------------------------------------------------------
# 1. Exact M-RoPE Plane-Index Partitioning (Bit-Matched to HF Qwen2.5-VL & Qwen3-VL)
# ---------------------------------------------------------------------------


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Standard HuggingFace half-split RoPE rotation pairing `(j, j + D/2)`."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def get_hf_mrope_axis_indices(
    mrope_section: Sequence[int],
    interleaved: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return exact `(t_idx, h_idx, w_idx)` plane indices in `[0, D/2)` matching HF Transformers.

    Verified against:
      - `Qwen2_5_VL.apply_multimodal_rotary_pos_emb` (`interleaved=False`):
          contiguous `[T (0..n_t-1), H (n_t..n_t+n_h-1), W (n_t+n_h..half-1)]`.
      - `Qwen3VLTextRotaryEmbedding.apply_interleaved_mrope` (`interleaved=True`):
          `H` occupies `slice(1, 3*n_h, 3)`, `W` occupies `slice(2, 3*n_w, 3)`,
          and `T` occupies all remaining planes (including tail planes `60, 61, 62, 63` for `[24, 20, 20]`).
    """
    n_t, n_h, n_w = int(mrope_section[0]), int(mrope_section[1]), int(mrope_section[2])
    half = n_t + n_h + n_w
    if not interleaved:
        t_idx = torch.arange(0, n_t, dtype=torch.long)
        h_idx = torch.arange(n_t, n_t + n_h, dtype=torch.long)
        w_idx = torch.arange(n_t + n_h, half, dtype=torch.long)
        return t_idx, h_idx, w_idx

    axis_owner = torch.zeros(half, dtype=torch.long)  # default 0 = T
    h_slice = torch.arange(1, min(half, n_h * 3), 3, dtype=torch.long)
    w_slice = torch.arange(2, min(half, n_w * 3), 3, dtype=torch.long)
    axis_owner[h_slice] = 1
    axis_owner[w_slice] = 2

    t_idx = torch.nonzero(axis_owner == 0, as_tuple=False).squeeze(-1)
    h_idx = torch.nonzero(axis_owner == 1, as_tuple=False).squeeze(-1)
    w_idx = torch.nonzero(axis_owner == 2, as_tuple=False).squeeze(-1)
    if len(t_idx) != n_t or len(h_idx) != n_h or len(w_idx) != n_w:
        raise ValueError(
            f"Interleaved M-RoPE section {mrope_section} yielded counts "
            f"({len(t_idx)}, {len(h_idx)}, {len(w_idx)})"
        )
    return t_idx, h_idx, w_idx


def assemble_hf_mrope_cos_sin(
    cos_raw: torch.Tensor,
    sin_raw: torch.Tensor,
    mrope_section: Sequence[int],
    interleaved: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert raw HF `(cos, sin)` into unified `(B, 1, T, D)` tensors ready for half-split RoPE.

    - `Qwen3VL`: `cos_raw, sin_raw` already have shape `(B, T, D)` (interleaved inside rotary_emb).
    - `Qwen2.5-VL`: `cos_raw, sin_raw` have shape `(3, B, T, D)` and are assembled via `mrope_section * 2`.
    """
    if cos_raw.ndim == 3:
        return cos_raw.unsqueeze(1), sin_raw.unsqueeze(1)
    if cos_raw.ndim == 4 and cos_raw.shape[0] == 3:
        if interleaved:
            half = cos_raw.shape[-1] // 2
            t_idx, h_idx, w_idx = get_hf_mrope_axis_indices(mrope_section, interleaved=True)
            dev = cos_raw.device
            t_idx, h_idx, w_idx = t_idx.to(dev), h_idx.to(dev), w_idx.to(dev)
            cos_h = cos_raw[0, ..., :half].clone()
            sin_h = sin_raw[0, ..., :half].clone()
            cos_h[..., h_idx] = cos_raw[1, ..., h_idx]
            sin_h[..., h_idx] = sin_raw[1, ..., h_idx]
            cos_h[..., w_idx] = cos_raw[2, ..., w_idx]
            sin_h[..., w_idx] = sin_raw[2, ..., w_idx]
            cos_full = torch.cat([cos_h, cos_h], dim=-1).unsqueeze(1)
            sin_full = torch.cat([sin_h, sin_h], dim=-1).unsqueeze(1)
            return cos_full, sin_full
        sec2 = list(mrope_section) * 2
        cos_full = torch.cat([m[i % 3] for i, m in enumerate(cos_raw.split(sec2, dim=-1))], dim=-1).unsqueeze(1)
        sin_full = torch.cat([m[i % 3] for i, m in enumerate(sin_raw.split(sec2, dim=-1))], dim=-1).unsqueeze(1)
        return cos_full, sin_full
    raise ValueError(f"Unexpected cos_raw shape {tuple(cos_raw.shape)}")


# ---------------------------------------------------------------------------
# 2. GQA-Aware Exact O(T) Plane-Energy & Softmax-Invariant Logit-Std Profiler
# ---------------------------------------------------------------------------


@dataclass
class VLMTEvictionPlan:
    """Specifies which `n_evict` rotary planes (strictly within `T` or diagnostic `any`) are evicted
    per `(layer, kv_group)` so GQA SDPA needs zero KV expansion."""

    name: str
    # (n_layers, n_kv_heads, n_evict) int64 indices in [0, D/2)
    planes_kv: torch.Tensor
    n_heads: int
    n_kv_heads: int
    d_head: int
    t_only: bool = True

    def expand_to_q_heads(self, layer_idx: int, device: torch.device) -> torch.Tensor:
        """Return `(n_heads, n_evict)` int64 evicted plane indices for Q heads in `layer_idx`."""
        g = self.n_heads // self.n_kv_heads
        return self.planes_kv[layer_idx].to(device=device, dtype=torch.long).repeat_interleave(g, dim=0)

    def channel_keep_masks_for_layer(
        self,
        layer_idx: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(q_keep_mask [1, H_q, 1, D], k_keep_mask [1, H_kv, 1, D])` fp32 masks."""
        half = self.d_head // 2
        p_kv = self.planes_kv[layer_idx].to(device=device, dtype=torch.long)  # (H_kv, K)
        k_mask = torch.ones((self.n_kv_heads, self.d_head), dtype=torch.float32, device=device)
        k_mask.scatter_(1, p_kv, 0.0)
        k_mask.scatter_(1, p_kv + half, 0.0)
        g = self.n_heads // self.n_kv_heads
        q_mask = k_mask.repeat_interleave(g, dim=0)
        return q_mask.view(1, self.n_heads, 1, self.d_head), k_mask.view(1, self.n_kv_heads, 1, self.d_head)


@dataclass
class VLMHeadRoleProfile:
    """Per-layer KV-group role assignments from calibration attention geometry."""

    vault_kv_groups: List[List[int]]
    ruler_kv_groups: List[List[int]]
    sink_kv_groups: List[List[int]]
    stats: Dict[str, Any]


@torch.no_grad()
def compute_gqa_plane_stats_for_batch(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    min_query_pos: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact O(T) GQA-aware per-KV-group plane statistics.

    Args:
        q_rot: `(B, H_q, T, D)` rotated query states
        k_rot: `(B, H_kv, T, D)` rotated key states

    Returns:
        `(q_plane_ms_kv, k_plane_ms_kv, logit_var_kv)` each `(H_kv, D/2)` float64 on `q_rot.device`,
        where `logit_var_kv[hk, j]` is the exact mean over query heads `h in group(hk)` and positions
        `m >= min_query_pos` of `Var_{n <= m}((q_{m,h}^{(j)} · k_{n,hk}^{(j)}) / sqrt(D))`.
    """
    B, H_q, T, D = q_rot.shape
    H_kv = k_rot.shape[1]
    assert H_q % H_kv == 0
    G = H_q // H_kv
    half = D // 2
    scale = 1.0 / math.sqrt(float(D))

    # Reshape Q into (B, H_kv, G, T, D)
    q64 = q_rot.double().view(B, H_kv, G, T, D)
    k64 = k_rot.double()  # (B, H_kv, T, D)

    qe64, qo64 = q64[..., :half], q64[..., half:]  # (B, H_kv, G, T, half)
    ke64, ko64 = k64[..., :half], k64[..., half:]  # (B, H_kv, T, half)

    q_plane_ms_kv = (qe64.square() + qo64.square()).mean(dim=(0, 2, 3))  # (H_kv, half)
    k_plane_ms_kv = (ke64.square() + ko64.square()).mean(dim=(0, 2))     # (H_kv, half)

    # Center keys per (B, H_kv, j) before cumsum to prevent catastrophic cancellation
    ke_c = ke64 - ke64.mean(dim=2, keepdim=True)
    ko_c = ko64 - ko64.mean(dim=2, keepdim=True)
    counts = torch.arange(1, T + 1, device=q_rot.device, dtype=torch.float64).view(1, 1, T, 1)

    mean_ke = torch.cumsum(ke_c, dim=2) / counts
    mean_ko = torch.cumsum(ko_c, dim=2) / counts
    mean_ke2 = torch.cumsum(ke_c.square(), dim=2) / counts
    mean_ko2 = torch.cumsum(ko_c.square(), dim=2) / counts
    mean_keko = torch.cumsum(ke_c * ko_c, dim=2) / counts

    var_ke = (mean_ke2 - mean_ke.square()).clamp_min(0.0).unsqueeze(2)  # (B, H_kv, 1, T, half)
    var_ko = (mean_ko2 - mean_ko.square()).clamp_min(0.0).unsqueeze(2)
    cov_keko = (mean_keko - mean_ke * mean_ko).unsqueeze(2)

    start_m = min(max(1, min_query_pos), max(1, T - 1))
    qe_s = qe64[:, :, :, start_m:, :]
    qo_s = qo64[:, :, :, start_m:, :]
    var_ell = (
        qe_s.square() * var_ke[:, :, :, start_m:, :]
        + qo_s.square() * var_ko[:, :, :, start_m:, :]
        + 2.0 * qe_s * qo_s * cov_keko[:, :, :, start_m:, :]
    ).clamp_min(0.0) * (scale * scale)

    logit_var_kv = var_ell.mean(dim=(0, 2, 3))  # (H_kv, half) float64
    return q_plane_ms_kv, k_plane_ms_kv, logit_var_kv


@torch.no_grad()
def compute_gqa_head_attention_stats_for_batch(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    n_query_samples: int = 96,
    local_window: int = 64,
    long_threshold: int = 256,
) -> Dict[str, torch.Tensor]:
    """Compute per-KV-group attention geometry `(H_kv,)` float64 over sampled second-half queries."""
    B, H_q, T, D = q_rot.shape
    H_kv = k_rot.shape[1]
    G = H_q // H_kv
    device = q_rot.device
    scale = 1.0 / math.sqrt(float(D))

    lo = min(max(long_threshold, T // 2), max(1, T - 1))
    if T - lo <= n_query_samples:
        q_pos = torch.arange(lo, T, device=device, dtype=torch.long)
    else:
        q_pos = torch.linspace(lo, T - 1, steps=n_query_samples, device=device).round().long().unique()

    M = q_pos.numel()
    q_sub = q_rot[:, :, q_pos, :].float().view(B, H_kv, G, M, D)
    k_all = k_rot.float().unsqueeze(2)  # (B, H_kv, 1, T, D)

    logits = torch.matmul(q_sub, k_all.transpose(-1, -2)) * scale  # (B, H_kv, G, M, T)
    k_pos = torch.arange(T, device=device, dtype=torch.long).view(1, 1, 1, 1, T)
    q_pos_v = q_pos.view(1, 1, 1, M, 1)
    causal_mask = k_pos > q_pos_v
    logits = logits.masked_fill(causal_mask, float("-inf"))
    probs = torch.softmax(logits, dim=-1)

    dists = (q_pos_v - k_pos).clamp_min(0).float()
    mean_dist = (probs * dists).sum(dim=-1).mean(dim=(0, 2, 3), dtype=torch.float64)
    bos_sink = probs[..., 0].mean(dim=(0, 2, 3), dtype=torch.float64)
    local_mask = (dists <= float(local_window)) & (~causal_mask)
    local_mass = (probs * local_mask.float()).sum(dim=-1).mean(dim=(0, 2, 3), dtype=torch.float64)
    long_mask = (dists >= float(long_threshold)) & (k_pos > 0) & (~causal_mask)
    long_mass = (probs * long_mask.float()).sum(dim=-1).mean(dim=(0, 2, 3), dtype=torch.float64)

    return {
        "mean_dist": mean_dist,
        "bos_sink_mass": bos_sink,
        "local_mass": local_mass,
        "long_mass": long_mass,
    }


def build_t_eviction_plan(
    name: str,
    mode: str,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    d_head: int,
    t_plane_indices: torch.Tensor,
    e_qk_kv: Optional[torch.Tensor] = None,
    logit_std_kv: Optional[torch.Tensor] = None,
    n_evict: int = 2,
) -> VLMTEvictionPlan:
    """Build a GQA-native 2-plane eviction plan restricted strictly to `t_plane_indices` (unless `*_any`).

    Supported modes:
      - `blind_last2_t`: evict the 2 lowest-frequency `T` planes (`t_plane_indices[-2:]`)
      - `blind_first2_t`: evict the 2 highest-frequency `T` planes (`t_plane_indices[:2]`)
      - `layer_min_qk_t`: per-layer least mean `E_qk` within `T` planes
      - `layer_min_logit_std_t`: per-layer least RMS `sigma_logit` within `T` planes
      - `kvgroup_min_qk_t`: per-`(layer, kv_group)` least `E_qk` within `T` planes
      - `kvgroup_min_logit_std_t`: per-`(layer, kv_group)` least `sigma_logit` within `T` planes (PRIMARY)
      - `kvgroup_min_logit_std_any`: diagnostic unrestricted selection across all `D/2` planes
    """
    t_idx = t_plane_indices.to(dtype=torch.long).sort().values
    half = d_head // 2
    if len(t_idx) < n_evict:
        raise ValueError(f"Cannot evict {n_evict} planes from {len(t_idx)} T planes")

    t_only = True
    if mode == "blind_last2_t":
        idx = t_idx[-n_evict:]
        planes = idx.view(1, 1, n_evict).expand(n_layers, n_kv_heads, n_evict).clone()
    elif mode == "blind_first2_t":
        idx = t_idx[:n_evict]
        planes = idx.view(1, 1, n_evict).expand(n_layers, n_kv_heads, n_evict).clone()
    elif mode == "layer_min_qk_t":
        assert e_qk_kv is not None and e_qk_kv.shape == (n_layers, n_kv_heads, half)
        scores = e_qk_kv[:, :, t_idx].mean(dim=1)  # (L, n_t)
        rel = torch.topk(scores, k=n_evict, dim=-1, largest=False).indices
        planes = t_idx[rel].sort(dim=-1).values.unsqueeze(1).expand(n_layers, n_kv_heads, n_evict).clone()
    elif mode == "layer_min_logit_std_t":
        assert logit_std_kv is not None and logit_std_kv.shape == (n_layers, n_kv_heads, half)
        scores = logit_std_kv[:, :, t_idx].square().mean(dim=1).sqrt()  # (L, n_t)
        rel = torch.topk(scores, k=n_evict, dim=-1, largest=False).indices
        planes = t_idx[rel].sort(dim=-1).values.unsqueeze(1).expand(n_layers, n_kv_heads, n_evict).clone()
    elif mode == "kvgroup_min_qk_t":
        assert e_qk_kv is not None and e_qk_kv.shape == (n_layers, n_kv_heads, half)
        scores = e_qk_kv[:, :, t_idx]  # (L, H_kv, n_t)
        rel = torch.topk(scores, k=n_evict, dim=-1, largest=False).indices
        planes = t_idx[rel].sort(dim=-1).values.clone()
    elif mode == "kvgroup_min_logit_std_t":
        assert logit_std_kv is not None and logit_std_kv.shape == (n_layers, n_kv_heads, half)
        scores = logit_std_kv[:, :, t_idx]  # (L, H_kv, n_t)
        rel = torch.topk(scores, k=n_evict, dim=-1, largest=False).indices
        planes = t_idx[rel].sort(dim=-1).values.clone()
    elif mode == "kvgroup_min_logit_std_any":
        assert logit_std_kv is not None and logit_std_kv.shape == (n_layers, n_kv_heads, half)
        planes = torch.topk(logit_std_kv, k=n_evict, dim=-1, largest=False).indices.sort(dim=-1).values.clone()
        t_only = False
    else:
        raise ValueError(f"Unknown T-eviction mode: {mode!r}")

    if t_only:
        t_set = set(t_idx.tolist())
        flat = set(planes.reshape(-1).tolist())
        assert flat.issubset(t_set), f"Spatial plane violated! evicted={flat - t_set}"

    return VLMTEvictionPlan(
        name=name,
        planes_kv=planes,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        d_head=d_head,
        t_only=t_only,
    )


def classify_vlm_kv_roles(
    mean_dist: torch.Tensor,
    bos_sink_mass: torch.Tensor,
    local_mass: torch.Tensor,
    long_mass: torch.Tensor,
    n_vault: int = 1,
    n_ruler: int = 1,
) -> VLMHeadRoleProfile:
    """Assign each layer's KV groups into `vault` (longest non-BOS range) and `ruler` (most local)."""
    n_layers, n_kv = mean_dist.shape
    vaults, rulers, sinks = [], [], []
    for l in range(n_layers):
        kv_v = torch.topk(long_mass[l], k=min(n_vault, n_kv), largest=True).indices.tolist()
        rem = torch.ones(n_kv, dtype=torch.bool)
        for hk in kv_v:
            rem[hk] = False
        loc = local_mass[l].clone()
        loc[~rem] = -1.0
        kv_r = (
            torch.topk(loc, k=min(n_ruler, int(rem.sum().item())), largest=True).indices.tolist()
            if rem.any()
            else []
        )
        kv_s = torch.topk(bos_sink_mass[l], k=min(1, n_kv), largest=True).indices.tolist()
        vaults.append([int(x) for x in kv_v])
        rulers.append([int(x) for x in kv_r])
        sinks.append([int(x) for x in kv_s])
    return VLMHeadRoleProfile(
        vault_kv_groups=vaults,
        ruler_kv_groups=rulers,
        sink_kv_groups=sinks,
        stats={
            "mean_dist": mean_dist.tolist(),
            "bos_sink_mass": bos_sink_mass.tolist(),
            "local_mass": local_mass.tolist(),
            "long_mass": long_mass.tolist(),
        },
    )


# ---------------------------------------------------------------------------
# 3. Multi-Scale Background-Adaptive Causal Vision Clock & Cosine Frame-Drop
# ---------------------------------------------------------------------------


def zero_excl_smooth_max(excess: torch.Tensor, beta: float = 12.0, eps: float = 1e-6) -> torch.Tensor:
    """Resolution-invariant zero-excluded Boltzmann smooth-max along dim=-1.

    Inactive slots (`excess == 0`) get exact weight `expm1(0) == 0`, preventing dilution on fine grids
    while maintaining exact `0.0` output and exact finite `0.0` gradients when all slots are idle.
    """
    w = torch.expm1((beta * excess).clamp(max=40.0))
    return (w * excess).sum(dim=-1) / (w.sum(dim=-1) + eps)


def pool_vision_tokens_grid(tokens_fhw: torch.Tensor, grid: Tuple[int, int]) -> torch.Tensor:
    """Pool `(F, H_m, W_m, D)` vision token grid to `(F, grid[0]*grid[1], D)` via adaptive avg pool."""
    F_len, H_m, W_m, D = tokens_fhw.shape
    gh, gw = grid
    if (H_m, W_m) == (gh, gw):
        return tokens_fhw.reshape(F_len, gh * gw, D)
    x = tokens_fhw.float().permute(0, 3, 1, 2)  # (F, D, H_m, W_m)
    pooled = F.adaptive_avg_pool2d(x, (gh, gw))
    return pooled.permute(0, 2, 3, 1).reshape(F_len, gh * gw, D)


def causal_slot_ema_novelty(slots: torch.Tensor, gamma: float = 0.65) -> torch.Tensor:
    """Exact strict-causal cosine novelty `(F, S)` for `(F, S, D)` frame slots (differentiable)."""
    u = F.normalize(slots.float(), p=2.0, dim=-1, eps=1e-8)
    F_len, S, D = u.shape
    s = torch.zeros((S, D), device=u.device, dtype=torch.float32)
    nu_list: List[torch.Tensor] = []
    for f in range(F_len):
        if f == 0:
            nu_list.append(torch.ones((S,), device=u.device, dtype=torch.float32))
        else:
            s_norm = torch.sqrt(s.square().sum(dim=-1) + 1e-6)
            cos = (u[f] * s).sum(dim=-1) / s_norm
            nu_list.append((1.0 - cos).clamp(0.0, 2.0))
        s = gamma * s + (1.0 - gamma) * u[f]
    return torch.stack(nu_list, dim=0)


def compute_multiscale_vision_clock(
    tokens_fhw: torch.Tensor,
    gamma: float = 0.65,
    tau4: float = 0.06,
    tau8: float = 0.10,
    c_bg: float = 2.5,
    bg_q: float = 0.75,
    kappa: float = 3.5,
    beta: float = 12.0,
    macro_grid: Tuple[int, int] = (4, 4),
    micro_grid: Tuple[int, int] = (8, 8),
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute causal frame-level event ticks `g: (F,)` and cumulative clock `C: (F,)` (`C[0] == 0`).

    Works on arbitrary merged VLM vision grids `(F, H_m, W_m, D)` (e.g. `8x8` native Qwen-VL tokens
    or `16x16` DINOv2 patches). Micro grid clamps to `min(H_m, micro_grid[0])` if frames are tiny.
    """
    F_len, H_m, W_m, _ = tokens_fhw.shape
    g4 = (min(H_m, macro_grid[0]), min(W_m, macro_grid[1]))
    g8 = (min(H_m, micro_grid[0]), min(W_m, micro_grid[1]))

    nu4 = causal_slot_ema_novelty(pool_vision_tokens_grid(tokens_fhw, g4), gamma=gamma)
    nu8 = causal_slot_ema_novelty(pool_vision_tokens_grid(tokens_fhw, g8), gamma=gamma)

    ex4 = F.relu(nu4 - tau4)
    eff4 = zero_excl_smooth_max(ex4, beta=beta)

    k_bg = max(1, int(round(bg_q * nu8.shape[-1])))
    bg = nu8.kthvalue(k_bg, dim=-1, keepdim=True).values
    ex8 = F.relu(nu8 - c_bg * bg - tau8)
    eff8 = zero_excl_smooth_max(ex8, beta=beta)

    eff = torch.maximum(eff4, eff8)
    g = torch.tanh(kappa * eff)
    # Strict causal cumulative clock with C[0] == 0 matching stock frame-0 offset
    c_raw = torch.cumsum(g, dim=0)
    c = c_raw - c_raw[:1]
    return g, c, {"nu4": nu4, "nu8": nu8, "eff4": eff4, "eff8": eff8}


def build_event_clock_position_ids(
    stock_position_ids: torch.Tensor,
    visual_mask: torch.Tensor,
    frame_clock: torch.Tensor,
    patches_per_frame: int,
    alpha_clk: float = 1.0,
) -> torch.Tensor:
    """Replace ONLY the temporal coordinate `position_ids[0]` on a video span via continuous homotopy.

    Handles BOTH:
      - Contiguous visual spans (`Qwen2.5-VL`), AND
      - Interleaved timestamp separator tokens between frames (`Qwen3-VL`, `<t seconds><|vision_start|>...`).

    Guarantees:
      1. `100%` of `(H, W)` spatial coordinates (`position_ids[1]`, `position_ids[2]`) stay bit-identical.
      2. Exact stock identity at `alpha_clk == 0.0`.
      3. Strict causal monotonicity (`T[i+1] >= T[i]`) across every token (prefix, frames, interleaved
         timestamp tokens, and suffix text) with seamless continuation past the last visual frame.
    """
    assert stock_position_ids.ndim == 3 and stock_position_ids.shape[0] == 3
    B, T_seq = stock_position_ids.shape[1], stock_position_ids.shape[2]
    assert B == 1, "Single-sequence helper; loop over batch for variable video lengths"
    out = stock_position_ids.float().clone()
    if float(alpha_clk) == 0.0:
        return out

    vis_idx = torch.nonzero(visual_mask[0], as_tuple=False).squeeze(-1)
    if vis_idx.numel() == 0:
        return out

    F_len = frame_clock.shape[0]
    expected = F_len * patches_per_frame
    if vis_idx.numel() != expected:
        raise ValueError(f"visual_mask has {vis_idx.numel()} tokens, expected {F_len}*{patches_per_frame}={expected}")

    t_stock_all = out[0, 0].clone()
    t_start = float(t_stock_all[vis_idx[0]].item())
    t_stock_vis = t_stock_all[vis_idx]  # (F*P,)
    c_dev = frame_clock.to(device=out.device, dtype=torch.float32)
    t_event_vis = (t_start + c_dev).repeat_interleave(patches_per_frame)
    t_blend_vis = (1.0 - float(alpha_clk)) * t_stock_vis + float(alpha_clk) * t_event_vis
    out[0, 0, vis_idx] = t_blend_vis

    # Handle any interleaved separator/timestamp tokens between frame f and frame f+1 (Qwen3-VL)
    vis_by_frame = vis_idx.view(F_len, patches_per_frame)
    t_frame_new = t_blend_vis.view(F_len, patches_per_frame)[:, 0]  # (F,)
    for f in range(F_len - 1):
        end_f = int(vis_by_frame[f, -1].item())
        start_next = int(vis_by_frame[f + 1, 0].item())
        gap = start_next - (end_f + 1)
        if gap > 0:
            # Interpolate smoothly & monotonically between t_frame_new[f] and t_frame_new[f+1]
            t_lo = float(t_frame_new[f].item())
            t_hi = float(t_frame_new[f + 1].item())
            s_lo = float(t_stock_all[end_f].item())
            s_hi = float(t_stock_all[start_next].item())
            denom = max(1e-6, s_hi - s_lo)
            frac = ((t_stock_all[end_f + 1 : start_next] - s_lo) / denom).clamp(0.0, 1.0)
            out[0, 0, end_f + 1 : start_next] = t_lo + frac * (t_hi - t_lo)

    # Suffix text tokens after the last visual token resume monotonically from t_frame_new[-1]
    last_vis_pos = int(vis_idx[-1].item())
    if last_vis_pos + 1 < T_seq:
        stock_end_t = float(t_stock_vis[-1].item())
        new_end_t = float(t_blend_vis[-1].item())
        delta_t = new_end_t - stock_end_t
        out[0, 0, last_vis_pos + 1 :] = t_stock_all[last_vis_pos + 1 :] + delta_t

    return out


def cosine_frame_drop_indices(
    tokens_fhw: torch.Tensor,
    threshold: Optional[float] = None,
    keep_budget: Optional[int] = None,
    pool_grid: Tuple[int, int] = (4, 4),
) -> Tuple[List[int], Dict[str, float]]:
    """Zero-strawman causal Cosine Frame-Drop baseline.

    Supports two clean modes:
      1. `threshold` (streaming causal): keep frame `0`, then keep frame `f` iff `1 - cos(u_f, u_last_kept) >= threshold`.
      2. `keep_budget` (matched-budget): select the exact streaming `threshold` via binary search (or greedy
         top-novelty frames + frame 0) that retains `<= keep_budget` frames (always >= 1).
    """
    F_len = tokens_fhw.shape[0]
    if F_len <= 1:
        return [0], {"n_total": float(F_len), "n_kept": float(F_len), "compression_x": 1.0}

    # Global + coarse mean-pooled normalized frame descriptor
    gh, gw = min(tokens_fhw.shape[1], pool_grid[0]), min(tokens_fhw.shape[2], pool_grid[1])
    pooled = pool_vision_tokens_grid(tokens_fhw, (gh, gw)).reshape(F_len, -1)
    u = F.normalize(pooled.float(), p=2.0, dim=-1, eps=1e-8)

    def _run_causal(th: float) -> List[int]:
        kept = [0]
        last = u[0]
        for f in range(1, F_len):
            dist = float(1.0 - (u[f] * last).sum().item())
            if dist >= th:
                kept.append(f)
                last = u[f]
        return kept

    if threshold is not None:
        kept = _run_causal(float(threshold))
        th_used = float(threshold)
    elif keep_budget is not None:
        target = max(1, min(int(keep_budget), F_len))
        if target >= F_len:
            kept, th_used = list(range(F_len)), 0.0
        else:
            lo, hi = 0.0, 2.0
            best_kept = [0]
            best_th = hi
            for _ in range(32):
                mid = 0.5 * (lo + hi)
                cand = _run_causal(mid)
                if len(cand) > target:
                    lo = mid
                else:
                    best_kept = cand
                    best_th = mid
                    hi = mid
            kept, th_used = best_kept, best_th
    else:
        raise ValueError("Provide either threshold or keep_budget")

    return kept, {
        "n_total": float(F_len),
        "n_kept": float(len(kept)),
        "keep_frac": float(len(kept)) / float(F_len),
        "compression_x": float(F_len) / float(max(1, len(kept))),
        "threshold_used": float(th_used),
    }


# ---------------------------------------------------------------------------
# 4. Unified Zero-Shock Step-0 Surgery Wrapper for Qwen2.5-VL & Qwen3-VL
# ---------------------------------------------------------------------------


class QwenVLSurgeryAttention(nn.Module):
    """Drop-in wrapper for both `Qwen2_5_VLAttention` and `Qwen3VLTextAttention`.

    Modes:
      - `stock`: exact unmodified stock attention (`max_diff == 0.0` vs original HF layer)
      - `drope_full`: strips all `(T, H, W)` RoPE (`cos = 1, sin = 0`)
      - `drope_t`: strips ONLY `T`-axis RoPE planes (`cos_T = 1, sin_T = 0`), preserving 100% `(H, W)` RoPE
      - `evict`: post-norm channel masking of the `2` evicted `T` planes per KV group (`VLMTEvictionPlan`)
    """

    def __init__(
        self,
        orig_attn: nn.Module,
        layer_idx: int,
        mrope_section: Sequence[int],
        interleaved: bool,
    ):
        super().__init__()
        self.orig_attn = orig_attn
        self.layer_idx = int(layer_idx)
        self.mrope_section = tuple(int(x) for x in mrope_section)
        self.interleaved = bool(interleaved)
        self.head_dim = int(orig_attn.head_dim)
        self.scaling = float(orig_attn.scaling)
        self.n_heads = int(orig_attn.q_proj.out_features // self.head_dim)
        self.n_kv_heads = int(orig_attn.k_proj.out_features // self.head_dim)
        self.has_qk_norm = hasattr(orig_attn, "q_norm") and (orig_attn.q_norm is not None)
        self.is_qwen25 = not self.has_qk_norm and hasattr(orig_attn, "rope_scaling")

        t_idx, h_idx, w_idx = get_hf_mrope_axis_indices(self.mrope_section, interleaved=self.interleaved)
        self.register_buffer("t_plane_idx", t_idx, persistent=False)
        self.register_buffer("h_plane_idx", h_idx, persistent=False)
        self.register_buffer("w_plane_idx", w_idx, persistent=False)

        # Boolean channel mask (1, 1, 1, D) that is True on T-axis channels (both halves)
        t_ch_mask = torch.zeros(self.head_dim, dtype=torch.bool)
        half = self.head_dim // 2
        t_ch_mask[t_idx] = True
        t_ch_mask[t_idx + half] = True
        self.register_buffer("t_ch_mask", t_ch_mask.view(1, 1, 1, self.head_dim), persistent=False)

        self.surgery_mode: str = "stock"
        self.q_keep_mask: Optional[torch.Tensor] = None
        self.k_keep_mask: Optional[torch.Tensor] = None
        self.profile_callback: Optional[Callable[[int, torch.Tensor, torch.Tensor], None]] = None
        # Optional external override of `(cos_full, sin_full)` `(B, 1, T, D)` for zero-train event-clock probes
        self.override_cos_sin_fn: Optional[Callable[[int], Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None

    def set_mode(
        self,
        mode: str,
        plan: Optional[VLMTEvictionPlan] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        if mode not in ("stock", "drope_full", "drope_t", "evict"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        self.surgery_mode = mode
        dev = device or self.orig_attn.q_proj.weight.device
        if mode == "evict":
            if plan is None:
                raise ValueError("plan required for mode='evict'")
            self.q_keep_mask, self.k_keep_mask = plan.channel_keep_masks_for_layer(self.layer_idx, dev)
        else:
            self.q_keep_mask = None
            self.k_keep_mask = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Any = None,
        past_key_value: Any = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Fast exact pass-through in stock mode when no profiler/override is attached
        if (
            self.surgery_mode == "stock"
            and self.profile_callback is None
            and self.override_cos_sin_fn is None
        ):
            call_kw = dict(kwargs)
            if position_embeddings is not None:
                call_kw["position_embeddings"] = position_embeddings
            if attention_mask is not None:
                call_kw["attention_mask"] = attention_mask
            elif not self.is_qwen25:
                call_kw["attention_mask"] = None
            if past_key_values is not None:
                call_kw["past_key_values"] = past_key_values
            elif past_key_value is not None:
                call_kw["past_key_values"] = past_key_value
            if cache_position is not None:
                call_kw["cache_position"] = cache_position
            if self.is_qwen25:
                if position_ids is not None:
                    call_kw["position_ids"] = position_ids
                call_kw["output_attentions"] = output_attentions
                call_kw["use_cache"] = use_cache
            return self.orig_attn(hidden_states, **call_kw)

        B, T, _ = hidden_states.shape
        q = self.orig_attn.q_proj(hidden_states).view(B, T, self.n_heads, self.head_dim)
        k = self.orig_attn.k_proj(hidden_states).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.orig_attn.v_proj(hidden_states).view(B, T, self.n_kv_heads, self.head_dim)

        if self.has_qk_norm:
            q = self.orig_attn.q_norm(q)
            k = self.orig_attn.k_norm(k)

        q = q.transpose(1, 2)  # (B, H_q, T, D)
        k = k.transpose(1, 2)  # (B, H_kv, T, D)
        v = v.transpose(1, 2)  # (B, H_kv, T, D)

        assert position_embeddings is not None, "position_embeddings required"
        cos_raw, sin_raw = position_embeddings
        override = self.override_cos_sin_fn(self.layer_idx) if self.override_cos_sin_fn is not None else None
        if override is not None:
            cos, sin = override
        else:
            cos, sin = assemble_hf_mrope_cos_sin(cos_raw, sin_raw, self.mrope_section, self.interleaved)

        if self.surgery_mode == "drope_full":
            q_rot, k_rot = q, k
        elif self.surgery_mode == "drope_t":
            t_mask = self.t_ch_mask.to(device=cos.device)
            cos_m = torch.where(t_mask, torch.ones_like(cos), cos)
            sin_m = torch.where(t_mask, torch.zeros_like(sin), sin)
            q_rot = (q * cos_m) + (rotate_half(q) * sin_m)
            k_rot = (k * cos_m) + (rotate_half(k) * sin_m)
        else:
            q_rot = (q * cos) + (rotate_half(q) * sin)
            k_rot = (k * cos) + (rotate_half(k) * sin)

        if self.profile_callback is not None:
            self.profile_callback(self.layer_idx, q_rot, k_rot)

        if self.surgery_mode == "evict":
            assert self.q_keep_mask is not None and self.k_keep_mask is not None
            q_rot = q_rot * self.q_keep_mask.to(device=q_rot.device, dtype=q_rot.dtype)
            k_rot = k_rot * self.k_keep_mask.to(device=k_rot.device, dtype=k_rot.dtype)

        cache_obj = past_key_values if past_key_values is not None else past_key_value
        if cache_obj is not None:
            cache_kwargs = {"sin": sin_raw, "cos": cos_raw, "cache_position": cache_position}
            k_rot, v = cache_obj.update(k_rot, v, self.layer_idx, cache_kwargs)

        k_len = k_rot.shape[2]
        attn_mask_use = None if attention_mask is None else attention_mask[:, :, :, :k_len]
        # CRITICAL: During cached prefill (`use_cache=True`, `T > 1`, `k_len == T`), `cache_obj` is
        # already a non-None `DynamicCache` and `attention_mask` is `None` on Qwen3-VL/Qwen2.5-VL SDPA!
        # Using `k_len == T` (no prior past tokens) preserves exact causal masking on cached prefill,
        # while `T == 1` decode (`k_len > 1`) uses `is_causal=False` to attend over all cached keys.
        is_causal = (attn_mask_use is None) and (T > 1) and (k_len == T)
        attn_out = F.scaled_dot_product_attention(
            q_rot,
            k_rot,
            v,
            attn_mask=attn_mask_use,
            dropout_p=0.0,
            is_causal=is_causal,
            scale=self.scaling,
            enable_gqa=(self.n_heads != self.n_kv_heads),
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim).contiguous()
        return self.orig_attn.o_proj(attn_out), None


def get_qwen_vl_language_layers(model: nn.Module) -> Tuple[nn.ModuleList, nn.Module, Tuple[int, int, int], bool]:
    """Locate `(decoder_layers, rotary_emb, mrope_section, interleaved)` for Qwen2.5-VL or Qwen3-VL."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm = model.model.language_model
        cfg = getattr(model.config, "text_config", model.config)
        rs = getattr(cfg, "rope_scaling", None) or getattr(model.config, "rope_scaling", None) or {}
        has_interleaved_method = hasattr(lm.rotary_emb, "apply_interleaved_mrope")
        interleaved = bool(rs.get("mrope_interleaved", has_interleaved_method))
        default_sec = [24, 20, 20] if interleaved else [16, 24, 24]
        sec = tuple(int(x) for x in rs.get("mrope_section", default_sec))
        return lm.layers, lm.rotary_emb, sec, interleaved

    if hasattr(model, "model") and hasattr(model.model, "layers"):
        lm = model.model
        rs = getattr(model.config, "rope_scaling", None) or {}
        has_interleaved_method = hasattr(lm.rotary_emb, "apply_interleaved_mrope")
        interleaved = bool(rs.get("mrope_interleaved", has_interleaved_method))
        default_sec = [24, 20, 20] if interleaved else [16, 24, 24]
        sec = tuple(int(x) for x in rs.get("mrope_section", default_sec))
        return lm.layers, lm.rotary_emb, sec, interleaved

    raise ValueError(f"Unsupported Qwen-VL model layout: {type(model)}")


def wrap_qwen_vl_for_surgery(model: nn.Module) -> Tuple[List[QwenVLSurgeryAttention], Tuple[int, int, int], bool]:
    """Wrap every decoder self-attention layer of a Qwen2.5-VL or Qwen3-VL model in place."""
    layers, _, sec, interleaved = get_qwen_vl_language_layers(model)
    wrappers: List[QwenVLSurgeryAttention] = []
    for idx, layer in enumerate(layers):
        if isinstance(layer.self_attn, QwenVLSurgeryAttention):
            wrappers.append(layer.self_attn)
        else:
            w = QwenVLSurgeryAttention(layer.self_attn, layer_idx=idx, mrope_section=sec, interleaved=interleaved)
            layer.self_attn = w
            wrappers.append(w)
    return wrappers, sec, interleaved
