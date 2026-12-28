"""Drop-in Qwen2.5-VL / Qwen3-VL M-RoPE `T`-axis retrofit helper for `HelicalMRoPEGQA`.

Maps pretrained `(q_weight, k_weight, v_weight, o_weight)`, optional `(q_bias, k_bias, v_bias)`,
and optional Qwen3-VL per-head RMSNorm `(q_norm_weight, k_norm_weight)` into a single fused
`HelicalMRoPEGQA` block while preserving **100% of pretrained `(H, W)` spatial rotary planes**:
  - Given source `src_mrope_section = (src_t, src_h, src_w)` summing to `d_head // 2`
    (e.g., Qwen2.5-VL `(16, 24, 24)` contiguous + QKV bias, or Qwen3-VL `(24, 20, 20)` interleaved +
    `qk_norm=True` without QKV bias, or `d_head = 64` `(8, 12, 12)`), drops ONLY the `2`
    lowest-frequency temporal planes (`src_t - 2`) to make room for the 4-channel 14-bit Dekker
    double-`bf16` helical coordinates (`124 + 4 = 128` or `60 + 4 = 64`), keeping all `src_h` and
    `src_w` spatial planes untouched.
  - Supports both HuggingFace `half_split` (`rotate_half`: `(j, j + d_head/2)`) and `interleaved`
    (`(2j, 2j+1)`) source RoPE layouts, as well as both `mrope_interleaved=True` (Qwen3-VL) and
    `mrope_interleaved=False` (Qwen2 / Qwen2.5-VL).
  - Without `qk_norm`: rescales `Q` (weight and optional bias) by `1 / q_scale` so
    `HelicalMRoPEGQA`'s internal `q_scale` reproduces exact pretrained `q·k / sqrt(d_head)` logits.
  - With `qk_norm=True` (Qwen3-VL): keeps `q_weight` unscaled, maps `(q_norm_weight, k_norm_weight)`
    into the interleaved `d_head - 4` content layout, scales `qk_norm_eps` by `d_head / (d_head - 4)`,
    and scales `k_norm.weight` by `sqrt(d_head / (d_head - 4))` (while `q_scale` supplies the
    matching factor on `Q`), preserving exact step-0 parity on kept planes and unbiased logit scale.
  - Defaults to `value_mode="none"` (zero-step drop-in parity with pretrained VLM weights) or
    `value_mode="tslice"` (canonical GQA mode for brief continual video/GUI adaptation).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from helical_mrope.mrope_gqa import HelicalMRoPEGQA, build_mrope_axis_indices


def _select_and_interleave_1d(
    vec: torch.Tensor,
    d_head: int,
    keep_src_pairs: torch.Tensor,
    dst_pairs: torch.Tensor,
    rope_layout: str,
) -> torch.Tensor:
    """Map a `(d_head,)` per-head norm vector into interleaved `(d_head - 4,)` layout."""
    if vec.shape != (d_head,):
        raise ValueError(f"Expected 1D norm weight of shape ({d_head},), got {tuple(vec.shape)}")
    half = d_head // 2
    n_keep = len(keep_src_pairs)
    if rope_layout == "half_split":
        e_src, o_src = vec[:half], vec[half:]
    elif rope_layout == "interleaved":
        e_src, o_src = vec[0::2], vec[1::2]
    else:
        raise ValueError(f"rope_layout must be 'half_split' or 'interleaved', got {rope_layout!r}")
    e_dst = torch.empty((n_keep,), device=vec.device, dtype=vec.dtype)
    o_dst = torch.empty((n_keep,), device=vec.device, dtype=vec.dtype)
    e_dst[dst_pairs] = e_src[keep_src_pairs]
    o_dst[dst_pairs] = o_src[keep_src_pairs]
    return torch.stack([e_dst, o_dst], dim=-1).reshape(d_head - 4)


def _select_and_interleave_qk(
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    n_heads: int,
    d_head: int,
    keep_src_pairs: torch.Tensor,
    dst_pairs: torch.Tensor,
    rope_layout: str,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Map `(n_heads * d_head, d_model)` Q/K weights (& optional biases) into interleaved `(d_head - 4)` layout."""
    d_model = weight.shape[1]
    half = d_head // 2
    n_keep = len(keep_src_pairs)
    assert n_keep == half - 2 and len(dst_pairs) == n_keep

    w_h = weight.view(n_heads, d_head, d_model)
    if rope_layout == "half_split":
        even_src = w_h[:, :half, :]     # (H, half, D)
        odd_src = w_h[:, half:, :]      # (H, half, D)
    elif rope_layout == "interleaved":
        even_src = w_h[:, 0::2, :]
        odd_src = w_h[:, 1::2, :]
    else:
        raise ValueError(f"rope_layout must be 'half_split' or 'interleaved', got {rope_layout!r}")

    w_even_dst = torch.empty((n_heads, n_keep, d_model), device=weight.device, dtype=weight.dtype)
    w_odd_dst = torch.empty((n_heads, n_keep, d_model), device=weight.device, dtype=weight.dtype)
    w_even_dst[:, dst_pairs, :] = even_src[:, keep_src_pairs, :]
    w_odd_dst[:, dst_pairs, :] = odd_src[:, keep_src_pairs, :]
    w_out = torch.stack([w_even_dst, w_odd_dst], dim=2).reshape(n_heads * (d_head - 4), d_model)

    b_out: Optional[torch.Tensor] = None
    if bias is not None:
        b_h = bias.view(n_heads, d_head)
        if rope_layout == "half_split":
            be_src, bo_src = b_h[:, :half], b_h[:, half:]
        else:
            be_src, bo_src = b_h[:, 0::2], b_h[:, 1::2]
        be_dst = torch.empty((n_heads, n_keep), device=bias.device, dtype=bias.dtype)
        bo_dst = torch.empty((n_heads, n_keep), device=bias.device, dtype=bias.dtype)
        be_dst[:, dst_pairs] = be_src[:, keep_src_pairs]
        bo_dst[:, dst_pairs] = bo_src[:, keep_src_pairs]
        b_out = torch.stack([be_dst, bo_dst], dim=2).reshape(n_heads * (d_head - 4))

    return w_out, b_out


@torch.no_grad()
def retrofit_mrope_weights_into_helical(
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    o_weight: torch.Tensor,
    q_bias: Optional[torch.Tensor] = None,
    k_bias: Optional[torch.Tensor] = None,
    v_bias: Optional[torch.Tensor] = None,
    q_norm_weight: Optional[torch.Tensor] = None,
    k_norm_weight: Optional[torch.Tensor] = None,
    qk_norm_eps: float = 1e-6,
    d_head: int = 128,
    src_mrope_section: Optional[Tuple[int, int, int]] = None,
    mrope_interleaved: bool = True,
    rope_layout: str = "half_split",
    rope_base: float = 1_000_000.0,
    value_mode: str = "none",
    text_spatial_mode: str = "diagonal",
    text_clock_mode: str = "fixed",
    coarse_grid: Tuple[int, int] = (4, 4),
    d_gate: int = 32,
    init_u_std: float = 0.01,
    init_lambda_range: Tuple[float, float] = (1e-5, 1e-3),
    seed: int = 0,
) -> HelicalMRoPEGQA:
    """Warm-start a `HelicalMRoPEGQA` block from pretrained Qwen2.5-VL / Qwen3-VL weights.

    Preserves 100% of `(H, W)` spatial planes and the top `src_t - 2` temporal planes, mapping
    their exact pretrained frequencies into `HelicalMRoPEGQA.inv_freq_content`.
    """
    q_out, d_model = q_weight.shape
    k_out, d_k_in = k_weight.shape
    v_out, d_v_in = v_weight.shape
    if q_out % d_head != 0 or k_out % d_head != 0 or v_out != k_out:
        raise ValueError(
            f"Expected d_head={d_head} GQA projections, got q={tuple(q_weight.shape)}, "
            f"k={tuple(k_weight.shape)}, v={tuple(v_weight.shape)}"
        )
    if d_k_in != d_model or d_v_in != d_model or o_weight.shape != (d_model, q_out):
        raise ValueError("Mismatched d_model dimensions across (q, k, v, o) weights.")

    has_bias = any(b is not None for b in (q_bias, k_bias, v_bias))
    if has_bias and not all(b is not None for b in (q_bias, k_bias, v_bias)):
        raise ValueError("Provide either all of (q_bias, k_bias, v_bias) or none of them.")

    has_qk_norm = (q_norm_weight is not None) or (k_norm_weight is not None)
    if has_qk_norm and not (q_norm_weight is not None and k_norm_weight is not None):
        raise ValueError("Provide both q_norm_weight and k_norm_weight, or neither.")

    n_heads = q_out // d_head
    n_kv_heads = k_out // d_head
    half = d_head // 2
    if src_mrope_section is None:
        if d_head == 128:
            src_mrope_section = (24, 20, 20) if has_qk_norm else (16, 24, 24)
        else:
            src_mrope_section = (8, 12, 12)
    src_t, src_h, src_w = src_mrope_section
    if src_t + src_h + src_w != half or src_t < 3:
        raise ValueError(f"Invalid src_mrope_section={src_mrope_section} for d_head={d_head}")

    dst_mrope_section = (src_t - 2, src_h, src_w)
    dev = q_weight.device
    dt = q_weight.dtype

    # When qk_norm=True on (d_head - 4) dims, scale eps by d_head / (d_head - 4) so
    # mean(x_kept^2) + eps_scaled == (d_head / (d_head - 4)) * (mean(x_full^2) + eps)
    # whenever the 2 dropped T planes carry 0 energy.
    scaled_eps = qk_norm_eps * (float(d_head) / float(d_head - 4))

    helical = HelicalMRoPEGQA(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        d_head=d_head,
        d_gate=d_gate,
        mrope_section=dst_mrope_section,
        mrope_interleaved=mrope_interleaved,
        coarse_grid=coarse_grid,
        rope_base=rope_base,
        value_mode=value_mode,
        text_spatial_mode=text_spatial_mode,
        text_clock_mode=text_clock_mode,
        qk_norm=has_qk_norm,
        qk_norm_eps=scaled_eps,
        qkv_bias=has_bias,
    ).to(device=dev, dtype=dt)

    # Exact plane-index alignment: keep top (src_t - 2) T planes + ALL H & W planes from source
    src_t_idx, src_h_idx, src_w_idx = build_mrope_axis_indices(src_mrope_section, interleaved=mrope_interleaved)
    dst_t_idx, dst_h_idx, dst_w_idx = build_mrope_axis_indices(dst_mrope_section, interleaved=mrope_interleaved)
    keep_src_pairs = torch.cat([src_t_idx[:-2], src_h_idx, src_w_idx], dim=0).to(dev)
    dst_pairs = torch.cat([dst_t_idx, dst_h_idx, dst_w_idx], dim=0).to(dev)

    # Copy exact source rotary frequencies for each kept plane so spatial & temporal wavelengths match step-0
    src_inv_freq = 1.0 / (rope_base ** (torch.arange(0, half, device=dev, dtype=torch.float32) / float(half)))
    helical.inv_freq_content[dst_pairs] = src_inv_freq[keep_src_pairs]

    q_w_dst, q_b_dst = _select_and_interleave_qk(
        q_weight, q_bias, n_heads, d_head, keep_src_pairs, dst_pairs, rope_layout
    )
    k_w_dst, k_b_dst = _select_and_interleave_qk(
        k_weight, k_bias, n_kv_heads, d_head, keep_src_pairs, dst_pairs, rope_layout
    )

    if has_qk_norm:
        assert helical.q_norm is not None and helical.k_norm is not None
        assert q_norm_weight is not None and k_norm_weight is not None
        qn_dst = _select_and_interleave_1d(q_norm_weight, d_head, keep_src_pairs, dst_pairs, rope_layout)
        kn_dst = _select_and_interleave_1d(k_norm_weight, d_head, keep_src_pairs, dst_pairs, rope_layout)
        # On (d_head - 4) dims, inv_rms_kept = sqrt((d_head - 4)/d_head) * inv_rms_full.
        # For Q, helical.q_scale = sqrt(d_head/(d_head - 4)) cancels this factor exactly;
        # for K, multiply k_norm.weight by sqrt(d_head/(d_head - 4)) to match exactly.
        rms_comp = math.sqrt(float(d_head) / float(d_head - 4))
        helical.q_norm.weight.copy_(qn_dst.to(device=dev, dtype=helical.q_norm.weight.dtype))
        helical.k_norm.weight.copy_((kn_dst.float() * rms_comp).to(device=dev, dtype=helical.k_norm.weight.dtype))
    else:
        # Undo HelicalMRoPEGQA's internal q_scale so pre-adaptation q·k / sqrt(d_head) matches pretrained scale
        inv_q_scale = 1.0 / helical.q_scale
        q_w_dst = (q_w_dst.float() * inv_q_scale).to(dt)
        if q_b_dst is not None:
            q_b_dst = (q_b_dst.float() * inv_q_scale).to(dt)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    u_rows = (torch.randn((helical.u_dim, d_model), generator=gen, dtype=torch.float32) * init_u_std).to(
        device=dev, dtype=dt
    )
    fused_w = torch.cat([q_w_dst, k_w_dst, v_weight, u_rows], dim=0)
    assert fused_w.shape == helical.qkvu.weight.shape
    helical.qkvu.weight.copy_(fused_w)
    helical.o_proj.weight.copy_(o_weight)

    if has_bias:
        assert helical.qkvu.bias is not None and q_b_dst is not None and k_b_dst is not None and v_bias is not None
        u_bias = torch.zeros(helical.u_dim, device=dev, dtype=dt)
        helical.qkvu.bias.copy_(torch.cat([q_b_dst, k_b_dst, v_bias, u_bias], dim=0))

    # Gentle warm-start helical decay so step-0 attention closely tracks the pretrained checkpoint
    lam_lo, lam_hi = init_lambda_range
    init_lams = (
        torch.logspace(math.log10(lam_lo), math.log10(lam_hi), steps=n_kv_heads, dtype=torch.float32)
        if n_kv_heads > 1
        else torch.tensor([lam_lo], dtype=torch.float32)
    )
    helical.spiral_eta.copy_(torch.log(torch.expm1(init_lams)).to(device=dev, dtype=helical.spiral_eta.dtype))
    return helical


if __name__ == "__main__":
    # Smoke test demonstrating step-0 weight-transfer compatibility (diagnostic only;
    # see CLOSURE_M0_VLM_PAUSE.md for why from-scratch pretraining is required for full OOD gains).
    torch.manual_seed(0)
    d_model, n_heads, n_kv_heads, d_head = 256, 4, 2, 64
    q_w = torch.randn(n_heads * d_head, d_model) * 0.02
    k_w = torch.randn(n_kv_heads * d_head, d_model) * 0.02
    v_w = torch.randn(n_kv_heads * d_head, d_model) * 0.02
    o_w = torch.randn(d_model, n_heads * d_head) * 0.02
    qn_w = torch.ones(d_head)
    kn_w = torch.ones(d_head)
    hel = retrofit_mrope_weights_into_helical(
        q_weight=q_w, k_weight=k_w, v_weight=v_w, o_weight=o_w,
        q_norm_weight=qn_w, k_norm_weight=kn_w,
        d_head=d_head, src_mrope_section=(8, 12, 12), value_mode="none",
    ).eval()
    x = torch.randn(1, 2 * 16 + 4, d_model)
    with torch.no_grad():
        y, diag = hel(x, n_frames=2, grid_hw=(4, 4), return_diagnostics=True)
    print(f"[qwen_vl_retrofit] output shape={tuple(y.shape)}, finite={bool(torch.isfinite(y).all())}")
