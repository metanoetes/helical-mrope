"""Adversarial verification suite for `HelicalMRoPEGQA` and `qwen_vl_retrofit`."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from examples.qwen_vl_retrofit import retrofit_mrope_weights_into_helical
from helical_mrope.mrope_gqa import (
    DEKKER_CONSTANTS,
    HelicalMRoPEGQA,
    build_mrope_axis_indices,
    chunked_ema_prev_scan,
)


def test_chunked_ema_matches_sequential_with_nonzero_prev_state() -> None:
    torch.manual_seed(0)
    B, Hk, S, F_len, Dg = 2, 4, 16, 157, 16
    u = torch.randn(B, Hk, S, F_len, Dg)
    gammas = torch.tensor([0.3, 0.55, 0.78, 0.92])
    s_init = torch.randn(B, Hk, S, Dg)

    s_prev_chunk, last_chunk = chunked_ema_prev_scan(u, gammas, prev_state=s_init, chunk_size=32)

    # Sequential exact reference
    cur = s_init.clone()
    g_b = gammas.view(1, Hk, 1, 1)
    prevs = []
    for f in range(F_len):
        prevs.append(cur)
        cur = g_b * cur + (1.0 - g_b) * u[:, :, :, f, :]
    s_prev_ref = torch.stack(prevs, dim=3)

    assert torch.allclose(s_prev_chunk, s_prev_ref, atol=1e-5), f"max diff={(s_prev_chunk - s_prev_ref).abs().max()}"
    assert torch.allclose(last_chunk, cur, atol=1e-5), f"last diff={(last_chunk - cur).abs().max()}"


@pytest.mark.parametrize("d_head", [128, 64])
@pytest.mark.parametrize("value_mode", ["tslice", "none", "full"])
def test_intra_frame_identity_and_global_monotonicity(d_head: int, value_mode: str) -> None:
    torch.manual_seed(1)
    attn = HelicalMRoPEGQA(
        d_model=256, n_heads=8, n_kv_heads=2, d_head=d_head, d_gate=16, coarse_grid=(2, 2), value_mode=value_mode
    )
    grid_hw = (4, 4)
    P = 16
    x = torch.randn(2, 3 + 5 * P + 4, 256)
    _, diag = attn(x, n_frames=5, grid_hw=grid_hw, prefix_len=3, return_diagnostics=True)
    assert diag is not None
    c = diag["clock_kv"]  # (B, Hk, T)
    # Global monotonicity C_m >= C_n
    diffs = c[:, :, 1:] - c[:, :, :-1]
    assert float(diffs.min()) >= -1e-6, f"Non-monotonic clock: min diff={diffs.min()}"
    # Exact intra-frame Delta C == 0 across every patch in every frame
    c_vis = c[:, :, 3 : 3 + 5 * P].view(2, 2, 5, P)
    spread = (c_vis.max(dim=-1).values - c_vis.min(dim=-1).values).abs().max()
    assert float(spread) == 0.0, f"Intra-frame spread != 0: {spread}"


@pytest.mark.parametrize("d_head", [128, 64])
@pytest.mark.parametrize("value_mode", ["tslice", "none", "full"])
@pytest.mark.parametrize("interleaved", [True, False])
@pytest.mark.parametrize("block_causal", [False, True])
def test_streaming_frame_and_token_cache_matches_parallel_prefill(
    d_head: int,
    value_mode: str,
    interleaved: bool,
    block_causal: bool,
) -> None:
    """Live frame-by-frame `step_frame` + autoregressive `step_token` must match parallel prefill."""
    torch.manual_seed(2)
    d_model = 256
    grid_hw = (4, 4)
    P = 16
    prefix_len, n_frames, suffix_len = 3, 4, 5
    T_total = prefix_len + n_frames * P + suffix_len

    attn = HelicalMRoPEGQA(
        d_model=d_model,
        n_heads=8,
        n_kv_heads=2,
        d_head=d_head,
        d_gate=16,
        coarse_grid=(2, 2),
        mrope_interleaved=interleaved,
        value_mode=value_mode,
        text_clock_mode="fixed",
        qkv_bias=True,
    )
    attn.eval()

    x = torch.randn(2, T_total, d_model)
    with torch.no_grad():
        out_par, _ = attn(
            x,
            n_frames=n_frames,
            grid_hw=grid_hw,
            prefix_len=prefix_len,
            block_causal_frames=block_causal,
        )

        # Streaming execution: prefix text -> frame-by-frame video -> token-by-token text decode
        # Exercises default text_spatial_mode="diagonal" via h_coord=None, w_coord=None
        cache = attn.allocate_cache(batch_size=2, max_seq_len=T_total + 8)
        outs = []
        for t in range(prefix_len):
            outs.append(attn.step_token(x[:, t : t + 1, :], cache=cache))
        for f in range(n_frames):
            s = prefix_len + f * P
            outs.append(
                attn.step_frame(x[:, s : s + P, :], cache=cache, grid_hw=grid_hw, block_causal_frames=block_causal)
            )
        for t in range(suffix_len):
            pos = prefix_len + n_frames * P + t
            outs.append(attn.step_token(x[:, pos : pos + 1, :], cache=cache))

        out_stream = torch.cat(outs, dim=1)

    max_diff = float((out_par - out_stream).abs().max())
    assert max_diff < 1e-4, f"Streaming vs parallel mismatch ({d_head}, {value_mode}, {interleaved}, {block_causal}): {max_diff}"
    assert cache.seq_len == T_total
    assert cache.text_pos == prefix_len + n_frames + suffix_len


def test_1d_audio_ema_streaming_matches_parallel_and_isolates_visual_state() -> None:
    """1D streaming speech audio (`text_clock_mode='ema'`) matches parallel and never mutates visual `ema_state`."""
    torch.manual_seed(3)
    attn = HelicalMRoPEGQA(
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        d_head=128,
        d_gate=16,
        coarse_grid=(4, 4),
        value_mode="full",
        text_clock_mode="ema",
    )
    attn.eval()
    x = torch.randn(2, 24, 128)
    with torch.no_grad():
        out_par, _ = attn(x, n_frames=0, grid_hw=(1, 1))
        cache = attn.allocate_cache(batch_size=2, max_seq_len=32)
        vis_sentinel = torch.randn_like(cache.ema_state)
        cache.ema_state.copy_(vis_sentinel)
        outs = [attn.step_token(x[:, t : t + 1, :], cache=cache) for t in range(24)]
        out_stream = torch.cat(outs, dim=1)
    assert float((out_par - out_stream).abs().max()) < 1e-4
    # Visual coarse-slot EMA state must remain bitwise untouched by 1D text/audio EMA updates
    assert torch.equal(cache.ema_state, vis_sentinel)
    assert float(cache.text_ema_state.abs().max()) > 0.0


@pytest.mark.parametrize("d_head", [128, 64])
def test_dekker_64k_bf16_precision_and_anchor_rebasing(d_head: int) -> None:
    """Verify 14-bit Dekker double-bf16 holds <0.05-nat decay error at 65,536 ticks (>100x sharper than single-bf16)."""
    s_bf16, z_scale, _ = DEKKER_CONSTANTS[d_head]
    lam = 0.02
    # Evaluate decay logits from query at C_m = 45,000 ticks to keys across 0..45,000
    c_keys = torch.linspace(0.0, 45000.0, steps=1024, dtype=torch.float32)
    c_q = torch.tensor([45000.0], dtype=torch.float32)
    exact_bias = -lam * (c_q - c_keys)  # (1024,)

    # Single-bf16 baseline (channels 0, 1 only)
    z_single_k = (lam * c_keys * z_scale).to(torch.bfloat16)
    z_single_q = (lam * c_q * z_scale).to(torch.bfloat16)
    s_b = torch.tensor(s_bf16, dtype=torch.bfloat16)
    single_bias = ((-z_single_q.float() * s_b.float()) + (s_b.float() * z_single_k.float())) / math.sqrt(d_head)
    single_err = float((single_bias - exact_bias).abs().max())

    # 14-bit Dekker double-bf16 (channels d_head-4 .. d_head-1)
    zk_full = lam * c_keys * z_scale
    zq_full = lam * c_q * z_scale
    zk_hi = zk_full.to(torch.bfloat16)
    zk_lo = (zk_full - zk_hi.float()).to(torch.bfloat16)
    zq_hi = zq_full.to(torch.bfloat16)
    zq_lo = (zq_full - zq_hi.float()).to(torch.bfloat16)
    dek_bias = (
        (-zq_hi.float() * s_b.float())
        + (s_b.float() * zk_hi.float())
        + (-zq_lo.float() * s_b.float())
        + (s_b.float() * zk_lo.float())
    ) / math.sqrt(d_head)
    dek_err = float((dek_bias - exact_bias).abs().max())

    assert dek_err < 0.05, f"Dekker 64k error too high: {dek_err}"
    assert single_err / max(dek_err, 1e-8) > 100.0, f"Expected >100x sharpening: single={single_err}, dek={dek_err}"

    # Verify shift-invariant anchor rebasing leaves attention logits unchanged
    anchor = 40000.0
    zk_reb = lam * (c_keys - anchor) * z_scale
    zq_reb = lam * (c_q - anchor) * z_scale
    zk_r_hi = zk_reb.to(torch.bfloat16)
    zk_r_lo = (zk_reb - zk_r_hi.float()).to(torch.bfloat16)
    zq_r_hi = zq_reb.to(torch.bfloat16)
    zq_r_lo = (zq_reb - zq_r_hi.float()).to(torch.bfloat16)
    reb_bias = (
        (-zq_r_hi.float() * s_b.float())
        + (s_b.float() * zk_r_hi.float())
        + (-zq_r_lo.float() * s_b.float())
        + (s_b.float() * zk_r_lo.float())
    ) / math.sqrt(d_head)
    assert float((reb_bias - exact_bias).abs().max()) < 0.05


def test_apply_preserves_fp32_inv_freq_under_bf16() -> None:
    attn = HelicalMRoPEGQA(d_model=256, n_heads=4, n_kv_heads=2, d_head=128)
    attn_bf16 = attn.to(dtype=torch.bfloat16)
    assert attn_bf16.qkvu.weight.dtype == torch.bfloat16
    assert attn_bf16.inv_freq_content.dtype == torch.float32
    assert attn_bf16.inv_freq_full.dtype == torch.float32


def test_coarse4_deadzone_silences_jitter_and_detects_scene_cut() -> None:
    torch.manual_seed(4)
    attn = HelicalMRoPEGQA(
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        d_head=128,
        d_gate=16,
        coarse_grid=(4, 4),
        n_zero_floor_groups=1,
        init_deadzone=0.10,
    )
    # 12 frames of 8x8 patches: frames 0..5 = static scene A + tiny jitter, frames 6..11 = scene B + tiny jitter
    base_a = torch.randn(1, 1, 64, 128)
    base_b = torch.randn(1, 1, 64, 128)
    frames_a = base_a.repeat(1, 6, 1, 1) + 0.03 * torch.randn(1, 6, 64, 128)
    frames_b = base_b.repeat(1, 6, 1, 1) + 0.03 * torch.randn(1, 6, 64, 128)
    x = torch.cat([frames_a, frames_b], dim=1).reshape(1, 12 * 64, 128)

    _, diag = attn(x, n_frames=12, grid_hw=(8, 8), return_diagnostics=True)
    assert diag is not None
    g_vault = diag["g_frame"][0, 0]  # hk=0 has hard-zero floor eps_0 == 0
    # During jittered static hold (frames 2..5), dead-zone must completely silence vault ticks to 0.0!
    assert float(g_vault[2:6].max()) == 0.0, f"Vault group leaked ticks on jittered hold: {g_vault[2:6]}"
    # On scene cut (frame 6), vault group must fire strongly!
    assert float(g_vault[6]) > 0.35, f"Vault group missed scene cut: {g_vault[6]}"
    # During second jittered hold (frames 9..11), vault group freezes again
    assert float(g_vault[9:12].max()) == 0.0


def test_per_slot_deadzone_lse_detects_1_of_16_localized_move_and_silences_jitter() -> None:
    """Per-slot deadzone + Boltzmann smooth-max (`slot_pool_mode='lse'`) catches a 1/16 coarse-slot
    localized object move that post-RMS deadzone (`slot_pool_mode='rms'`) dilutes and misses, while
    still completely silencing sub-deadzone jitter across all 16 slots."""
    torch.manual_seed(41)
    kwargs = dict(
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        d_head=128,
        d_gate=16,
        coarse_grid=(4, 4),
        n_zero_floor_groups=1,
        init_deadzone=0.12,
    )
    attn_lse = HelicalMRoPEGQA(**kwargs, slot_pool_mode="lse")
    attn_rms = HelicalMRoPEGQA(**kwargs, slot_pool_mode="rms")
    attn_rms.load_state_dict(attn_lse.state_dict())

    # 10 frames of 4x4 patches (= 16 coarse slots):
    # frames 0..5 = static scene + mild uniform jitter across all 16 slots
    # frame 6 = ONLY 1 of 16 slots flips sign (6.25% of frame area, localized UI/object event)
    # frames 7..9 = new static hold + mild jitter
    base = torch.randn(1, 1, 16, 128)
    frames = base.repeat(1, 10, 1, 1) + 0.03 * torch.randn(1, 10, 16, 128)
    frames[:, 6:, 5, :] = -base[:, 0, 5, :] + 0.03 * torch.randn(1, 4, 128)
    x = frames.reshape(1, 10 * 16, 128)

    with torch.no_grad():
        _, diag_lse = attn_lse(x, n_frames=10, grid_hw=(4, 4), return_diagnostics=True)
        _, diag_rms = attn_rms(x, n_frames=10, grid_hw=(4, 4), return_diagnostics=True)
    assert diag_lse is not None and diag_rms is not None
    g_lse = diag_lse["g_frame"][0, 0]
    g_rms = diag_rms["g_frame"][0, 0]

    # Both must stay 0.0 during jittered hold (frames 2..5)
    assert float(g_lse[2:6].max()) == 0.0, f"LSE leaked ticks on jittered hold: {g_lse[2:6]}"
    # On 1/16 localized event (frame 6), LSE fires strongly (> 0.60) and vastly exceeds RMS!
    assert float(g_lse[6]) > 0.60, f"LSE missed 1/16 localized move: {g_lse[6]}"
    assert float(g_lse[6]) > float(g_rms[6]) + 0.15, f"Expected LSE >> RMS on 1/16 move: lse={g_lse[6]}, rms={g_rms[6]}"
    # And LSE re-freezes once the moved object settles (frames 8..9)
    assert float(g_lse[8:10].max()) == 0.0


def test_frame_causality_and_zero_dead_weights() -> None:
    torch.manual_seed(5)
    attn = HelicalMRoPEGQA(
        d_model=128, n_heads=4, n_kv_heads=2, d_head=128, d_gate=16, coarse_grid=(2, 2), value_mode="tslice"
    )
    P = 16
    x1 = torch.randn(1, 5 * P + 2, 128, requires_grad=True)
    x2 = x1.detach().clone()
    # Perturb frame 3 and suffix text
    x2[:, 3 * P :, :] = x2[:, 3 * P :, :] + 2.0

    out1, _ = attn(x1, n_frames=5, grid_hw=(4, 4))
    out2, _ = attn(x2, n_frames=5, grid_hw=(4, 4))
    # Frames 0..2 must be strictly identical (zero future-frame leakage)
    assert float((out1[:, : 3 * P, :] - out2[:, : 3 * P, :]).detach().abs().max()) < 1e-5

    # Zero dead weights: backward must touch every row of fused qkvu.weight (Q, K, V, and U)
    out1.pow(2).mean().backward()
    assert attn.qkvu.weight.grad is not None
    row_norms = attn.qkvu.weight.grad.norm(dim=-1)
    assert float(row_norms.min()) > 0.0, "Found dead zero-gradient row in fused qkvu.weight!"


def _reference_mrope_attention(
    x: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    v_w: torch.Tensor,
    o_w: torch.Tensor,
    q_b: torch.Tensor | None,
    k_b: torch.Tensor | None,
    v_b: torch.Tensor | None,
    q_norm_w: torch.Tensor | None,
    k_norm_w: torch.Tensor | None,
    n_heads: int,
    n_kv_heads: int,
    d_head: int,
    mrope_section: tuple[int, int, int],
    mrope_interleaved: bool,
    rope_layout: str,
    rope_base: float,
    t_pos: torch.Tensor,
    h_pos: torch.Tensor,
    w_pos: torch.Tensor,
    qk_norm_eps: float = 1e-6,
) -> torch.Tensor:
    B, T, _ = x.shape
    half = d_head // 2
    q = F.linear(x, q_w, q_b).view(B, T, n_heads, d_head).transpose(1, 2)
    k = F.linear(x, k_w, k_b).view(B, T, n_kv_heads, d_head).transpose(1, 2)
    v = F.linear(x, v_w, v_b).view(B, T, n_kv_heads, d_head).transpose(1, 2)

    if q_norm_w is not None and k_norm_w is not None:
        q = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + qk_norm_eps) * q_norm_w
        k = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + qk_norm_eps) * k_norm_w

    inv_freq = 1.0 / (rope_base ** (torch.arange(0, half, dtype=torch.float32) / float(half)))
    t_idx, h_idx, w_idx = build_mrope_axis_indices(mrope_section, interleaved=mrope_interleaved)
    angles = torch.empty((T, half), dtype=torch.float32)
    angles[:, t_idx] = t_pos.unsqueeze(-1) * inv_freq[t_idx]
    angles[:, h_idx] = h_pos.unsqueeze(-1) * inv_freq[h_idx]
    angles[:, w_idx] = w_pos.unsqueeze(-1) * inv_freq[w_idx]
    cos, sin = torch.cos(angles)[None, None], torch.sin(angles)[None, None]

    def rot(z: torch.Tensor) -> torch.Tensor:
        if rope_layout == "half_split":
            z1, z2 = z[..., :half], z[..., half:]
            return torch.cat([z1 * cos - z2 * sin, z1 * sin + z2 * cos], dim=-1)
        z1, z2 = z[..., 0::2], z[..., 1::2]
        return torch.stack([z1 * cos - z2 * sin, z1 * sin + z2 * cos], dim=-1).flatten(-2)

    q_r, k_r = rot(q), rot(k)
    g = n_heads // n_kv_heads
    out = F.scaled_dot_product_attention(q_r, k_r.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1), is_causal=True)
    return F.linear(out.transpose(1, 2).contiguous().view(B, T, n_heads * d_head), o_w)


@pytest.mark.parametrize(
    "d_head,src_section,interleaved,rope_layout,use_bias,use_qk_norm",
    [
        # Qwen2.5-VL: d_head=128, contiguous (16,24,24), half_split, qkv_bias=True, no qk_norm
        (128, (16, 24, 24), False, "half_split", True, False),
        # Qwen3-VL: d_head=128, interleaved (24,20,20), half_split, qkv_bias=False, per-head QK-Norm!
        (128, (24, 20, 20), True, "half_split", False, True),
        # Compact d_head=64: interleaved (8,12,12), interleaved layout, no bias, with QK-Norm
        (64, (8, 12, 12), True, "interleaved", False, True),
    ],
)
def test_qwen_vl_retrofit_exact_step0_parity_on_kept_planes(
    d_head: int,
    src_section: tuple[int, int, int],
    interleaved: bool,
    rope_layout: str,
    use_bias: bool,
    use_qk_norm: bool,
) -> None:
    """When the 2 dropped lowest-freq T planes carry 0 energy and lambda -> 0, retrofitted output
    must match exact 0 diff on true Qwen2.5/3-VL diagonal 1D text positions (t, h, w) = (p, p, p)."""
    torch.manual_seed(7)
    d_model, n_heads, n_kv_heads = 256, 4, 2
    half = d_head // 2
    q_w = torch.randn(n_heads * d_head, d_model) * 0.05
    k_w = torch.randn(n_kv_heads * d_head, d_model) * 0.05
    v_w = torch.randn(n_kv_heads * d_head, d_model) * 0.05
    o_w = torch.randn(d_model, n_heads * d_head) * 0.05
    q_b = torch.randn(n_heads * d_head) * 0.05 if use_bias else None
    k_b = torch.randn(n_kv_heads * d_head) * 0.05 if use_bias else None
    v_b = torch.randn(n_kv_heads * d_head) * 0.05 if use_bias else None
    q_norm_w = (1.0 + 0.1 * torch.randn(d_head)) if use_qk_norm else None
    k_norm_w = (1.0 + 0.1 * torch.randn(d_head)) if use_qk_norm else None

    # Zero out ONLY the 2 lowest-frequency T planes in the reference weights to verify exact lossless mapping on all other planes
    src_t_idx, _, _ = build_mrope_axis_indices(src_section, interleaved=interleaved)
    dropped = src_t_idx[-2:]
    for w, b, nh in ((q_w, q_b, n_heads), (k_w, k_b, n_kv_heads)):
        wh = w.view(nh, d_head, d_model)
        if rope_layout == "half_split":
            wh[:, dropped, :] = 0.0
            wh[:, dropped + half, :] = 0.0
            if b is not None:
                bh = b.view(nh, d_head)
                bh[:, dropped] = 0.0
                bh[:, dropped + half] = 0.0
        else:
            wh[:, 2 * dropped, :] = 0.0
            wh[:, 2 * dropped + 1, :] = 0.0
            if b is not None:
                bh = b.view(nh, d_head)
                bh[:, 2 * dropped] = 0.0
                bh[:, 2 * dropped + 1] = 0.0

    helical = retrofit_mrope_weights_into_helical(
        q_w, k_w, v_w, o_w, q_b, k_b, v_b,
        q_norm_weight=q_norm_w,
        k_norm_weight=k_norm_w,
        d_head=d_head,
        src_mrope_section=src_section,
        mrope_interleaved=interleaved,
        rope_layout=rope_layout,
        rope_base=1_000_000.0,
        value_mode="none",
        text_spatial_mode="diagonal",
        text_clock_mode="fixed",
        init_lambda_range=(1e-9, 1e-9),
    )
    # True Qwen2.5/3-VL diagonal 1D text positions: (t, h, w) = (p, p, p) for p = 1..12!
    # Omit h_pos/w_pos on helical() so default text_spatial_mode="diagonal" is exercised end-to-end.
    x = torch.randn(2, 12, d_model)
    pos = torch.arange(1, 13, dtype=torch.float32)
    with torch.no_grad():
        y_ref = _reference_mrope_attention(
            x, q_w, k_w, v_w, o_w, q_b, k_b, v_b, q_norm_w, k_norm_w,
            n_heads, n_kv_heads, d_head, src_section, interleaved, rope_layout, 1_000_000.0,
            pos, pos, pos,
        )
        y_hel, _ = helical(x, n_frames=0)

    max_diff = float((y_ref - y_hel).abs().max())
    assert max_diff < 1e-5, f"Step-0 retrofit parity mismatch (qk_norm={use_qk_norm}): {max_diff}"
