"""Adversarial CPU unit tests for `helical_mrope.qwen_vl_surgery`."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from helical_mrope.qwen_vl_surgery import (
    QwenVLSurgeryAttention,
    assemble_hf_mrope_cos_sin,
    build_event_clock_position_ids,
    build_t_eviction_plan,
    classify_vlm_kv_roles,
    compute_gqa_head_attention_stats_for_batch,
    compute_gqa_plane_stats_for_batch,
    compute_multiscale_vision_clock,
    cosine_frame_drop_indices,
    get_hf_mrope_axis_indices,
    zero_excl_smooth_max,
)


def test_hf_mrope_axis_indices_exact_qwen25_and_qwen3() -> None:
    # Qwen2.5-VL: contiguous [16, 24, 24]
    t25, h25, w25 = get_hf_mrope_axis_indices((16, 24, 24), interleaved=False)
    assert t25.tolist() == list(range(0, 16))
    assert h25.tolist() == list(range(16, 40))
    assert w25.tolist() == list(range(40, 64))

    # Qwen3-VL: interleaved [24, 20, 20] matching HF apply_interleaved_mrope!
    t3, h3, w3 = get_hf_mrope_axis_indices((24, 20, 20), interleaved=True)
    assert h3.tolist() == list(range(1, 60, 3))
    assert w3.tolist() == list(range(2, 60, 3))
    assert t3.tolist() == list(range(0, 60, 3)) + [60, 61, 62, 63]
    assert len(t3) == 24 and len(h3) == 20 and len(w3) == 20
    assert sorted(t3.tolist() + h3.tolist() + w3.tolist()) == list(range(64))


def test_gqa_plane_stats_matches_exact_o_t2_reference() -> None:
    """Verify O(T) GQA causal variance matches brute-force O(T^2) reference to < 1e-11."""
    torch.manual_seed(7)
    B, H_q, H_kv, T, D = 2, 8, 2, 48, 32
    G = H_q // H_kv
    half = D // 2
    scale = 1.0 / math.sqrt(D)
    q = torch.randn(B, H_q, T, D, dtype=torch.float64) + 3.0  # high DC offset stress test
    k = torch.randn(B, H_kv, T, D, dtype=torch.float64) + 5.0

    q_ms, k_ms, lvar = compute_gqa_plane_stats_for_batch(q, k, min_query_pos=8)

    # Brute-force O(T^2) reference
    lvar_ref = torch.zeros((H_kv, half), dtype=torch.float64)
    for hk in range(H_kv):
        for j in range(half):
            acc = []
            for b in range(B):
                ke = k[b, hk, :, j]
                ko = k[b, hk, :, j + half]
                for g_i in range(G):
                    h = hk * G + g_i
                    for m in range(8, T):
                        ell = (q[b, h, m, j] * ke[: m + 1] + q[b, h, m, j + half] * ko[: m + 1]) * scale
                        acc.append(ell.var(unbiased=False))
            lvar_ref[hk, j] = torch.stack(acc).mean()

    assert torch.allclose(lvar, lvar_ref, atol=1e-11, rtol=1e-10), f"max diff={(lvar - lvar_ref).abs().max()}"
    assert q_ms.shape == (H_kv, half) and k_ms.shape == (H_kv, half)


def test_t_only_eviction_never_touches_spatial_hw_planes() -> None:
    torch.manual_seed(11)
    n_layers, n_heads, n_kv_heads, d_head = 4, 32, 8, 128
    t_idx, h_idx, w_idx = get_hf_mrope_axis_indices((24, 20, 20), interleaved=True)
    hw_set = set(h_idx.tolist() + w_idx.tolist())
    # Make HW planes artificially tiny so an unconstrained selector would pick them!
    lstd = torch.ones((n_layers, n_kv_heads, 64), dtype=torch.float64)
    lstd[:, :, h_idx] = 1e-6
    lstd[:, :, w_idx] = 1e-6
    lstd[:, :, t_idx] = torch.linspace(0.5, 2.0, steps=24, dtype=torch.float64)

    for mode in ("blind_last2_t", "blind_first2_t", "layer_min_logit_std_t", "kvgroup_min_logit_std_t"):
        plan = build_t_eviction_plan(
            name=mode,
            mode=mode,
            n_layers=n_layers,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            d_head=d_head,
            t_plane_indices=t_idx,
            logit_std_kv=lstd,
            n_evict=2,
        )
        evicted = set(plan.planes_kv.reshape(-1).tolist())
        assert evicted.isdisjoint(hw_set), f"Mode {mode} evicted HW planes: {evicted & hw_set}"
        qm, km = plan.channel_keep_masks_for_layer(0, torch.device("cpu"))
        assert qm.shape == (1, n_heads, 1, d_head) and km.shape == (1, n_kv_heads, 1, d_head)
        # Every HW channel must be 1.0
        for p in hw_set:
            assert float(qm[0, :, 0, p].min()) == 1.0
            assert float(qm[0, :, 0, p + 64].min()) == 1.0
            assert float(km[0, :, 0, p].min()) == 1.0
            assert float(km[0, :, 0, p + 64].min()) == 1.0
        # Exactly 4 channels zeroed per head (124 kept)
        assert int((km[0, 0, 0] == 0.0).sum().item()) == 4
        assert int((qm[0, 0, 0] == 0.0).sum().item()) == 4


def test_multiscale_clock_finite_diff_gradients_and_zero_idle_no_nan() -> None:
    """Verify zero_excl_smooth_max and multiscale clock have zero NaNs at idle and exact gradients when active."""
    # 1. Exact zero idle gradient check (must be 0.0, NEVER NaN!)
    ex_zero = torch.zeros((4, 64), dtype=torch.float64, requires_grad=True)
    y_zero = zero_excl_smooth_max(ex_zero, beta=12.0).sum()
    y_zero.backward()
    assert torch.isfinite(ex_zero.grad).all() and float(ex_zero.grad.abs().max()) == 0.0

    # 2. Active finite-difference check
    torch.manual_seed(3)
    ex_act = torch.tensor([[0.0, 0.0, 0.18, 0.31, 0.0]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: zero_excl_smooth_max(x, beta=12.0), (ex_act,), eps=1e-6, atol=1e-4)

    # 3. Causal invariance: changing future frame F-1 must NOT change clock at frames 0..F-2
    vid = torch.randn(8, 8, 8, 32, dtype=torch.float32)
    g1, c1, _ = compute_multiscale_vision_clock(vid)
    vid2 = vid.clone()
    vid2[-1] = torch.randn(8, 8, 32)
    g2, c2, _ = compute_multiscale_vision_clock(vid2)
    assert torch.allclose(g1[:-1], g2[:-1], atol=1e-7)
    assert torch.allclose(c1[:-1], c2[:-1], atol=1e-7)
    assert float(c1[0]) == 0.0
    assert float((c1[1:] - c1[:-1]).min()) >= 0.0


def test_event_clock_position_ids_preserves_hw_and_suffix_continuity() -> None:
    # 2 prefix text + 4 frames * 4 patches + 3 suffix text = 21 tokens
    P = 4
    F_len = 4
    pos = torch.zeros((3, 1, 2 + F_len * P + 3), dtype=torch.long)
    # Prefix text: diagonal (0,0,0), (1,1,1)
    for i in range(2):
        pos[:, 0, i] = i
    # Video frames: t = 2, 3, 4, 5; h,w in 2x2
    idx = 2
    for f in range(F_len):
        for r in range(2):
            for c in range(2):
                pos[0, 0, idx] = 2 + f
                pos[1, 0, idx] = r
                pos[2, 0, idx] = c
                idx += 1
    # Suffix text: diagonal 6, 7, 8
    for s in range(3):
        pos[:, 0, idx + s] = 6 + s

    vis_mask = torch.zeros((1, 21), dtype=torch.bool)
    vis_mask[0, 2:18] = True
    # Frames 1 & 2 are idle (clock stays at 0.0), frame 3 jumps +1.0 -> clock = [0, 0, 0, 1]
    c_ev = torch.tensor([0.0, 0.0, 0.0, 1.0])

    # alpha_clk = 0.0 must be bit-identical to stock!
    out0 = build_event_clock_position_ids(pos, vis_mask, c_ev, patches_per_frame=P, alpha_clk=0.0)
    assert torch.equal(out0, pos.float())

    # alpha_clk = 1.0 preserves H & W identically, compresses T from 2..5 -> 2..3, and shifts suffix 6..8 -> 4..6
    out1 = build_event_clock_position_ids(pos, vis_mask, c_ev, patches_per_frame=P, alpha_clk=1.0)
    assert torch.equal(out1[1], pos[1].float())
    assert torch.equal(out1[2], pos[2].float())
    assert out1[0, 0, 2:18].tolist() == [2.0] * 12 + [3.0] * 4
    assert out1[0, 0, 18:].tolist() == [4.0, 5.0, 6.0]

    # Qwen3-VL interleaved timestamp separator tokens between frames must ALSO stay strictly monotonic!
    # Layout: 2 prefix + [4 vis + 2 sep] * 3 + 4 vis + 2 suffix = 26 tokens
    pos3 = torch.zeros((3, 1, 26), dtype=torch.long)
    vis3 = torch.zeros((1, 26), dtype=torch.bool)
    t_cur = 0
    cur = 0
    for _ in range(2):
        pos3[:, 0, cur] = t_cur; t_cur += 1; cur += 1
    for f in range(4):
        for r in range(2):
            for c in range(2):
                pos3[0, 0, cur] = t_cur; pos3[1, 0, cur] = r; pos3[2, 0, cur] = c
                vis3[0, cur] = True; cur += 1
        t_cur += 1
        if f < 3:
            for _ in range(2):
                pos3[:, 0, cur] = t_cur; t_cur += 1; cur += 1
    for _ in range(2):
        pos3[:, 0, cur] = t_cur; t_cur += 1; cur += 1

    out3 = build_event_clock_position_ids(pos3, vis3, c_ev, patches_per_frame=4, alpha_clk=1.0)
    assert torch.equal(out3[1], pos3[1].float()) and torch.equal(out3[2], pos3[2].float())
    # Strictly causally monotonic across every single token (prefix, frames, separators, suffix)!
    diffs = out3[0, 0, 1:] - out3[0, 0, :-1]
    assert float(diffs.min()) >= -1e-6, f"Non-monotonic interleaved T clock: {out3[0, 0].tolist()}"
    # Idle frames 0, 1, 2 and separators between them all freeze at t=2.0
    assert out3[0, 0, 2:18].max().item() == 2.0 and out3[0, 0, 2:18].min().item() == 2.0


def test_cosine_frame_drop_causality_and_budget() -> None:
    torch.manual_seed(5)
    base_a = torch.randn(1, 8, 8, 32)
    base_b = torch.randn(1, 8, 8, 32)
    # 10 frames of A, then 10 frames of B
    vid = torch.cat([base_a.repeat(10, 1, 1, 1), base_b.repeat(10, 1, 1, 1)], dim=0)
    kept, info = cosine_frame_drop_indices(vid, threshold=0.05)
    assert kept == [0, 10], f"Expected exact transition frames [0, 10], got {kept}"
    assert info["compression_x"] == 10.0

    # Budget mode obeys <= keep_budget
    vid_var = torch.randn(20, 8, 8, 32)
    kept_b, info_b = cosine_frame_drop_indices(vid_var, keep_budget=5)
    assert 1 <= len(kept_b) <= 5 and kept_b[0] == 0


def test_dekker_bf16_ste_backward_has_zero_cancellation() -> None:
    """Verify HelicalMRoPEGQA bf16 Dekker ST backward matches exact fp32 analytical gradient."""
    from helical_mrope.mrope_gqa import HelicalMRoPEGQA

    torch.manual_seed(99)
    attn_fp32 = HelicalMRoPEGQA(
        d_model=128, n_heads=4, n_kv_heads=2, d_head=128, d_gate=16,
        coarse_grid=(2, 2), slot_pool_mode="multiscale_bg", value_mode="none",
    )
    attn_bf16 = HelicalMRoPEGQA(
        d_model=128, n_heads=4, n_kv_heads=2, d_head=128, d_gate=16,
        coarse_grid=(2, 2), slot_pool_mode="multiscale_bg", value_mode="none",
    )
    attn_bf16.load_state_dict(attn_fp32.state_dict())
    attn_bf16 = attn_bf16.to(torch.bfloat16)

    x = torch.randn(1, 2 + 3 * 16 + 2, 128)
    y32, _ = attn_fp32(x, n_frames=3, grid_hw=(4, 4), prefix_len=2)
    y32.pow(2).mean().backward()

    y16, _ = attn_bf16(x.to(torch.bfloat16), n_frames=3, grid_hw=(4, 4), prefix_len=2)
    y16.float().pow(2).mean().backward()

    assert attn_bf16.spiral_eta.grad is not None and torch.isfinite(attn_bf16.spiral_eta.grad).all()
    # Must be same sign and close magnitude (not zeroed by bf16 cancellation!)
    g32 = attn_fp32.spiral_eta.grad.float()
    g16 = attn_bf16.spiral_eta.grad.float()
    assert g16.abs().max() > 0.0
    rel_err = float((g16 - g32).abs().max() / g32.abs().max().clamp(min=1e-6))
    assert rel_err < 0.05, f"Dekker bf16 ST backward drifted from fp32: rel_err={rel_err}, g32={g32}, g16={g16}"


def test_real_hf_qwen3_vl_and_qwen25_vl_attention_parity() -> None:
    """Verify exact wrapper parity against live HF `Qwen3VLTextAttention` and `Qwen2_5_VLAttention`."""
    transformers = pytest.importorskip("transformers")
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLAttention, Qwen2_5_VLRotaryEmbedding
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextAttention, Qwen3VLTextRotaryEmbedding

    torch.manual_seed(42)

    # 1. Qwen3-VL TextAttention (qk_norm=True, interleaved [24, 20, 20], GQA 8Q/2KV, d_head=128)
    cfg3 = Qwen3VLTextConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=128,
        rope_theta=5_000_000.0,
        rope_scaling={"rope_type": "default", "mrope_interleaved": True, "mrope_section": [24, 20, 20]},
    )
    cfg3._attn_implementation = "sdpa"
    attn3 = Qwen3VLTextAttention(cfg3, layer_idx=0).eval()
    rot3 = Qwen3VLTextRotaryEmbedding(cfg3).eval()
    x3 = torch.randn(1, 24, 256)
    pos3 = torch.stack([torch.arange(24), torch.arange(24) % 4, torch.arange(24) // 4], dim=0).unsqueeze(1)
    pe3 = rot3(x3, pos3)

    with torch.no_grad():
        ref3, _ = attn3(x3, position_embeddings=pe3, attention_mask=None)
        wrap3 = QwenVLSurgeryAttention(attn3, layer_idx=0, mrope_section=(24, 20, 20), interleaved=True).eval()
        # Stock fast-path parity
        out3_stock, _ = wrap3(x3, position_embeddings=pe3, attention_mask=None)
        assert float((ref3 - out3_stock).abs().max()) == 0.0
        # Custom forward path parity (triggered via dummy profile_callback)
        seen = []
        wrap3.profile_callback = lambda li, qr, kr: seen.append((li, qr.shape, kr.shape))
        out3_prof, _ = wrap3(x3, position_embeddings=pe3, attention_mask=None)
        assert len(seen) == 1 and seen[0] == (0, (1, 8, 24, 128), (1, 2, 24, 128))
        assert float((ref3 - out3_prof).abs().max()) < 1e-5, f"Qwen3 custom path diff={(ref3-out3_prof).abs().max()}"
        # drope_t & evict run cleanly
        wrap3.profile_callback = None
        wrap3.set_mode("drope_t")
        out3_dt, _ = wrap3(x3, position_embeddings=pe3, attention_mask=None)
        assert torch.isfinite(out3_dt).all()
        plan3 = build_t_eviction_plan("b", "blind_last2_t", 1, 8, 2, 128, wrap3.t_plane_idx)
        wrap3.set_mode("evict", plan=plan3)
        out3_ev, _ = wrap3(x3, position_embeddings=pe3, attention_mask=None)
        assert torch.isfinite(out3_ev).all()

        # Regression test for cached prefill (`DynamicCache`, `T > 1`, `attention_mask=None`) + T=1 decode!
        from transformers.cache_utils import DynamicCache
        wrap3.set_mode("stock")
        wrap3.profile_callback = lambda li, qr, kr: None  # force custom SDPA path!
        c_ref = DynamicCache()
        c_wrap = DynamicCache()
        ref3_pre, _ = attn3(x3[:, :20], position_embeddings=(pe3[0][:, :20], pe3[1][:, :20]), attention_mask=None, past_key_values=c_ref)
        wrap3_pre, _ = wrap3(x3[:, :20], position_embeddings=(pe3[0][:, :20], pe3[1][:, :20]), attention_mask=None, past_key_values=c_wrap)
        assert float((ref3_pre - wrap3_pre).abs().max()) < 1e-5, f"Cached prefill bug! diff={(ref3_pre-wrap3_pre).abs().max()}"
        # T=1 decode step against filled cache
        ref3_dec, _ = attn3(x3[:, 20:21], position_embeddings=(pe3[0][:, 20:21], pe3[1][:, 20:21]), attention_mask=None, past_key_values=c_ref)
        wrap3_dec, _ = wrap3(x3[:, 20:21], position_embeddings=(pe3[0][:, 20:21], pe3[1][:, 20:21]), attention_mask=None, past_key_values=c_wrap)
        assert float((ref3_dec - wrap3_dec).abs().max()) < 1e-5, f"Cached decode bug! diff={(ref3_dec-wrap3_dec).abs().max()}"
        wrap3.profile_callback = None

    # 2. Qwen2.5-VL Attention (qkv_bias=True, no qk_norm, contiguous [16, 24, 24], GQA 4Q/2KV, d_head=128)
    cfg25 = Qwen2_5_VLConfig(
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        rope_theta=1_000_000.0,
        rope_scaling={"type": "mrope", "mrope_section": [16, 24, 24]},
        use_sliding_window=False,
    )
    cfg25._attn_implementation = "sdpa"
    attn25 = Qwen2_5_VLAttention(cfg25, layer_idx=0).eval()
    rot25 = Qwen2_5_VLRotaryEmbedding(cfg25).eval()
    x25 = torch.randn(1, 24, 512)
    pos25 = torch.stack([torch.arange(24), torch.arange(24) % 4, torch.arange(24) // 4], dim=0).unsqueeze(1)
    pe25 = rot25(x25, pos25)

    with torch.no_grad():
        ref25, _ = attn25(x25, position_embeddings=pe25, attention_mask=None)
        wrap25 = QwenVLSurgeryAttention(attn25, layer_idx=0, mrope_section=(16, 24, 24), interleaved=False).eval()
        out25_stock, _ = wrap25(x25, position_embeddings=pe25, attention_mask=None)
        assert float((ref25 - out25_stock).abs().max()) == 0.0
        wrap25.profile_callback = lambda li, qr, kr: None
        out25_prof, _ = wrap25(x25, position_embeddings=pe25, attention_mask=None)
        assert float((ref25 - out25_prof).abs().max()) < 1e-5, f"Qwen2.5 custom path diff={(ref25-out25_prof).abs().max()}"
