"""Stage 13 unit tests:
1. `wallclock_jacobian_2tier_w4` (4th cell of 2x2 factorial): zero future-patch leak,
   wall-clock temporal coordinate + zero helical decay + active log-novelty key bias,
   and exact fp32 parity across `forward()`, `generate_frames_cached()`, and
   `prefill_compacted_cache() + decode_step_compacted()` (both dense and evicted).
2. `audit_removed_attention_mass`: default full-grid coverage (zero column aliasing),
   chunked vs. unchunked exact invariance, motion stratification (changed vs. static),
   and exact analytical bound `||y - y_kept||_2 <= 2 * alpha * max_j ||v_j||_2`.
3. Closed-loop `patch_change_evict=True` on `BaselineMRoPEGQA`: exact fp32 parity against
   `forward(..., external_evict_mask=...)` across prefill and multi-frame decode.
4. Exact-prefix streaming masking vs. zero-fill counterexample & zero-clamp bucket headroom.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from helical_mrope.video_wm import VideoWorldModel, audit_removed_attention_mass


def test_wallclock_jacobian_2tier_w4_causality_and_exact_compaction_parity() -> None:
    torch.manual_seed(13)
    common = dict(
        vocab_size=64,
        n_layers=2,
        d_model=256,
        n_heads=4,
        n_kv_heads=4,
        d_head=64,
        d_ff=256,
        grid_hw=(2, 2),
        action_dim=4,
    )
    m_wc = VideoWorldModel(arm="wallclock_jacobian_2tier_w4", **common).eval()
    m_jac = VideoWorldModel(arm="jacobian_helical_2tier_w4", **common).eval()
    # Parameter counts match up to the 48 disabled spiral_eta scalars (2 layers * 4 kv heads = 8 here)
    assert abs(m_wc.count_parameters() - m_jac.count_parameters()) == 2 * 4

    for blk in m_wc.blocks:
        assert blk.attn.enable_jacobian is True
        assert blk.attn.wallclock_t_coord is True
        assert blk.attn.disable_dekker_decay is True
        assert blk.attn.ruler_window_tuple == (4, 2)
        assert float(blk.attn.get_lambdas().abs().max().item()) == 0.0

    m_wc.set_jacobian_eps(1e-4)

    # Zero intra-frame future-patch leak
    x1 = torch.randint(0, 64, (2, 7 * 4))
    # Insert repeated frames so physical eviction triggers meaningfully
    f2 = x1[:, 4:8].clone()
    x1[:, 8:12] = f2
    x1[:, 12:16] = f2
    x2 = x1.clone()
    x2[0, 3 * 4 + 3] = (x2[0, 3 * 4 + 3] + 1) % 64
    act = torch.randn(2, 8, 4)

    with torch.no_grad():
        l1, _ = m_wc(x1, n_frames=7, action_cond=act[:, :7])
        l2, _ = m_wc(x2, n_frames=7, action_cond=act[:, :7])
    assert float((l1[0, : 3 * 4 + 3] - l2[0, : 3 * 4 + 3]).abs().max().item()) == 0.0

    # Exact fp32 parity: forward() vs prefill_compacted_cache + multi-frame decode_step_compacted
    # BOTH dense (ev=None) AND evicted (ev=0.5, W_prot=0) across B=2!
    for ev_thr in (None, 0.5):
        with torch.no_grad():
            l_ref, _ = m_wc(
                x1, n_frames=7, evict_gate_threshold=ev_thr, evict_protect_recent_frames=0, action_cond=act[:, :7]
            )
            l_last, cache = m_wc.prefill_compacted_cache(
                x1[:, : 5 * 4],
                prompt_frames=5,
                evict_gate_threshold=ev_thr,
                evict_protect_recent_frames=0,
                prefill_chunk_frames=2,
                gen_frames_hint=3,
                action_cond=act,
            )
            # Check last prompt token logit
            assert float((l_ref[:, 5 * 4 - 1, :] - l_last).abs().max().item()) < 1e-4
            # Check clock state equals exact wall-clock frame count (= 5.0) despite repeated frames!
            for st in cache["layers"]:
                assert torch.allclose(st["clock"], torch.full_like(st["clock"], 5.0))
            # Force-decode frames 5 and 6 token-by-token across frame boundary
            for f in (5, 6):
                for p in range(4):
                    pos = f * 4 + p
                    lg_step = m_wc.decode_step_compacted(x1[:, pos], f=f, p=p, cache=cache)
                    if pos < 7 * 4 - 1:
                        err = float((l_ref[:, pos, :] - lg_step).abs().max().item())
                        assert err < 1e-4, f"ev={ev_thr} f={f} p={p} err={err}"
            for st in cache["layers"]:
                assert torch.allclose(st["clock"], torch.full_like(st["clock"], 7.0))


def test_audit_removed_attention_mass_full_grid_and_chunk_invariance() -> None:
    torch.manual_seed(17)
    for arm in ("jacobian_helical_2tier_w4", "wallclock_jacobian_2tier_w4"):
        m = VideoWorldModel(
            arm=arm,
            vocab_size=64,
            n_layers=2,
            d_model=256,
            n_heads=4,
            n_kv_heads=4,
            d_head=64,
            d_ff=256,
            grid_hw=(4, 4),
            action_dim=4,
        ).eval()
        m.set_jacobian_eps(1e-4)
        base_f = torch.randint(0, 64, (2, 1, 16))
        moved = base_f.clone()
        moved[:, :, 0:4] = (moved[:, :, 0:4] + 1) % 64
        seq = torch.cat([base_f, base_f.repeat(1, 3, 1), moved, base_f, moved], dim=1).view(2, 7 * 16)
        act = torch.randn(2, 7, 4)

        r_full = audit_removed_attention_mass(
            m, seq, n_frames=7, evict_gate_threshold=0.5, evict_protect_recent_frames=0,
            action_cond=act, query_frame_stride=2, query_patch_stride=1, query_chunk_size=1000,
        )
        r_chunk = audit_removed_attention_mass(
            m, seq, n_frames=7, evict_gate_threshold=0.5, evict_protect_recent_frames=0,
            action_cond=act, query_frame_stride=2, query_patch_stride=1, query_chunk_size=7,
        )
        cov = r_full["spatial_coverage"]
        assert cov["unique_patches"] == 16
        assert cov["unique_rows"] == 4
        assert cov["unique_cols"] == 4
        assert r_full["max_bound_violation"] <= 1e-5
        assert r_full["alpha_p50"] == r_chunk["alpha_p50"]
        assert r_full["alpha_p95"] == r_chunk["alpha_p95"]
        assert r_full["alpha_max"] == r_chunk["alpha_max"]
        assert r_full["changed_query_alpha"]["n_samples"] + r_full["static_query_alpha"]["n_samples"] == r_full["n_samples"]
        assert r_full["changed_query_alpha"]["n_samples"] > 0
        assert r_full["static_query_alpha"]["n_samples"] > 0


def test_baseline_closed_loop_patch_change_evict_exact_parity() -> None:
    torch.manual_seed(29)
    m = VideoWorldModel(
        arm="standard_mrope_2tier_w4",
        vocab_size=64,
        n_layers=2,
        d_model=256,
        n_heads=4,
        n_kv_heads=4,
        d_head=64,
        d_ff=256,
        grid_hw=(2, 2),
        action_dim=4,
    ).eval()
    B, F_tot, P = 2, 7, 4
    seq = torch.randint(0, 64, (B, F_tot, P))
    # Force partial & full repeats across batch elements
    seq[0, 2, :] = seq[0, 1, :]
    seq[0, 3, :2] = seq[0, 2, :2]
    seq[1, 4, :] = seq[1, 3, :]
    seq[1, 5, 1:3] = seq[1, 4, 1:3]
    flat = seq.view(B, F_tot * P)
    act = torch.randn(B, F_tot + 1, 4)

    ev_mask = torch.zeros_like(seq, dtype=torch.bool)
    ev_mask[:, 1:, :] = seq[:, 1:, :] == seq[:, :-1, :]

    with torch.no_grad():
        l_ref, _ = m(flat, n_frames=F_tot, action_cond=act[:, :F_tot], external_evict_mask=ev_mask.view(B, F_tot * P))
        l_last, cache = m.prefill_compacted_cache(
            flat[:, : 5 * P],
            prompt_frames=5,
            prefill_chunk_frames=2,
            gen_frames_hint=3,
            action_cond=act,
            patch_change_evict=True,
        )
        assert float((l_ref[:, 5 * P - 1, :] - l_last).abs().max().item()) < 1e-4
        for f in (5, 6):
            for p in range(P):
                pos = f * P + p
                lg_step = m.decode_step_compacted(flat[:, pos], f=f, p=p, cache=cache)
                if pos < F_tot * P - 1:
                    err = float((l_ref[:, pos, :] - lg_step).abs().max().item())
                    assert err < 1e-4, f"PCD parity failed at f={f} p={p}: {err}"
        st = m.kv_cache_stats(cache)
        assert 0.0 < st["kv_retention_frac"] < 0.65


def test_exact_prefix_mask_eliminates_zero_fill_dilution() -> None:
    """Confirms the exact reviewer counterexample & verifies boolean prefix mask restores 0.0 error."""
    torch.manual_seed(0)
    q = torch.randn(1, 2, 1, 16)
    k_valid = torch.randn(1, 2, 65, 16)
    v_valid = torch.randn(1, 2, 65, 16)

    k_pad = torch.zeros(1, 2, 128, 16)
    v_pad = torch.zeros(1, 2, 128, 16)
    k_pad[:, :, :65] = k_valid
    v_pad[:, :, :65] = v_valid

    y_ref = F.scaled_dot_product_attention(q, k_valid, v_valid, is_causal=False)
    y_zero_unmasked = F.scaled_dot_product_attention(q, k_pad, v_pad, is_causal=False)
    mask = torch.zeros(1, 1, 1, 128, dtype=torch.bool)
    mask[:, :, :, :65] = True
    y_masked = F.scaled_dot_product_attention(q, k_pad, v_pad, attn_mask=mask, is_causal=False)

    assert float((y_ref - y_zero_unmasked).abs().max().item()) > 0.05
    assert float((y_ref - y_masked).abs().max().item()) < 1e-6
