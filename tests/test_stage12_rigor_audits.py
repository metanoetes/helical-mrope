"""Stage 12 rigor audit unit tests:
1. `strict_distant_only_reexp_mask` closes recent-window `[f-gap, f)` and sink `[0, sinks)` loopholes.
2. `helical_2tier_w4` (`β=0` 2x2 factorial arm): exact param parity with `jacobian_helical_2tier_w4`,
   zero future-patch leak (`0.000000`), exact physical KV compaction parity, and `enable_jacobian=False`.
3. `audit_removed_attention_mass` satisfies `||y - y_kept||_2 <= 2 * alpha * max_j ||v_j||_2` identically.
4. `external_evict_mask` on `BaselineMRoPEGQA` / `VideoWorldModel` (equal-KV heuristic baseline) preserves
   exact frame-0 retention and raster causality (`0.000000` leak).
"""

from __future__ import annotations

import torch

from helical_mrope.video_wm import (
    VideoWorldModel,
    audit_removed_attention_mass,
    strict_distant_only_reexp_mask,
    strict_mid_reexp_mask,
)


def test_strict_distant_only_reexp_mask_closes_reviewer_counterexamples() -> None:
    """Reproduces the exact 3 cases from `helical_mrope_review.ipynb`."""
    F_len, P = 41, 4
    for title, positions, expect_dist in (
        ("recent_copy", [3, 37, 40], False),
        ("sink_copy", [0, 3, 40], False),
        ("only_distant", [3, 40], True),
    ):
        clips = torch.full((1, F_len, P), 7, dtype=torch.long)
        for pos in positions:
            clips[0, pos, 0] = 99
        flat = clips.view(1, F_len * P)
        old_m, _ = strict_mid_reexp_mask(flat, n_frames=F_len, patches_per_frame=P, min_gap=24, exclude_sink_frames=2)
        new_m, _ = strict_distant_only_reexp_mask(
            flat, n_frames=F_len, patches_per_frame=P, min_gap=24, exclude_sink_frames=2
        )
        assert bool(old_m[0, 40, 0].item()) is True, f"Old mask expected True for {title}"
        assert bool(new_m[0, 40, 0].item()) is expect_dist, f"New mask mismatch for {title}"
        # New mask must always be a strict subset of old mask
        assert bool((new_m & (~old_m)).any().item()) is False


def test_helical_2tier_w4_arm_causality_and_param_parity() -> None:
    torch.manual_seed(0)
    common = dict(
        vocab_size=64, n_layers=2, d_model=256, n_heads=4, n_kv_heads=4, d_head=64,
        d_ff=256, grid_hw=(2, 2), action_dim=4,
    )
    m_hel2 = VideoWorldModel(arm="helical_2tier_w4", **common).eval()
    m_jac2 = VideoWorldModel(arm="jacobian_helical_2tier_w4", **common).eval()
    assert m_hel2.count_parameters() == m_jac2.count_parameters()
    for blk in m_hel2.blocks:
        assert blk.attn.enable_jacobian is False
        assert blk.attn.ruler_window_tuple == (4, 2)
        assert blk.attn.mem_t_nope is False

    # Zero intra-frame future-patch leak
    x1 = torch.randint(0, 64, (1, 6 * 4))
    x2 = x1.clone()
    x2[0, 2 * 4 + 3] = (x2[0, 2 * 4 + 3] + 1) % 64
    act = torch.randn(1, 6, 4)
    with torch.no_grad():
        l1, _ = m_hel2(x1, n_frames=6, action_cond=act)
        l2, _ = m_hel2(x2, n_frames=6, action_cond=act)
    leak = float((l1[0, : 2 * 4 + 3] - l2[0, : 2 * 4 + 3]).abs().max().item())
    assert leak == 0.0

    # Physical KV compaction parity
    with torch.no_grad():
        l_ref, _ = m_hel2(x1, n_frames=6, evict_gate_threshold=0.05, evict_protect_recent_frames=0, action_cond=act)
        l_phys, _ = m_hel2.prefill_compacted_cache(
            x1, prompt_frames=6, evict_gate_threshold=0.05, evict_protect_recent_frames=0,
            prefill_chunk_frames=2, gen_frames_hint=1, action_cond=act,
        )
    diff = float((l_ref[:, -1, :] - l_phys).abs().max().item())
    assert diff < 1e-4, f"Physical KV parity failed for helical_2tier_w4: {diff}"


def test_audit_removed_attention_mass_bound_holds() -> None:
    torch.manual_seed(42)
    m = VideoWorldModel(
        arm="jacobian_helical_2tier_w4",
        vocab_size=64, n_layers=2, d_model=256, n_heads=4, n_kv_heads=4, d_head=64,
        d_ff=256, grid_hw=(2, 2), action_dim=4,
    ).eval()
    m.set_jacobian_eps(1e-4)
    # Construct sequence with repeated frames so eviction triggers
    base_f = torch.randint(0, 64, (2, 1, 4))
    seq = torch.cat([base_f, base_f.repeat(1, 5, 1), torch.randint(0, 64, (2, 2, 4))], dim=1).view(2, 8 * 4)
    act = torch.randn(2, 8, 4)
    res = audit_removed_attention_mass(
        m, seq, n_frames=8, evict_gate_threshold=0.5, evict_protect_recent_frames=0,
        action_cond=act, query_frame_stride=2, query_patch_stride=1,
    )
    assert res["n_samples"] > 0
    assert res["max_bound_violation"] <= 1e-5, f"Analytical bound violated: {res['max_bound_violation']}"
    assert len(res["per_layer"]) == 2
    assert 0.0 <= res["alpha_p50"] <= res["alpha_p95"] <= res["alpha_max"] <= 1.0


def test_baseline_external_evict_mask_causality_and_retention() -> None:
    torch.manual_seed(7)
    m = VideoWorldModel(
        arm="standard_mrope_2tier_w4",
        vocab_size=64, n_layers=2, d_model=256, n_heads=4, n_kv_heads=4, d_head=64,
        d_ff=256, grid_hw=(2, 2), action_dim=4,
    ).eval()
    x1 = torch.randint(0, 64, (2, 6 * 4))
    ev = torch.zeros((2, 6 * 4), dtype=torch.bool)
    ev[:, 4:16] = True  # evict frames 1..3 in archive groups
    act = torch.randn(2, 6, 4)
    with torch.no_grad():
        l1, diags = m(x1, n_frames=6, return_diagnostics=True, action_cond=act, external_evict_mask=ev)
        x2 = x1.clone()
        x2[:, 20:] = (x2[:, 20:] + 1) % 64
        l2, _ = m(x2, n_frames=6, action_cond=act, external_evict_mask=ev)
    assert float((l1[:, :20] - l2[:, :20]).abs().max().item()) == 0.0
    assert diags is not None and 0.0 < float(diags[0]["kv_retention_frac"].item()) < 1.0
