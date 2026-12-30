"""CPU Unit & Pre-Flight Tests for Stage 17 TMLR Fresh Held-Out Evaluation (`helical_mrope/stage17_eval.py`)."""

from __future__ import annotations

import torch

from helical_mrope.stage17_eval import (
    apply_coherent_region_swap,
    build_fresh_disjoint_split,
    build_scene_change_clips,
    mine_coherent_region_swaps,
    paired_episode_bootstrap_ci,
    patch_change_evict_mask,
    seed_mean_sd_ci,
)
from helical_mrope.video_wm import VideoWorldModel


def test_fresh_disjoint_split_zero_overlap_and_sha256_determinism() -> None:
    episodes = [
        {"episode_index": i, "is_val": (i % 5 == 0), "length": 180, "offset": i * 180}
        for i in range(1000)
    ]
    s1 = build_fresh_disjoint_split(episodes, n_prior_val=64, n_fresh_test=64, min_length=160, perm_seed=2026)
    s2 = build_fresh_disjoint_split(episodes, n_prior_val=64, n_fresh_test=64, min_length=160, perm_seed=2026)
    assert s1["manifest"]["fresh_test64_sha256"] == s2["manifest"]["fresh_test64_sha256"]
    assert s1["manifest"]["prior_val64_sha256"] == s2["manifest"]["prior_val64_sha256"]
    prior_ids = set(s1["manifest"]["prior_val64_ep_indices"])
    fresh_ids = set(s1["manifest"]["fresh_test64_ep_indices"])
    assert len(prior_ids) == 64 and len(fresh_ids) == 64
    assert prior_ids.isdisjoint(fresh_ids)
    assert s1["manifest"]["n_fresh_pool"] == 200 - 64


def test_coherent_2x2_region_swap_mining_and_application() -> None:
    # Construct 4 synthetic 48-frame clips (8x8=64 patches) with a clear 2x2 occluded block reappearing at f=40
    torch.manual_seed(0)
    N, F_len, P = 4, 48, 64
    clips = torch.randint(100, 500, (N, F_len, P), dtype=torch.long)
    # Plant a unique 2x2 block at (r0=2, c0=3) in clip 0 at frames 5..8, occlude 9..39, reappear at f=40
    block_patches = [2 * 8 + 3, 2 * 8 + 4, 3 * 8 + 3, 3 * 8 + 4]
    plant_tokens = [10, 11, 12, 13]
    for p_i, tok in zip(block_patches, plant_tokens):
        clips[0, 5:9, p_i] = tok
        clips[0, 40, p_i] = tok
    # Ensure donor clips have disjoint tokens > 500 at f=10
    for c_d in range(1, N):
        for k, p_i in enumerate(block_patches):
            clips[c_d, 10, p_i] = 700 + c_d * 10 + k

    cases = mine_coherent_region_swaps(
        clips.view(N, F_len * P),
        n_cases=8,
        grid_hw=(8, 8),
        block_hw=(2, 2),
        min_active_patches=3,
        min_gap=24,
        exclude_sink_frames=2,
        f_min=32,
        f_max=45,
        seed=17,
    )
    assert len(cases) >= 1
    c0 = next(c for c in cases if c["c"] == 0 and c["f"] == 40)
    assert len(c0["patches"]) >= 3
    x_orig, x_swap = apply_coherent_region_swap(clips[0].reshape(-1), c0, patches_per_frame=64)
    xf_o = x_orig.view(41, 64)
    xf_s = x_swap.view(41, 64)
    # Swapped frames 5..8 changed to A_prime; sink [0..2), occlusion [16..40), and target frame 40 untouched!
    for p_i, ta, tap in zip(c0["patches"], c0["A_tokens"], c0["A_prime_tokens"]):
        assert bool((xf_s[5:9, p_i] == tap).all().item())
        assert bool((xf_o[5:9, p_i] == ta).all().item())
        assert int(xf_s[40, p_i].item()) == ta
        assert bool((xf_s[16:40, p_i] == xf_o[16:40, p_i]).all().item())


def test_scene_change_stitching_disjoint_and_causal() -> None:
    n_eps, ep_len = 8, 80
    eps = [{"episode_index": i, "is_val": True, "length": ep_len, "offset": i * ep_len} for i in range(n_eps)]
    all_tok = torch.arange(n_eps * ep_len * 64, dtype=torch.int16).view(n_eps * ep_len, 64)
    all_act = torch.randn(n_eps * ep_len, 8)
    sc_tok, sc_u, pair_ids = build_scene_change_clips(eps, all_tok, all_act, n_pairs=4, f_a1=48, f_b=32, f_a2=16, stride=1)
    assert sc_tok.shape == (4, 96 * 64)
    assert sc_u.shape == (4, 96, 8)
    assert len(pair_ids) == 4
    for a_id, b_id in pair_ids:
        assert a_id != b_id
    # Verify frames 0..47 come from episode 0, 48..79 from episode 4, 80..95 resume episode 0 at frame 48..63
    st0 = sc_tok[0].view(96, 64)
    assert torch.equal(st0[:48], all_tok[0:48].to(torch.long))
    assert torch.equal(st0[48:80], all_tok[4 * ep_len : 4 * ep_len + 32].to(torch.long))
    assert torch.equal(st0[80:96], all_tok[48:64].to(torch.long))


def test_dual_uncertainty_bootstrap_and_seed_ci() -> None:
    a = [3.60, 3.62, 3.58, 3.65, 3.59, 3.61, 3.63, 3.57]
    b = [4.25, 4.30, 4.22, 4.28, 4.24, 4.27, 4.29, 4.21]
    boot = paired_episode_bootstrap_ci(a, b, n_boot=500, seed=17)
    assert boot["n_episodes"] == 8
    assert boot["mean_diff"] < -0.60
    assert boot["ci95_hi"] < -0.50
    s_ci = seed_mean_sd_ci([3.60, 3.65, 3.70])
    assert s_ci["n_seeds"] == 3 and abs(s_ci["mean"] - 3.65) < 1e-5 and s_ci["sd"] > 0.0


def test_v21_cmdonly_82m_config_alignment_and_tau0005_compacted_parity() -> None:
    # Pre-flight H100 WGMMA alignment check at exact 81.9M Stage-17 config (meta device)
    with torch.device("meta"):
        m_v21 = VideoWorldModel(
            arm="event_evict_2ch_nope_2tier_w4", vocab_size=8192, n_layers=12, d_model=768,
            n_heads=12, n_kv_heads=4, d_head=64, grid_hw=(8, 8), action_dim=16,
        )
        m_base = VideoWorldModel(
            arm="standard_mrope_2tier_w4", vocab_size=8192, n_layers=12, d_model=768,
            n_heads=12, n_kv_heads=4, d_head=64, grid_hw=(8, 8), action_dim=16,
        )
        assert m_v21.blocks[0].mlp.w_down.in_features % 16 == 0
        assert m_base.blocks[0].mlp.w_down.in_features % 16 == 0
        spread = abs(m_v21.count_parameters() - m_base.count_parameters()) / m_base.count_parameters()
        assert spread < 1e-4

    # Verify external_evict_mask PatchChangeEvict forward on standard_mrope_2tier_w4
    m_std = VideoWorldModel(
        arm="standard_mrope_2tier_w4", vocab_size=64, n_layers=2, d_model=256,
        n_heads=4, n_kv_heads=4, d_head=64, d_ff=256, grid_hw=(4, 4), action_dim=16,
    ).eval()
    x_pc = torch.randint(0, 64, (2, 4 * 16))
    x_pc[:, 16:32] = x_pc[:, :16]  # frame 1 identical to frame 0 -> evicted
    ev_m = patch_change_evict_mask(x_pc, n_frames=4, patches_per_frame=16)
    assert bool(ev_m[:, 16:32].all().item()) and not bool(ev_m[:, :16].any().item())
    with torch.no_grad():
        lg_pc, diags_pc = m_std(
            x_pc, n_frames=4, grid_hw=(4, 4), external_evict_mask=ev_m,
            return_diagnostics=True, action_cond=torch.zeros(2, 4, 16),
        )
    assert lg_pc.shape == (2, 64, 64) and float(diags_pc[0]["kv_retention_frac"].item()) < 1.0

    # Live small CPU compacted-vs-masked parity check for v2.1 at locked tau=0.005 with action_dim=16
    torch.manual_seed(7)
    m = VideoWorldModel(
        arm="event_evict_2ch_nope_2tier_w4", vocab_size=64, n_layers=2, d_model=256,
        n_heads=4, n_kv_heads=4, d_head=64, d_ff=256, grid_hw=(4, 4), action_dim=16,
    ).eval()
    m.set_jacobian_eps(1e-4)
    pr = torch.randint(0, 64, (2, 6 * 16))
    act = torch.randn(2, 8, 16) * 0.2
    with torch.no_grad():
        gen_c, lg_c, _ = m.generate_frames_compacted(
            pr, prompt_frames=6, gen_frames=2, grid_hw=(4, 4),
            evict_gate_threshold=0.005, evict_protect_recent_frames=0,
            temperature=0.0, top_p=1.0, episode_seeds=[1, 2], return_logits=True, return_stats=True, action_cond=act,
        )
        full = torch.cat([pr, gen_c.reshape(2, -1)], dim=1)
        lg_ref, _ = m(
            full, n_frames=8, grid_hw=(4, 4), evict_gate_threshold=0.005,
            evict_protect_recent_frames=0, action_cond=act[:, :8],
        )
    ref_s = lg_ref[:, 6 * 16 - 1 : 8 * 16 - 1]
    comp_s = lg_c.reshape(2, 32, -1)
    max_diff = float((ref_s - comp_s).abs().max().item())
    assert max_diff < 1e-4, f"v2.1 tau=0.005 compacted vs masked parity drift: {max_diff}"
    assert torch.equal(ref_s.argmax(dim=-1), comp_s.argmax(dim=-1))


def test_flex_attention_gqa_backward_version_guard() -> None:
    import helical_mrope.mrope_gqa as mgqa

    assert mgqa._parse_torch_version_xy("2.5.1+cu124") == (2, 5)
    assert mgqa._parse_torch_version_xy("2.6.0") == (2, 6)
    assert mgqa._parse_torch_version_xy("2.10.1a0+git123") == (2, 10)

    q_gqa = torch.zeros(1, 3, 128, 64)
    k_gqa = torch.zeros(1, 1, 128, 64)
    q_mha = torch.zeros(1, 1, 128, 64)
    orig_safe = mgqa._FLEX_BACKWARD_GQA_SAFE
    try:
        mgqa._FLEX_BACKWARD_GQA_SAFE = False
        with torch.enable_grad():
            assert not mgqa._flex_attn_safe_for_qkv(q_gqa, k_gqa)
            assert mgqa._flex_attn_safe_for_qkv(q_mha, k_gqa)
        with torch.no_grad():
            assert mgqa._flex_attn_safe_for_qkv(q_gqa, k_gqa)
        mgqa._FLEX_BACKWARD_GQA_SAFE = True
        with torch.enable_grad():
            assert mgqa._flex_attn_safe_for_qkv(q_gqa, k_gqa)
    finally:
        mgqa._FLEX_BACKWARD_GQA_SAFE = orig_safe
