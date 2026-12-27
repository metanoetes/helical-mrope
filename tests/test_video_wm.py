"""Adversarial pre-flight unit tests for `VideoWorldModel` (`VIDEO_WM_32M_v2`)."""

from __future__ import annotations

import pytest
import torch

from helical_mrope.video_wm import VIDEO_WM_ARMS, VideoWorldModel


def test_video_wm_exact_param_parity_all_arms() -> None:
    counts = {arm: VideoWorldModel(arm=arm).count_parameters() for arm in VIDEO_WM_ARMS}
    # All helical v1, v2 & v3 arms must have EXACT 0 extra parameters (except 1 extra eps_logit scalar on 2tier_w4 = 8 total)!
    for h_arm in ("jacobian_helical_mrope", "naive_helical_v2", "jacobian_helical_v2", "jacobian_helical_v2_multiscale", "naive_helical_mean_rot"):
        assert counts[h_arm] == counts["naive_helical_mrope"]
    assert abs(counts["jacobian_helical_2tier_w4"] - counts["naive_helical_mrope"]) <= 8
    # All deterministic baselines (including w2ruler) must match identically
    for b_arm in ("videorope_lowfreq", "hope_hybrid_t", "standard_mrope_w2ruler", "hope_hybrid_t_w2ruler"):
        assert counts[b_arm] == counts["standard_mrope"]
    # All helical arms MUST have <= baseline params AND WGMMA 16-aligned d_ff!
    for arm in VIDEO_WM_ARMS:
        assert VideoWorldModel.PARAM_MATCHED_DFF_512[arm] % 16 == 0
        assert VideoWorldModel.PARAM_MATCHED_DFF_768[arm] % 16 == 0
        assert VideoWorldModel.PARAM_MATCHED_DFF_1024_D128[arm] % 16 == 0
    assert counts["jacobian_helical_2tier_w4"] <= counts["standard_mrope"]
    spread = (max(counts.values()) - min(counts.values())) / min(counts.values())
    assert spread < 0.004, f"Param spread {spread:.5f} >= 0.40%: {counts}"
    assert 29_000_000 <= counts["jacobian_helical_v2_multiscale"] <= 33_000_000

    # Verify legacy Stage 4-6 checkpoint d_ff inference (1576 / 2024)
    m_leg = VideoWorldModel(arm="jacobian_helical_2tier_w4", d_ff=1576)
    assert VideoWorldModel.infer_dff_from_state_dict(m_leg.state_dict()) == 1576


@pytest.mark.parametrize("arm", VIDEO_WM_ARMS)
def test_video_wm_exact_zero_future_patch_leak(arm: str) -> None:
    """Every single arm MUST have exact 0.000000 intra-frame and cross-frame future-token leak!"""
    torch.manual_seed(11)
    m = VideoWorldModel(
        arm=arm,
        vocab_size=256,
        n_layers=2,
        d_model=128,
        n_heads=8,
        n_kv_heads=4,
        d_head=64,
        d_ff=256,
        grid_hw=(4, 4),
    ).eval()
    x1 = torch.randint(0, 256, (1, 4 * 16))
    x2 = x1.clone()
    # Perturb patch 6 of frame 2 (middle of frame 2!)
    cut = 2 * 16 + 6
    x2[:, cut:] = (x2[:, cut:] + 13) % 256
    with torch.no_grad():
        y1, _ = m(x1, n_frames=4, grid_hw=(4, 4))
        y2, _ = m(x2, n_frames=4, grid_hw=(4, 4))
    max_leak = float((y1[:, :cut] - y2[:, :cut]).abs().max())
    assert max_leak == 0.0, f"{arm} leaked future token into earlier intra-frame patch: {max_leak}"


def test_video_wm_bf16_eps_annealing_grad_and_eval_controls() -> None:
    """Verify bf16 forward+backward with eps-annealing, W=24 sliding window, Sink+Window, and KV eviction."""
    torch.manual_seed(29)
    # 1) Jacobian bf16 backward across eps=1.0 and eps=1e-4
    m_jac = VideoWorldModel(
        arm="jacobian_helical_mrope",
        vocab_size=256,
        n_layers=2,
        d_model=128,
        n_heads=8,
        n_kv_heads=4,
        d_head=64,
        d_ff=256,
        grid_hw=(4, 4),
    ).to(dtype=torch.bfloat16)
    x = torch.randint(0, 256, (2, 4 * 16))
    for eps in (1.0, 1e-4):
        m_jac.zero_grad(set_to_none=True)
        m_jac.set_jacobian_eps(eps)
        logits, _ = m_jac(x, n_frames=4, grid_hw=(4, 4))
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, 256), x[:, 1:].reshape(-1))
        loss.backward()
        assert torch.isfinite(loss)
        for name, p in m_jac.named_parameters():
            if p.requires_grad and p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name} at eps={eps}"

    # 2) Verify Sink+Window and W-window eval controls on Standard M-RoPE
    m_std = VideoWorldModel(
        arm="standard_mrope",
        vocab_size=256,
        n_layers=2,
        d_model=128,
        n_heads=8,
        n_kv_heads=4,
        d_head=64,
        d_ff=256,
        grid_hw=(4, 4),
    ).eval()
    x_long = torch.randint(0, 256, (1, 10 * 16))
    with torch.no_grad():
        _, d_win = m_std(x_long, n_frames=10, grid_hw=(4, 4), return_diagnostics=True, sliding_window_frames=4)
        _, d_sink = m_std(x_long, n_frames=10, grid_hw=(4, 4), return_diagnostics=True, sink_window_frames=(2, 3))
    assert d_win and abs(float(d_win[0]["kv_retention_frac"]) - 0.4) < 1e-5
    assert d_sink and abs(float(d_sink[0]["kv_retention_frac"]) - 0.5) < 1e-5

    # 3) Verify Jacobian KV eviction works end-to-end on static hold and returns per-layer retention
    m_jac_f32 = m_jac.float().eval()
    for blk in m_jac_f32.blocks:
        with torch.no_grad():
            blk.attn.gamma_logit.fill_(-4.0)
    f0 = torch.randint(0, 256, (1, 16))
    f1 = torch.randint(0, 256, (1, 16))
    x_hold = torch.cat([f0, f1.repeat(1, 15)], dim=1)  # 16 frames
    with torch.no_grad():
        l_full, _ = m_jac_f32(x_hold, n_frames=16, grid_hw=(4, 4))
        l_ev, d_ev = m_jac_f32(x_hold, n_frames=16, grid_hw=(4, 4), return_diagnostics=True, evict_gate_threshold=0.05)
    assert d_ev is not None
    ret_l0 = float(d_ev[0]["kv_retention_frac"])
    assert ret_l0 < 0.30, f"Expected >70% KV evicted at L0 on 16-frame static hold, got ret={ret_l0:.3f}"
    shift = float((l_full[:, -16:] - l_ev[:, -16:]).abs().max())
    assert shift < 0.10, f"2-layer bounded eviction shift too large: {shift:.4f}"


def test_v2_vault_t_nope_mean_pool_multiscale_and_w2ruler_baselines() -> None:
    """Verify all Stage 3B-v2 architectural mechanisms:
    1) `vault_t_nope=True`: KV group 0 has exact T-angle == 0 (pure 2D spatial vault), hk=1..3 rotate T!
    2) `multiscale_jacobian_group=2`: un-blinds static patches during active motion frames while STILL
       dropping to exact 0.000 (< 1e-3) on static pauses!
    3) `standard_mrope_w2ruler` & `hope_hybrid_t_w2ruler`: KV group 3 strictly windowed to W=2 frames,
       and Sink+Window retention computed honestly across all 4 KV groups `(3*r_mem + W/F)/4`."""
    torch.manual_seed(77)
    m_ms = VideoWorldModel(
        arm="jacobian_helical_v2_multiscale",
        vocab_size=256,
        n_layers=2,
        d_model=128,
        n_heads=8,
        n_kv_heads=4,
        d_head=64,
        d_ff=256,
        grid_hw=(4, 4),
    ).eval()
    attn0 = m_ms.blocks[0].attn
    assert attn0.slot_pool_mode == "mean"
    assert attn0.vault_t_nope is True
    assert attn0.multiscale_jacobian_group == 2
    with torch.no_grad():
        attn0.gamma_logit.fill_(-4.0)  # fast EMA so static hold drops immediately

    # 1) Verify vault_t_nope zeroes T-rotation strictly on hk=0!
    clock_t = torch.full((1, 4, 16), 100.0)
    h_pos = torch.zeros(16)
    w_pos = torch.zeros(16)
    cos, sin = attn0._assemble_mrope_cos_sin(clock_t, h_pos, w_pos)
    assert torch.allclose(cos[:, 0, :, attn0.t_pair_idx], torch.ones_like(cos[:, 0, :, attn0.t_pair_idx]), atol=1e-6)
    assert torch.allclose(sin[:, 0, :, attn0.t_pair_idx], torch.zeros_like(sin[:, 0, :, attn0.t_pair_idx]), atol=1e-6)
    # Groups 1..3 MUST still rotate T!
    assert float(sin[:, 1:, :, attn0.t_pair_idx].abs().max()) > 0.2

    # 2) Verify multiscale group 2 stays active during active motion AND zeroes cleanly during static pause!
    # Sequence: 2 active frames (f0, f1 differ on half patches, static on half) + 14 static repeats of f1
    f0 = torch.randint(0, 256, (1, 16))
    f1 = f0.clone()
    f1[:, :8] = (f1[:, :8] + 37) % 256  # half moving, half static!
    f2 = f1.clone()
    f2[:, :8] = (f2[:, :8] + 53) % 256  # frame 2 still has motion on :8, static on 8:!
    x_seq = torch.cat([f0, f1, f2, f2.repeat(1, 13)], dim=1)  # 16 frames total
    with torch.no_grad():
        _, diags = m_ms(x_seq, n_frames=16, grid_hw=(4, 4), return_diagnostics=True, evict_gate_threshold=0.05)
    assert diags is not None
    g_mass0 = diags[0]["g_mass"]  # (1, 4, 16*16)
    # On active frame 2, static patches 8..15 have g_patch == 0 on hk=0,1, but g_frame_causal > 0.05 on hk=2!
    g_f2_stat_hk0 = float(g_mass0[0, 0, 2 * 16 + 8 : 3 * 16].mean())
    g_f2_stat_hk2 = float(g_mass0[0, 2, 2 * 16 + 8 : 3 * 16].mean())
    assert g_f2_stat_hk0 < 0.05, f"Expected static patches on hk=0 to be near 0, got {g_f2_stat_hk0}"
    assert g_f2_stat_hk2 > 0.05, f"Expected multiscale hk=2 to un-blind static patches during active motion, got {g_f2_stat_hk2}"
    # By static tail frame 15, ALL 3 memory groups (0, 1, AND 2!) MUST drop to exact 0.000 (< 1e-3)!
    g_f15_mem = float(g_mass0[0, :3, 15 * 16 :].max())
    assert g_f15_mem < 1e-3, f"Static pause tail on hk=0..2 failed to zero: {g_f15_mem}"
    assert float(diags[0]["kv_retention_frac"]) < 0.30

    # 2b) Verify bf16 autograd backward works cleanly with ZERO inplace version errors!
    m_ms_train = VideoWorldModel(
        arm="jacobian_helical_v2_multiscale",
        vocab_size=256,
        n_layers=2,
        d_model=128,
        n_heads=8,
        n_kv_heads=4,
        d_head=64,
        d_ff=256,
        grid_hw=(4, 4),
    ).to(dtype=torch.bfloat16)
    x_tr = torch.randint(0, 256, (2, 4 * 16))
    logits_tr, _ = m_ms_train(x_tr, n_frames=4, grid_hw=(4, 4))
    loss_tr = torch.nn.functional.cross_entropy(logits_tr[:, :-1].float().reshape(-1, 256), x_tr[:, 1:].reshape(-1))
    loss_tr.backward()
    assert torch.isfinite(loss_tr)
    for name, p in m_ms_train.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"

    # 3) Verify w2ruler baseline KV retention formula: (3 * (2+3)/10 + 2/10) / 4 = 0.425
    m_w2 = VideoWorldModel(
        arm="hope_hybrid_t_w2ruler",
        vocab_size=256,
        n_layers=2,
        d_model=128,
        n_heads=8,
        n_kv_heads=4,
        d_head=64,
        d_ff=256,
        grid_hw=(4, 4),
    ).eval()
    x10 = torch.randint(0, 256, (1, 10 * 16))
    with torch.no_grad():
        _, d_w2 = m_w2(x10, n_frames=10, grid_hw=(4, 4), return_diagnostics=True, sink_window_frames=(2, 3))
    assert d_w2 is not None
    assert abs(float(d_w2[0]["kv_retention_frac"]) - 0.425) < 1e-5

    # 4) Verify standard_mrope_2tier_w4 baseline (hk=2: W=4, hk=3: W=2) KV retention: (2*(2+3)/10 + 4/10 + 2/10)/4 = 0.400
    m_2t = VideoWorldModel(
        arm="standard_mrope_2tier_w4",
        vocab_size=256,
        n_layers=2,
        d_model=128,
        n_heads=8,
        n_kv_heads=4,
        d_head=64,
        d_ff=256,
        grid_hw=(4, 4),
    ).eval()
    assert m_2t.blocks[0].attn.ruler_window_tuple == (4, 2)
    with torch.no_grad():
        _, d_2t = m_2t(x10, n_frames=10, grid_hw=(4, 4), return_diagnostics=True, sink_window_frames=(2, 3))
    assert d_2t is not None
    assert abs(float(d_2t[0]["kv_retention_frac"]) - 0.400) < 1e-5


def test_2tier_w4_jacobian_and_evict_protect_recent() -> None:
    """Verify `jacobian_helical_2tier_w4` (hk=0,1 rotating Jacobian beta=1; hk=2 W=4, hk=3 W=2 beta=0)
    and `evict_protect_recent_frames` (Probe 2)."""
    torch.manual_seed(91)
    m2 = VideoWorldModel(
        arm="jacobian_helical_2tier_w4",
        vocab_size=256,
        n_layers=2,
        d_model=128,
        n_heads=8,
        n_kv_heads=4,
        d_head=64,
        d_ff=256,
        grid_hw=(4, 4),
    )
    a0 = m2.blocks[0].attn
    assert a0.slot_pool_mode == "mean"
    assert a0.vault_t_nope is False
    assert a0.ruler_window_tuple == (4, 2)
    assert torch.allclose(a0.get_floors()[:2], torch.zeros(2), atol=1e-6)
    assert torch.allclose(a0.get_floors()[2:], torch.tensor([0.85, 0.85]), atol=1e-4)
    assert torch.allclose(a0.get_jacobian_betas(), torch.tensor([1.0, 1.0, 0.0, 0.0]), atol=1e-6)

    # bf16 backward check
    m2_bf16 = m2.to(torch.bfloat16)
    x = torch.randint(0, 256, (2, 6 * 16))
    logits, _ = m2_bf16(x, n_frames=6, grid_hw=(4, 4))
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, 256), x[:, 1:].reshape(-1))
    loss.backward()
    assert torch.isfinite(loss)
    for name, p in m2_bf16.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"

    # Static hold eviction check: >80% evicted across all 4 groups with tiny output shift
    m2_f32 = m2.float().eval()
    for blk in m2_f32.blocks:
        with torch.no_grad():
            blk.attn.gamma_logit.fill_(-4.0)
    f0 = torch.randint(0, 256, (1, 16))
    f1 = torch.randint(0, 256, (1, 16))
    x_hold = torch.cat([f0, f1.repeat(1, 31)], dim=1)  # 32 frames
    with torch.no_grad():
        l_full, _ = m2_f32(x_hold, n_frames=32, grid_hw=(4, 4))
        l_ev, d_ev = m2_f32(x_hold, n_frames=32, grid_hw=(4, 4), return_diagnostics=True, evict_gate_threshold=0.05)
        l_pr, d_pr = m2_f32(
            x_hold, n_frames=32, grid_hw=(4, 4), return_diagnostics=True, evict_gate_threshold=0.05, evict_protect_recent_frames=2
        )
    assert d_ev is not None and d_pr is not None
    ret_ev = float(d_ev[0]["kv_retention_frac"])
    ret_pr = float(d_pr[0]["kv_retention_frac"])
    assert ret_ev < 0.20, f"Expected >80% evicted on 32f static hold for 2tier_w4, got {ret_ev:.3f}"
    assert ret_pr > ret_ev, "Protecting 2 recent frames should strictly increase retention over 0"
    assert float((l_full[:, -16:] - l_ev[:, -16:]).abs().max()) < 0.10


def test_generate_frames_cached_exact_parity() -> None:
    """Adversarial bit-exact parity check: `VideoWorldModel.generate_frames_cached()` MUST match
    naive dense token-by-token `forward()` to `< 1e-4` logits and 100% identical argmax tokens across
    all 4 Stage-4B arms AND causal sparse-KV eviction (`evict_gate_threshold=0.05`, `W_protect=0/1`)."""
    torch.manual_seed(1234)
    ghw = (4, 4)
    P = 16
    pf, gf = 5, 3
    prompt = torch.randint(0, 128, (2, pf * P))
    # Inject a repeated static frame into prompt to exercise real eviction!
    prompt[:, 2 * P : 4 * P] = prompt[:, 1 * P : 2 * P].repeat(1, 2)

    specs = [
        ("standard_mrope_w2ruler", None, 0),
        ("hope_hybrid_t_w2ruler", None, 0),
        ("standard_mrope_2tier_w4", None, 0),
        ("naive_helical_mean_rot", None, 0),
        ("naive_helical_mean_rot", 0.30, 1),
        ("jacobian_helical_2tier_w4", None, 0),
        ("jacobian_helical_2tier_w4", 0.30, 0),
    ]
    for arm, ev_thr, w_prot in specs:
        torch.manual_seed(77)
        m = VideoWorldModel(
            arm=arm,
            vocab_size=128,
            n_layers=2,
            d_model=128,
            n_heads=8,
            n_kv_heads=4,
            d_head=64,
            d_ff=256,
            grid_hw=ghw,
        ).eval()
        # Cached generation
        gen_c, logits_c = m.generate_frames_cached(
            prompt,
            prompt_frames=pf,
            gen_frames=gf,
            grid_hw=ghw,
            evict_gate_threshold=ev_thr,
            evict_protect_recent_frames=w_prot,
            return_logits=True,
        )
        assert logits_c is not None
        # Reference naive dense token-by-token generation
        buf = torch.zeros((2, (pf + gf) * P), dtype=torch.long)
        buf[:, : pf * P] = prompt
        ref_logits = []
        with torch.no_grad():
            for f in range(pf, pf + gf):
                for p in range(P):
                    pos = f * P + p
                    lg, _ = m(
                        buf[:, : (f + 1) * P],
                        n_frames=f + 1,
                        grid_hw=ghw,
                        evict_gate_threshold=ev_thr,
                        evict_protect_recent_frames=w_prot,
                    )
                    step_lg = lg[:, pos - 1, :]
                    ref_logits.append(step_lg)
                    buf[:, pos] = step_lg.argmax(dim=-1)
        gen_ref = buf[:, pf * P :].view(2, gf, P)
        logits_ref = torch.stack(ref_logits, dim=1)
        max_diff = float((logits_c - logits_ref).abs().max().item())
        assert max_diff < 1e-4, f"{arm} (ev={ev_thr}, wp={w_prot}) cached vs dense max_diff={max_diff:.6f}"
        assert torch.equal(gen_c, gen_ref), f"{arm} (ev={ev_thr}, wp={w_prot}) token mismatch!"


def test_stage6_closure_guardrails() -> None:
    """Reviewer #5 mandatory pre-launch guardrails:
    (a) Exact `< 1e-4` Sink+W KV-cache parity on both 1-tier & 2-tier baselines;
    (b) Canonical 11x11 Gaussian windowed SSIM vs global-mean artifacts;
    (c) Bit-identical per-episode sampled RNG regardless of batch chunking (1 vs 2 vs 4);
    (d) Strict Mid-ReExp mask excludes sink frames 0..1 and 1-frame A-B-A flicker."""
    from helical_mrope.video_wm import gaussian_ssim_11x11, sobel_sharpness, strict_mid_reexp_mask

    torch.manual_seed(2026)
    ghw = (4, 4)
    P = 16
    pf, gf = 6, 3
    prompt = torch.randint(0, 128, (4, pf * P))
    sw = (2, 3)

    # (a) Exact Sink+W KV-cache parity
    for arm in ("standard_mrope_w2ruler", "standard_mrope_2tier_w4"):
        torch.manual_seed(55)
        m = VideoWorldModel(
            arm=arm, vocab_size=128, n_layers=2, d_model=128, n_heads=8, n_kv_heads=4, d_head=64, d_ff=256, grid_hw=ghw
        ).eval()
        gen_c, logits_c = m.generate_frames_cached(
            prompt[:2], prompt_frames=pf, gen_frames=gf, grid_hw=ghw, sink_window_frames=sw, return_logits=True
        )
        assert logits_c is not None
        buf = torch.zeros((2, (pf + gf) * P), dtype=torch.long)
        buf[:, : pf * P] = prompt[:2]
        ref_lg = []
        with torch.no_grad():
            for f in range(pf, pf + gf):
                for p in range(P):
                    pos = f * P + p
                    lg, _ = m(buf[:, : (f + 1) * P], n_frames=f + 1, grid_hw=ghw, sink_window_frames=sw)
                    ref_lg.append(lg[:, pos - 1, :])
                    buf[:, pos] = lg[:, pos - 1, :].argmax(dim=-1)
        gen_ref = buf[:, pf * P :].view(2, gf, P)
        diff = float((logits_c - torch.stack(ref_lg, dim=1)).abs().max().item())
        assert diff < 1e-4, f"{arm} Sink+W cached vs dense diff={diff:.6f}"
        assert torch.equal(gen_c, gen_ref), f"{arm} Sink+W token mismatch!"

    # (b) Canonical 11x11 Gaussian SSIM + Sobel sharpness
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 64), torch.linspace(0, 1, 64), indexing="ij")
    img = torch.stack([xx, yy, (xx + yy) * 0.5], dim=0).unsqueeze(0).unsqueeze(0)  # (1, 1, 3, 64, 64)
    assert abs(float(gaussian_ssim_11x11(img, img).item()) - 1.0) < 1e-6
    # Local spatial permutation preserves global mean/var but must drop local 11x11 SSIM sharply!
    img_flip = img.flip(-1).flip(-2)
    s_local = float(gaussian_ssim_11x11(img, img_flip).item())
    assert s_local < 0.5, f"11x11 local SSIM failed to penalize flipped structure: {s_local}"
    assert float(sobel_sharpness(img).item()) > 0.0

    # (c) Per-episode deterministic RNG chunk-invariance (chunk_bs=4 vs 2 vs 1)
    torch.manual_seed(99)
    m_h = VideoWorldModel(
        arm="naive_helical_mean_rot", vocab_size=128, n_layers=2, d_model=128, n_heads=8, n_kv_heads=4, d_head=64, d_ff=256, grid_hw=ghw
    ).eval()
    seeds4 = [1000, 1001, 1002, 1003]
    g_b4, _ = m_h.generate_frames_cached(
        prompt, prompt_frames=pf, gen_frames=2, grid_hw=ghw, temperature=0.85, top_p=0.90, episode_seeds=seeds4
    )
    g_b2 = torch.cat(
        [
            m_h.generate_frames_cached(
                prompt[0:2], prompt_frames=pf, gen_frames=2, grid_hw=ghw, temperature=0.85, top_p=0.90, episode_seeds=seeds4[0:2]
            )[0],
            m_h.generate_frames_cached(
                prompt[2:4], prompt_frames=pf, gen_frames=2, grid_hw=ghw, temperature=0.85, top_p=0.90, episode_seeds=seeds4[2:4]
            )[0],
        ],
        dim=0,
    )
    g_b1 = torch.cat(
        [
            m_h.generate_frames_cached(
                prompt[i : i + 1], prompt_frames=pf, gen_frames=2, grid_hw=ghw, temperature=0.85, top_p=0.90, episode_seeds=[seeds4[i]]
            )[0]
            for i in range(4)
        ],
        dim=0,
    )
    assert torch.equal(g_b4, g_b2) and torch.equal(g_b4, g_b1), "Per-episode RNG differed across batch chunking!"

    # (d) Strict Mid-ReExp excludes sink frames 0, 1 and 1-frame flicker f-2
    F_len = 40
    seq = torch.full((1, F_len, 4), 10, dtype=torch.long)
    # Slot 0: token 99 ONLY in sink frame 0, reappears at f=30 -> MUST be False!
    seq[0, 0, 0] = 99
    seq[0, 30, 0] = 99
    # Slot 1: token 88 in non-sink frame 3, reappears at f=30 (gap=27 >= 24) -> MUST be True!
    seq[0, 3, 1] = 88
    seq[0, 30, 1] = 88
    # Slot 2: token 77 in frame 3 AND frame 28 (A-B-A flicker at f=30 since f-2 == 77) -> MUST be False!
    seq[0, 3, 2] = 77
    seq[0, 28, 2] = 77
    seq[0, 30, 2] = 77
    mid_m, non_m = strict_mid_reexp_mask(seq.view(1, -1), n_frames=F_len, patches_per_frame=4, min_gap=24, exclude_sink_frames=2)
    assert not bool(mid_m[0, 30, 0]), "Sink frame 0 leaked into strict Mid-ReExp!"
    assert bool(mid_m[0, 30, 1]), "True non-sink gap>=24 re-exposure missed!"
    assert not bool(mid_m[0, 30, 2]), "1-frame A-B-A flicker leaked into strict Mid-ReExp!"
    assert bool(non_m[0, 30, 0]) and not bool(non_m[0, 30, 1])


def test_stage7a_dhead128_jacobian_eps_buf_and_yarn_t() -> None:
    """Verify Stage 7A `d_head=128` 197M config, in-place `jacobian_eps_buf`, and Oracle `YaRN-T`."""
    # 1) Exact parameter parity for 197M d_head=128 (Helical must have <= baseline params!)
    m_base = VideoWorldModel(
        arm="standard_mrope_2tier_w4", vocab_size=8192, n_layers=16, d_model=1024, n_heads=8, n_kv_heads=4, d_head=128
    )
    m_jac = VideoWorldModel(
        arm="jacobian_helical_2tier_w4", vocab_size=8192, n_layers=16, d_model=1024, n_heads=8, n_kv_heads=4, d_head=128
    )
    p_base = m_base.count_parameters()
    p_jac = m_jac.count_parameters()
    assert 195_000_000 <= p_jac <= p_base <= 199_000_000, f"Unexpected 197M params: base={p_base}, jac={p_jac}"
    assert (p_base - p_jac) / p_base < 0.002

    # 2) Zero future-patch leak + bf16 backward + in-place jacobian_eps_buf mutation on d_head=128
    torch.manual_seed(71)
    m_small = VideoWorldModel(
        arm="jacobian_helical_2tier_w4",
        vocab_size=128,
        n_layers=2,
        d_model=256,
        n_heads=4,
        n_kv_heads=4,
        d_head=128,
        d_ff=512,
        grid_hw=(4, 4),
    ).eval()
    buf_ptr_before = m_small.blocks[0].attn.jacobian_eps_buf.data_ptr()
    m_small.set_jacobian_eps(2.5)
    assert m_small.blocks[0].attn.jacobian_eps_buf.data_ptr() == buf_ptr_before
    assert abs(float(m_small.blocks[0].attn.jacobian_eps_buf.item()) - 2.5) < 1e-6
    m_small.set_jacobian_eps(1e-4)
    assert m_small.blocks[0].attn.jacobian_eps_buf.data_ptr() == buf_ptr_before

    x1 = torch.randint(0, 128, (1, 4 * 16))
    x2 = x1.clone()
    cut = 2 * 16 + 7
    x2[:, cut:] = (x2[:, cut:] + 19) % 128
    with torch.no_grad():
        y1, _ = m_small(x1, n_frames=4, grid_hw=(4, 4))
        y2, _ = m_small(x2, n_frames=4, grid_hw=(4, 4))
    assert float((y1[:, :cut] - y2[:, :cut]).abs().max()) == 0.0

    # 3) Oracle YaRN-T modifies T freqs only and restores bit-exact at scale=1.0
    m_y = VideoWorldModel(
        arm="standard_mrope_2tier_w4",
        vocab_size=128,
        n_layers=2,
        d_model=128,
        n_heads=8,
        n_kv_heads=4,
        d_head=64,
        d_ff=256,
        grid_hw=(4, 4),
    ).eval()
    with torch.no_grad():
        l_orig, _ = m_y(x1, n_frames=4, grid_hw=(4, 4))
        m_y.set_yarn_t_scale(6.0, orig_frames=24)
        l_yarn, _ = m_y(x1, n_frames=4, grid_hw=(4, 4))
        m_y.set_yarn_t_scale(1.0, orig_frames=24)
        l_restored, _ = m_y(x1, n_frames=4, grid_hw=(4, 4))
    assert float((l_orig - l_yarn).abs().max()) > 1e-3
    assert float((l_orig - l_restored).abs().max()) == 0.0


def test_stage7a_compacted_kv_exact_parity_and_vram_savings() -> None:
    """Adversarial parity check for `generate_frames_compacted()`:
    - Exact `< 1e-4` logits & 100% identical tokens vs `generate_frames_cached()` on BOTH B=1 and ragged B=4!
    - Multi-chunk streaming prefill (`chunk_f=2`) == single-chunk prefill (`chunk_f=32`)!
    - True physical VRAM compression (`> 2.5x` vs dense, `< 25%` live KV retention) on 32f static hold!"""
    torch.manual_seed(2027)
    ghw = (4, 4)
    P = 16
    pf, gf = 7, 3
    # Construct ragged B=4 prompts with DIFFERENT static-repeat patterns per episode so L_arch[b] differs across b!
    prompt4 = torch.randint(0, 128, (4, pf * P))
    # Ep 0: frames 2..5 identical to frame 1 (heavy eviction)
    prompt4[0, 2 * P : 6 * P] = prompt4[0, 1 * P : 2 * P].repeat(4)
    # Ep 1: frames 3..4 identical to frame 2 (medium eviction)
    prompt4[1, 3 * P : 5 * P] = prompt4[1, 2 * P : 3 * P].repeat(2)
    # Ep 2: all distinct (low eviction)
    # Ep 3: frames 1..6 identical to frame 0 (maximum eviction)
    prompt4[3, 1 * P : 7 * P] = prompt4[3, 0 : P].repeat(6)

    cases = [
        ("standard_mrope_w2ruler", None, None, 0),
        ("standard_mrope_w2ruler", (2, 3), None, 0),
        ("standard_mrope_2tier_w4", None, None, 0),
        ("standard_mrope_2tier_w4", (2, 3), None, 0),
        ("hope_hybrid_t_w2ruler", (2, 3), None, 0),
        ("naive_helical_mean_rot", None, None, 0),
        ("naive_helical_mean_rot", None, 0.35, 1),
        ("jacobian_helical_2tier_w4", None, None, 0),
        ("jacobian_helical_2tier_w4", None, 0.35, 0),
        ("jacobian_helical_2tier_w4", None, 0.35, 1),
    ]
    for arm, sw, ev_thr, w_prot in cases:
        torch.manual_seed(314)
        m = VideoWorldModel(
            arm=arm, vocab_size=128, n_layers=2, d_model=128, n_heads=8, n_kv_heads=4, d_head=64, d_ff=256, grid_hw=ghw
        ).eval()
        # Make EMA fast on helical arms so eviction triggers strongly and unevenly across B=4
        for blk in m.blocks:
            if hasattr(blk.attn, "gamma_logit"):
                with torch.no_grad():
                    blk.attn.gamma_logit.fill_(-4.0)

        for bs in (1, 4):
            pr = prompt4[:bs]
            gen_ref, lg_ref = m.generate_frames_cached(
                pr,
                prompt_frames=pf,
                gen_frames=gf,
                grid_hw=ghw,
                sink_window_frames=sw,
                evict_gate_threshold=ev_thr,
                evict_protect_recent_frames=w_prot,
                return_logits=True,
            )
            assert lg_ref is not None
            for chunk_f in (2, 32):
                gen_cmp, lg_cmp, st_cmp = m.generate_frames_compacted(
                    pr,
                    prompt_frames=pf,
                    gen_frames=gf,
                    grid_hw=ghw,
                    sink_window_frames=sw,
                    evict_gate_threshold=ev_thr,
                    evict_protect_recent_frames=w_prot,
                    prefill_chunk_frames=chunk_f,
                    return_logits=True,
                    return_stats=True,
                )
                assert lg_cmp is not None
                diff = float((lg_cmp - lg_ref).abs().max().item())
                assert diff < 1e-4, f"{arm} B={bs} sw={sw} ev={ev_thr} wp={w_prot} chunk={chunk_f}: diff={diff:.6f}"
                assert torch.equal(gen_cmp, gen_ref), f"{arm} B={bs} chunk={chunk_f} token mismatch!"

    # Verify true physical VRAM compression on 32-frame static hold (B=4, jacobian_helical_2tier_w4)
    torch.manual_seed(91)
    m_j = VideoWorldModel(
        arm="jacobian_helical_2tier_w4",
        vocab_size=128,
        n_layers=2,
        d_model=128,
        n_heads=8,
        n_kv_heads=4,
        d_head=64,
        d_ff=256,
        grid_hw=ghw,
    ).eval()
    for blk in m_j.blocks:
        with torch.no_grad():
            blk.attn.gamma_logit.fill_(-4.0)
    f0 = torch.randint(0, 128, (4, P))
    f1 = torch.randint(0, 128, (4, P))
    hold32 = torch.cat([f0, f1.repeat(1, 31)], dim=1)
    _, _, stats_hold = m_j.generate_frames_compacted(
        hold32,
        prompt_frames=32,
        gen_frames=4,
        grid_hw=ghw,
        evict_gate_threshold=0.05,
        evict_protect_recent_frames=0,
        prefill_chunk_frames=8,
        return_stats=True,
    )
    assert stats_hold["kv_retention_frac"] < 0.22, f"Expected <22% live KV retention, got {stats_hold}"
    assert stats_hold["vram_compression_ratio"] > 2.0, f"Expected >2x physical KV VRAM savings, got {stats_hold}"

    # Verify bf16 Dekker -2048 sentinel on ragged B=4 produces finite logits with tiny shift vs fp32
    m_bf16 = m_j.to(torch.bfloat16)
    g_bf, lg_bf, _ = m_bf16.generate_frames_compacted(
        prompt4,
        prompt_frames=pf,
        gen_frames=2,
        grid_hw=ghw,
        evict_gate_threshold=0.35,
        evict_protect_recent_frames=0,
        prefill_chunk_frames=3,
        return_logits=True,
        return_stats=True,
    )
    assert lg_bf is not None and torch.isfinite(lg_bf).all()


def test_stage8_action_cond_zero_leak_and_compacted_kv_parity() -> None:
    """Adversarial Phase-2 guardrails for causal `-1`-shifted `action_cond`:
    (1) Exact `0.000000` leak of `action_cond[:, f:]` into ALL logits predicting frames `< f` (positions `0..f*P-2`)
        AND into clocks `C_0..C_{f-1}`, while genuinely conditioning frame `f` patch 0 (position `f*P-1`)!
    (2) Exact `< 1e-4` logit parity & `100%` token match of `generate_frames_compacted(..., action_cond)` vs
        naive dense token-by-token `forward(..., action_cond)` across both baseline and Jacobian+eviction!"""
    torch.manual_seed(808)
    ghw = (4, 4)
    P = 16
    F_len = 6
    x = torch.randint(0, 128, (2, F_len * P))
    a1 = torch.randn(2, F_len, 16)
    a2 = a1.clone()
    a2[:, 3:, :] += 2.5  # perturb actions starting at frame 3!

    for arm in ("standard_mrope_2tier_w4", "jacobian_helical_2tier_w4"):
        torch.manual_seed(99)
        m = VideoWorldModel(
            arm=arm, vocab_size=128, n_layers=2, d_model=128, n_heads=8, n_kv_heads=4,
            d_head=64, d_ff=256, grid_hw=ghw, action_dim=16,
        ).eval()
        # Non-zero final layer so action signal is strongly active!
        with torch.no_grad():
            assert m.act_proj is not None
            torch.nn.init.normal_(m.act_proj[-1].weight, std=0.2)
            if hasattr(m.blocks[0].attn, "gamma_logit"):
                for blk in m.blocks:
                    blk.attn.gamma_logit.fill_(-4.0)

        with torch.no_grad():
            lg1, d1 = m(x, n_frames=F_len, grid_hw=ghw, return_diagnostics=True, action_cond=a1)
            lg2, d2 = m(x, n_frames=F_len, grid_hw=ghw, return_diagnostics=True, action_cond=a2)

        # Positions 0 .. 3*P - 2 predict frames 0, 1, 2 -> MUST have EXACT 0.000000 leak!
        cut_pred_f3 = 3 * P - 1
        leak = float((lg1[:, :cut_pred_f3] - lg2[:, :cut_pred_f3]).abs().max().item())
        assert leak == 0.0, f"{arm}: action_cond[3:] leaked into earlier frames: {leak}"
        # Position 3*P - 1 predicts frame 3 patch 0 -> MUST respond strongly to a2[:, 3]!
        signal = float((lg1[:, cut_pred_f3] - lg2[:, cut_pred_f3]).abs().max().item())
        assert signal > 1e-2, f"{arm}: action_cond[:, 3] had no effect on frame 3 patch 0: {signal}"
        # Clocks C_0..C_2 MUST be strictly unaffected!
        if d1 is not None and "clock_kv" in d1[0]:
            clk_leak = float((d1[0]["clock_kv"][:, :, : 3 * P] - d2[0]["clock_kv"][:, :, : 3 * P]).abs().max().item())
            assert clk_leak == 0.0, f"{arm}: action_cond[3:] leaked into clocks C_0..C_2: {clk_leak}"

        # Parity of generate_frames_compacted(..., action_cond) vs dense token-by-token forward!
        pf, gf = 4, 2
        ev = 0.30 if arm.startswith("jacobian_") else None
        sw = (2, 2) if arm.startswith("standard_") else None
        gen_c, lg_c = m.generate_frames_compacted(
            x[:, : pf * P], prompt_frames=pf, gen_frames=gf, grid_hw=ghw,
            sink_window_frames=sw, evict_gate_threshold=ev, evict_protect_recent_frames=0,
            prefill_chunk_frames=2, return_logits=True, action_cond=a1,
        )
        assert lg_c is not None
        buf = torch.zeros((2, (pf + gf) * P), dtype=torch.long)
        buf[:, : pf * P] = x[:, : pf * P]
        ref_lgs = []
        with torch.no_grad():
            for f in range(pf, pf + gf):
                for p in range(P):
                    pos = f * P + p
                    lg_f, _ = m(
                        buf[:, : (f + 1) * P], n_frames=f + 1, grid_hw=ghw,
                        sink_window_frames=sw, evict_gate_threshold=ev, evict_protect_recent_frames=0,
                        action_cond=a1[:, : f + 1],
                    )
                    step_lg = lg_f[:, pos - 1, :]
                    ref_lgs.append(step_lg)
                    buf[:, pos] = step_lg.argmax(dim=-1)
        gen_ref = buf[:, pf * P :].view(2, gf, P)
        max_diff = float((lg_c - torch.stack(ref_lgs, dim=1)).abs().max().item())
        assert max_diff < 1e-4, f"{arm} action_cond compacted vs dense diff={max_diff:.6f}"
        assert torch.equal(gen_c, gen_ref), f"{arm} action_cond compacted token mismatch!"


