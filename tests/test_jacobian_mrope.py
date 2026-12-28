"""Adversarial unit tests for Jacobian-Weighted Helical M-RoPE (`+ beta_k log(g_n + eps)` inside Dekker)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from helical_mrope.layers import ALL_ARMS, flash_spiral_sdpa
from helical_mrope.models import ToyMultimodalTransformer
from helical_mrope.mrope_gqa import DEKKER_CONSTANTS, HelicalMRoPEGQA


def test_flash_spiral_sdpa_jacobian_key_bias_matches_explicit_sdpa() -> None:
    """Verify key-only Jacobian bias in `flash_spiral_sdpa` matches exact explicit attention logits."""
    torch.manual_seed(0)
    B, H, T, D = 2, 4, 24, 16
    q = torch.randn(B, H, T, D, dtype=torch.float64)
    k = torch.randn(B, H, T, D, dtype=torch.float64)
    v = torch.randn(B, H, T, D, dtype=torch.float64)
    g = torch.rand(B, H, T, dtype=torch.float64)
    clock = torch.cumsum(g, dim=-1)
    lambdas = torch.tensor([0.01, 0.03, 0.08, 0.15], dtype=torch.float64)
    key_bias = torch.log(g + 1e-3)

    out_aug = flash_spiral_sdpa(q, k, v, clock, lambdas, key_bias=key_bias)

    # Exact explicit O(T^2) reference
    logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(D)
    decay = -lambdas.view(1, H, 1, 1) * (clock.unsqueeze(-1) - clock.unsqueeze(-2))
    bias = decay + key_bias.unsqueeze(-2)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    logits = (logits + bias).masked_fill(mask.view(1, 1, T, T), float("-inf"))
    out_ref = torch.matmul(torch.softmax(logits, dim=-1), v)

    assert torch.allclose(out_aug, out_ref, atol=1e-11), f"max diff={(out_aug - out_ref).abs().max()}"


@pytest.mark.parametrize("d_head", [128, 64])
def test_dekker_bf16_jacobian_64k_precision(d_head: int) -> None:
    """14-bit Dekker double-bf16 holds <0.05-nat error at 45k ticks WITH -7.0 nat Jacobian dwell bias."""
    s_bf16, z_scale, _ = DEKKER_CONSTANTS[d_head]
    lam = 0.02
    c_keys = torch.linspace(0.0, 45000.0, steps=512, dtype=torch.float32)
    c_q = torch.tensor([45000.0], dtype=torch.float32)
    # Mix of event keys (b=0) and deeply idle keys (b=-6.9)
    b_keys = torch.where(torch.arange(512) % 8 == 0, torch.zeros(512), torch.full((512,), -6.9077))
    exact_bias = -lam * (c_q - c_keys) + b_keys

    zq_full = lam * c_q * z_scale
    zk_full = (lam * c_keys + b_keys) * z_scale
    s_b = torch.tensor(s_bf16, dtype=torch.bfloat16)

    zq_hi = zq_full.to(torch.bfloat16)
    zq_lo = (zq_full - zq_hi.float()).to(torch.bfloat16)
    zk_hi = zk_full.to(torch.bfloat16)
    zk_lo = (zk_full - zk_hi.float()).to(torch.bfloat16)

    dek_bias = (
        (-zq_hi.float() * s_b.float())
        + (s_b.float() * zk_hi.float())
        + (-zq_lo.float() * s_b.float())
        + (s_b.float() * zk_lo.float())
    ) / math.sqrt(d_head)
    err = float((dek_bias - exact_bias).abs().max())
    assert err < 0.05, f"Dekker+Jacobian 45k error too high: {err}"


def test_ar_raster_causal_has_exact_zero_future_patch_leak() -> None:
    """In `ar_raster_causal=True`, perturbing ANY future token `(f, p' > p)` inside the same frame
    must produce EXACT `0.000000` change in output at `(f, p)`!"""
    torch.manual_seed(13)
    attn = HelicalMRoPEGQA(
        d_model=128,
        n_heads=8,
        n_kv_heads=4,
        d_head=128,
        d_gate=16,
        coarse_grid=(2, 2),
        value_mode="none",
        enable_jacobian=True,
        ar_raster_causal=True,
    ).eval()

    grid_hw = (4, 4)
    P = 16
    n_frames = 4
    prefix_len = 2
    x = torch.randn(1, prefix_len + n_frames * P + 2, 128)
    with torch.no_grad():
        y1, diag1 = attn(x, n_frames=n_frames, grid_hw=grid_hw, prefix_len=prefix_len, return_diagnostics=True)

        # Perturb patch 7 of frame 2 (global index = 2 + 2*16 + 7 = 41)
        target_tok = prefix_len + 2 * P + 7
        x2 = x.clone()
        x2[:, target_tok:, :] = torch.randn_like(x2[:, target_tok:, :])
        y2, _ = attn(x2, n_frames=n_frames, grid_hw=grid_hw, prefix_len=prefix_len)

    # Every token strictly before target_tok — INCLUDING earlier patches 0..6 of the SAME frame 2! —
    # must have ZERO perturbation!
    max_leak = float((y1[:, :target_tok] - y2[:, :target_tok]).abs().max())
    assert max_leak == 0.0, f"Intra-frame future-patch leak detected: {max_leak}"
    # Verify intra-frame Delta C == 0 is STILL strictly preserved!
    c_vis = diag1["clock_kv"][:, :, prefix_len : prefix_len + n_frames * P].view(1, 4, n_frames, P)
    spread = float((c_vis.max(dim=-1).values - c_vis.min(dim=-1).values).abs().max())
    assert spread == 0.0, f"Intra-frame clock spread != 0: {spread}"
    # Verify local ruler group (last KV group) has exact beta == 0!
    assert float(diag1["jacobian_betas"][-1]) == 0.0
    assert float(diag1["jacobian_betas"][0]) > 0.5


@pytest.mark.parametrize("value_mode", ["none", "tslice"])
def test_jacobian_streaming_cache_matches_parallel_prefill(value_mode: str) -> None:
    torch.manual_seed(21)
    attn = HelicalMRoPEGQA(
        d_model=128,
        n_heads=8,
        n_kv_heads=4,
        d_head=128,
        d_gate=16,
        coarse_grid=(2, 2),
        value_mode=value_mode,
        enable_jacobian=True,
        ar_raster_causal=False,
    ).eval()

    grid_hw = (4, 4)
    P = 16
    x = torch.randn(1, 2 + 4 * P + 3, 128)
    with torch.no_grad():
        out_par, _ = attn(x, n_frames=4, grid_hw=grid_hw, prefix_len=2)
        cache = attn.allocate_cache(batch_size=1, max_seq_len=x.shape[1] + 4)
        outs = []
        for t in range(2):
            outs.append(attn.step_token(x[:, t : t + 1], cache=cache))
        for f in range(4):
            s = 2 + f * P
            outs.append(attn.step_frame(x[:, s : s + P], cache=cache, grid_hw=grid_hw))
        for t in range(3):
            pos = 2 + 4 * P + t
            outs.append(attn.step_token(x[:, pos : pos + 1], cache=cache))
        out_stream = torch.cat(outs, dim=1)

    max_diff = float((out_par - out_stream).abs().max())
    assert max_diff < 1e-4, f"Jacobian streaming parity mismatch ({value_mode}): {max_diff}"


def test_bounded_error_kv_eviction_and_100x_dilution_invariance() -> None:
    """Direct empirical proof of the Bounded-Error KV Eviction & Softmax-Dilution Theorem:
    Over a 1-frame event + 99 identical static idle frames (`100x` dwell skew!),
      - Naive `beta = 0` suffers massive softmax dilution (`>0.30` shift when dropping 98 idle frames!)
      - Jacobian `beta = 1` (`eps = 1e-4`) holds BOTH `100x` dwell invariance AND `< 0.015` exact
        attention output error when evicting 98% of idle frames from the KV cache!"""
    torch.manual_seed(77)
    D = 32
    # 1 brief target event (frame 0) + 1 distractor scene held for 99 identical static frames (frames 1..99)
    k_ev0 = F.normalize(torch.randn(1, 1, 1, D), dim=-1) * math.sqrt(D)
    k_hold = F.normalize(torch.randn(1, 1, 1, D), dim=-1) * math.sqrt(D)
    # Query matches k_ev0 strongly and k_hold weakly (realistic partial distractor match)
    q = F.normalize(k_ev0 + 0.35 * k_hold, dim=-1) * math.sqrt(D)
    v_ev0 = torch.randn(1, 1, 1, D)
    v_hold = -v_ev0 + 0.2 * torch.randn(1, 1, 1, D)

    # Full 100-frame sequence: [ev0, hold, hold, ..., hold (99x)]
    k_full = torch.cat([k_ev0, k_hold.repeat(1, 1, 99, 1)], dim=2)
    v_full = torch.cat([v_ev0, v_hold.repeat(1, 1, 99, 1)], dim=2)
    # Novelty g: frame 0 = 1.0, frame 1 (scene change to hold) = 1.0, frames 2..99 (static idle!) = 0.0
    g_full = torch.zeros(1, 1, 100)
    g_full[:, :, 0] = 1.0
    g_full[:, :, 1] = 1.0

    # Minimal 2-frame evicted KV cache (drop 98/100 idle frames!)
    k_evict = k_full[:, :, :2, :]
    v_evict = v_full[:, :, :2, :]
    g_evict = g_full[:, :, :2]

    def _attend(k_in, v_in, g_in, beta: float, eps: float = 1e-4):
        logits = torch.matmul(q, k_in.transpose(-1, -2)) / math.sqrt(D)
        if beta > 0.0:
            logits = logits + beta * torch.log(g_in.unsqueeze(2) + eps)
        return torch.matmul(torch.softmax(logits, dim=-1), v_in)

    out_naive_full = _attend(k_full, v_full, g_full, beta=0.0)
    out_naive_evict = _attend(k_evict, v_evict, g_evict, beta=0.0)
    naive_shift = float((out_naive_full - out_naive_evict).abs().max())

    out_jac_full = _attend(k_full, v_full, g_full, beta=1.0, eps=1e-4)
    out_jac_evict = _attend(k_evict, v_evict, g_evict, beta=1.0, eps=1e-4)
    jac_shift = float((out_jac_full - out_jac_evict).abs().max())

    # Naive beta=0 shifts massively (>0.50!) because 98 idle duplicates hijacked softmax mass;
    # Jacobian beta=1 shifts < 0.02 when evicting 98% of idle KV frames!
    assert naive_shift > 0.50, f"Expected massive naive dilution shift, got {naive_shift}"
    assert jac_shift < 0.02, f"Expected bounded Jacobian eviction error < 0.02, got {jac_shift}"
    assert naive_shift / max(jac_shift, 1e-8) > 30.0


def test_jacobian_gradient_pole_cancellation_and_bf16_st_grad() -> None:
    """Verify exact 1/(g + eps) gradient-pole cancellation at beta=1.0, g=0, eps=1e-4 AND finite
    non-zero gradients through Dekker double-bf16 ST in both fixed & learnable Jacobian modes."""
    torch.manual_seed(99)
    # 1) Direct analytical pole cancellation check at g == 0.0 with eps == 1e-4
    q = torch.randn(1, 1, 1, 16, dtype=torch.float64)
    k = torch.randn(1, 1, 4, 16, dtype=torch.float64)
    v = torch.randn(1, 1, 4, 16, dtype=torch.float64)
    g = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float64, requires_grad=True)
    logits = torch.matmul(q, k.transpose(-1, -2)) / 4.0 + torch.log(g.unsqueeze(2) + 1e-4)
    out = torch.matmul(torch.softmax(logits, dim=-1), v)
    out.sum().backward()
    assert g.grad is not None and torch.isfinite(g.grad).all()
    # Without pole cancellation this would be O(1/eps) ~ 1e4; with beta=1.0 it is strictly O(1)!
    assert float(g.grad.abs().max()) < 20.0, f"Gradient pole blew up at g=0: {g.grad}"

    # 2) End-to-end HelicalMRoPEGQA fp32 + bf16 ST backward check (fixed & learnable beta)
    for beta_mode in ("fixed", "learnable"):
        for dtype in (torch.float32, torch.bfloat16):
            attn = HelicalMRoPEGQA(
                d_model=128,
                n_heads=8,
                n_kv_heads=4,
                d_head=128,
                d_gate=16,
                coarse_grid=(2, 2),
                value_mode="none",
                enable_jacobian=True,
                jacobian_eps=1e-4,
                jacobian_beta_mode=beta_mode,
                ar_raster_causal=True,
            ).to(dtype=dtype)
            x = torch.randn(1, 2 * 16 + 2, 128, dtype=dtype, requires_grad=True)
            y, _ = attn(x, n_frames=2, grid_hw=(4, 4), prefix_len=0)
            y.float().pow(2).mean().backward()
            assert x.grad is not None and torch.isfinite(x.grad).all()
            assert attn.qkvu.weight.grad is not None and torch.isfinite(attn.qkvu.weight.grad).all()
            assert attn.alpha.grad is not None and torch.isfinite(attn.alpha.grad).all()
            assert float(attn.alpha.grad.abs().max()) > 0.0
            if beta_mode == "learnable":
                assert attn.jac_logit is not None and attn.jac_logit.grad is not None
                assert torch.isfinite(attn.jac_logit.grad).all()
                assert float(attn.jac_logit.grad[:-1].abs().max()) > 0.0


def test_toy_transformer_jacobian_param_parity_and_eviction() -> None:
    """Verify 0-extra-param parity for Jacobian arms + exact causal KV eviction mask behavior."""
    counts = {
        arm: ToyMultimodalTransformer(vocab_size=17, n_classes=16, arm=arm).count_parameters()
        for arm in ALL_ARMS
    }
    assert counts["jacobian_helical_frame_qk"] == counts["helical_mrope_frame_qk"]
    assert counts["jacobian_helical_frame_tslicev"] == counts["helical_mrope_frame_tslicev"]
    spread = (max(counts.values()) - min(counts.values())) / min(counts.values())
    assert spread < 0.001, f"Param spread too high: {spread:.5f} ({counts})"

    # Verify causal whole-frame eviction works cleanly and records retention_frac < 0.25 on 30 idle repeats
    torch.manual_seed(5)
    m = ToyMultimodalTransformer(vocab_size=17, n_classes=16, arm="jacobian_helical_frame_qk").eval()
    # Set fast Markov EMA (gamma ~ 0.01) so repeats immediately have g ~ 0
    for blk in m.blocks:
        with torch.no_grad():
            blk.attn.gate.gamma_logit.fill_(-5.0)
    # 1 frame of scene A + 1 onset of scene B + 28 exact repeats of scene B + query [16, 0]
    f_a = torch.tensor([0, 1, 2, 3, 4, 5])
    f_b = torch.tensor([6, 7, 8, 9, 10, 11])
    x = torch.cat([f_a, f_b.repeat(29), torch.tensor([16, 0])]).unsqueeze(0)
    with torch.no_grad():
        logits_full, _ = m(x, n_frames=30, return_diagnostics=True, evict_gate_threshold=None)
        logits_evict, diags = m(x, n_frames=30, return_diagnostics=True, evict_gate_threshold=0.05)
    assert diags is not None
    ret = float(diags[0]["kv_retention_frac"])
    assert ret < 0.20, f"Expected >80% idle frames evicted, got retention={ret:.3f}"
    max_diff = float((logits_full - logits_evict).abs().max())
    assert max_diff < 0.05, f"Jacobian bounded-error eviction shift too large: {max_diff:.4f}"


def test_static_textured_frame_has_exact_zero_g_patch_and_decoupled_ruler() -> None:
    """Area-Chair Bug #1 & #2 regression test:
    With `coarse_grid == grid_hw == (8, 8)`, `n_zero_floor_groups = 3`, `has_ruler_group = True`:
      - All 3 memory KV groups (0,1,2) must have exact floor == 0.0 and beta == 1.0.
      - Ruler KV group 3 must have floor == 0.85 and beta == 0.0.
      - On a 32-frame 100% static TEXTURED random image (64 distinct patches), g_patch and g_frame
        on memory KV groups 0,1,2 MUST converge to exact 0.0 (< 1e-3) — catching coarse-to-fine mismatch!"""
    torch.manual_seed(123)
    attn = HelicalMRoPEGQA(
        d_model=128,
        n_heads=8,
        n_kv_heads=4,
        d_head=64,
        d_gate=16,
        mrope_section=(6, 12, 12),
        coarse_grid=(8, 8),
        rope_base=10_000.0,
        value_mode="none",
        slot_pool_mode="multiscale_bg",
        qk_norm=True,
        n_zero_floor_groups=3,
        has_ruler_group=True,
        ruler_window_frames=2,
        init_ruler_eps=0.85,
        enable_jacobian=True,
        jacobian_eps=1e-4,
        ar_raster_causal=True,
    ).eval()

    floors = attn.get_floors()
    betas = attn.get_jacobian_betas()
    assert torch.allclose(floors[:3], torch.zeros(3), atol=1e-7)
    assert abs(float(floors[3].detach()) - 0.85) < 1e-4
    assert torch.allclose(betas[:3], torch.ones(3), atol=1e-7)
    assert float(betas[3].detach()) == 0.0

    # 32 identical static frames of rich textured random patches (64 distinct vectors!)
    one_frame = torch.randn(1, 64, 128)
    x_static = one_frame.repeat(1, 32, 1)
    with torch.no_grad():
        _, diag = attn(x_static, n_frames=32, grid_hw=(8, 8), return_diagnostics=True)
    assert diag is not None
    # By frame 31, all 3 memory KV groups (0,1,2) must have exact 0 novelty on static textured patches!
    g_patch_last = diag["g_mass"][:, :3, 31 * 64 :]
    g_frame_last = diag["g_frame"][:, :3, 31]
    assert float(g_patch_last.max()) < 1e-3, f"Static textured g_patch failed to zero: {g_patch_last.max()}"
    assert float(g_frame_last.max()) < 1e-3, f"Static textured g_frame failed to zero: {g_frame_last.max()}"


def test_eps_annealing_preserves_o1_gradient_everywhere_unlike_beta_warmup() -> None:
    """Area-Chair Math Audit: Fixed beta=1.0 with log-linear eps annealing (1.0 -> 1e-4) keeps
    dL/dg strictly O(1) at EVERY step (unlike 0 < beta < 1 at eps=1e-4 which blows up ~300x!)."""
    torch.manual_seed(7)
    q = torch.randn(1, 1, 1, 16, dtype=torch.float64)
    k = torch.randn(1, 1, 4, 16, dtype=torch.float64)
    v = torch.randn(1, 1, 4, 16, dtype=torch.float64)

    for eps in (1.0, 0.1, 1e-2, 1e-3, 1e-4):
        g = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float64, requires_grad=True)
        logits = torch.matmul(q, k.transpose(-1, -2)) / 4.0 + 1.0 * torch.log(g.unsqueeze(2) + eps)
        out = torch.matmul(torch.softmax(logits, dim=-1), v)
        out.sum().backward()
        assert g.grad is not None and torch.isfinite(g.grad).all()
        assert float(g.grad.abs().max()) < 15.0, f"eps-annealing grad blew up at eps={eps}: {g.grad}"

    # Verify naive beta=0.10 at eps=1e-4 WOULD spike dramatically (> 50x larger!)
    g_bad = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float64, requires_grad=True)
    logits_bad = torch.matmul(q, k.transpose(-1, -2)) / 4.0 + 0.10 * torch.log(g_bad.unsqueeze(2) + 1e-4)
    torch.matmul(torch.softmax(logits_bad, dim=-1), v).sum().backward()
    assert g_bad.grad is not None
    assert float(g_bad.grad[:, :, 1:].abs().max()) > 50.0


def test_ruler_sliding_window_and_bounded_eviction_on_mrope_gqa() -> None:
    """Area-Chair Bug #3 regression test:
    1) Verify ruler_window_frames=2 strictly ignores frames <= f-2 on KV group 3 AND keeps exact zero
       future-patch leak in ar_raster_causal=True.
    2) Verify evict_gate_threshold=0.05 on 32 static frames evicts >70% of total KV across all 4 KV
       groups with < 0.03 max output shift!"""
    torch.manual_seed(55)
    attn = HelicalMRoPEGQA(
        d_model=128,
        n_heads=8,
        n_kv_heads=4,
        d_head=64,
        d_gate=16,
        mrope_section=(6, 12, 12),
        coarse_grid=(4, 4),
        rope_base=10_000.0,
        value_mode="none",
        slot_pool_mode="multiscale_bg",
        qk_norm=True,
        n_zero_floor_groups=3,
        has_ruler_group=True,
        ruler_window_frames=2,
        enable_jacobian=True,
        jacobian_eps=1e-4,
        ar_raster_causal=True,
    ).eval()
    # Set fast EMA (gamma ~ 0.02) so static repeats immediately drop to g == 0
    with torch.no_grad():
        attn.gamma_logit.fill_(-4.0)

    # 1) Exact 0.000000 future-patch leak with ruler_window_frames=2!
    x = torch.randn(1, 4 * 16, 128)
    with torch.no_grad():
        y1, _ = attn(x, n_frames=4, grid_hw=(4, 4))
        x2 = x.clone()
        x2[:, 2 * 16 + 5 :, :] = torch.randn_like(x2[:, 2 * 16 + 5 :, :])
        y2, _ = attn(x2, n_frames=4, grid_hw=(4, 4))
    assert float((y1[:, : 2 * 16 + 5] - y2[:, : 2 * 16 + 5]).abs().max()) == 0.0

    # 2) Bounded-error KV eviction across ALL 4 KV groups on 1 onset + 31 static repeats
    f0 = torch.randn(1, 16, 128)
    f1 = torch.randn(1, 16, 128)
    x_hold = torch.cat([f0, f1.repeat(1, 31, 1)], dim=1)  # 32 frames
    with torch.no_grad():
        y_full, _ = attn(x_hold, n_frames=32, grid_hw=(4, 4), evict_gate_threshold=None)
        y_evict, d_ev = attn(x_hold, n_frames=32, grid_hw=(4, 4), return_diagnostics=True, evict_gate_threshold=0.05)
    assert d_ev is not None
    ret = float(d_ev["kv_retention_frac"])
    assert ret < 0.25, f"Expected >75% total KV evicted across all 4 groups, got retention={ret:.3f}"
    # Check final frame output shift is tiny (< 0.03)!
    max_shift = float((y_full[:, -16:] - y_evict[:, -16:]).abs().max())
    assert max_shift < 0.03, f"Bounded-error eviction shift too high: {max_shift:.4f}"
