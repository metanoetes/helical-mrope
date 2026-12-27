"""Adversarial unit tests for Helical M-RoPE 2D+T v2 kill-gate."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from helical_mrope import (
    ALL_ARMS,
    BANDPASS_N_CLASSES,
    BANDPASS_VOCAB,
    GRID_H,
    GRID_W,
    OVERWRITE_N_CLASSES,
    OVERWRITE_VOCAB,
    SlotEMANoveltyGate,
    ToyMultimodalTransformer,
    flash_spiral_sdpa,
    generate_visual_bandpass_batch,
    generate_visual_kv_overwrite_batch,
    parallel_ema_scan,
    sequential_ema_reference,
)

P = GRID_H * GRID_W


def test_exact_parameter_parity_all_9_arms() -> None:
    counts = {}
    for arm in ALL_ARMS:
        m = ToyMultimodalTransformer(OVERWRITE_VOCAB, OVERWRITE_N_CLASSES, arm=arm)
        counts[arm] = m.count_parameters()
    lo, hi = min(counts.values()), max(counts.values())
    spread = hi - lo
    rel_spread = spread / lo
    assert spread <= 32, f"Param spread too wide: {counts} (spread={spread})"
    assert rel_spread < 5e-4, f"Relative param spread {rel_spread:.6f} >= 0.05%: {counts}"


def test_parallel_vs_sequential_ema_equivalence() -> None:
    torch.manual_seed(0)
    u = torch.randn(3, 4, P, 37, 16)
    gamma = torch.tensor([0.2, 0.5, 0.75, 0.88]).view(1, 4, 1, 1, 1)
    s_par = parallel_ema_scan(u, gamma)
    s_seq = sequential_ema_reference(u, gamma)
    assert torch.allclose(s_par, s_seq, atol=1e-5), f"max diff={(s_par - s_seq).abs().max()}"


def test_slot_ema_matches_sequential_and_freezes_on_static_holds() -> None:
    torch.manual_seed(1)
    gate = SlotEMANoveltyGate(d_model=64, n_heads=4, d_gate=16, max_gamma=0.88, pool_frames=True)
    f0 = torch.randn(2, P, 64)
    f1 = f0.clone()
    f1[:, 2, :] = torch.randn(2, 64)  # single patch changes
    frames = torch.cat([f0.unsqueeze(1).repeat(1, 6, 1, 1), f1.unsqueeze(1).repeat(1, 6, 1, 1)], dim=1)
    x_vis = frames.reshape(2, 12 * P, 64)

    g_frame, _ = gate.forward_frames(x_vis, n_frames=12)
    g_frame = g_frame.detach()
    assert float(g_frame[:, :, 5].mean()) < 0.02, f"Static hold failed to freeze: {g_frame[:, :, 5]}"
    assert float(g_frame[:, :, 6].mean()) > 5.0 * float(g_frame[:, :, 5].mean())
    assert float(g_frame[:, :, 11].mean()) < 0.02


def test_slot_ema_detects_pure_spatial_object_move() -> None:
    """Bag-of-patches mean would miss swapping two cells; slot-EMA must detect it cleanly."""
    torch.manual_seed(2)
    gate = SlotEMANoveltyGate(d_model=64, n_heads=4, d_gate=16, max_gamma=0.88, pool_frames=True)
    f0 = torch.randn(1, P, 64)
    f_move = f0.clone()
    f_move[:, 0, :] = f0[:, P - 1, :]
    f_move[:, P - 1, :] = f0[:, 0, :]
    frames = torch.cat([f0.unsqueeze(1).repeat(1, 5, 1, 1), f_move.unsqueeze(1)], dim=1)
    g_frame, _ = gate.forward_frames(frames.reshape(1, 6 * P, 64), n_frames=6)
    g_frame = g_frame.detach()
    assert float(g_frame[:, :, 4].mean()) < 0.02
    assert float(g_frame[:, :, 5].mean()) > 0.25, f"Failed to detect pure spatial swap: {g_frame[:, :, 5]}"


def test_intra_frame_identity_and_global_monotonicity_theorem() -> None:
    """Verify exact Delta C == 0 intra-frame and C_m >= C_n globally for frame-level Helical M-RoPE."""
    torch.manual_seed(3)
    m = ToyMultimodalTransformer(OVERWRITE_VOCAB, OVERWRITE_N_CLASSES, arm="helical_mrope_frame_fullv")
    rng = np.random.default_rng(123)
    batch = generate_visual_kv_overwrite_batch(4, n_updates=4, n_frames=16, rng=rng, n_queries=1)
    _, diags = m(batch.x, n_frames=16, return_diagnostics=True)
    assert diags is not None
    for layer_idx, d in enumerate(diags):
        c = d["clock"]
        diffs = c[:, :, 1:] - c[:, :, :-1]
        assert float(diffs.min()) >= -1e-6, f"Layer {layer_idx} clock not monotonic: min diff={diffs.min()}"
        c_vis = c[:, :, : 16 * P].view(4, 4, 16, P)
        intra_spread = (c_vis.max(dim=-1).values - c_vis.min(dim=-1).values).abs().max()
        assert float(intra_spread) == 0.0, f"Intra-frame clock spread != 0: {intra_spread}"


def test_per_slot_clock_breaks_monotonicity() -> None:
    """Empirically verify our theorem that unpooled per-slot clocks violate C_m >= C_n."""
    torch.manual_seed(4)
    m = ToyMultimodalTransformer(OVERWRITE_VOCAB, OVERWRITE_N_CLASSES, arm="helical_mrope_slot_fullv")
    rng = np.random.default_rng(456)
    batch = generate_visual_kv_overwrite_batch(4, n_updates=4, n_frames=16, rng=rng, n_queries=1)
    _, diags = m(batch.x, n_frames=16, return_diagnostics=True)
    assert diags is not None
    c = diags[0]["clock"]
    diffs = c[:, :, 1:] - c[:, :, :-1]
    assert float(diffs.min()) < -0.1, f"Expected per-slot clock to break monotonicity, got min diff={diffs.min()}"


def test_frame_causality_zero_future_frame_or_query_leakage() -> None:
    """Perturbing frame f+1 or query tokens must produce 0.0 change on frames <= f."""
    torch.manual_seed(5)
    rng = np.random.default_rng(789)
    batch = generate_visual_kv_overwrite_batch(2, n_updates=4, n_frames=12, rng=rng, n_queries=1)
    x1 = batch.x.clone()
    x2 = batch.x.clone()
    # Perturb frame 8 and final query token
    x2[:, 8 * P : 9 * P] = (x2[:, 8 * P : 9 * P] + 5) % OVERWRITE_N_CLASSES
    x2[:, -1] = (x2[:, -1] + 3) % OVERWRITE_N_CLASSES

    for arm in ALL_ARMS:
        m = ToyMultimodalTransformer(OVERWRITE_VOCAB, OVERWRITE_N_CLASSES, arm=arm)
        m.eval()
        h1 = m.tok_emb(x1)
        h2 = m.tok_emb(x2)
        for blk in m.blocks:
            h1, _ = blk(h1, n_frames=12)
            h2, _ = blk(h2, n_frames=12)
        max_diff = float((h1[:, : 8 * P, :] - h2[:, : 8 * P, :]).detach().abs().max())
        assert max_diff < 1e-5, f"Causality violation in {arm}: max_diff={max_diff}"


def test_flash_spiral_sdpa_matches_explicit_mask() -> None:
    torch.manual_seed(6)
    B, H, T, D = 2, 4, 32, 16
    q = torch.randn(B, H, T, D)
    k = torch.randn(B, H, T, D)
    v = torch.randn(B, H, T, D)
    g = torch.rand(B, H, T) * 0.5
    clock = torch.cumsum(g, dim=-1)
    lambdas = torch.tensor([0.01, 0.03, 0.07, 0.12])

    out_flash = flash_spiral_sdpa(q, k, v, clock, lambdas)
    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(D)
    bias = -lambdas.view(1, H, 1, 1) * (clock.unsqueeze(-1) - clock.unsqueeze(-2))
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scores = (scores + bias).masked_fill(causal, float("-inf"))
    out_ref = torch.matmul(F.softmax(scores, dim=-1), v)
    assert torch.allclose(out_flash, out_ref, atol=1e-5), f"max diff={(out_flash - out_ref).abs().max()}"


def test_data_generators_invariants() -> None:
    rng = np.random.default_rng(42)
    for split in ("overwritten", "untouched", "spatial_lastframe", "mixed"):
        ob = generate_visual_kv_overwrite_batch(
            32, n_updates=4, n_frames=16, rng=rng, query_split=split, n_queries=1
        )
        assert ob.x.shape == (32, 16 * P + 2)
        assert ob.y.shape == (32,)
        assert int(ob.y.min()) >= 0 and int(ob.y.max()) < OVERWRITE_N_CLASSES
        if split == "overwritten":
            assert ob.is_overwritten.all()
            assert all(len(s) >= 1 and int(ob.y[i]) not in s for i, s in enumerate(ob.stale_vals))
        elif split == "untouched":
            assert (~ob.is_overwritten).all()
            assert all(len(s) == 0 for s in ob.stale_vals)

    ob_mq = generate_visual_kv_overwrite_batch(16, n_updates=4, n_frames=16, rng=rng, n_queries=4)
    assert ob_mq.x.shape == (16, 16 * P + 11)
    assert ob_mq.y.shape == (16, 4)
    assert ob_mq.q_positions is not None and ob_mq.q_positions.shape == (4,)

    bp = generate_visual_bandpass_batch(32, n_frames=60, rng=rng, allowed_offsets=(3, 4, 5, 6))
    assert bp.x.shape == (32, 60 * P + 1)
    assert bp.y.shape == (32,)
    assert int(bp.y.min()) >= 0 and int(bp.y.max()) < BANDPASS_N_CLASSES
    assert set(bp.k.tolist()).issubset({3, 4, 5, 6})

    for arm in ALL_ARMS:
        m_ov = ToyMultimodalTransformer(OVERWRITE_VOCAB, OVERWRITE_N_CLASSES, arm=arm)
        logits_ov, _ = m_ov(ob_mq.x[:2], n_frames=16, query_positions=ob_mq.q_positions)
        assert logits_ov.shape == (2, 4, OVERWRITE_N_CLASSES)

        m_bp = ToyMultimodalTransformer(BANDPASS_VOCAB, BANDPASS_N_CLASSES, arm=arm)
        logits_bp, _ = m_bp(bp.x[:2], n_frames=60)
        assert logits_bp.shape == (2, BANDPASS_N_CLASSES)


def test_hope_hybrid_t_zeroes_lowest_temporal_frequencies() -> None:
    """NeurIPS 2025 HoPE Hybrid Frequency Allocation removes the LOWEST temporal frequencies."""
    m = ToyMultimodalTransformer(OVERWRITE_VOCAB, OVERWRITE_N_CLASSES, arm="hope_hybrid_t")
    inv_t = m.blocks[0].attn.inv_freq_t
    assert inv_t.shape == (4,)
    assert float(inv_t[0]) > float(inv_t[1]) > 0.0
    assert float(inv_t[2]) == 0.0 and float(inv_t[3]) == 0.0
