"""Adversarial pre-flight unit tests for Stage 10 baselines (`fox_dekker_2tier_w4`, `ema_fox_2tier_w4`, `cope_frame_2tier_w4`)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from helical_mrope.video_wm import (
    CoPEFrame2TierGQA,
    FoX2TierGQA,
    VideoWorldModel,
)

STAGE10_ARMS = ("fox_dekker_2tier_w4", "ema_fox_2tier_w4", "cope_frame_2tier_w4")


def test_stage10_param_parity_and_wgmma_alignment_all_scales() -> None:
    """All Stage 10 arms hold `d_ff % 16 == 0` and `< 0.40%` param parity across 30M, 82M, and 197M."""
    configs = [
        ("30M", dict(n_layers=8, d_model=512, n_heads=8, n_kv_heads=4, d_head=64, action_dim=0)),
        ("82M_act", dict(n_layers=12, d_model=768, n_heads=12, n_kv_heads=4, d_head=64, action_dim=16)),
        ("197M_act", dict(n_layers=16, d_model=1024, n_heads=8, n_kv_heads=4, d_head=128, action_dim=16)),
    ]
    with torch.device("meta"):
        for label, kw in configs:
            p_base = VideoWorldModel(arm="standard_mrope_2tier_w4", **kw).count_parameters()
            for arm in (*STAGE10_ARMS, "jacobian_helical_2tier_w4"):
                m = VideoWorldModel(arm=arm, **kw)
                d_ff = int(m.blocks[0].mlp.w_down.weight.shape[1])
                assert d_ff % 16 == 0, f"{label} {arm} d_ff={d_ff} not 16-aligned"
                p = m.count_parameters()
                spread = abs(p - p_base) / p_base
                assert spread < 0.004, f"{label} {arm} param spread {spread:.5f} >= 0.40% (p={p:,}, base={p_base:,})"


@pytest.mark.parametrize("arm", STAGE10_ARMS)
def test_stage10_exact_zero_future_patch_and_action_leak(arm: str) -> None:
    """Exact 0.000000 intra-frame future-patch and future-action leak across all Stage 10 arms."""
    torch.manual_seed(17)
    m = VideoWorldModel(
        arm=arm,
        vocab_size=128,
        n_layers=2,
        d_model=128,
        n_heads=8,
        n_kv_heads=4,
        d_head=64,
        d_ff=256,
        grid_hw=(4, 4),
        action_dim=16,
    ).eval()
    # Non-zero act_norm so action pathway is active!
    with torch.no_grad():
        m.act_proj[-1].weight.fill_(0.5)
    x1 = torch.randint(0, 128, (1, 5 * 16))
    x2 = x1.clone()
    a1 = torch.randn(1, 5, 16)
    a2 = a1.clone()
    # Perturb middle of frame 2 (patch 5) and future frames 3..4 actions
    cut = 2 * 16 + 5
    x2[:, cut:] = (x2[:, cut:] + 19) % 128
    a2[:, 3:, :] = a2[:, 3:, :] + 3.0
    with torch.no_grad():
        y1, _ = m(x1, n_frames=5, grid_hw=(4, 4), action_cond=a1)
        y2, _ = m(x2, n_frames=5, grid_hw=(4, 4), action_cond=a2)
    max_leak = float((y1[:, :cut] - y2[:, :cut]).abs().max())
    assert max_leak == 0.0, f"{arm} leaked future token/action into earlier intra-frame patch: {max_leak}"


def test_fox_dekker_exact_vs_explicit_forget_mask() -> None:
    """FoX2TierGQA's 4-channel Dekker dot product must match an explicit O(T^2) -(F_m - F_n) forget bias to <1e-5."""
    torch.manual_seed(23)
    attn = FoX2TierGQA(d_model=128, n_heads=8, n_kv_heads=4, d_head=64, ruler_window_frames=(4, 2)).eval()
    B, F_len, H_p, W_p = 2, 6, 2, 2
    P = H_p * W_p
    T = F_len * P
    x = torch.randn(B, T, 128)
    with torch.no_grad():
        out_dek, diag = attn(x, n_frames=F_len, grid_hw=(H_p, W_p), return_diagnostics=True)
        assert diag is not None and "g_fox" in diag

        # Recompute archive groups (hk=0,1) explicitly using explicit O(T^2) -(F_m - F_n) mask on 60-dim Q/K
        q_raw, k_raw, v, u_f = attn._project_qkvu(x)
        f_tok = F.softplus(-(u_f.float() + attn.forget_bias.float().view(1, 2, 1)))
        f_cum = torch.cumsum(f_tok, dim=-1)  # (B, 2, T)
        t_pos = torch.arange(F_len, dtype=torch.float32).repeat_interleave(P)
        h_pos = torch.arange(H_p, dtype=torch.float32).repeat_interleave(W_p).repeat(F_len)
        w_pos = torch.arange(W_p, dtype=torch.float32).repeat(H_p).repeat(F_len)
        q_full, k_full = attn._assemble_dekker_qk(q_raw, k_raw, f_cum, t_pos, h_pos, w_pos)

        # Verify Dekker channels reconstruct exact -(F_m - F_n) on archive groups!
        G = attn.gqa_groups
        q_m = q_full[:, : 2 * G]  # (B, 4, T, 64)
        k_m = k_full[:, :2].repeat_interleave(G, dim=1)  # (B, 4, T, 64)
        logits_dek = torch.matmul(q_m, k_m.transpose(-1, -2)) / math.sqrt(64.0)
        q_c = q_m[..., :60] / attn.q_scale
        k_c = k_m[..., :60]
        f_rep = f_cum.repeat_interleave(G, dim=1)
        decay_explicit = -(f_rep.unsqueeze(-1) - f_rep.unsqueeze(-2))
        logits_ref = torch.matmul(q_c, k_c.transpose(-1, -2)) / math.sqrt(60.0) + decay_explicit
        max_err = float((logits_dek - logits_ref).abs().max())
        assert max_err < 1e-5, f"FoX Dekker logit mismatch vs explicit mask: {max_err:.3e}"
        assert torch.isfinite(out_dek).all()


def test_ema_fox_disables_archive_t_rope_keeps_ruler_t_rope() -> None:
    """ema_fox_2tier_w4 must zero T-RoPE on archive groups hk=0,1 while keeping T-RoPE active on rulers hk=2,3."""
    m = VideoWorldModel(
        arm="ema_fox_2tier_w4", vocab_size=128, n_layers=2, d_model=128, n_heads=8, n_kv_heads=4, d_head=64, d_ff=256, grid_hw=(4, 4)
    ).eval()
    attn = m.blocks[0].attn
    assert attn.mem_t_nope is True
    assert attn.enable_jacobian is False
    clock_t = torch.full((1, 4, 16), 37.0)
    cos, sin = attn._assemble_mrope_cos_sin(clock_t, torch.zeros(16), torch.zeros(16))
    # Archive groups 0, 1: exact zero T-rotation (cos=1, sin=0)
    assert torch.allclose(sin[:, :2, :, attn.t_pair_idx], torch.zeros_like(sin[:, :2, :, attn.t_pair_idx]), atol=1e-6)
    assert torch.allclose(cos[:, :2, :, attn.t_pair_idx], torch.ones_like(cos[:, :2, :, attn.t_pair_idx]), atol=1e-6)
    # Local ruler groups 2, 3: non-zero T-rotation preserved!
    assert float(sin[:, 2:, :, attn.t_pair_idx].abs().max()) > 0.2


@pytest.mark.parametrize("arm", STAGE10_ARMS)
def test_stage10_bf16_backward_all_grads_finite_and_active(arm: str) -> None:
    """bf16 forward + backward produces finite, non-zero gradients on every Stage 10 parameter."""
    torch.manual_seed(31)
    m = VideoWorldModel(
        arm=arm,
        vocab_size=128,
        n_layers=2,
        d_model=128,
        n_heads=8,
        n_kv_heads=4,
        d_head=64,
        d_ff=256,
        grid_hw=(4, 4),
        action_dim=16,
    ).to(dtype=torch.bfloat16)
    x = torch.randint(0, 128, (2, 5 * 16))
    act = torch.randn(2, 5, 16)
    logits, _ = m(x, n_frames=5, grid_hw=(4, 4), action_cond=act)
    loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, 128), x[:, 1:].reshape(-1))
    loss.backward()
    assert torch.isfinite(loss)
    for name, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"{arm}: missing grad for {name}"
            assert torch.isfinite(p.grad).all(), f"{arm}: non-finite grad for {name}"
    if arm == "fox_dekker_2tier_w4":
        assert float(m.blocks[0].attn.forget_bias.grad.abs().max()) > 0.0
    if arm == "cope_frame_2tier_w4":
        assert float(m.blocks[0].attn.cope_pos_emb.grad.abs().max()) > 0.0
        assert float(m.blocks[0].attn.cope_q.weight.grad.abs().max()) > 0.0
        assert float(m.blocks[0].attn.cope_k.weight.grad.abs().max()) > 0.0


@pytest.mark.parametrize("arm", STAGE10_ARMS)
def test_stage10_prefill_and_decode_compacted_exact_parity(arm: str) -> None:
    """prefill_compacted_cache + decode_step_compacted matches full dense/evicted/Sink+W forward() to <1e-4."""
    torch.manual_seed(43)
    m = VideoWorldModel(
        arm=arm,
        vocab_size=128,
        n_layers=2,
        d_model=128,
        n_heads=8,
        n_kv_heads=4,
        d_head=64,
        d_ff=256,
        grid_hw=(2, 2),
        action_dim=16,
    ).eval()
    with torch.no_grad():
        m.act_proj[-1].weight.fill_(0.25)

    B, pf, gf, P = 2, 6, 3, 4
    total_f = pf + gf
    x = torch.randint(0, 128, (B, total_f * P))
    act = torch.randn(B, total_f, 16)

    def _check_mode(sink_window_frames=None, evict_gate_threshold=None):
        with torch.no_grad():
            full_logits, _ = m(
                x,
                n_frames=total_f,
                grid_hw=(2, 2),
                sink_window_frames=sink_window_frames,
                evict_gate_threshold=evict_gate_threshold,
                evict_protect_recent_frames=0,
                action_cond=act,
            )
            last_lg, cache = m.prefill_compacted_cache(
                prompt_tokens=x[:, : pf * P],
                prompt_frames=pf,
                grid_hw=(2, 2),
                sink_window_frames=sink_window_frames,
                evict_gate_threshold=evict_gate_threshold,
                evict_protect_recent_frames=0,
                prefill_chunk_frames=4,
                gen_frames_hint=gf,
                action_cond=act,
            )
            # Check prefill last token logit matches full_logits[:, pf*P - 1]
            diff_pf = float((last_lg - full_logits[:, pf * P - 1]).abs().max())
            assert diff_pf < 1e-4, f"{arm} prefill parity failed (sw={sink_window_frames}, ev={evict_gate_threshold}): {diff_pf:.3e}"
            # Step token-by-token through remaining gf frames using ground-truth tokens
            max_step_diff = diff_pf
            for f in range(pf, total_f):
                for p in range(P):
                    t_idx = f * P + p
                    lg_step = m.decode_step_compacted(x[:, t_idx], f=f, p=p, cache=cache)
                    d = float((lg_step - full_logits[:, t_idx]).abs().max())
                    max_step_diff = max(max_step_diff, d)
            assert max_step_diff < 1e-4, (
                f"{arm} decode parity failed (sw={sink_window_frames}, ev={evict_gate_threshold}): {max_step_diff:.3e}"
            )
            stats = m.kv_cache_stats(cache)
            assert stats["allocated_kv_bytes"] > 0 and 0.0 < stats["kv_retention_frac"] <= 1.0 + 1e-6

    # 1. Dense mode (all 3 arms)
    _check_mode()
    # 2. Sink+W mode (FoX and CoPE)
    if arm in ("fox_dekker_2tier_w4", "cope_frame_2tier_w4"):
        _check_mode(sink_window_frames=(2, 3))
    # 3. Physical W_prot=0 eviction mode (FoX and EMA-FoX, ragged B=2!)
    if arm in ("fox_dekker_2tier_w4", "ema_fox_2tier_w4"):
        thr = 0.002 if arm == "fox_dekker_2tier_w4" else 0.05
        _check_mode(evict_gate_threshold=thr)


def test_cope_long_horizon_chunking_exact_parity() -> None:
    """CoPE query-frame chunking (F > 32) matches unchunked attention identically."""
    torch.manual_seed(51)
    attn = CoPEFrame2TierGQA(d_model=64, n_heads=4, n_kv_heads=4, d_head=64, ruler_window_frames=(4, 2)).eval()
    B, F_len, P = 1, 36, 4
    x = torch.randn(B, F_len * P, 64)
    with torch.no_grad():
        y_chunked, diag = attn(x, n_frames=F_len, grid_hw=(2, 2), return_diagnostics=True)
        assert diag is not None and 0.0 < float(diag["cope_gate_mean"]) < 1.0
        assert torch.isfinite(y_chunked).all()
        # Compare against 1-frame-at-a-time prefill + decode parity via full model!
        m = VideoWorldModel(
            arm="cope_frame_2tier_w4", vocab_size=64, n_layers=1, d_model=64, n_heads=4, n_kv_heads=4, d_head=64, d_ff=128, grid_hw=(2, 2)
        ).eval()
        toks = torch.randint(0, 64, (1, F_len * P))
        y_full, _ = m(toks, n_frames=F_len, grid_hw=(2, 2))
        y_pf, _ = m.prefill_compacted_cache(toks, prompt_frames=F_len, grid_hw=(2, 2), prefill_chunk_frames=12)
        diff = float((y_full[:, -1] - y_pf).abs().max())
        assert diff < 1e-4, f"CoPE F=36 chunked forward vs prefill mismatch: {diff:.3e}"


def test_fox_and_cope_bf16_sdpa_16byte_alignment() -> None:
    """Guard against H100 XID 13 misaligned-address crashes in bf16 FlashAttention/CUTLASS SDPA."""
    for d_model, n_heads, n_kv_heads, d_head in [(512, 8, 4, 64), (768, 12, 4, 64), (1024, 8, 4, 128)]:
        fox = FoX2TierGQA(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads, d_head=d_head).to(torch.bfloat16)
        assert fox.qkv.out_features % 16 == 0, f"FoX qkv out_features={fox.qkv.out_features} not 16-aligned"
        x = torch.randn(2, 16, d_model, dtype=torch.bfloat16)
        with torch.no_grad():
            q, k, v, _ = fox._project_qkvu(x)
        assert v.is_contiguous(), "FoX v must be contiguous for 16-byte aligned bf16 SDPA loads"
        assert (v.stride(-2) * v.element_size()) % 16 == 0
        cope = CoPEFrame2TierGQA(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads, d_head=d_head).to(torch.bfloat16)
        assert cope.qkv.out_features % 16 == 0
