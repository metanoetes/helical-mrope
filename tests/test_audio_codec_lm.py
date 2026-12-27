"""Adversarial unit tests for Phase 1 5-arm 124M Audio Codec LM (`audio_codec_lm.py`)."""

from __future__ import annotations

import pytest
import torch

from helical_mrope.audio_codec_lm import (
    AUDIO_CLOCK_PARAM_NAMES,
    AudioCodecLMConfig,
    AudioCodecTransformer,
    HelicalAudioGQA,
    VALID_AUDIO_ARMS,
    _audio_decoupled_qkvu_124_4_fwd_op,
    _pytorch_decoupled_qkvu_124_4_ref,
    freeze_audio_clock_parameters,
)


def _tiny_cfg() -> AudioCodecLMConfig:
    return AudioCodecLMConfig(
        vocab_size=128,
        d_model=256,
        n_heads=2,
        n_kv_heads=2,
        n_layers=3,
        base_d_ff=256,
        d_gate=16,
        rope_base=10_000.0,
        param_match=True,
    )


def test_exact_124m_parameter_parity_across_all_7_arms() -> None:
    """All 7 audio codec arms must sit within <0.05% parameter spread."""
    cfg = AudioCodecLMConfig()  # 12L, d=1024, Hq=8, Hkv=4, base_d_ff=2304, V=2064
    counts = {}
    for arm in VALID_AUDIO_ARMS:
        m = AudioCodecTransformer(cfg, arm=arm)
        counts[arm] = m.count_parameters()
        assert all(d % 16 == 0 for d in m.layer_dffs), f"Non-16-aligned d_ff in {arm}: {m.layer_dffs}"
    lo, hi = min(counts.values()), max(counts.values())
    rel_spread = (hi - lo) / lo
    assert 120_000_000 < lo <= hi < 130_000_000, f"Unexpected 124M scale: {counts}"
    assert rel_spread < 5e-4, f"Relative param spread {rel_spread:.6f} >= 0.05%: {counts}"


@pytest.mark.parametrize("arm", VALID_AUDIO_ARMS)
def test_strict_causality_and_zero_dead_weights(arm: str) -> None:
    """Perturbing tokens >= 17 must cause 0.0 change on positions 0..16, and backward must touch every param."""
    torch.manual_seed(10)
    m = AudioCodecTransformer(_tiny_cfg(), arm=arm)
    m.eval()
    x1 = torch.randint(0, 128, (2, 32))
    x2 = x1.clone()
    x2[:, 17:] = (x2[:, 17:] + 13) % 128

    with torch.no_grad():
        y1, _, _ = m(x1, targets=x1)
        y2, _, _ = m(x2, targets=x2)
    max_diff = float((y1[:, :17, :] - y2[:, :17, :]).abs().max())
    assert max_diff < 1e-5, f"Causality leak in {arm}: max_diff={max_diff}"

    # Zero dead weights (every trainable param must receive non-zero gradient)
    m.train()
    _, loss, _ = m(x1[:, :-1], targets=x1[:, 1:])
    assert loss is not None
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, f"Missing grad for {arm}.{name}"
        if "dw_conv" in name or "shift_scale_raw" in name:
            # At step 0, shift_proj.weight is exact 0 so dw_conv/shift_scale_raw get grad on step 2 after shift_proj moves;
            # verify shift_proj itself gets nonzero grad at step 0!
            continue
        assert float(p.grad.abs().max()) > 0.0, f"Zero grad for {arm}.{name}"

    if arm == "cd_rope_causal":
        # Verify one optimizer step activates dw_conv & shift_scale_raw gradients on step 2
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        opt.step()
        opt.zero_grad()
        _, loss2, _ = m(x1[:, :-1], targets=x1[:, 1:])
        assert loss2 is not None
        loss2.backward()
        for name, p in m.named_parameters():
            assert p.grad is not None and float(p.grad.abs().max()) > 0.0, f"Dead CD-RoPE param {name} on step 2"


def test_deadzone_arm_silences_repeated_tokens_and_fires_on_novelty() -> None:
    torch.manual_seed(11)
    attn = HelicalAudioGQA(
        d_model=256, n_heads=2, n_kv_heads=2, d_gate=16, clock_mode="ema", use_deadzone=True, init_deadzone=0.12
    )
    # 16 tokens: 0..7 static repeated acoustic state + small jitter, 8..15 novel acoustic state + jitter
    a = torch.randn(1, 1, 256)
    b = torch.randn(1, 1, 256)
    x = torch.cat([a.repeat(1, 8, 1) + 0.03 * torch.randn(1, 8, 256), b.repeat(1, 8, 1) + 0.03 * torch.randn(1, 8, 256)], dim=1)
    with torch.no_grad():
        _, diag = attn(x, return_diagnostics=True)
    assert diag is not None
    g_vault = diag["g"][0, 0]  # hk=0 has eps_0 == 0
    assert float(g_vault[3:8].max()) == 0.0, f"Vault leaked ticks on static hold: {g_vault[3:8]}"
    assert float(g_vault[8]) > 0.40, f"Vault missed novel shift: {g_vault[8]}"
    assert float(g_vault[12:16].max()) == 0.0


@pytest.mark.parametrize("arm", VALID_AUDIO_ARMS)
def test_freeze_audio_clock_parameters_bitwise_zero_drift_under_adamw(arm: str) -> None:
    torch.manual_seed(12)
    m = AudioCodecTransformer(_tiny_cfg(), arm=arm)
    info = freeze_audio_clock_parameters(m)
    try:
        snaps = {
            n: p.detach().clone()
            for n, p in m.named_parameters()
            if any(k in n for k in AUDIO_CLOCK_PARAM_NAMES)
        }
        u_snaps = [
            blk.attn.qkvu.weight.detach()[blk.attn.qkv_dim :, :].clone()
            for blk in m.blocks
            if isinstance(blk.attn, HelicalAudioGQA)
        ]
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.1)
        for _ in range(5):
            x = torch.randint(0, 128, (2, 24))
            opt.zero_grad()
            _, loss, _ = m(x[:, :-1], targets=x[:, 1:])
            assert loss is not None
            loss.backward()
            opt.step()

        for n, snap in snaps.items():
            cur = dict(m.named_parameters())[n].detach()
            assert torch.equal(cur, snap), f"Frozen clock param {arm}.{n} drifted!"
        u_idx = 0
        for blk in m.blocks:
            if isinstance(blk.attn, HelicalAudioGQA):
                cur_u = blk.attn.qkvu.weight.detach()[blk.attn.qkv_dim :, :]
                assert torch.equal(cur_u, u_snaps[u_idx]), f"Frozen U-rows in {arm} drifted!"
                u_idx += 1
    finally:
        for h in info["hook_handles"]:
            h.remove()
        if info["opt_handle"] is not None:
            info["opt_handle"].remove()


@pytest.mark.parametrize("arm", VALID_AUDIO_ARMS)
def test_bf16_apply_preserves_fp32_inv_freq(arm: str) -> None:
    m = AudioCodecTransformer(_tiny_cfg(), arm=arm).to(dtype=torch.bfloat16)
    assert m.tok_emb.weight.dtype == torch.bfloat16
    for blk in m.blocks:
        assert blk.attn.inv_freq.dtype == torch.float32


def test_decoupled_custom_op_matches_pytorch_autograd_fwd_and_bwd() -> None:
    """Exact forward & backward gradient parity for `_audio_decoupled_qkvu_124_4_fwd_op`."""
    torch.manual_seed(99)
    B, T, h_q, h_kv = 2, 19, 4, 2
    qkv_dim = 124 * h_q + 124 * h_kv + 128 * h_kv
    qkv1 = torch.randn(B, T, qkv_dim, requires_grad=True)
    c1 = torch.rand(B, h_kv, T).cumsum(dim=-1).detach().requires_grad_(True)
    d1 = (0.3 * torch.rand(B, h_kv, T)).cumsum(dim=-1).detach().requires_grad_(True)
    inv_f = 1.0 / (10_000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))

    qkv2 = qkv1.detach().clone().requires_grad_(True)
    c2 = c1.detach().clone().requires_grad_(True)
    d2 = d1.detach().clone().requires_grad_(True)

    q_op, k_op, v_op = _audio_decoupled_qkvu_124_4_fwd_op(qkv1, c1, d1, inv_f, h_q, h_kv, False)
    q_ref, k_ref, v_ref = _pytorch_decoupled_qkvu_124_4_ref(qkv2, c2, d2, inv_f, h_q, h_kv, False)

    assert torch.allclose(q_op, q_ref, atol=1e-5)
    assert torch.allclose(k_op, k_ref, atol=1e-5)
    assert torch.allclose(v_op, v_ref, atol=1e-5)

    w_q = torch.randn_like(q_op)
    w_k = torch.randn_like(k_op)
    w_v = torch.randn_like(v_op)
    ((q_op * w_q).sum() + (k_op * w_k).sum() + (v_op * w_v).sum()).backward()
    ((q_ref * w_q).sum() + (k_ref * w_k).sum() + (v_ref * w_v).sum()).backward()

    assert torch.allclose(qkv1.grad, qkv2.grad, atol=1e-4)
    assert torch.allclose(c1.grad, c2.grad, atol=1e-4)
    assert torch.allclose(d1.grad, d2.grad, atol=1e-4)


def test_decoupled_arm_vault_protected_while_nonvault_spikes_freely() -> None:
    torch.manual_seed(101)
    attn = HelicalAudioGQA(
        d_model=512,
        n_heads=4,
        n_kv_heads=4,
        d_gate=16,
        clock_mode="decoupled",
        n_zero_floor_groups=1,
        eps_init_override=(0.02, 0.05, 0.10),
        lambda_init_override=(0.0005, 0.015, 0.10, 0.60),
    )
    a = torch.randn(1, 1, 512)
    x = a.repeat(1, 12, 1)
    with torch.no_grad():
        _, diag = attn(x, return_diagnostics=True)
    assert diag is not None and "g_forget" in diag
    # Vault group hk=0 must freeze near 0 on repeated static tokens (both EMA clock and forget barrier!)
    assert float(diag["g"][0, 0, 5:].max()) < 0.02
    assert float(diag["g_forget"][0, 0, 5:].max()) < 1e-4
    # Meanwhile non-vault forget groups hk=1..3 stay active at their sub-second linear barrier rates
    assert float(diag["g_forget"][0, 3, 5:].mean()) > 0.25
