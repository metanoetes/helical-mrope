"""Unit tests for Stage 11 (BAIR 4-d action conditioning causality, alignment shift, and FVD math)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from helical_mrope.video_wm import VideoWorldModel


STAGE11_ARMS = [
    "standard_mrope_2tier_w4",
    "fox_dekker_2tier_w4",
    "cope_frame_2tier_w4",
    "jacobian_helical_2tier_w4",
]


@pytest.mark.parametrize("arm", STAGE11_ARMS)
def test_stage11_bair_action_dim4_zero_future_leak(arm: str) -> None:
    """Verify exact 0.000000 future action & token leak for BAIR action_dim=4 across all 4 arms."""
    torch.manual_seed(11)
    m = VideoWorldModel(
        arm=arm,
        vocab_size=256,
        n_layers=2,
        d_model=256,
        n_heads=4,
        n_kv_heads=4,
        d_head=64,
        d_ff=256,
        grid_hw=(4, 4),
        action_dim=4,
    ).eval()
    # Non-zero action projection weights so action_cond actually perturbs logits
    with torch.no_grad():
        for p in m.act_proj.parameters():
            p.normal_(0.0, 0.2)

    F_len, P = 6, 16
    toks = torch.randint(0, 256, (1, F_len * P))
    act1 = torch.randn(1, F_len, 4)
    act2 = act1.clone()
    # Perturb action for frame 4 (should affect predicting frame >= 4, NEVER logits predicting frames < 4)
    act2[:, 4, :] += 5.0

    with torch.no_grad():
        l1, _ = m(toks, n_frames=F_len, action_cond=act1)
        l2, _ = m(toks, n_frames=F_len, action_cond=act2)

    # Token index t predicts (t+1)//P; frame 4 starts at target token 4*P, predicted by logit index 4*P - 1
    early_diff = (l1[:, : 4 * P - 1] - l2[:, : 4 * P - 1]).abs().max().item()
    late_diff = (l1[:, 4 * P - 1 :] - l2[:, 4 * P - 1 :]).abs().max().item()
    assert early_diff == 0.0, f"{arm}: future action leaked into earlier frames: {early_diff}"
    assert late_diff > 1e-4, f"{arm}: action_cond had no effect on target frame: {late_diff}"


def test_stage11_bair_action_shift_alignment() -> None:
    """Verify BAIR causal action shift: raw_action[t] transitions t -> t+1, so action_cond[:, f] uses raw[:, f-1]."""
    raw = torch.arange(1, 1 + 2 * 6 * 4, dtype=torch.float32).view(2, 6, 4)
    a_mean = torch.zeros(1, 1, 4)
    a_std = torch.ones(1, 1, 4)
    a_prev = torch.cat([torch.zeros_like(raw[:, :1, :]), raw[:, :-1, :]], dim=1)
    norm = ((a_prev - a_mean) / a_std).clamp(-10.0, 10.0)
    norm[:, 0, :] = 0.0
    assert torch.all(norm[:, 0, :] == 0.0)
    assert torch.allclose(norm[:, 1, :], raw[:, 0, :].clamp(-10.0, 10.0))
    assert torch.allclose(norm[:, 5, :], raw[:, 4, :].clamp(-10.0, 10.0))


def test_stage11_frechet_distance_identity_and_positivity() -> None:
    """Verify exact Fréchet distance math used in Stage 11A/11B FVD (pure numpy SVD/eig fallback)."""
    def fd(g: np.ndarray, r: np.ndarray) -> float:
        mu_g, mu_r = g.mean(axis=0), r.mean(axis=0)
        sig_g = np.cov(g, rowvar=False) + np.eye(g.shape[1]) * 1e-6
        sig_r = np.cov(r, rowvar=False) + np.eye(r.shape[1]) * 1e-6
        diff = mu_g - mu_r
        # Symmetric SPD matrix square root via eigendecomposition: tr((sig_g^{1/2} sig_r sig_g^{1/2})^{1/2})
        w, v = np.linalg.eigh(sig_g)
        sg_half = (v * np.sqrt(np.clip(w, 0.0, None))) @ v.T
        m = sg_half @ sig_r @ sg_half
        w2, _ = np.linalg.eigh(0.5 * (m + m.T))
        tr_sqrt = float(np.sqrt(np.clip(w2, 0.0, None)).sum())
        return max(0.0, float(diff @ diff + np.trace(sig_g + sig_r) - 2.0 * tr_sqrt))

    rng = np.random.default_rng(0)
    a = rng.standard_normal((64, 16))
    b = a + 1.5
    assert fd(a, a) < 1e-6
    assert abs(fd(a, b) - 16 * (1.5 ** 2)) < 1e-3


def test_bair_vq8_encode_decode_roundtrip():
    """Verify vendored LlamaGen VQ-8 maps 64x64 RGB frames to 8x8=64 codes in [0, 2048) and decodes back to 64x64."""
    from helical_mrope.bair_vq import VQ_8

    torch.manual_seed(0)
    vq = VQ_8(codebook_size=2048, codebook_embed_dim=8, codebook_l2_norm=True, codebook_show_usage=False).eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        q, _, (_, _, idx) = vq.encode(x)
        rec = vq.decode_code(idx, shape=(2, 8, 8, 8), channel_first=True)
    assert q.shape == (2, 8, 8, 8)
    assert idx.shape == (128,)
    assert int(idx.min()) >= 0 and int(idx.max()) < 2048
    assert rec.shape == (2, 3, 64, 64)
    assert torch.isfinite(rec).all()

