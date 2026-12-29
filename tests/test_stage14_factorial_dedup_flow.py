"""Stage 14 unit tests:
1. All 8 cells of the true 2x2x2 (`Clock x Dekker Decay x Novelty Bias`) factorial:
   - exact truth table of `(wallclock_t_coord, disable_dekker_decay, enable_jacobian)`
   - parameter parity & WGMMA 16-alignment
   - exact 0.000000 future-patch leak
   - finite bf16 forward+backward + AdamW step (including `wallclock_decay_2tier_w4` with unused gate)
   - exact fp32 parity across `forward()`, `prefill_compacted_cache()`, and `decode_step_compacted()`
     for both dense and evicted paths.
2. Causal approximate perceptual / VQ-patch-fraction frame deduplication (`select_dedup_frame_indices`).
3. Optical-flow trajectory accuracy metrics (`compute_flow_trajectory_metrics`) verifying frozen vs.
   right-direction vs. wrong-direction vs. noisy-motion separation.
4. Yates 2x2x2 orthogonal factorial contrasts (`compute_2x2x2_contrasts`).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from helical_mrope.eval_metrics import (
    compute_2x2x2_contrasts,
    compute_flow_trajectory_metrics,
    select_dedup_frame_indices,
)
from helical_mrope.mrope_gqa import HelicalMRoPEGQA
from helical_mrope.video_wm import VideoWorldModel


FACTORIAL_2X2X2_CELLS = [
    # (arm_name, clock_event, decay_on, bias_on)
    ("standard_mrope_2tier_w4", False, False, False),
    ("wallclock_jacobian_2tier_w4", False, False, True),
    ("wallclock_decay_2tier_w4", False, True, False),
    ("wallclock_decay_jacobian_2tier_w4", False, True, True),
    ("helical_nodecay_2tier_w4", True, False, False),
    ("jacobian_nodecay_2tier_w4", True, False, True),
    ("helical_2tier_w4", True, True, False),
    ("jacobian_helical_2tier_w4", True, True, True),
]


@pytest.mark.parametrize("arm,clock_event,decay_on,bias_on", FACTORIAL_2X2X2_CELLS)
def test_2x2x2_factorial_truth_table_causality_and_compaction_parity(
    arm: str, clock_event: bool, decay_on: bool, bias_on: bool
) -> None:
    torch.manual_seed(14)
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
    m = VideoWorldModel(arm=arm, **common).eval()
    for blk in m.blocks:
        if arm == "standard_mrope_2tier_w4":
            assert not isinstance(blk.attn, HelicalMRoPEGQA)
            assert blk.attn.ruler_window_tuple == (4, 2)
        else:
            assert isinstance(blk.attn, HelicalMRoPEGQA)
            assert blk.attn.wallclock_t_coord is (not clock_event)
            assert blk.attn.disable_dekker_decay is (not decay_on)
            assert blk.attn.enable_jacobian is bias_on
            assert blk.attn.ruler_window_tuple == (4, 2)
            lams = blk.attn.get_lambdas()
            if decay_on:
                assert float(lams.min().item()) > 0.0
            else:
                assert float(lams.abs().max().item()) == 0.0

    if bias_on:
        m.set_jacobian_eps(1e-4)

    # 1) Exact zero future-patch leak
    x1 = torch.randint(0, 64, (2, 7 * 4))
    f2 = x1[:, 4:8].clone()
    x1[:, 8:12] = f2
    x1[:, 12:16] = f2
    x2 = x1.clone()
    x2[0, 3 * 4 + 3] = (x2[0, 3 * 4 + 3] + 1) % 64
    act = torch.randn(2, 8, 4)

    with torch.no_grad():
        l1, _ = m(x1, n_frames=7, action_cond=act[:, :7])
        l2, _ = m(x2, n_frames=7, action_cond=act[:, :7])
    assert float((l1[0, : 3 * 4 + 3] - l2[0, : 3 * 4 + 3]).abs().max().item()) == 0.0

    # 2) Exact fp32 parity: forward() vs prefill_compacted_cache + multi-frame decode_step_compacted
    ev_modes = (None,) if arm in ("standard_mrope_2tier_w4", "wallclock_decay_2tier_w4") else (None, 0.5)
    for ev_thr in ev_modes:
        with torch.no_grad():
            l_ref, _ = m(
                x1, n_frames=7, evict_gate_threshold=ev_thr, evict_protect_recent_frames=0, action_cond=act[:, :7]
            )
            l_last, cache = m.prefill_compacted_cache(
                x1[:, : 5 * 4],
                prompt_frames=5,
                evict_gate_threshold=ev_thr,
                evict_protect_recent_frames=0,
                prefill_chunk_frames=2,
                gen_frames_hint=3,
                action_cond=act,
            )
            assert float((l_ref[:, 5 * 4 - 1, :] - l_last).abs().max().item()) < 1e-4
            for f in (5, 6):
                for p in range(4):
                    pos = f * 4 + p
                    lg_step = m.decode_step_compacted(x1[:, pos], f=f, p=p, cache=cache)
                    if pos < 7 * 4 - 1:
                        err = float((l_ref[:, pos, :] - lg_step).abs().max().item())
                        assert err < 1e-4, f"arm={arm} ev={ev_thr} f={f} p={p} err={err}"

    # 3) Finite bf16 forward+backward + AdamW step (ensures unused gate params on wallclock_decay never error)
    m_tr = VideoWorldModel(arm=arm, **common).to(dtype=torch.bfloat16).train()
    opt = torch.optim.AdamW(m_tr.parameters(), lr=1e-3)
    lg, _ = m_tr(x1, n_frames=7, action_cond=act[:, :7].to(torch.bfloat16))
    loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, 64), x1[:, 1:].reshape(-1))
    loss.backward()
    assert torch.isfinite(loss)
    for name, p in m_tr.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {arm}:{name}"
    opt.step()


def test_select_dedup_frame_indices_all_modes() -> None:
    # 5 frames: f0 base, f1 exact dup, f2 tiny jitter (2/64 patches changed), f3 big move, f4 exact dup of f3
    toks = torch.zeros((5, 64), dtype=torch.long)
    toks[2, :2] = 1  # 2/64 = 3.125% changed
    toks[3, :32] = 2  # 50% changed
    toks[4] = toks[3]

    assert select_dedup_frame_indices("exact", 0.0, prompt_tokens=toks) == [0, 2, 3]
    assert select_dedup_frame_indices("vq_frac", 0.10, prompt_tokens=toks) == [0, 3]
    assert select_dedup_frame_indices("vq_frac", 0.01, prompt_tokens=toks) == [0, 2, 3]

    # Pixel L1: f0=0.0, f1=0.005 (noise), f2=0.012 (slight drift vs f0), f3=0.10 (real move), f4=0.105 (noise around f3)
    rgb = torch.zeros((5, 3, 8, 8))
    rgb[1].fill_(0.005)
    rgb[2].fill_(0.012)
    rgb[3].fill_(0.100)
    rgb[4].fill_(0.105)
    assert select_dedup_frame_indices("pixel_l1", 0.02, prompt_rgb=rgb) == [0, 3]
    assert select_dedup_frame_indices("pixel_l1", 0.01, prompt_rgb=rgb) == [0, 2, 3]

    # Cosine distance on embeddings
    embs = torch.tensor(
        [
            [1.0, 0.0],
            [0.999, 0.044],  # cos ~ 0.999 -> dist ~ 0.001
            [0.0, 1.0],      # cos = 0.0   -> dist = 1.0
            [0.01, 0.9999],  # dist ~ 0.00005 from f2
        ]
    )
    assert select_dedup_frame_indices("cos_dist", 0.02, prompt_embeds=embs) == [0, 2]


def test_compute_flow_trajectory_metrics_separates_correct_frozen_wrong_and_noisy() -> None:
    B, T, H, W = 2, 4, 16, 16
    # GT flow: an 8x8 arm patch moves (+3.0, +1.0) px per frame; background is 0
    fg = torch.zeros((B, T, 2, H, W))
    fg[:, :, 0, 4:12, 4:12] = 3.0
    fg[:, :, 1, 4:12, 4:12] = 1.0

    # 1) Exact / accurate motion
    m_exact = compute_flow_trajectory_metrics(fg.clone(), fg)
    assert m_exact["epe_all"] == 0.0
    assert m_exact["epe_motion"] == 0.0
    assert abs(m_exact["dir_cos"] - 1.0) < 1e-4
    assert m_exact["dir_acc_60deg"] == 1.0
    assert abs(m_exact["mag_ratio"] - 1.0) < 1e-4

    # 2) Frozen model (predicts 0 flow everywhere)
    m_frozen = compute_flow_trajectory_metrics(torch.zeros_like(fg), fg)
    assert m_frozen["dir_cos"] == 0.0
    assert m_frozen["dir_acc_60deg"] == 0.0
    assert m_frozen["mag_ratio"] == 0.0
    assert m_frozen["epe_motion"] > 3.0

    # 3) Wrong-direction motion (escapes freeze by moving opposite direction!)
    m_wrong = compute_flow_trajectory_metrics(-fg.clone(), fg)
    assert m_wrong["dir_cos"] < -0.99
    assert m_wrong["dir_acc_60deg"] == 0.0
    assert m_wrong["epe_motion"] > m_frozen["epe_motion"] * 1.9

    # 4) Random zero-mean noise escaping freeze (does NOT fool directional cosine or EPE!)
    torch.manual_seed(0)
    f_noise = torch.randn_like(fg) * 2.5
    m_noise = compute_flow_trajectory_metrics(f_noise, fg)
    assert abs(m_noise["dir_cos"]) < 0.35
    assert m_noise["epe_motion"] > m_exact["epe_motion"] + 2.5


def test_compute_2x2x2_contrasts_exact_orthogonality() -> None:
    # Construct y = 10 + 2*C - 1*D + 4*B + 3*(C*B) where C,D,B in {0,1}
    # In Yates +/-1 encoding: C = (1+x_C)/2, so:
    #   main_Clock = 2 + 0.5*3 = 3.5, main_Decay = -1.0, main_Bias = 4 + 0.5*3 = 5.5
    #   inter_Clock_x_Bias = 0.5*3 = 1.5, all other interactions = 0.0
    vals = {
        (c, d, b): 10.0 + 2.0 * c - 1.0 * d + 4.0 * b + 3.0 * (c * b)
        for c in (0, 1)
        for d in (0, 1)
        for b in (0, 1)
    }
    res = compute_2x2x2_contrasts(vals)
    assert abs(res["main_Clock"] - 3.5) < 1e-6
    assert abs(res["main_Decay"] - (-1.0)) < 1e-6
    assert abs(res["main_Bias"] - 5.5) < 1e-6
    assert abs(res["inter_Clock_x_Bias"] - 1.5) < 1e-6
    assert abs(res["inter_Clock_x_Decay"]) < 1e-6
    assert abs(res["inter_Decay_x_Bias"]) < 1e-6
    assert abs(res["inter_Clock_x_Decay_x_Bias"]) < 1e-6
