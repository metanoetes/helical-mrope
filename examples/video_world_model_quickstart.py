#!/usr/bin/env python3
"""Minimal runnable quickstart for Event-Clock & Jacobian 2-Tier Helical M-RoPE.

Demonstrates:
1. Instantiating `VideoWorldModel(arm="jacobian_helical_2tier_w4")` with causal action conditioning.
2. Verifying exact 0.000000 intra-frame future-patch causality.
3. Verifying exact zero-mask in-place physical KV compaction parity vs. masked eviction.
"""
from __future__ import annotations

import torch

from helical_mrope import VideoWorldModel


def main() -> None:
    torch.manual_seed(0)
    grid_hw = (4, 4)  # 16 patches/frame for fast CPU execution (paper uses 8x8 and 16x16)
    p_per_frame = grid_hw[0] * grid_hw[1]
    n_frames = 6

    model = VideoWorldModel(
        arm="jacobian_helical_2tier_w4",
        vocab_size=256,
        n_layers=2,
        d_model=256,
        n_heads=4,
        n_kv_heads=4,
        d_head=64,
        d_ff=768,
        grid_hw=grid_hw,
        action_dim=16,
    ).eval()
    model.set_jacobian_eps(1e-4)

    # Create a 6-frame clip with a 3-frame static pause (frames 1, 2, 3 identical to frame 0)
    f0 = torch.randint(0, 256, (1, p_per_frame))
    f4 = torch.randint(0, 256, (1, p_per_frame))
    f5 = torch.randint(0, 256, (1, p_per_frame))
    tokens = torch.cat([f0, f0, f0, f0, f4, f5], dim=1)
    actions = torch.randn(1, n_frames, 16) * 0.1

    with torch.no_grad():
        logits_a, _ = model(tokens, n_frames=n_frames, action_cond=actions)

        # 1. Zero future-patch leak check: perturb the last patch of frame 0 and confirm patch 0 is identical
        tokens_pert = tokens.clone()
        tokens_pert[:, p_per_frame - 1] = (tokens_pert[:, p_per_frame - 1] + 1) % 256
        logits_b, _ = model(tokens_pert, n_frames=n_frames, action_cond=actions)
        future_leak = float((logits_a[:, 0] - logits_b[:, 0]).abs().max())

        # 2. Masked vs. zero-mask in-place physical KV compaction parity
        logits_masked, _ = model(
            tokens,
            n_frames=n_frames,
            evict_gate_threshold=0.05,
            evict_protect_recent_frames=0,
            action_cond=actions,
        )
        gen_toks, gen_logits, stats = model.generate_frames_compacted(
            prompt_tokens=tokens[:, : (n_frames - 1) * p_per_frame],
            prompt_frames=n_frames - 1,
            gen_frames=1,
            evict_gate_threshold=0.05,
            evict_protect_recent_frames=0,
            return_logits=True,
            return_stats=True,
            temperature=0.0,
            action_cond=actions,
        )
        # First token of generated frame (f=5, p=0) compares directly against teacher-forced masked eviction
        parity_diff = float((logits_masked[:, (n_frames - 1) * p_per_frame - 1] - gen_logits[:, 0]).abs().max())

    print(f"[video_world_model_quickstart] arm=jacobian_helical_2tier_w4, params={model.count_parameters():,}")
    print(f"  forward logits shape         : {tuple(logits_a.shape)}")
    print(f"  intra-frame future-patch leak: {future_leak:.6f} (must be 0.000000)")
    print(f"  masked vs physical KV diff   : {parity_diff:.2e} (< 1e-4 exact parity)")
    print(f"  physical KV retention frac   : {stats['kv_retention_frac']*100:.1f}% (generated {gen_toks.shape[1]} tokens)")
    assert future_leak == 0.0, f"Unexpected future-patch leak: {future_leak}"
    assert parity_diff < 1e-4, f"Physical KV parity mismatch: {parity_diff}"


if __name__ == "__main__":
    main()
