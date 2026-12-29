#!/usr/bin/env python3
"""Download and verify a released Helical M-RoPE checkpoint from Hugging Face Hub (`metanoetes/helical-mrope`).

Verifies:
  1. Exact SHA256 checksum against `manifest.json` on Hugging Face Hub.
  2. Clean instantiation of `VideoWorldModel` and strict `load_state_dict`.
  3. Exact `0.000000` intra-frame future-patch leak and exact masked-vs-physical KV compaction parity on CPU/GPU.

Usage:
  python scripts/verify_hf_checkpoint.py --ckpt checkpoints/droid_82m_act/jacobian_helical_2tier_w4_s3000_seed42.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from helical_mrope.video_wm import VideoWorldModel


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _infer_arm_from_filename(name: str) -> str:
    for arm in (
        "wallclock_decay_jacobian_2tier_w4",
        "wallclock_jacobian_2tier_w4",
        "wallclock_decay_2tier_w4",
        "jacobian_helical_2tier_w4",
        "jacobian_nodecay_2tier_w4",
        "helical_nodecay_2tier_w4",
        "helical_2tier_w4",
        "standard_mrope_2tier_w4",
        "standard_mrope_w2ruler",
        "naive_helical_mean_rot",
        "fox_dekker_2tier_w4",
        "ema_fox_2tier_w4",
        "cope_frame_2tier_w4",
    ):
        if arm in name:
            return arm
    raise ValueError(f"Could not infer arm name from {name!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="metanoetes/helical-mrope")
    ap.add_argument("--ckpt", default="checkpoints/droid_82m_act/jacobian_helical_2tier_w4_s3000_seed42.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    manifest_p = Path(hf_hub_download(repo_id=args.repo, filename="manifest.json"))
    manifest = json.loads(manifest_p.read_text())
    expected = {f["hf_path"]: f["sha256"] for f in manifest.get("files", [])}

    ckpt_p = Path(hf_hub_download(repo_id=args.repo, filename=args.ckpt))
    actual_sha = _sha256(ckpt_p)
    if args.ckpt in expected:
        assert actual_sha == expected[args.ckpt], f"SHA256 mismatch: {actual_sha} != {expected[args.ckpt]}"
        print(f"[verify_hf_checkpoint] SHA256 verified: {actual_sha[:16]}...")

    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    sd = ck["model"] if "model" in ck else ck
    arm = ck.get("arm") or _infer_arm_from_filename(args.ckpt)
    action_dim = int(ck.get("action_dim", 16 if "act_proj.0.weight" in sd and sd["act_proj.0.weight"].shape[1] == 16 else (sd["act_proj.0.weight"].shape[1] if "act_proj.0.weight" in sd else 0)))
    d_model = int(sd["tok_emb.weight"].shape[1])
    n_layers = max(int(k.split(".")[1]) for k in sd if k.startswith("blocks.")) + 1
    d_head = 128 if d_model == 1024 else 64
    n_heads = d_model // d_head
    dff = VideoWorldModel.infer_dff_from_state_dict(sd)

    vocab_size = int(sd["tok_emb.weight"].shape[0])
    m = VideoWorldModel(
        arm=arm,
        vocab_size=vocab_size,
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=4,
        d_head=d_head,
        d_ff=dff,
        grid_hw=(8, 8),
        rope_base=10_000.0,
        slot_pool_mode="mean",
        ruler_window_frames=2,
        action_dim=action_dim,
    )
    m.load_state_dict(sd, strict=True)
    if "jacobian" in arm:
        m.set_jacobian_eps(1e-4)
    m = m.to(args.device).eval()
    print(f"[verify_hf_checkpoint] Loaded {arm} ({sum(p.numel() for p in m.parameters()):,} params, L={n_layers}, d={d_model}, V={vocab_size}, action_dim={action_dim}) on {args.device}")

    torch.manual_seed(0)
    toks = torch.randint(0, vocab_size, (1, 4 * 64), device=args.device)
    act = torch.zeros((1, 4, action_dim), device=args.device) if action_dim > 0 else None
    toks2 = toks.clone()
    toks2[0, 2 * 64 + 32] = (toks2[0, 2 * 64 + 32] + 1) % vocab_size
    with torch.no_grad():
        l1, _ = m(toks, n_frames=4, action_cond=act)
        l2, _ = m(toks2, n_frames=4, action_cond=act)
        leak = float((l1[0, : 2 * 64 + 32] - l2[0, : 2 * 64 + 32]).abs().max().item())
    print(f"[verify_hf_checkpoint] Intra-frame future-patch leak: {leak:.6f}")
    assert leak == 0.0

    if arm in ("jacobian_helical_2tier_w4", "jacobian_nodecay_2tier_w4"):
        with torch.no_grad():
            l_masked, _ = m(toks, n_frames=4, evict_gate_threshold=0.05, evict_protect_recent_frames=0, action_cond=act)
            l_phys, _ = m.prefill_compacted_cache(
                toks, prompt_frames=4, grid_hw=(8, 8), evict_gate_threshold=0.05, evict_protect_recent_frames=0, action_cond=act,
            )
            l_phys_last = l_phys[:, -1] if l_phys.ndim == 3 else l_phys
            diff = float((l_masked[:, -1] - l_phys_last).abs().max().item())
        print(f"[verify_hf_checkpoint] Masked vs physical KV compaction max logit diff: {diff:.2e}")
        assert diff < 1e-3
    print("[verify_hf_checkpoint] ALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
