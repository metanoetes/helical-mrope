"""Stage 11C (Tier 2b, CPU-only ~$0.02): Export trained `81.9M` DROID (3 seeds × 4 arms),
`197M` DROID (4 arms), and `81.9M` BAIR (4 arms) checkpoints directly from the Modal volume
to Hugging Face Hub (`metanoetes/helical-mrope`) with SHA256 manifest and model card.

Reads local `~/.cache/huggingface/token` (never logged or saved to repo) and uploads directly
from Modal over datacenter bandwidth so third parties can reproduce inference without re-training.

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run modal_stage11c_export_hf.py
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

APP_NAME = "helical-mrope-stage11c-export-hf"
VOL_NAME = "constellation-hf-cache"
HF_REPO_ID = "metanoetes/helical-mrope"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

export_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "huggingface_hub>=0.28.0",
    "torch==2.5.1",
    "numpy>=1.26.0,<2.0",
)

# Exact list of (volume_rel_path, hf_path_in_repo, description)
EXPORT_MANIFEST: List[Tuple[str, str, str]] = [
    # 81.9M Action-Conditioned DROID (3 seeds × 4 core matched arms)
    ("droid_wm_82m_act_v2/jacobian_helical_2tier_w4_82m_act_s3000_seed42.pt", "checkpoints/droid_82m_act/jacobian_helical_2tier_w4_s3000_seed42.pt", "81.6M Jacobian (2-tier) DROID act-cond seed 42"),
    ("droid_wm_82m_act_v2/jacobian_helical_2tier_w4_82m_act_s3000_seed101.pt", "checkpoints/droid_82m_act/jacobian_helical_2tier_w4_s3000_seed101.pt", "81.6M Jacobian (2-tier) DROID act-cond seed 101"),
    ("droid_wm_82m_act_v2/jacobian_helical_2tier_w4_82m_act_s3000_seed202.pt", "checkpoints/droid_82m_act/jacobian_helical_2tier_w4_s3000_seed202.pt", "81.6M Jacobian (2-tier) DROID act-cond seed 202"),
    ("droid_wm_82m_act_v2/standard_mrope_2tier_w4_82m_act_s3000_seed42.pt", "checkpoints/droid_82m_act/standard_mrope_2tier_w4_s3000_seed42.pt", "81.9M M-RoPE (2-tier) DROID act-cond seed 42"),
    ("droid_wm_82m_act_v2/standard_mrope_2tier_w4_82m_act_s3000_seed101.pt", "checkpoints/droid_82m_act/standard_mrope_2tier_w4_s3000_seed101.pt", "81.9M M-RoPE (2-tier) DROID act-cond seed 101"),
    ("droid_wm_82m_act_v2/standard_mrope_2tier_w4_82m_act_s3000_seed202.pt", "checkpoints/droid_82m_act/standard_mrope_2tier_w4_s3000_seed202.pt", "81.9M M-RoPE (2-tier) DROID act-cond seed 202"),
    ("droid_wm_82m_act_v2/fox_dekker_2tier_w4_82m_act_s3000_seed42.pt", "checkpoints/droid_82m_act/fox_dekker_2tier_w4_s3000_seed42.pt", "81.8M FoX (2-tier) DROID act-cond seed 42"),
    ("droid_wm_82m_act_v2/fox_dekker_2tier_w4_82m_act_s3000_seed101.pt", "checkpoints/droid_82m_act/fox_dekker_2tier_w4_s3000_seed101.pt", "81.8M FoX (2-tier) DROID act-cond seed 101"),
    ("droid_wm_82m_act_v2/fox_dekker_2tier_w4_82m_act_s3000_seed202.pt", "checkpoints/droid_82m_act/fox_dekker_2tier_w4_s3000_seed202.pt", "81.8M FoX (2-tier) DROID act-cond seed 202"),
    ("droid_wm_82m_act_v2/cope_frame_2tier_w4_82m_act_s3000_seed42.pt", "checkpoints/droid_82m_act/cope_frame_2tier_w4_s3000_seed42.pt", "81.8M CoPE (2-tier) DROID act-cond seed 42"),
    ("droid_wm_82m_act_v2/cope_frame_2tier_w4_82m_act_s3000_seed101.pt", "checkpoints/droid_82m_act/cope_frame_2tier_w4_s3000_seed101.pt", "81.8M CoPE (2-tier) DROID act-cond seed 101"),
    ("droid_wm_82m_act_v2/cope_frame_2tier_w4_82m_act_s3000_seed202.pt", "checkpoints/droid_82m_act/cope_frame_2tier_w4_s3000_seed202.pt", "81.8M CoPE (2-tier) DROID act-cond seed 202"),
    ("droid_wm_82m_act_v2/ema_fox_2tier_w4_82m_act_s3000_seed42.pt", "checkpoints/droid_82m_act/ema_fox_2tier_w4_s3000_seed42.pt", "81.6M EMA-FoX (2-tier) DROID act-cond seed 42"),
    ("droid_wm_82m_act_v2/helical_2tier_w4_82m_act_s3000_seed42.pt", "checkpoints/droid_82m_act/helical_2tier_w4_s3000_seed42.pt", "81.6M Helical (2-tier, C=1,D=1,B=0) DROID act-cond seed 42 (Stage 12A/14A)"),
    ("droid_wm_82m_act_v2/helical_2tier_w4_82m_act_s3000_seed101.pt", "checkpoints/droid_82m_act/helical_2tier_w4_s3000_seed101.pt", "81.6M Helical (2-tier, C=1,D=1,B=0) DROID act-cond seed 101 (Stage 14A)"),
    ("droid_wm_82m_act_v2/helical_2tier_w4_82m_act_s3000_seed202.pt", "checkpoints/droid_82m_act/helical_2tier_w4_s3000_seed202.pt", "81.6M Helical (2-tier, C=1,D=1,B=0) DROID act-cond seed 202 (Stage 14A)"),
    ("droid_wm_82m_act_v2/wallclock_jacobian_2tier_w4_82m_act_s3000_seed42.pt", "checkpoints/droid_82m_act/wallclock_jacobian_2tier_w4_s3000_seed42.pt", "81.6M Wall-Clock Jacobian (2-tier, C=0,D=0,B=1) DROID act-cond seed 42 (Stage 13C/14A)"),
    ("droid_wm_82m_act_v2/wallclock_jacobian_2tier_w4_82m_act_s3000_seed101.pt", "checkpoints/droid_82m_act/wallclock_jacobian_2tier_w4_s3000_seed101.pt", "81.6M Wall-Clock Jacobian (2-tier, C=0,D=0,B=1) DROID act-cond seed 101 (Stage 14A)"),
    ("droid_wm_82m_act_v2/wallclock_jacobian_2tier_w4_82m_act_s3000_seed202.pt", "checkpoints/droid_82m_act/wallclock_jacobian_2tier_w4_s3000_seed202.pt", "81.6M Wall-Clock Jacobian (2-tier, C=0,D=0,B=1) DROID act-cond seed 202 (Stage 14A)"),
    ("droid_wm_82m_act_v2/wallclock_decay_2tier_w4_82m_act_s3000_seed42.pt", "checkpoints/droid_82m_act/wallclock_decay_2tier_w4_s3000_seed42.pt", "81.6M Wall-Clock + Dekker Decay (2-tier, C=0,D=1,B=0) DROID act-cond seed 42 (Stage 14A)"),
    ("droid_wm_82m_act_v2/wallclock_decay_2tier_w4_82m_act_s3000_seed101.pt", "checkpoints/droid_82m_act/wallclock_decay_2tier_w4_s3000_seed101.pt", "81.6M Wall-Clock + Dekker Decay (2-tier, C=0,D=1,B=0) DROID act-cond seed 101 (Stage 14A)"),
    ("droid_wm_82m_act_v2/wallclock_decay_2tier_w4_82m_act_s3000_seed202.pt", "checkpoints/droid_82m_act/wallclock_decay_2tier_w4_s3000_seed202.pt", "81.6M Wall-Clock + Dekker Decay (2-tier, C=0,D=1,B=0) DROID act-cond seed 202 (Stage 14A)"),
    ("droid_wm_82m_act_v2/wallclock_decay_jacobian_2tier_w4_82m_act_s3000_seed42.pt", "checkpoints/droid_82m_act/wallclock_decay_jacobian_2tier_w4_s3000_seed42.pt", "81.6M Wall-Clock + Decay + Bias (2-tier, C=0,D=1,B=1) DROID act-cond seed 42 (Stage 14A)"),
    ("droid_wm_82m_act_v2/wallclock_decay_jacobian_2tier_w4_82m_act_s3000_seed101.pt", "checkpoints/droid_82m_act/wallclock_decay_jacobian_2tier_w4_s3000_seed101.pt", "81.6M Wall-Clock + Decay + Bias (2-tier, C=0,D=1,B=1) DROID act-cond seed 101 (Stage 14A)"),
    ("droid_wm_82m_act_v2/wallclock_decay_jacobian_2tier_w4_82m_act_s3000_seed202.pt", "checkpoints/droid_82m_act/wallclock_decay_jacobian_2tier_w4_s3000_seed202.pt", "81.6M Wall-Clock + Decay + Bias (2-tier, C=0,D=1,B=1) DROID act-cond seed 202 (Stage 14A)"),
    ("droid_wm_82m_act_v2/helical_nodecay_2tier_w4_82m_act_s3000_seed42.pt", "checkpoints/droid_82m_act/helical_nodecay_2tier_w4_s3000_seed42.pt", "81.6M Helical No-Decay (2-tier, C=1,D=0,B=0) DROID act-cond seed 42 (Stage 14A)"),
    ("droid_wm_82m_act_v2/helical_nodecay_2tier_w4_82m_act_s3000_seed101.pt", "checkpoints/droid_82m_act/helical_nodecay_2tier_w4_s3000_seed101.pt", "81.6M Helical No-Decay (2-tier, C=1,D=0,B=0) DROID act-cond seed 101 (Stage 14A)"),
    ("droid_wm_82m_act_v2/helical_nodecay_2tier_w4_82m_act_s3000_seed202.pt", "checkpoints/droid_82m_act/helical_nodecay_2tier_w4_s3000_seed202.pt", "81.6M Helical No-Decay (2-tier, C=1,D=0,B=0) DROID act-cond seed 202 (Stage 14A)"),
    ("droid_wm_82m_act_v2/jacobian_nodecay_2tier_w4_82m_act_s3000_seed42.pt", "checkpoints/droid_82m_act/jacobian_nodecay_2tier_w4_s3000_seed42.pt", "81.6M Jacobian No-Decay (2-tier, C=1,D=0,B=1, lambda=0) DROID act-cond seed 42 (Stage 14A)"),
    ("droid_wm_82m_act_v2/jacobian_nodecay_2tier_w4_82m_act_s3000_seed101.pt", "checkpoints/droid_82m_act/jacobian_nodecay_2tier_w4_s3000_seed101.pt", "81.6M Jacobian No-Decay (2-tier, C=1,D=0,B=1, lambda=0) DROID act-cond seed 101 (Stage 14A)"),
    ("droid_wm_82m_act_v2/jacobian_nodecay_2tier_w4_82m_act_s3000_seed202.pt", "checkpoints/droid_82m_act/jacobian_nodecay_2tier_w4_s3000_seed202.pt", "81.6M Jacobian No-Decay (2-tier, C=1,D=0,B=1, lambda=0) DROID act-cond seed 202 (Stage 14A)"),
    ("droid_wm_82m_act_v2/naive_helical_mean_rot_82m_act_s3000_seed42.pt", "checkpoints/droid_82m_act/naive_helical_mean_rot_s3000_seed42.pt", "81.6M Helical (1-tier) DROID act-cond seed 42"),
    # 81.9M Strictly Command-Conditioned DROID (actions_f16.pt only, zero realized states, 3 seeds, Stage 14C)
    ("droid_wm_82m_cmd_act_v1/standard_mrope_2tier_w4_82m_cmdact_s3000_seed42.pt", "checkpoints/droid_82m_cmd_act/standard_mrope_2tier_w4_s3000_seed42.pt", "81.9M M-RoPE (2-tier) strictly command-conditioned DROID seed 42 (Stage 14C)"),
    ("droid_wm_82m_cmd_act_v1/standard_mrope_2tier_w4_82m_cmdact_s3000_seed101.pt", "checkpoints/droid_82m_cmd_act/standard_mrope_2tier_w4_s3000_seed101.pt", "81.9M M-RoPE (2-tier) strictly command-conditioned DROID seed 101 (Stage 14C)"),
    ("droid_wm_82m_cmd_act_v1/standard_mrope_2tier_w4_82m_cmdact_s3000_seed202.pt", "checkpoints/droid_82m_cmd_act/standard_mrope_2tier_w4_s3000_seed202.pt", "81.9M M-RoPE (2-tier) strictly command-conditioned DROID seed 202 (Stage 14C)"),
    ("droid_wm_82m_cmd_act_v1/jacobian_helical_2tier_w4_82m_cmdact_s3000_seed42.pt", "checkpoints/droid_82m_cmd_act/jacobian_helical_2tier_w4_s3000_seed42.pt", "81.6M Jacobian (2-tier) strictly command-conditioned DROID seed 42 (Stage 14C)"),
    ("droid_wm_82m_cmd_act_v1/jacobian_helical_2tier_w4_82m_cmdact_s3000_seed101.pt", "checkpoints/droid_82m_cmd_act/jacobian_helical_2tier_w4_s3000_seed101.pt", "81.6M Jacobian (2-tier) strictly command-conditioned DROID seed 101 (Stage 14C)"),
    ("droid_wm_82m_cmd_act_v1/jacobian_helical_2tier_w4_82m_cmdact_s3000_seed202.pt", "checkpoints/droid_82m_cmd_act/jacobian_helical_2tier_w4_s3000_seed202.pt", "81.6M Jacobian (2-tier) strictly command-conditioned DROID seed 202 (Stage 14C)"),
    # Native 256x256 (16x16=256 tok/f) Loss-Gated Rescue (Stage 12C)
    ("droid_wm_82m_256px_act_v2/jacobian_helical_2tier_w4_lossgated_82m_256px_s3600_seed42.pt", "checkpoints/droid_256px/jacobian_helical_2tier_w4_lossgated_s3600_seed42.pt", "81.6M Jacobian (2-tier) native 256x256 loss-gated eps-anneal rescue seed 42 (Stage 12C)"),
    # 197M d_head=128 Action-Conditioned DROID (s3500 final)
    ("droid_wm_197m_act_v1/jacobian_helical_2tier_w4_197m_act_s3500_seed42.pt", "checkpoints/droid_197m_act/jacobian_helical_2tier_w4_s3500_seed42.pt", "197.0M Jacobian (2-tier) DROID act-cond seed 42"),
    ("droid_wm_197m_act_v1/standard_mrope_2tier_w4_197m_act_s3500_seed42.pt", "checkpoints/droid_197m_act/standard_mrope_2tier_w4_s3500_seed42.pt", "197.3M M-RoPE (2-tier) DROID act-cond seed 42"),
    ("droid_wm_197m_act_v1/naive_helical_mean_rot_197m_act_s3500_seed42.pt", "checkpoints/droid_197m_act/naive_helical_mean_rot_s3500_seed42.pt", "197.0M Helical (1-tier) DROID act-cond seed 42"),
    ("droid_wm_197m_act_v1/standard_mrope_w2ruler_197m_act_s3500_seed42.pt", "checkpoints/droid_197m_act/standard_mrope_w2ruler_s3500_seed42.pt", "197.3M M-RoPE (w2) DROID act-cond seed 42"),
    # Compact DROID flagship validation eval slice (~3.5 MB, exact Stage 9D-1 / 11A rng=2026 splits)
    ("droid_wm_82m_act_v2/droid_val_n128_p64_eval.pt", "eval_data/droid_val_flagship/droid_val_n128_p64_eval.pt", "DROID exact Stage 9D-1/11A val splits (n=128 15fps + ref128 + n=32 5fps Pause64 tokens & 16-d actions)"),
    # 77M Action-Conditioned BAIR 64x64 aux1_image (Stage 11B v2)
    ("bair64_wm_77m_aux1_v2/jacobian_helical_2tier_w4_77m_bair_s4000_seed42.pt", "checkpoints/bair_77m_act/jacobian_helical_2tier_w4_s4000_seed42.pt", "76.9M Jacobian (2-tier) BAIR 64x64 aux1 act-cond seed 42"),
    ("bair64_wm_77m_aux1_v2/standard_mrope_2tier_w4_77m_bair_s4000_seed42.pt", "checkpoints/bair_77m_act/standard_mrope_2tier_w4_s4000_seed42.pt", "77.2M M-RoPE (2-tier) BAIR 64x64 aux1 act-cond seed 42"),
    ("bair64_wm_77m_aux1_v2/fox_dekker_2tier_w4_77m_bair_s4000_seed42.pt", "checkpoints/bair_77m_act/fox_dekker_2tier_w4_s4000_seed42.pt", "77.1M FoX (2-tier) BAIR 64x64 aux1 act-cond seed 42"),
    ("bair64_wm_77m_aux1_v2/cope_frame_2tier_w4_77m_bair_s4000_seed42.pt", "checkpoints/bair_77m_act/cope_frame_2tier_w4_s4000_seed42.pt", "77.1M CoPE (2-tier) BAIR 64x64 aux1 act-cond seed 42"),
    # Frozen BAIR-train VQ-8 tokenizer (V=2048, 64x64 -> 8x8) & 256 official test aux1 clips
    ("bair64_vq8x8_aux1_v2/bair_vq8x8_v2048.pt", "tokenizers/bair64_vq8x8_v2048.pt", "Frozen LlamaGen VQ-8 (V=2048, 64x64->8x8) fine-tuned strictly on BAIR train aux1_image"),
    ("bair64_vq8x8_aux1_v2/test_tokens_i16.pt", "eval_data/bair64_test/test_tokens_i16.pt", "Tokenized BAIR 256 official test aux1_image clips (bair_vq8x8_v2048)"),
    ("bair64_vq8x8_aux1_v2/test_actions_f16.pt", "eval_data/bair64_test/test_actions_f16.pt", "BAIR 256 official test 4-d actions"),
    ("bair64_vq8x8_aux1_v2/meta.json", "eval_data/bair64_test/meta.json", "BAIR aux1_image normalization stats & alignment metadata"),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@app.function(
    image=export_image,
    cpu=4.0,
    memory=8192,
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def upload_checkpoints_to_hf(hf_token: str, repo_id: str = HF_REPO_ID) -> Dict[str, Any]:
    import numpy as np
    import torch
    from huggingface_hub import HfApi

    vol.reload()
    # Materialize compact ~3.5 MB DROID flagship validation slice if not already cached
    droid_eval_p = Path("/vol/droid_wm_82m_act_v2/droid_val_n128_p64_eval.pt")
    droid_data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    if not droid_eval_p.exists() and (droid_data_dir / "index.json").exists():
        print("[Export] Building compact DROID flagship val slice (exact Stage 9D-1/11A rng=2026 splits)...", flush=True)
        index = json.loads((droid_data_dir / "index.json").read_text())
        all_tokens = torch.load(droid_data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
        all_states = torch.load(droid_data_dir / "states_f16.pt", map_location="cpu", weights_only=True)
        ns = index["norm_stats"]
        s_mean = torch.tensor(ns["state_mean"], dtype=torch.float32).view(1, 1, 8)
        s_std = torch.tensor(ns["state_std"], dtype=torch.float32).view(1, 1, 8)
        dq3_std = torch.tensor(ns["dq3_std"], dtype=torch.float32).view(1, 1, 8)

        def _build_act(states_seq: torch.Tensor) -> torch.Tensor:
            s = torch.nan_to_num(states_seq.float(), nan=0.0, posinf=0.0, neginf=0.0)
            q_prev = torch.cat([s[:, :1, :], s[:, :-1, :]], dim=1)
            dq = torch.cat([torch.zeros_like(s[:, :1, :]), s[:, 1:, :] - s[:, :-1, :]], dim=1)
            return torch.cat([((q_prev - s_mean) / s_std).clamp(-10.0, 10.0), (dq / dq3_std).clamp(-10.0, 10.0)], dim=-1).to(torch.float16)

        val_160 = [e for e in index["episodes"] if e["is_val"] and e["length"] >= 160]
        perm = np.random.default_rng(2026).permutation(len(val_160))
        eps_128 = [val_160[int(i)] for i in perm[:128]]
        ref_128 = [val_160[int(i)] for i in perm[128:256]]
        eps_32 = eps_128[:32]

        n128_tok = torch.stack([all_tokens[e["offset"] : e["offset"] + 128].reshape(-1) for e in eps_128], dim=0).to(torch.int16)
        n128_act = _build_act(torch.stack([all_states[e["offset"] : e["offset"] + 128] for e in eps_128], dim=0))
        ref128_tok = torch.stack([all_tokens[e["offset"] + 112 : e["offset"] + 128].reshape(-1) for e in ref_128], dim=0).to(torch.int16)

        f5_40_tok = torch.stack([all_tokens[e["offset"] : e["offset"] + 39 * 3 + 1 : 3].reshape(-1) for e in eps_32], dim=0).to(torch.int16)
        f5_40_sts = torch.stack([all_states[e["offset"] : e["offset"] + 39 * 3 + 1 : 3] for e in eps_32], dim=0)
        p64_tok = torch.cat([f5_40_tok[:, : 12 * 64], f5_40_tok[:, 11 * 64 : 12 * 64].repeat(1, 64), f5_40_tok[:, 12 * 64 : 28 * 64]], dim=1)
        p64_sts = torch.cat([f5_40_sts[:, :12, :], f5_40_sts[:, 11:12, :].repeat(1, 64, 1), f5_40_sts[:, 12:28, :]], dim=1)
        p64_act = _build_act(p64_sts)

        torch.save(
            {
                "n128_tok_i16": n128_tok,
                "n128_act_f16": n128_act,
                "ref128_last16_tok_i16": ref128_tok,
                "p64_tok_i16": p64_tok,
                "p64_act_f16": p64_act,
                "norm_stats": ns,
                "rng_seed": 2026,
            },
            droid_eval_p,
        )
        vol.commit()
        print(f"[Export] Saved {droid_eval_p} ({droid_eval_p.stat().st_size / 1e6:.2f} MB)", flush=True)

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

    # Check existing manifest on HF so re-runs only upload new/changed files
    existing_sha: Dict[str, str] = {}
    try:
        from huggingface_hub import hf_hub_download
        prev_m = json.loads(Path(hf_hub_download(repo_id=repo_id, filename="manifest.json", token=hf_token)).read_text())
        existing_sha = {f["hf_path"]: f["sha256"] for f in prev_m.get("files", [])}
    except Exception:
        pass

    uploaded: List[Dict[str, Any]] = []
    missing: List[str] = []
    for vol_rel, hf_path, desc in EXPORT_MANIFEST:
        p = Path("/vol") / vol_rel
        if not p.exists():
            print(f"[Export] MISSING (skipping): {vol_rel}", flush=True)
            missing.append(vol_rel)
            continue
        size_mb = round(p.stat().st_size / (1024.0 * 1024.0), 2)
        digest = _sha256(p)
        if existing_sha.get(hf_path) == digest:
            print(f"[Export] Already up-to-date on HF: {hf_path} ({size_mb:.1f} MB, sha256={digest[:12]}...)", flush=True)
        else:
            print(f"[Export] Uploading {hf_path} ({size_mb:.1f} MB, sha256={digest[:12]}...)...", flush=True)
            api.upload_file(
                path_or_fileobj=str(p),
                path_in_repo=hf_path,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload {hf_path}",
            )
        uploaded.append({"hf_path": hf_path, "size_mb": size_mb, "sha256": digest, "description": desc})

    manifest_obj = {"repo_id": repo_id, "n_uploaded": len(uploaded), "files": uploaded, "missing": missing}
    tmp_manifest = Path("/tmp/manifest.json")
    tmp_manifest.write_text(json.dumps(manifest_obj, indent=2))
    api.upload_file(
        path_or_fileobj=str(tmp_manifest),
        path_in_repo="manifest.json",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload SHA256 checkpoint manifest",
    )

    rows = "\n".join(
        f"| `{u['hf_path']}` | {u['size_mb']:.1f} MB | `{u['sha256'][:16]}...` | {u['description']} |"
        for u in uploaded
    )
    readme = f"""---
license: mit
tags:
  - video-world-model
  - rotary-position-embedding
  - kv-cache-eviction
  - robotics
---

# Helical M-RoPE — Trained Checkpoints & Eval Manifest

Official trained PyTorch checkpoints for **Helical M-RoPE: Event-Clock Temporal Indexing and Trainable Physical KV Eviction for Causal Video World Models** ([GitHub repo](https://github.com/metanoetes/helical-mrope)).

## Quick Verification

```bash
pip install git+https://github.com/metanoetes/helical-mrope.git huggingface_hub
python scripts/verify_hf_checkpoint.py --ckpt checkpoints/droid_82m_act/jacobian_helical_2tier_w4_s3000_seed42.pt
```

## Released Artifacts (`{len(uploaded)}` files)

| File | Size | SHA256 (prefix) | Description |
|---|---:|---|---|
{rows}

Full SHA256 checksums are stored in [`manifest.json`](manifest.json).
"""
    tmp_readme = Path("/tmp/README.md")
    tmp_readme.write_text(readme)
    api.upload_file(
        path_or_fileobj=str(tmp_readme),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Update model card README",
    )
    return manifest_obj


@app.local_entrypoint()
def main(repo_id: str = HF_REPO_ID) -> None:
    tok_p = Path.home() / ".cache" / "huggingface" / "token"
    token = os.environ.get("HF_TOKEN") or (tok_p.read_text().strip() if tok_p.exists() else "")
    assert token, "No Hugging Face token found in HF_TOKEN or ~/.cache/huggingface/token"
    res = upload_checkpoints_to_hf.remote(hf_token=token, repo_id=repo_id)
    out_p = Path("results/stage11c_hf_checkpoint_manifest.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"[Stage 11C] Uploaded {res['n_uploaded']} files to https://huggingface.co/{repo_id} (saved {out_p})", flush=True)
