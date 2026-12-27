"""Stage 9D-1 (Est $0.75, Cap $1.00 H100): Canonical 3D Video FVD (`R(2+1)D-18` & `R3D-18` Kinetics-400)
+ `T ∈ {0.0, 0.5}` + `5 fps` (`3.2s`) Action-Following & `Pause64` Non-Freezing Closure on Stage 8B-v2 `82M`!

Pre-registered in `PREREG_STAGE9_PHASE3_SCALING_AND_HIGHRES.md` Section 2:
  - Eval-only on saved Stage 8B-v2 `82M` `seed=42` checkpoints (`/vol/droid_wm_82m_act_v2/`):
    1. **Part A — Canonical 3D Video FVD & KVD (`n=128, K=1` distinct episodes vs `128` disjoint real episodes,
       `pf=112, gf=16, T=0.85, p=0.90`):** Uses pretrained Kinetics-400 `r2plus1d_18` & `r3d_18` (standard
       Fréchet Video Distance + unbiased RBF-MMD² KVD, replacing quarantined `ST-MMD²`!) + `DINOv2 AppMMD²`
       + `Mot-PSNR` + exact real-vs-real noise floor.
    2. **Part B — Temperature & `5 fps` (`3.2s` horizon!) Rollout Protocol Sweep (`n=32`):**
       - `15 fps` `long_112to128` (`pf=112, gf=16`) at `T=0.50` & `T=0.0` (greedy)
       - `5 fps` (`stride=3`, `3.2s` dramatic arm motion!) `id_24to40` (`pf=24, gf=16`) at `T=0.50` & `T=0.85`
       - `5 fps` Zero-Action `Pause64` (`pf=76, gf=16`, `3.2s` post-pause commanded resumption!) at `T=0.85` & `T=0.50`,
         reporting `PSNR`, `Mot-PSNR`, `SSIM11`, `LPIPS`, `FVD_r2plus1d18`, **`freeze_rate_exact_copy`**, and
         **`freeze_rate_near`** (`>95%` static tokens vs `pf-1`) + 4 side-by-side PNG strips!

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run --detach modal_stage9d1_fvd_and_5fps.py
"""

from __future__ import annotations

import io
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage9d1-fvd-5fps"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

eval_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "lpips==0.1.4",
        "diffusers==0.32.2",
        "transformers==4.48.3",
        "accelerate==1.3.0",
        "huggingface_hub>=0.28.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "pillow>=10.0.0",
    )
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)


def _frechet_distance(feats_g: "Any", feats_r: "Any") -> float:
    """Exact Fréchet distance between `(N, D)` generated & `(M, D)` real feature matrices (SciPy `sqrtm`)."""
    import numpy as np
    from scipy import linalg

    g = np.asarray(feats_g, dtype=np.float64)
    r = np.asarray(feats_r, dtype=np.float64)
    mu_g, mu_r = g.mean(axis=0), r.mean(axis=0)
    sig_g = np.cov(g, rowvar=False) + np.eye(g.shape[1]) * 1e-6
    sig_r = np.cov(r, rowvar=False) + np.eye(r.shape[1]) * 1e-6
    diff = mu_g - mu_r
    covmean, _ = linalg.sqrtm(sig_g @ sig_r, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fvd = float(diff @ diff + np.trace(sig_g + sig_r - 2.0 * covmean))
    return max(0.0, fvd)


def _unbiased_rbf_mmd2(x: "Any", y: "Any", sigmas: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)) -> float:
    import torch

    x = x.float()
    y = y.float()
    d_xx = torch.cdist(x, x, p=2.0).pow(2)
    d_yy = torch.cdist(y, y, p=2.0).pow(2)
    d_xy = torch.cdist(x, y, p=2.0).pow(2)
    n, m = x.shape[0], y.shape[0]
    med = float(d_yy[torch.triu(torch.ones((m, m), dtype=torch.bool, device=y.device), diagonal=1)].median().item())
    base_bw = max(med, 1e-6)
    mmd_sum = 0.0
    for s in sigmas:
        bw = base_bw * float(s)
        k_xx = torch.exp(-d_xx / (2.0 * bw))
        k_yy = torch.exp(-d_yy / (2.0 * bw))
        k_xy = torch.exp(-d_xy / (2.0 * bw))
        t_xx = (k_xx.sum() - k_xx.diag().sum()) / max(1, n * (n - 1))
        t_yy = (k_yy.sum() - k_yy.diag().sum()) / max(1, m * (m - 1))
        t_xy = k_xy.mean()
        mmd_sum += float((t_xx + t_yy - 2.0 * t_xy).item())
    return mmd_sum / float(len(sigmas))


@app.function(
    image=eval_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage9d1_eval(steps: int = 3000) -> Dict[str, Any]:
    import gc
    import sys

    import lpips
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from diffusers import VQModel
    from PIL import Image, ImageDraw
    from torchvision.models.video import (
        R2Plus1D_18_Weights,
        R3D_18_Weights,
        r2plus1d_18,
        r3d_18,
    )
    from transformers import AutoModel

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.video_wm import VideoWorldModel, gaussian_ssim_11x11

    t0 = time.time()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["TORCH_HOME"] = "/vol/torch_cache"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    mgqa.USE_FLEX_ATTENTION = True
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()

    data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_act_v2")
    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    all_states = torch.load(data_dir / "states_f16.pt", map_location="cpu", weights_only=True)
    ns = index["norm_stats"]
    s_mean = torch.tensor(ns["state_mean"], dtype=torch.float32).view(1, 1, 8)
    s_std = torch.tensor(ns["state_std"], dtype=torch.float32).view(1, 1, 8)
    dq3_std = torch.tensor(ns["dq3_std"], dtype=torch.float32).view(1, 1, 8)

    def _build_act(states_seq: torch.Tensor) -> torch.Tensor:
        s = torch.nan_to_num(states_seq.float(), nan=0.0, posinf=0.0, neginf=0.0)
        q_prev = torch.cat([s[:, :1, :], s[:, :-1, :]], dim=1)
        dq = torch.cat([torch.zeros_like(s[:, :1, :]), s[:, 1:, :] - s[:, :-1, :]], dim=1)
        return torch.cat([((q_prev - s_mean) / s_std).clamp(-10.0, 10.0), (dq / dq3_std).clamp(-10.0, 10.0)], dim=-1)

    def _build_clips(ep_list: List[Dict[str, Any]], n_frames: int, stride: int) -> Tuple[torch.Tensor, torch.Tensor]:
        span = (n_frames - 1) * stride + 1
        toks = torch.stack([all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0).to(torch.long)
        sts = torch.stack([all_states[e["offset"] : e["offset"] + span : stride] for e in ep_list], dim=0)
        return toks, _build_act(sts)

    print("[Stage 9D-1] Loading VQ-VAE, LPIPS, DINOv2-small, R(2+1)D-18 (K400), & R3D-18 (K400)...", flush=True)
    vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()
    vq_emb_dim = int(vq.quantize.embedding.weight.shape[1])
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    dino = AutoModel.from_pretrained("facebook/dinov2-small").to(device=device, dtype=torch.bfloat16).eval()
    r2p1d = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1)
    r2p1d.fc = nn.Identity()
    r2p1d = r2p1d.to(device).eval()
    r3d = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
    r3d.fc = nn.Identity()
    r3d = r3d.to(device).eval()
    for mod in (lpips_fn, dino, r2p1d, r3d):
        for p in mod.parameters():
            p.requires_grad_(False)

    k400_mean = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
    k400_std = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)
    dino_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    dino_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def _decode(tok_ids: torch.Tensor) -> torch.Tensor:
        B, F_len, _ = tok_ids.shape
        flat = tok_ids.reshape(B * F_len, 64).to(device=device, dtype=torch.long)
        imgs = []
        for s in range(0, B * F_len, 64):
            ch = flat[s : s + 64]
            dec = vq.decode(ch.reshape(-1), force_not_quantize=True, shape=(ch.shape[0], 8, 8, vq_emb_dim)).sample.float()
            imgs.append(((dec.clamp(-1, 1) + 1.0) * 0.5).cpu())
        return torch.cat(imgs, dim=0).view(B, F_len, 3, 128, 128)

    @torch.no_grad()
    def _lpips(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        B, F_len, C, H, W = pred.shape
        pf_t = (pred.reshape(B * F_len, C, H, W) * 2.0 - 1.0).to(device)
        gf_t = (gt.reshape(B * F_len, C, H, W) * 2.0 - 1.0).to(device)
        outs = []
        for s in range(0, B * F_len, 64):
            outs.append(lpips_fn(pf_t[s : s + 64], gf_t[s : s + 64]).reshape(-1).cpu())
        return torch.cat(outs, dim=0).view(B, F_len)

    @torch.no_grad()
    def _extract_3d_video_feats(imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """`(B, F, 3, 128, 128)` -> `(r2plus1d_feats (B, 512), r3d_feats (B, 512))` on CPU."""
        B, F_len, C, H, W = imgs.shape
        f1_l, f2_l = [], []
        for s in range(0, B, 16):
            ch = imgs[s : s + 16].to(device=device, dtype=torch.float32)  # (b, F, 3, 128, 128)
            b_n = ch.shape[0]
            ch_112 = F.interpolate(ch.reshape(b_n * F_len, C, H, W), size=(112, 112), mode="bilinear", align_corners=False)
            vid = ch_112.view(b_n, F_len, C, 112, 112).permute(0, 2, 1, 3, 4)  # (b, 3, F, 112, 112)
            vid = (vid - k400_mean) / k400_std
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                f1_l.append(r2p1d(vid).float().cpu())
                f2_l.append(r3d(vid).float().cpu())
        return torch.cat(f1_l, dim=0), torch.cat(f2_l, dim=0)

    @torch.no_grad()
    def _extract_dino_app(imgs: torch.Tensor) -> torch.Tensor:
        B, F_len, C, H, W = imgs.shape
        flat = imgs.reshape(B * F_len, C, H, W)
        outs = []
        for s in range(0, B * F_len, 64):
            ch = flat[s : s + 64].to(device=device, dtype=torch.float32)
            ch = F.interpolate(ch, size=(224, 224), mode="bilinear", align_corners=False)
            ch = ((ch - dino_mean) / dino_std).to(torch.bfloat16)
            outs.append(F.normalize(dino(pixel_values=ch).last_hidden_state[:, 0, :].float(), dim=-1).cpu())
        return torch.cat(outs, dim=0).view(B, F_len, -1).mean(dim=1)

    def _load_ckpt(arm: str) -> VideoWorldModel:
        sd = torch.load(ckpt_dir / f"{arm}_82m_act_s{steps}_seed42.pt", map_location="cpu", weights_only=False)["model"]
        dff = VideoWorldModel.infer_dff_from_state_dict(sd)
        m = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
            d_head=64, d_ff=dff, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
            ruler_window_frames=2, action_dim=16,
        )
        m.load_state_dict(sd)
        if arm.startswith("jacobian_"):
            m.set_jacobian_eps(1e-4)
        return m.to(device=device, dtype=torch.bfloat16).eval()

    @torch.no_grad()
    def _rollout(
        model: VideoWorldModel,
        gt_seq: torch.Tensor,
        act_seq: torch.Tensor,
        pf: int,
        gf: int,
        sw: Optional[Tuple[int, int]] = None,
        ev: Optional[float] = None,
        temperature: float = 0.85,
        top_p: float = 0.90,
        base_seed: int = 8000,
        chunk_bs: int = 32,
    ) -> Tuple[torch.Tensor, float]:
        outs = []
        last_ret = 1.0
        for s in range(0, gt_seq.shape[0], chunk_bs):
            e = min(gt_seq.shape[0], s + chunk_bs)
            pr = gt_seq[s:e, : pf * 64].to(device=device, dtype=torch.long)
            ab = act_seq[s:e, : pf + gf, :].to(device=device)
            ep_seeds = [base_seed + idx for idx in range(s, e)]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gtok, _, st = model.generate_frames_compacted(
                    pr, prompt_frames=pf, gen_frames=gf, grid_hw=(8, 8),
                    sink_window_frames=sw, evict_gate_threshold=ev, evict_protect_recent_frames=0,
                    prefill_chunk_frames=32, temperature=temperature, top_p=top_p,
                    episode_seeds=ep_seeds, return_stats=True, action_cond=ab,
                )
            outs.append(gtok.cpu())
            last_ret = float(st["kv_retention_frac"])
        return torch.cat(outs, dim=0), last_ret

    # Episode sets (exact Stage 8B-v2 `rng=2026` permutation!)
    val_160 = [e for e in index["episodes"] if e["is_val"] and e["length"] >= 160]
    perm = np.random.default_rng(2026).permutation(len(val_160))
    eps_128 = [val_160[int(i)] for i in perm[:128]]
    ref_128 = [val_160[int(i)] for i in perm[128:256]]
    eps_32 = eps_128[:32]

    # Set A: n=128 15fps long_112to128 (pf=112, gf=16)
    n128_tok, n128_act = _build_clips(eps_128, 128, 1)
    ref128_tok, _ = _build_clips(ref_128, 128, 1)
    gt128_rgb = _decode(n128_tok[:, 112 * 64 :].view(128, 16, 64))
    gt128_prev = _decode(n128_tok[:, 111 * 64 : 112 * 64].view(128, 1, 64))
    ref128_rgb = _decode(ref128_tok[:, 112 * 64 :].view(128, 16, 64))
    ref_r2p1d, ref_r3d = _extract_3d_video_feats(ref128_rgb)
    gt_r2p1d, gt_r3d = _extract_3d_video_feats(gt128_rgb)
    ref_dino = _extract_dino_app(ref128_rgb)
    gt_dino = _extract_dino_app(gt128_rgb)

    noise_floor = {
        "real_vs_real_fvd_r2plus1d18": round(_frechet_distance(gt_r2p1d, ref_r2p1d), 3),
        "real_vs_real_fvd_r3d18": round(_frechet_distance(gt_r3d, ref_r3d), 3),
        "real_vs_real_kvd_r2plus1d18_x1e3": round(_unbiased_rbf_mmd2(gt_r2p1d, ref_r2p1d) * 1000.0, 4),
        "real_vs_real_dino_app_mmd2_x1e3": round(_unbiased_rbf_mmd2(gt_dino, ref_dino) * 1000.0, 4),
    }
    print(f"[Stage 9D-1] Disjoint n=128 Real-vs-Real noise floor: {noise_floor}", flush=True)

    # Set B: 5 fps (stride=3) 3.2s action-following (pf=24, gf=16 -> 40 frames = 8.0s!) & 5 fps Pause64 (pf=76, gf=16 -> 92 frames!)
    f5_40_tok, f5_40_act = _build_clips(eps_32, 40, 3)  # span = 118 <= 160!
    f5_40_sts = torch.stack([all_states[e["offset"] : e["offset"] + 39 * 3 + 1 : 3] for e in eps_32], dim=0)
    # 5 fps Pause64: 12f real + 64f exact pause (dq=0) + 16f real resumption (3.2s!) = 92f total, pf=76, gf=16!
    p64_tok = torch.cat(
        [f5_40_tok[:, : 12 * 64], f5_40_tok[:, 11 * 64 : 12 * 64].repeat(1, 64), f5_40_tok[:, 12 * 64 : 28 * 64]], dim=1
    )
    p64_sts = torch.cat([f5_40_sts[:, :12, :], f5_40_sts[:, 11:12, :].repeat(1, 64, 1), f5_40_sts[:, 12:28, :]], dim=1)
    p64_act = _build_act(p64_sts)

    gt_f5_rgb = _decode(f5_40_tok[:, 24 * 64 :].view(32, 16, 64))
    gt_f5_prev = _decode(f5_40_tok[:, 23 * 64 : 24 * 64].view(32, 1, 64))
    gt_p64_rgb = _decode(p64_tok[:, 76 * 64 :].view(32, 16, 64))
    gt_p64_prev = _decode(p64_tok[:, 75 * 64 : 76 * 64].view(32, 1, 64))
    gt_p64_r2p1d, _ = _extract_3d_video_feats(gt_p64_rgb)
    gt_f5_r2p1d, _ = _extract_3d_video_feats(gt_f5_rgb)

    def _score_set(
        gen_t: torch.Tensor,
        last_prompt_tok: torch.Tensor,
        gt_rgb: torch.Tensor,
        gt_prev: torch.Tensor,
        ref_f1: torch.Tensor,
        ref_f2: Optional[torch.Tensor] = None,
        ref_d: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, Any], torch.Tensor]:
        pred_rgb = _decode(gen_t)
        sq = (pred_rgb - gt_rgb).pow(2)
        psnr_ep = (-10.0 * torch.log10(sq.mean(dim=(2, 3, 4)).clamp(min=1e-8))).mean(dim=1)
        ssim_ep = gaussian_ssim_11x11(pred_rgb, gt_rgb).mean(dim=1)
        lp_ep = _lpips(pred_rgb, gt_rgb).mean(dim=1)
        pix_diff = (gt_rgb - gt_prev).abs().mean(dim=2, keepdim=True)
        mot_m = (pix_diff > 0.05).expand_as(gt_rgb)
        mse_mot = float(sq[mot_m].mean().clamp(min=1e-8).item()) if mot_m.any() else 1e-8
        # Forensic exact/near freeze rate vs copy_last_frame!
        copy_tok = last_prompt_tok.unsqueeze(1).expand_as(gen_t)  # (B, gf, 64)
        same_frac = (gen_t == copy_tok).float().mean(dim=(1, 2))  # (B,)
        exact_freeze_cnt = int((same_frac >= 0.999).sum().item())
        near_freeze_cnt = int((same_frac >= 0.95).sum().item())
        f1, f2 = _extract_3d_video_feats(pred_rgb)
        out: Dict[str, Any] = {
            "psnr": round(float(psnr_ep.mean().item()), 3),
            "psnr_motion": round(float(-10.0 * math.log10(mse_mot)), 3),
            "ssim11": round(float(ssim_ep.mean().item()), 4),
            "lpips": round(float(lp_ep.mean().item()), 4),
            "fvd_r2plus1d18": round(_frechet_distance(f1, ref_f1), 3),
            "kvd_r2plus1d18_x1e3": round(_unbiased_rbf_mmd2(f1, ref_f1) * 1000.0, 4),
            "exact_freeze_cnt": exact_freeze_cnt,
            "near_freeze_cnt": near_freeze_cnt,
            "mean_static_vs_prompt_pct": round(float(same_frac.mean().item() * 100.0), 2),
        }
        if ref_f2 is not None:
            out["fvd_r3d18"] = round(_frechet_distance(f2, ref_f2), 3)
            out["kvd_r3d18_x1e3"] = round(_unbiased_rbf_mmd2(f2, ref_f2) * 1000.0, 4)
        if ref_d is not None:
            out["dino_app_mmd2_x1e3"] = round(_unbiased_rbf_mmd2(_extract_dino_app(pred_rgb), ref_d) * 1000.0, 4)
        return out, pred_rgb

    # Copy-last-frame anchors
    c128_tok = n128_tok[:, 111 * 64 : 112 * 64].view(128, 1, 64).repeat(1, 16, 1)
    cf5_tok = f5_40_tok[:, 23 * 64 : 24 * 64].view(32, 1, 64).repeat(1, 16, 1)
    cp64_tok = p64_tok[:, 75 * 64 : 76 * 64].view(32, 1, 64).repeat(1, 16, 1)

    partA_fvd: Dict[str, Any] = {"noise_floor": noise_floor, "arms": {}}
    partB_temp: Dict[str, Any] = {"long112_T050": {}, "long112_T000": {}, "fps5_3p2s_T050": {}, "fps5_3p2s_T085": {}, "pause64_3p2s_T085": {}, "pause64_3p2s_T050": {}}

    partA_fvd["copy_last_frame"], _ = _score_set(c128_tok, n128_tok[:, 111 * 64 : 112 * 64], gt128_rgb, gt128_prev, ref_r2p1d, ref_r3d, ref_dino)
    partB_temp["long112_T050"]["copy_last_frame"], _ = _score_set(c128_tok[:32], n128_tok[:32, 111 * 64 : 112 * 64], gt128_rgb[:32], gt128_prev[:32], gt_r2p1d[:32])
    partB_temp["long112_T000"]["copy_last_frame"] = partB_temp["long112_T050"]["copy_last_frame"]
    partB_temp["fps5_3p2s_T050"]["copy_last_frame"], _ = _score_set(cf5_tok, f5_40_tok[:, 23 * 64 : 24 * 64], gt_f5_rgb, gt_f5_prev, gt_f5_r2p1d)
    partB_temp["fps5_3p2s_T085"]["copy_last_frame"] = partB_temp["fps5_3p2s_T050"]["copy_last_frame"]
    partB_temp["pause64_3p2s_T085"]["copy_last_frame"], copy_p64_rgb = _score_set(cp64_tok, p64_tok[:, 75 * 64 : 76 * 64], gt_p64_rgb, gt_p64_prev, gt_p64_r2p1d)
    partB_temp["pause64_3p2s_T050"]["copy_last_frame"] = partB_temp["pause64_3p2s_T085"]["copy_last_frame"]

    print(
        f"  [copy_last_frame] n128 FVD_r2p1d={partA_fvd['copy_last_frame']['fvd_r2plus1d18']:.1f} FVD_r3d={partA_fvd['copy_last_frame']['fvd_r3d18']:.1f} | "
        f"5fps 3.2s PSNR={partB_temp['fps5_3p2s_T050']['copy_last_frame']['psnr']:.2f} | P64 3.2s PSNR={partB_temp['pause64_3p2s_T085']['copy_last_frame']['psnr']:.2f}",
        flush=True,
    )

    # Full 10 configs on Part A (n=128 canonical 3D FVD), 7 key configs on Part B (temp + 5fps 3.2s sweep!)
    specs_a = [
        ("standard_mrope_w2ruler", "standard_mrope_w2ruler", None, None, True),
        ("standard_mrope_w2ruler_sink2_w22", "standard_mrope_w2ruler", (2, 22), None, False),
        ("hope_hybrid_t_w2ruler", "hope_hybrid_t_w2ruler", None, None, False),
        ("hope_hybrid_t_w2ruler_sink2_w22", "hope_hybrid_t_w2ruler", (2, 22), None, False),
        ("standard_mrope_2tier_w4", "standard_mrope_2tier_w4", None, None, True),
        ("standard_mrope_2tier_w4_sink2_w22", "standard_mrope_2tier_w4", (2, 22), None, True),
        ("naive_helical_mean_rot", "naive_helical_mean_rot", None, None, True),
        ("jacobian_helical_2tier_w4", "jacobian_helical_2tier_w4", None, None, True),
        ("jacobian_2tier_evict_tau005", "jacobian_helical_2tier_w4", None, 0.05, True),
        ("jacobian_2tier_evict_tau0005", "jacobian_helical_2tier_w4", None, 0.005, True),
    ]

    vis_p64: Dict[str, torch.Tensor] = {"GT": gt_p64_rgb[:4], "copy_last_frame": copy_p64_rgb[:4]}
    vis_keep = {"standard_mrope_w2ruler", "standard_mrope_2tier_w4", "standard_mrope_2tier_w4_sink2_w22", "jacobian_helical_2tier_w4", "jacobian_2tier_evict_tau005"}

    loaded_arm: Optional[str] = None
    cur_m: Optional[VideoWorldModel] = None
    for label, ck_arm, sw, ev, do_partB in specs_a:
        if loaded_arm != ck_arm:
            if cur_m is not None:
                del cur_m
                gc.collect()
                torch.cuda.empty_cache()
            cur_m = _load_ckpt(ck_arm)
            loaded_arm = ck_arm
        assert cur_m is not None

        # Part A: n=128 K=1 Canonical 3D FVD
        g128, ret128 = _rollout(cur_m, n128_tok, n128_act, 112, 16, sw=sw, ev=ev, temperature=0.85, top_p=0.90, base_seed=8000, chunk_bs=32)
        sc_a, _ = _score_set(g128, n128_tok[:, 111 * 64 : 112 * 64], gt128_rgb, gt128_prev, ref_r2p1d, ref_r3d, ref_dino)
        sc_a["kv_retention_frac"] = round(ret128, 4)
        partA_fvd["arms"][label] = sc_a
        print(
            f"  [PartA n=128 {label:33s}] FVD_r2p1d={sc_a['fvd_r2plus1d18']:6.1f} FVD_r3d={sc_a['fvd_r3d18']:6.1f} "
            f"KVD*1e3={sc_a['kvd_r2plus1d18_x1e3']:5.2f} AppMMD={sc_a['dino_app_mmd2_x1e3']:5.2f} "
            f"PSNR={sc_a['psnr']:.2f} Mot={sc_a['psnr_motion']:.2f} frz={sc_a['exact_freeze_cnt']:2d}/{sc_a['near_freeze_cnt']:2d}",
            flush=True,
        )

        if do_partB:
            # 1) 15fps long_112to128 at T=0.50 & T=0.00
            for t_val, key_n in ((0.50, "long112_T050"), (0.0, "long112_T000")):
                g_l, _ = _rollout(cur_m, n128_tok[:32], n128_act[:32], 112, 16, sw=sw, ev=ev, temperature=t_val, top_p=0.90, base_seed=8100, chunk_bs=32)
                sc_l, _ = _score_set(g_l, n128_tok[:32, 111 * 64 : 112 * 64], gt128_rgb[:32], gt128_prev[:32], gt_r2p1d[:32])
                partB_temp[key_n][label] = sc_l
            # 2) 5fps 3.2s action-following (pf=24, gf=16) at T=0.50 & T=0.85
            for t_val, key_n in ((0.50, "fps5_3p2s_T050"), (0.85, "fps5_3p2s_T085")):
                g_f5, _ = _rollout(cur_m, f5_40_tok, f5_40_act, 24, 16, sw=sw, ev=ev, temperature=t_val, top_p=0.90, base_seed=8200, chunk_bs=32)
                sc_f5, _ = _score_set(g_f5, f5_40_tok[:, 23 * 64 : 24 * 64], gt_f5_rgb, gt_f5_prev, gt_f5_r2p1d)
                partB_temp[key_n][label] = sc_f5
            # 3) 5fps 3.2s Zero-Action Pause64 (pf=76, gf=16) at T=0.85 & T=0.50
            for t_val, key_n in ((0.85, "pause64_3p2s_T085"), (0.50, "pause64_3p2s_T050")):
                g_p, ret_p = _rollout(cur_m, p64_tok, p64_act, 76, 16, sw=sw, ev=ev, temperature=t_val, top_p=0.90, base_seed=8300, chunk_bs=32)
                sc_p, rgb_p = _score_set(g_p, p64_tok[:, 75 * 64 : 76 * 64], gt_p64_rgb, gt_p64_prev, gt_p64_r2p1d)
                sc_p["kv_retention_frac"] = round(ret_p, 4)
                partB_temp[key_n][label] = sc_p
                if key_n == "pause64_3p2s_T085" and label in vis_keep:
                    vis_p64[label] = rgb_p[:4]
            s_f5 = partB_temp["fps5_3p2s_T050"][label]
            s_p85 = partB_temp["pause64_3p2s_T085"][label]
            s_l50 = partB_temp["long112_T050"][label]
            print(
                f"  [PartB       {label:33s}] L112(T0.5) PSNR={s_l50['psnr']:.2f} FVD={s_l50['fvd_r2plus1d18']:5.1f} | "
                f"5fps3.2s(T0.5) PSNR={s_f5['psnr']:.2f} Mot={s_f5['psnr_motion']:.2f} FVD={s_f5['fvd_r2plus1d18']:5.1f} | "
                f"P64-3.2s(T0.85) PSNR={s_p85['psnr']:.2f} Mot={s_p85['psnr_motion']:.2f} FVD={s_p85['fvd_r2plus1d18']:5.1f} exact_frz={s_p85['exact_freeze_cnt']:2d}/32",
                flush=True,
            )

    # Render 4 crisp 5fps 3.2s Pause64 PNG strips (showing baselines frozen vs Jacobian executing 3.2s commanded motion!)
    png_strips: Dict[str, bytes] = {}
    row_order = [
        ("GT (3.2s 5fps)", "GT"),
        ("Copy Last Frame", "copy_last_frame"),
        ("w2ruler (dense)", "standard_mrope_w2ruler"),
        ("2tier_w4 (dense)", "standard_mrope_2tier_w4"),
        ("2tier+Sink+W(22)", "standard_mrope_2tier_w4_sink2_w22"),
        ("Jac-2tier (dense)", "jacobian_helical_2tier_w4"),
        ("Jac-2tier (evict)", "jacobian_2tier_evict_tau005"),
    ]
    cols = [0, 2, 4, 6, 8, 10, 12, 15]
    for ep_i in range(4):
        cell, pad, lbl_w = 128, 4, 155
        canvas = Image.new("RGB", (lbl_w + len(cols) * (cell + pad), len(row_order) * (cell + pad) + 26), (18, 18, 22))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 5), f"Stage 9D-1: 5 fps 3.2s Zero-Action Pause64 Resumption (ep {ep_i}, pf=76, gf=16, T=0.85)", fill=(242, 242, 242))
        for ri, (rlabel, rkey) in enumerate(row_order):
            y0 = 26 + ri * (cell + pad)
            draw.text((8, y0 + 52), rlabel, fill=(235, 235, 235))
            fr_t = vis_p64[rkey][ep_i]
            for ci, fi in enumerate(cols):
                arr = (fr_t[fi].permute(1, 2, 0).clamp(0, 1).numpy() * 255.0).astype(np.uint8)
                canvas.paste(Image.fromarray(arr), (lbl_w + ci * (cell + pad), y0))
        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        png_strips[f"stage9d1_5fps_pause64_3p2s_ep{ep_i}.png"] = buf.getvalue()

    elapsed_s = time.time() - t0
    est_cost = elapsed_s / 3600.0 * H100_RATE_PER_HR
    out = {
        "partA_canonical_3d_fvd_n128": partA_fvd,
        "partB_temp_and_5fps_3p2s": partB_temp,
        "png_strips": png_strips,
        "elapsed_s": round(elapsed_s, 1),
        "est_cost_usd": round(est_cost, 3),
    }
    torch.save(out, ckpt_dir / "stage9d1_fvd_5fps_cache.pt")
    vol.commit()
    print(f"[Stage 9D-1 DONE] {elapsed_s:.1f}s (~${est_cost:.3f})", flush=True)
    return out


@app.local_entrypoint()
def main() -> None:
    res = run_stage9d1_eval.remote()
    strips = res.pop("png_strips", {})
    vis_dir = Path("results/rollout_visuals_stage9d1")
    vis_dir.mkdir(parents=True, exist_ok=True)
    for fn, data in strips.items():
        (vis_dir / fn).write_bytes(data)
    out_p = Path("results/stage9d1_fvd_and_5fps.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved {out_p} + {len(strips)} PNGs in {vis_dir} | cost=${res['est_cost_usd']}")
