"""Stage 14B (Est ~$1.20 H100, Cap $2.50): Eval-Only Approximate Perceptual Frame-Deduplication Baselines
& RAFT-Small Optical-Flow Motion-Trajectory Accuracy Across All Core Models (3 Seeds).

Pre-registered in `PREREG_STAGE14_FACTORIAL_DEDUP_FLOW_CMDACT.md`:
  Directly addresses Reviewer Concern 1 (Priority 2: approximate perceptual frame deduplication)
  and Concern 2 (verify motion-trajectory direction & displacement accuracy rather than relying on FVD/PSNR):
    1. Core 81.9M models (`M-RoPE`, `Sink+W`, `PatchChangeEvict`, `FoX`, `CoPE`, `Jacobian dense / τ=.005 / τ=.05`)
       + `copy_last_frame` trivial baseline evaluated with RAFT-Small optical-flow trajectory metrics
       (`epe_all`, `epe_motion`, `dir_cos`, `dir_acc_60deg`, `mag_ratio`, `cum_disp_err_px`) across all 3 seeds
       on Exact Pause64, Jittered/Noisy Pause64, and Real Natural DROID Pauses.
    2. Front-end Approximate Frame Deduplication baselines on `M-RoPE (2-tier)`:
       - `ExactFrameSkip`: exact VQ-frame match
       - `PerceptL1Skip`: RGB mean absolute diff `< δ_L1` (`δ_L1 ∈ {0.015, 0.025, 0.040}`)
       - `PerceptCosSkip`: DINOv2-small CLS cosine distance `< δ_cos` (`δ_cos ∈ {0.015, 0.030, 0.060}`)
       - `VQFracSkip`: changed VQ-patch fraction `< δ_frac` (`δ_frac ∈ {0.15, 0.30, 0.60}`)
       Evaluated on BOTH:
         (a) Pause rollouts (Exact Pause64, Jittered Pause64, Natural DROID Pauses) with full FVD + PSNR + RAFT flow, AND
         (b) Active continuous 144f video (`n=16` clips): exact KV retention fraction & NLL degradation at the SAME threshold,
             explicitly measuring the frame-level vs. patch-level compression trade-off!

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run --detach modal_stage14b_dedup_and_flow.py
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage14b-dedup-flow"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30
L4_RATE_PER_HR = 0.80

DEDUP_CONFIGS: List[Tuple[str, str, float]] = [
    ("exact_frame_skip", "exact", 0.0),
    ("percept_l1_0p015", "pixel_l1", 0.015),
    ("percept_l1_0p025", "pixel_l1", 0.025),
    ("percept_l1_0p040", "pixel_l1", 0.040),
    ("percept_dino_cos_0p015", "cos_dist", 0.015),
    ("percept_dino_cos_0p035", "cos_dist", 0.035),
    ("vq_frac_0p20", "vq_frac", 0.20),
    ("vq_frac_0p45", "vq_frac", 0.45),
]

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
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
    )
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)


def _build_act(states_seq: "Any", s_mean: "Any", s_std: "Any", dq3_std: "Any") -> "Any":
    import torch

    s = torch.nan_to_num(states_seq.float(), nan=0.0, posinf=0.0, neginf=0.0)
    q_prev = torch.cat([s[:, :1, :], s[:, :-1, :]], dim=1)
    dq = torch.cat([torch.zeros_like(s[:, :1, :]), s[:, 1:, :] - s[:, :-1, :]], dim=1)
    return torch.cat([((q_prev - s_mean) / s_std).clamp(-10.0, 10.0), (dq / dq3_std).clamp(-10.0, 10.0)], dim=-1)


def _frechet_distance(feats_g: "Any", feats_r: "Any") -> float:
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
    return max(0.0, float(diff @ diff + np.trace(sig_g + sig_r - 2.0 * covmean)))


def _run_stage14b_core_or_dedup(
    seed: int,
    steps: int,
    part: str,
    dedup_slice: Optional[Tuple[int, int]],
    gpu_rate: float,
) -> Dict[str, Any]:
    """Run Stage 14B (`part='all'`, `'core'`, or `'dedup'`) on ONE seed."""
    import sys

    import lpips
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from diffusers import VQModel
    from huggingface_hub import hf_hub_download
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18
    from transformers import AutoModel

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.eval_metrics import compute_flow_trajectory_metrics, select_dedup_frame_indices
    from helical_mrope.video_wm import VideoWorldModel, gaussian_ssim_11x11, strict_distant_only_reexp_mask

    t0 = time.time()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["TORCH_HOME"] = "/vol/torch_cache"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    mgqa.USE_FLEX_ATTENTION = False
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()

    out_vol = Path("/vol/stage14_results")
    out_vol.mkdir(parents=True, exist_ok=True)
    seed_cache = out_vol / f"stage14b_seed_{seed}.json"
    if part == "all" and seed_cache.exists():
        print(f"[Stage 14B s{seed}] Reusing cached {seed_cache.name}", flush=True)
        return json.loads(seed_cache.read_text())

    data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_act_v2")
    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    all_states = torch.load(data_dir / "states_f16.pt", map_location="cpu", weights_only=True)
    ns = index["norm_stats"]
    s_mean = torch.tensor(ns["state_mean"], dtype=torch.float32).view(1, 1, 8)
    s_std = torch.tensor(ns["state_std"], dtype=torch.float32).view(1, 1, 8)
    dq3_std = torch.tensor(ns["dq3_std"], dtype=torch.float32).view(1, 1, 8)

    val_160 = [e for e in index["episodes"] if e["is_val"] and e["length"] >= 160]
    perm = np.random.default_rng(2026).permutation(len(val_160))
    eps_64 = [val_160[int(i)] for i in perm[:64]]
    eps_32 = eps_64[:32]
    eps_16 = eps_64[:16]

    def _build_clips(ep_list: List[Dict[str, Any]], nf: int, stride: int) -> Tuple[torch.Tensor, torch.Tensor]:
        span = (nf - 1) * stride + 1
        toks = torch.stack(
            [all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0
        ).to(torch.long)
        sts = torch.stack([all_states[e["offset"] : e["offset"] + span : stride] for e in ep_list], dim=0)
        return toks, _build_act(sts, s_mean, s_std, dq3_std)

    # Load evaluators (VQ, LPIPS, DINOv2-small for perceptual dedup, K400 R(2+1)D + I3D, RAFT-Small)
    vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()
    vq_emb_dim = int(vq.quantize.embedding.weight.shape[1])
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    dino = AutoModel.from_pretrained("facebook/dinov2-small").to(device=device, dtype=torch.bfloat16).eval()
    r2p1d = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1)
    r2p1d.fc = nn.Identity()
    r2p1d = r2p1d.to(device).eval()
    i3d_p = hf_hub_download("flateon/FVD-I3D-torchscript", "i3d_torchscript.pt")
    i3d = torch.jit.load(i3d_p, map_location=device).eval()
    raft = raft_small(weights=Raft_Small_Weights.DEFAULT).to(device).eval()
    for mod in (vq, lpips_fn, dino, r2p1d, i3d, raft):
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
        for s in range(0, B * F_len, 128):
            ch = flat[s : s + 128]
            dec = vq.decode(ch.reshape(-1), force_not_quantize=True, shape=(ch.shape[0], 8, 8, vq_emb_dim)).sample.float()
            imgs.append(((dec.clamp(-1, 1) + 1.0) * 0.5).cpu())
        return torch.cat(imgs, dim=0).view(B, F_len, 3, 128, 128)

    @torch.no_grad()
    def _encode_rgb_128(imgs: torch.Tensor) -> torch.Tensor:
        B, F_len, C, H, W = imgs.shape
        flat = imgs.reshape(B * F_len, C, H, W)
        toks = []
        for s in range(0, B * F_len, 128):
            ch = flat[s : s + 128].to(device=device, dtype=torch.bfloat16) * 2.0 - 1.0
            lat = vq.encode(ch).latents
            _, _, (_, _, indices) = vq.quantize(lat)
            toks.append(indices.reshape(ch.shape[0], 64).long().cpu())
        return torch.cat(toks, dim=0).view(B, F_len, 64)

    @torch.no_grad()
    def _dino_frame_embeds(imgs: torch.Tensor) -> torch.Tensor:
        """Compute `(B, F, D)` DINOv2-small CLS embeddings for perceptual frame deduplication."""
        B, F_len, C, H, W = imgs.shape
        flat = imgs.reshape(B * F_len, C, H, W)
        outs = []
        for s in range(0, B * F_len, 128):
            ch = flat[s : s + 128].to(device=device, dtype=torch.float32)
            ch224 = F.interpolate(ch, size=(224, 224), mode="bilinear", align_corners=False)
            ch_n = ((ch224 - dino_mean) / dino_std).to(torch.bfloat16)
            emb = dino(pixel_values=ch_n).last_hidden_state[:, 0, :].float().cpu()
            outs.append(emb)
        return torch.cat(outs, dim=0).view(B, F_len, -1)

    @torch.no_grad()
    def _extract_k400(imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, F_len, C, H, W = imgs.shape
        r2_l, i3_l = [], []
        for s in range(0, B, 16):
            ch = imgs[s : s + 16].to(device=device, dtype=torch.float32)
            bn = ch.shape[0]
            ch112 = F.interpolate(ch.reshape(bn * F_len, C, H, W), size=(112, 112), mode="bilinear", align_corners=False)
            vid_r2 = (ch112.view(bn, F_len, C, 112, 112).permute(0, 2, 1, 3, 4) - k400_mean) / k400_std
            vid_i3 = (ch.permute(0, 2, 1, 3, 4) * 255.0).contiguous()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                r2_l.append(r2p1d(vid_r2).float().cpu())
            i3_l.append(i3d(vid_i3, rescale=True, resize=True, return_features=True).float().cpu())
        return torch.cat(r2_l, dim=0), torch.cat(i3_l, dim=0)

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
    def _compute_raft_flows(prev_frame: torch.Tensor, gen_frames: torch.Tensor) -> torch.Tensor:
        seq = torch.cat([prev_frame, gen_frames], dim=1)
        B, Fp1, C, H, W = seq.shape
        T_tr = Fp1 - 1
        img1 = (seq[:, :-1].reshape(B * T_tr, C, H, W) * 2.0 - 1.0).contiguous()
        img2 = (seq[:, 1:].reshape(B * T_tr, C, H, W) * 2.0 - 1.0).contiguous()
        flows = []
        for s in range(0, B * T_tr, 64):
            i1 = img1[s : s + 64].to(device=device, dtype=torch.float32)
            i2 = img2[s : s + 64].to(device=device, dtype=torch.float32)
            flows.append(raft(i1, i2)[-1].float().cpu())
        return torch.cat(flows, dim=0).view(B, T_tr, 2, H, W)

    def _load(arm: str) -> VideoWorldModel:
        p = ckpt_dir / f"{arm}_82m_act_s{steps}_seed{seed}.pt"
        sd = torch.load(p, map_location="cpu", weights_only=False)["model"]
        dff = VideoWorldModel.infer_dff_from_state_dict(sd)
        m = VideoWorldModel(
            arm=arm,
            vocab_size=8192,
            n_layers=12,
            d_model=768,
            n_heads=12,
            n_kv_heads=4,
            d_head=64,
            d_ff=dff,
            grid_hw=(8, 8),
            rope_base=10_000.0,
            slot_pool_mode="mean",
            ruler_window_frames=2,
            action_dim=16,
        )
        m.load_state_dict(sd)
        if arm == "jacobian_helical_2tier_w4":
            m.set_jacobian_eps(1e-4)
        return m.to(device=device, dtype=torch.bfloat16).eval()

    # =========================================================================
    # Build Exact Pause64, Jittered Pause64, Natural DROID Pauses, & 144f Active
    # =========================================================================
    f5_40_tok, _ = _build_clips(eps_32, 40, 3)
    f5_40_sts = torch.stack([all_states[e["offset"] : e["offset"] + 39 * 3 + 1 : 3] for e in eps_32], dim=0)
    p64_tok = torch.cat(
        [f5_40_tok[:, : 12 * 64], f5_40_tok[:, 11 * 64 : 12 * 64].repeat(1, 64), f5_40_tok[:, 12 * 64 : 28 * 64]], dim=1
    )
    p64_sts = torch.cat([f5_40_sts[:, :12, :], f5_40_sts[:, 11:12, :].repeat(1, 64, 1), f5_40_sts[:, 12:28, :]], dim=1)
    p64_act = _build_act(p64_sts, s_mean, s_std, dq3_std)
    gt_p64_rgb = _decode(p64_tok[:, 76 * 64 :].view(32, 16, 64))
    gt_p64_prev = _decode(p64_tok[:, 75 * 64 : 76 * 64].view(32, 1, 64))
    gt_p64_r2, gt_p64_i3 = _extract_k400(gt_p64_rgb)
    gt_p64_flow = _compute_raft_flows(gt_p64_prev, gt_p64_rgb)

    # Prompt RGB + DINOv2 embeddings for Exact, Jittered, Natural, and 144f Active
    p64_prompt_rgb = _decode(p64_tok[:, : 76 * 64].view(32, 76, 64))
    p64_prompt_emb = _dino_frame_embeds(p64_prompt_rgb)

    f11_rgb = p64_prompt_rgb[:, 11]
    g_jit = torch.Generator().manual_seed(12123)
    jit_frames = torch.empty((32, 64, 3, 128, 128), dtype=torch.float32)
    for fi in range(64):
        dx = torch.randint(-1, 2, (32,), generator=g_jit)
        dy = torch.randint(-1, 2, (32,), generator=g_jit)
        noise = torch.randn((32, 3, 128, 128), generator=g_jit) * (4.0 / 255.0)
        for bi in range(32):
            sx, sy = int(dx[bi].item()), int(dy[bi].item())
            padded = F.pad(f11_rgb[bi : bi + 1], (1, 1, 1, 1), mode="replicate")
            shifted = padded[0, :, 1 + sy : 1 + sy + 128, 1 + sx : 1 + sx + 128]
            jit_frames[bi, fi] = (shifted + noise[bi]).clamp(0.0, 1.0)
    jit_pause_tok = _encode_rgb_128(jit_frames)
    p64_jit_tok = torch.cat(
        [f5_40_tok[:, : 12 * 64], jit_pause_tok.reshape(32, 64 * 64), f5_40_tok[:, 12 * 64 : 28 * 64]], dim=1
    )
    p64_jit_act = p64_act.clone()
    # Notice: realistic front-end perceptual dedup sees the actual noisy input RGB frames BEFORE VQ tokenization!
    p64_jit_prompt_rgb = torch.cat([p64_prompt_rgb[:, :12], jit_frames], dim=1)  # (32, 76, 3, 128, 128)
    p64_jit_prompt_emb = _dino_frame_embeds(p64_jit_prompt_rgb)
    gt_jit_prev = _decode(p64_jit_tok[:, 75 * 64 : 76 * 64].view(32, 1, 64))

    # Natural DROID pauses (bit-identical to Stage 12A)
    nat_candidates = []
    for e in val_160:
        n5 = (e["length"] - 1) // 3 + 1
        if n5 < 64:
            continue
        tk5 = all_tokens[e["offset"] : e["offset"] + (n5 - 1) * 3 + 1 : 3].to(torch.long)
        st5 = all_states[e["offset"] : e["offset"] + (n5 - 1) * 3 + 1 : 3].float()
        dq5 = torch.zeros(n5)
        dq5[1:] = (st5[1:] - st5[:-1]).norm(dim=-1)
        chg5 = torch.zeros(n5)
        chg5[1:] = (tk5[1:] != tk5[:-1]).float().mean(dim=-1)
        best_score, best_fres = -1e9, -1
        for f_res in range(48, n5 - 16):
            pause_dq = float(dq5[f_res - 24 : f_res].mean().item())
            pause_chg = float(chg5[f_res - 24 : f_res].mean().item())
            post_dq = float(dq5[f_res : f_res + 16].mean().item())
            post_chg = float(chg5[f_res : f_res + 16].mean().item())
            if pause_dq < 0.025 and pause_chg < 0.20 and post_dq > 0.05 and post_chg > 0.12:
                sc = post_dq - 5.0 * pause_dq - 2.0 * pause_chg
                if sc > best_score:
                    best_score, best_fres = sc, f_res
        if best_fres >= 48:
            nat_candidates.append((best_score, e, best_fres))
    nat_candidates.sort(key=lambda r: r[0], reverse=True)
    nat_sel = nat_candidates[:32]
    nat_tok = torch.stack(
        [all_tokens[r[1]["offset"] + (r[2] - 48) * 3 : r[1]["offset"] + (r[2] + 16) * 3 : 3].reshape(-1) for r in nat_sel],
        dim=0,
    ).to(torch.long)
    nat_sts = torch.stack(
        [all_states[r[1]["offset"] + (r[2] - 48) * 3 : r[1]["offset"] + (r[2] + 16) * 3 : 3] for r in nat_sel],
        dim=0,
    )
    nat_act = _build_act(nat_sts, s_mean, s_std, dq3_std)
    nat_prompt_rgb = _decode(nat_tok[:, : 48 * 64].view(32, 48, 64))
    nat_prompt_emb = _dino_frame_embeds(nat_prompt_rgb)
    gt_nat_rgb = _decode(nat_tok[:, 48 * 64 :].view(32, 16, 64))
    gt_nat_prev = nat_prompt_rgb[:, 47:48]
    gt_nat_r2, gt_nat_i3 = _extract_k400(gt_nat_rgb)
    gt_nat_flow = _compute_raft_flows(gt_nat_prev, gt_nat_rgb)

    # Active continuous 144f video (n=16 clips, 15 fps) to test frame-dedup KV retention & NLL on non-pause streams!
    clips_144_16, act_144_16 = _build_clips(eps_16, 144, 1)
    rgb_144_16 = _decode(clips_144_16.view(16, 144, 64))
    emb_144_16 = _dino_frame_embeds(rgb_144_16)
    dist_144_16, _ = strict_distant_only_reexp_mask(
        clips_144_16, n_frames=144, patches_per_frame=64, min_gap=24, exclude_sink_frames=2
    )

    def _score_predictions(
        gen_t: torch.Tensor,
        gt_seq: torch.Tensor,
        pf: int,
        gt_rgb: torch.Tensor,
        gt_prev: torch.Tensor,
        rf_r2,
        rf_i3,
        gt_flow: torch.Tensor,
        kv_ret: float,
    ) -> Dict[str, Any]:
        last_pt = gt_seq[:, (pf - 1) * 64 : pf * 64]
        same_f = (gen_t == last_pt.unsqueeze(1).expand_as(gen_t)).float().mean(dim=(1, 2))
        pred_rgb = _decode(gen_t)
        sq = (pred_rgb - gt_rgb).pow(2)
        psnr_ep = (-10.0 * torch.log10(sq.mean(dim=(2, 3, 4)).clamp(min=1e-8))).mean(dim=1)
        ssim_ep = gaussian_ssim_11x11(pred_rgb, gt_rgb).mean(dim=1)
        lp_ep = _lpips(pred_rgb, gt_rgb).mean(dim=1)
        mot_m = ((gt_rgb - gt_prev).abs().mean(dim=2, keepdim=True) > 0.05).expand_as(gt_rgb)
        mse_mot = float(sq[mot_m].mean().clamp(min=1e-8).item()) if mot_m.any() else 1e-8
        r2_p, i3_p = _extract_k400(pred_rgb)
        pred_flow = _compute_raft_flows(gt_prev, pred_rgb)
        return {
            "psnr": round(float(psnr_ep.mean().item()), 3),
            "psnr_ep": [round(float(v), 4) for v in psnr_ep.tolist()],
            "psnr_motion": round(float(-10.0 * math.log10(mse_mot)), 3),
            "ssim11": round(float(ssim_ep.mean().item()), 4),
            "lpips": round(float(lp_ep.mean().item()), 4),
            "fvd_r2plus1d18": round(_frechet_distance(r2_p, rf_r2), 3),
            "fvd_i3d": round(_frechet_distance(i3_p, rf_i3), 3),
            "mean_same_frac": round(float(same_f.mean().item()), 4),
            "exact_freeze_cnt": int((same_f >= 0.999).sum().item()),
            "near_freeze_cnt": int((same_f >= 0.95).sum().item()),
            "kv_retention_frac": round(kv_ret, 4),
            "raft_flow": compute_flow_trajectory_metrics(pred_flow, gt_flow),
        }

    @torch.no_grad()
    def _rollout_model(
        m: VideoWorldModel,
        gt_seq: torch.Tensor,
        act_seq: torch.Tensor,
        pf: int,
        gf: int,
        gt_rgb: torch.Tensor,
        gt_prev: torch.Tensor,
        rf_r2,
        rf_i3,
        gt_flow: torch.Tensor,
        sw=None,
        ev=None,
        patch_change_evict: bool = False,
        base_seed: int = 8300,
        chunk_bs: int = 32,
    ) -> Dict[str, Any]:
        N = gt_seq.shape[0]
        outs = []
        tot_live, tot_dense = 0.0, 0.0
        for s in range(0, N, chunk_bs):
            e = min(N, s + chunk_bs)
            pr = gt_seq[s:e, : pf * 64].to(device=device, dtype=torch.long)
            ab = act_seq[s:e, : pf + gf].to(device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gtok, _, st = m.generate_frames_compacted(
                    pr,
                    prompt_frames=pf,
                    gen_frames=gf,
                    grid_hw=(8, 8),
                    sink_window_frames=sw,
                    evict_gate_threshold=ev,
                    evict_protect_recent_frames=0,
                    prefill_chunk_frames=32,
                    temperature=0.85,
                    top_p=0.90,
                    episode_seeds=[base_seed + i for i in range(s, e)],
                    return_stats=True,
                    action_cond=ab,
                    patch_change_evict=patch_change_evict,
                )
            outs.append(gtok.cpu())
            tot_live += float(st["mean_live_kv_tokens"]) * float(e - s)
            tot_dense += float(st["dense_tokens"]) * float(e - s)
        gen_t = torch.cat(outs, dim=0)
        return _score_predictions(gen_t, gt_seq, pf, gt_rgb, gt_prev, rf_r2, rf_i3, gt_flow, tot_live / max(1.0, tot_dense))

    @torch.no_grad()
    def _rollout_frame_dedup(
        m: VideoWorldModel,
        mode: str,
        thr: float,
        gt_seq: torch.Tensor,
        act_seq: torch.Tensor,
        prompt_rgb: torch.Tensor,
        prompt_emb: torch.Tensor,
        pf: int,
        gf: int,
        gt_rgb: torch.Tensor,
        gt_prev: torch.Tensor,
        rf_r2,
        rf_i3,
        gt_flow: torch.Tensor,
        base_seed: int = 8300,
    ) -> Dict[str, Any]:
        """Causal front-end frame deduplication before M-RoPE (2-tier), grouped by kept length for fast exact batching!"""
        N = gt_seq.shape[0]
        keep_all: List[List[int]] = []
        len_groups: Dict[int, List[int]] = {}
        for i in range(N):
            pr_f = gt_seq[i, : pf * 64].view(pf, 64)
            keep_idx = select_dedup_frame_indices(
                mode=mode,
                threshold=thr,
                prompt_tokens=pr_f,
                prompt_rgb=prompt_rgb[i],
                prompt_embeds=prompt_emb[i],
                always_keep_last=False,
            )
            keep_all.append(keep_idx)
            len_groups.setdefault(len(keep_idx), []).append(i)

        gen_t = torch.empty((N, gf, 64), dtype=torch.long)
        tot_kept_prompt = float(sum(len(k) for k in keep_all))
        tot_live, tot_dense = 0.0, 0.0

        for k_len, ep_indices in sorted(len_groups.items()):
            pr_rows, act_rows, seeds_b = [], [], []
            for i in ep_indices:
                k_t = torch.tensor(keep_all[i], dtype=torch.long)
                pr_f = gt_seq[i, : pf * 64].view(pf, 64)
                pr_rows.append(pr_f.index_select(0, k_t).reshape(k_len * 64))
                act_rows.append(torch.cat([act_seq[i, k_t], act_seq[i, pf : pf + gf]], dim=0))
                seeds_b.append(base_seed + i)
            pr_comp = torch.stack(pr_rows, dim=0).to(device=device, dtype=torch.long)
            act_comp = torch.stack(act_rows, dim=0).to(device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gtok_b, _, st = m.generate_frames_compacted(
                    pr_comp,
                    prompt_frames=k_len,
                    gen_frames=gf,
                    grid_hw=(8, 8),
                    prefill_chunk_frames=32,
                    temperature=0.85,
                    top_p=0.90,
                    episode_seeds=seeds_b,
                    return_stats=True,
                    action_cond=act_comp,
                )
            gtok_b = gtok_b.cpu()
            for j, i in enumerate(ep_indices):
                gen_t[i] = gtok_b[j]
            tot_live += float(st["mean_live_kv_tokens"]) * float(len(ep_indices))
            tot_dense += float((pf + gf) * 64) * float(len(ep_indices))

        sc = _score_predictions(gen_t, gt_seq, pf, gt_rgb, gt_prev, rf_r2, rf_i3, gt_flow, tot_live / max(1.0, tot_dense))
        sc["mean_kept_prompt_frames"] = round(tot_kept_prompt / float(N), 2)
        sc["prompt_skip_pct"] = round(100.0 * (1.0 - (tot_kept_prompt / float(N)) / float(pf)), 2)
        return sc

    @torch.no_grad()
    def _eval_active_144f_dedup(m: VideoWorldModel, mode: str, thr: float) -> Dict[str, Any]:
        """Measure KV retention and distant-only/overall NLL when dropping skipped frames on active 144f video
        via `external_evict_mask` (keeping exact sequence alignment while evicting dropped frame archive keys!)."""
        B = clips_144_16.shape[0]
        ext_ev = torch.zeros((B, 144, 64), dtype=torch.bool)
        kept_fracs = []
        for i in range(B):
            pr_f = clips_144_16[i].view(144, 64)
            keep_idx = select_dedup_frame_indices(
                mode=mode,
                threshold=thr,
                prompt_tokens=pr_f,
                prompt_rgb=rgb_144_16[i],
                prompt_embeds=emb_144_16[i],
            )
            keep_set = set(keep_idx)
            kept_fracs.append(len(keep_idx) / 144.0)
            for f in range(1, 144):
                if f not in keep_set:
                    ext_ev[i, f, :] = True
        ext_flat = ext_ev.view(B, 144 * 64)
        ce_all = torch.empty((B, 144 * 64 - 1), dtype=torch.float32)
        rets = []
        for s in range(0, B, 2):
            xb = clips_144_16[s : s + 2].to(device)
            ab = act_144_16[s : s + 2].to(device)
            em = ext_flat[s : s + 2].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, diags = m(xb, n_frames=144, grid_hw=(8, 8), return_diagnostics=True, action_cond=ab, external_evict_mask=em)
            ce = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1), reduction="none")
            ce_all[s : s + 2] = ce.view(xb.shape[0], -1).cpu()
            rets.append(float(sum(float(d["kv_retention_frac"].item()) for d in diags) / len(diags)))
        ce_f = torch.zeros((B, 144, 64))
        ce_f.view(B, -1)[:, 1:] = ce_all
        return {
            "kept_frames_pct": round(100.0 * float(np.mean(kept_fracs)), 2),
            "live_kv_pct": round(100.0 * float(np.mean(rets)), 2),
            "f144_ov": round(float(ce_all.mean().item()), 4),
            "distant_only_reexp": round(float(ce_f[dist_144_16].mean().item()), 4) if dist_144_16.any() else 0.0,
        }

    res: Dict[str, Any] = {"seed": seed, "copy_last_frame": {}, "core_arms": {}, "frame_dedup_on_mrope": {}}
    loaded_arm_name: Optional[str] = None
    m_cur: Optional[VideoWorldModel] = None

    if part in ("all", "core"):
        # 0) Copy-last-frame trivial reference on all 3 pause suites (sanity anchor for RAFT dir_cos=0)
        for lbl, gt_s, pf_v, g_rgb, g_prev, r2_r, i3_r, g_fl in (
            ("exact_pause64", p64_tok, 76, gt_p64_rgb, gt_p64_prev, gt_p64_r2, gt_p64_i3, gt_p64_flow),
            ("jittered_pause64", p64_jit_tok, 76, gt_p64_rgb, gt_jit_prev, gt_p64_r2, gt_p64_i3, gt_p64_flow),
            ("natural_pause", nat_tok, 48, gt_nat_rgb, gt_nat_prev, gt_nat_r2, gt_nat_i3, gt_nat_flow),
        ):
            copy_t = gt_s[:, (pf_v - 1) * 64 : pf_v * 64].unsqueeze(1).expand(32, 16, 64).clone()
            res["copy_last_frame"][lbl] = _score_predictions(copy_t, gt_s, pf_v, g_rgb, g_prev, r2_r, i3_r, g_fl, 0.0)

        # 1) Core trained arms with RAFT optical-flow metrics
        core_specs: List[Tuple[str, str, Optional[Tuple[int, int]], Optional[float], bool]] = [
            ("mrope_dense", "standard_mrope_2tier_w4", None, None, False),
            ("mrope_sink2_w22", "standard_mrope_2tier_w4", (2, 22), None, False),
            ("mrope_patch_change_evict", "standard_mrope_2tier_w4", None, None, True),
            ("fox_dense", "fox_dekker_2tier_w4", None, None, False),
            ("cope_dense", "cope_frame_2tier_w4", None, None, False),
            ("jacobian_dense", "jacobian_helical_2tier_w4", None, None, False),
            ("jacobian_evict_tau0005", "jacobian_helical_2tier_w4", None, 0.005, False),
            ("jacobian_evict_tau005", "jacobian_helical_2tier_w4", None, 0.05, False),
        ]
        for spec_name, arm_name, sw_v, ev_v, pcd_v in core_specs:
            if arm_name != loaded_arm_name:
                if m_cur is not None:
                    del m_cur
                    gc.collect()
                    torch.cuda.empty_cache()
                m_cur = _load(arm_name)
                loaded_arm_name = arm_name
            assert m_cur is not None
            cbs = 8 if arm_name == "cope_frame_2tier_w4" else (16 if pcd_v else 32)
            spec_out: Dict[str, Any] = {}
            spec_out["exact_pause64"] = _rollout_model(
                m_cur, p64_tok, p64_act, 76, 16, gt_p64_rgb, gt_p64_prev, gt_p64_r2, gt_p64_i3, gt_p64_flow,
                sw=sw_v, ev=ev_v, patch_change_evict=pcd_v, base_seed=8300, chunk_bs=cbs,
            )
            spec_out["jittered_pause64"] = _rollout_model(
                m_cur, p64_jit_tok, p64_jit_act, 76, 16, gt_p64_rgb, gt_jit_prev, gt_p64_r2, gt_p64_i3, gt_p64_flow,
                sw=sw_v, ev=ev_v, patch_change_evict=pcd_v, base_seed=12400, chunk_bs=cbs,
            )
            spec_out["natural_pause"] = _rollout_model(
                m_cur, nat_tok, nat_act, 48, 16, gt_nat_rgb, gt_nat_prev, gt_nat_r2, gt_nat_i3, gt_nat_flow,
                sw=sw_v, ev=ev_v, patch_change_evict=pcd_v, base_seed=12500, chunk_bs=cbs,
            )
            res["core_arms"][spec_name] = spec_out
            print(
                f"  [14B s{seed} {spec_name:24s}] ExactP64: frz={spec_out['exact_pause64']['exact_freeze_cnt']:2d} "
                f"EPEm={spec_out['exact_pause64']['raft_flow']['epe_motion']:.3f} cos={spec_out['exact_pause64']['raft_flow']['dir_cos']:+.3f} "
                f"acc60={spec_out['exact_pause64']['raft_flow']['dir_acc_60deg']*100:.1f}% magR={spec_out['exact_pause64']['raft_flow']['mag_ratio']:.2f} | "
                f"NatP: cos={spec_out['natural_pause']['raft_flow']['dir_cos']:+.3f} EPEm={spec_out['natural_pause']['raft_flow']['epe_motion']:.3f}",
                flush=True,
            )

    if part in ("all", "dedup"):
        # 2) Approximate Perceptual & Patch-Fraction Frame Deduplication Baselines on M-RoPE (2-tier)
        if loaded_arm_name != "standard_mrope_2tier_w4":
            if m_cur is not None:
                del m_cur
                gc.collect()
                torch.cuda.empty_cache()
            m_cur = _load("standard_mrope_2tier_w4")
        assert m_cur is not None

        lo, hi = dedup_slice if dedup_slice is not None else (0, len(DEDUP_CONFIGS))
        for d_name, d_mode, d_thr in DEDUP_CONFIGS[lo:hi]:
            d_out: Dict[str, Any] = {"mode": d_mode, "threshold": d_thr}
            d_out["exact_pause64"] = _rollout_frame_dedup(
                m_cur, d_mode, d_thr, p64_tok, p64_act, p64_prompt_rgb, p64_prompt_emb,
                76, 16, gt_p64_rgb, gt_p64_prev, gt_p64_r2, gt_p64_i3, gt_p64_flow, base_seed=8300,
            )
            d_out["jittered_pause64"] = _rollout_frame_dedup(
                m_cur, d_mode, d_thr, p64_jit_tok, p64_jit_act, p64_jit_prompt_rgb, p64_jit_prompt_emb,
                76, 16, gt_p64_rgb, gt_jit_prev, gt_p64_r2, gt_p64_i3, gt_p64_flow, base_seed=12400,
            )
            d_out["natural_pause"] = _rollout_frame_dedup(
                m_cur, d_mode, d_thr, nat_tok, nat_act, nat_prompt_rgb, nat_prompt_emb,
                48, 16, gt_nat_rgb, gt_nat_prev, gt_nat_r2, gt_nat_i3, gt_nat_flow, base_seed=12500,
            )
            d_out["active_144f"] = _eval_active_144f_dedup(m_cur, d_mode, d_thr)
            res["frame_dedup_on_mrope"][d_name] = d_out
            print(
                f"  [14B Dedup s{seed} {d_name:22s}] JitP64: skip={d_out['jittered_pause64']['prompt_skip_pct']:5.1f}% "
                f"FVD={d_out['jittered_pause64']['fvd_r2plus1d18']:5.1f} cos={d_out['jittered_pause64']['raft_flow']['dir_cos']:+.3f} | "
                f"NatP: skip={d_out['natural_pause']['prompt_skip_pct']:5.1f}% FVD={d_out['natural_pause']['fvd_r2plus1d18']:5.1f} "
                f"cos={d_out['natural_pause']['raft_flow']['dir_cos']:+.3f} | "
                f"Act144f: liveKV={d_out['active_144f']['live_kv_pct']:5.1f}% Dist={d_out['active_144f']['distant_only_reexp']:.4f}",
                flush=True,
            )

    elapsed = time.time() - t0
    res["elapsed_s"] = round(elapsed, 1)
    res["est_cost_usd"] = round((elapsed / 3600.0) * gpu_rate, 3)
    if part == "all":
        seed_cache.write_text(json.dumps(res, indent=2))
        vol.commit()
    return res


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    single_use_containers=True,
    volumes={"/vol": vol},
)
def eval_stage14b_core_h100(seed: int, steps: int = 3000) -> Dict[str, Any]:
    return _run_stage14b_core_or_dedup(seed=seed, steps=steps, part="core", dedup_slice=None, gpu_rate=H100_RATE_PER_HR)


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    single_use_containers=True,
    volumes={"/vol": vol},
)
def eval_stage14b_dedup_h100(seed: int, lo: int, hi: int, steps: int = 3000) -> Dict[str, Any]:
    return _run_stage14b_core_or_dedup(seed=seed, steps=steps, part="dedup", dedup_slice=(lo, hi), gpu_rate=H100_RATE_PER_HR)


@app.function(
    image=image,
    timeout=7200,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def orchestrate_stage14b(steps: int = 3000) -> Dict[str, Any]:
    """Reuse any cached seed JSONs on `/vol/stage14_results/` and shard any missing seed across
    1 H100 (core arms, ~4 min) + 4 H100s (2 dedup configs each, ~12 min wall-clock)."""
    vol.reload()
    out_vol = Path("/vol/stage14_results")
    out_vol.mkdir(parents=True, exist_ok=True)

    by_seed: Dict[str, Any] = {}
    missing_seeds: List[int] = []
    for sd in (42, 101, 202):
        cp = out_vol / f"stage14b_seed_{sd}.json"
        if cp.exists():
            print(f"[Stage 14B Orchestrator] Reusing complete cached {cp.name}", flush=True)
            by_seed[str(sd)] = json.loads(cp.read_text())
        else:
            missing_seeds.append(sd)

    for sd in missing_seeds:
        print(f"[Stage 14B Orchestrator] Launching sharded s{sd} (1 H100 core + 4 H100 dedup shards)...", flush=True)
        h_core = eval_stage14b_core_h100.spawn(seed=sd, steps=steps)
        d_handles = [
            eval_stage14b_dedup_h100.spawn(seed=sd, lo=i, hi=min(i + 2, len(DEDUP_CONFIGS)), steps=steps)
            for i in range(0, len(DEDUP_CONFIGS), 2)
        ]
        r_core = h_core.get()
        dedup_merged: Dict[str, Any] = {}
        shard_costs = [float(r_core["est_cost_usd"])]
        for dh in d_handles:
            rd = dh.get()
            dedup_merged.update(rd["frame_dedup_on_mrope"])
            shard_costs.append(float(rd["est_cost_usd"]))
        merged_seed = {
            "seed": sd,
            "copy_last_frame": r_core["copy_last_frame"],
            "core_arms": r_core["core_arms"],
            "frame_dedup_on_mrope": {name: dedup_merged[name] for name, _, _ in DEDUP_CONFIGS},
            "elapsed_s": r_core["elapsed_s"],
            "est_cost_usd": round(sum(shard_costs), 3),
        }
        (out_vol / f"stage14b_seed_{sd}.json").write_text(json.dumps(merged_seed, indent=2))
        vol.commit()
        by_seed[str(sd)] = merged_seed

    tot_cost = sum(float(by_seed[str(sd)]["est_cost_usd"]) for sd in (42, 101, 202))
    out = {
        "stage": "14B_approx_dedup_and_raft_flow",
        "seeds": by_seed,
        "total_est_cost_usd": round(tot_cost, 3),
    }
    (out_vol / "stage14b_dedup_and_flow.json").write_text(json.dumps(out, indent=2))
    vol.commit()
    return out


@app.local_entrypoint()
def main() -> None:
    out = orchestrate_stage14b.remote(steps=3000)
    out_p = Path("results/stage14b_dedup_and_flow.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[Stage 14B] DONE! Total est cost = ${out['total_est_cost_usd']:.3f} (saved {out_p})", flush=True)
