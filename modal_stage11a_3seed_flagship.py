"""Stage 11A (Tier 2a, Est $2.20, Cap $3.50 H100): Full 3-Seed Flagship Rollout Closure
on Already-Trained Stage 8B-v2 + Stage 10 `81.9M` Action-Conditioned DROID Checkpoints!

Pre-registered in `PREREG_STAGE11_3SEED_FLAGSHIP_AND_BAIR.md`:
  - Zero retraining! Evaluates existing `/vol/droid_wm_82m_act_v2/{arm}_82m_act_s3000_seed{42,101,202}.pt`
    across ALL 3 seeds `{42, 101, 202}` and ALL 7 core specs:
      1. `standard_mrope_2tier_w4` (dense)
      2. `standard_mrope_2tier_w4_sink2_w22` (`Sink(2)+W(22)`)
      3. `fox_dekker_2tier_w4` (dense)
      4. `cope_frame_2tier_w4` (dense)
      5. `jacobian_helical_2tier_w4` (dense)
      6. `jacobian_2tier_evict_tau005` (`tau=0.05, W_prot=0`)
      7. `jacobian_2tier_evict_tau0005` (`tau=0.005, W_prot=0`)
  - Exact `stage9d1` `rng=2026` splits:
      * `n=128, K=1` 15 fps (`pf=112, gf=16, T=0.85, p=0.90, base_seed=8000`)
      * `n=32` 5 fps 3.2s Zero-Action `Pause64` (`pf=76, gf=16, base_seed=8300`) at BOTH `T=0.85` AND `T=0.50`
  - Computes:
      * Official StyleGAN-V / VideoGPT / iVideoGPT Kinetics-400 I3D FVD (`flateon/FVD-I3D-torchscript`)
      * Kinetics-400 `R(2+1)D-18` & `R3D-18` FVD + KVD
      * `DINOv2-small` unbiased Appearance `MMD² × 10³`
      * `PSNR`, `Mot-PSNR`, `11×11` Gaussian `SSIM`, `AlexNet LPIPS`
      * Exact (`>=99.9%`) & Near (`>=95%`) freeze counts + per-episode arrays for exact clip-level bootstrap CIs!

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run --detach modal_stage11a_3seed_flagship.py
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

APP_NAME = "helical-mrope-stage11a-3seed-flagship"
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
    max_inputs=1,
    volumes={"/vol": vol},
)
def eval_one_seed(seed: int, steps: int = 3000) -> Dict[str, Any]:
    import sys

    import lpips
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from diffusers import VQModel
    from huggingface_hub import hf_hub_download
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
    cache_path = ckpt_dir / f"stage11a_flagship_seed{seed}_s{steps}.json"

    # Load cached partial/full results so container restarts never waste compute
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        if cached.get("complete", False):
            print(f"[Stage 11A s{seed}] Reusing complete cached result {cache_path.name}", flush=True)
            return cached
        n128_res: Dict[str, Any] = dict(cached.get("n128_T085", {}))
        p64_85_res: Dict[str, Any] = dict(cached.get("pause64_3p2s_T085", {}))
        p64_50_res: Dict[str, Any] = dict(cached.get("pause64_3p2s_T050", {}))
    else:
        n128_res, p64_85_res, p64_50_res = {}, {}, {}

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

    print(f"[Stage 11A s{seed}] Loading VQ-VAE, LPIPS, DINOv2-small, R(2+1)D-18, R3D-18, & Official I3D...", flush=True)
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

    i3d_dir = Path("/vol/fvd_i3d")
    i3d_dir.mkdir(parents=True, exist_ok=True)
    i3d_local = i3d_dir / "i3d_torchscript.pt"
    if not i3d_local.exists():
        dl = hf_hub_download(repo_id="flateon/FVD-I3D-torchscript", filename="i3d_torchscript.pt", cache_dir="/vol/hf_cache")
        i3d_local.write_bytes(Path(dl).read_bytes())
        vol.commit()
    i3d_model = torch.jit.load(str(i3d_local), map_location=device).eval()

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
    def _extract_video_feats(imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(r2plus1d (B,512), r3d (B,512), i3d_official (B,400))` on CPU."""
        B, F_len, C, H, W = imgs.shape
        f1_l, f2_l, f3_l = [], [], []
        for s in range(0, B, 16):
            ch = imgs[s : s + 16].to(device=device, dtype=torch.float32)  # (b, F, 3, H, W) in [0, 1]
            b_n = ch.shape[0]
            ch_112 = F.interpolate(ch.reshape(b_n * F_len, C, H, W), size=(112, 112), mode="bilinear", align_corners=False)
            vid_112 = (ch_112.view(b_n, F_len, C, 112, 112).permute(0, 2, 1, 3, 4) - k400_mean) / k400_std
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                f1_l.append(r2p1d(vid_112).float().cpu())
                f2_l.append(r3d(vid_112).float().cpu())
            # Official StyleGAN-V / VideoGPT / iVideoGPT I3D: input [0, 255], (B, C, T, H, W), fp32
            vid_255 = ch.permute(0, 2, 1, 3, 4).contiguous() * 255.0
            f3_l.append(i3d_model(vid_255, rescale=True, resize=True, return_features=True).float().cpu())
        return torch.cat(f1_l, dim=0), torch.cat(f2_l, dim=0), torch.cat(f3_l, dim=0)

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
        p = ckpt_dir / f"{arm}_82m_act_s{steps}_seed{seed}.pt"
        assert p.exists(), f"Missing checkpoint {p}"
        sd = torch.load(p, map_location="cpu", weights_only=False)["model"]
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
        tot_live_kv = 0.0
        tot_dense_kv = 0.0
        for s in range(0, gt_seq.shape[0], chunk_bs):
            e = min(gt_seq.shape[0], s + chunk_bs)
            n_ch = e - s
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
            tot_live_kv += float(st["mean_live_kv_tokens"]) * float(n_ch)
            tot_dense_kv += float(st["dense_tokens"]) * float(n_ch)
        return torch.cat(outs, dim=0), (tot_live_kv / max(1.0, tot_dense_kv))

    # Exact Stage 8B-v2 / 9D-1 `rng=2026` episode sets
    val_160 = [e for e in index["episodes"] if e["is_val"] and e["length"] >= 160]
    perm = np.random.default_rng(2026).permutation(len(val_160))
    eps_128 = [val_160[int(i)] for i in perm[:128]]
    ref_128 = [val_160[int(i)] for i in perm[128:256]]
    eps_32 = eps_128[:32]

    n128_tok, n128_act = _build_clips(eps_128, 128, 1)
    ref128_tok, _ = _build_clips(ref_128, 128, 1)
    gt128_rgb = _decode(n128_tok[:, 112 * 64 :].view(128, 16, 64))
    gt128_prev = _decode(n128_tok[:, 111 * 64 : 112 * 64].view(128, 1, 64))
    ref128_rgb = _decode(ref128_tok[:, 112 * 64 :].view(128, 16, 64))
    ref_r2p1d, ref_r3d, ref_i3d = _extract_video_feats(ref128_rgb)
    gt_r2p1d, gt_r3d, gt_i3d = _extract_video_feats(gt128_rgb)
    ref_dino = _extract_dino_app(ref128_rgb)
    gt_dino = _extract_dino_app(gt128_rgb)

    noise_floor = {
        "real_vs_real_fvd_r2plus1d18": round(_frechet_distance(gt_r2p1d, ref_r2p1d), 3),
        "real_vs_real_fvd_r3d18": round(_frechet_distance(gt_r3d, ref_r3d), 3),
        "real_vs_real_fvd_i3d": round(_frechet_distance(gt_i3d, ref_i3d), 3),
        "real_vs_real_kvd_r2plus1d18_x1e3": round(_unbiased_rbf_mmd2(gt_r2p1d, ref_r2p1d) * 1000.0, 4),
        "real_vs_real_dino_app_mmd2_x1e3": round(_unbiased_rbf_mmd2(gt_dino, ref_dino) * 1000.0, 4),
    }

    f5_40_tok, _ = _build_clips(eps_32, 40, 3)
    f5_40_sts = torch.stack([all_states[e["offset"] : e["offset"] + 39 * 3 + 1 : 3] for e in eps_32], dim=0)
    p64_tok = torch.cat(
        [f5_40_tok[:, : 12 * 64], f5_40_tok[:, 11 * 64 : 12 * 64].repeat(1, 64), f5_40_tok[:, 12 * 64 : 28 * 64]], dim=1
    )
    p64_sts = torch.cat([f5_40_sts[:, :12, :], f5_40_sts[:, 11:12, :].repeat(1, 64, 1), f5_40_sts[:, 12:28, :]], dim=1)
    p64_act = _build_act(p64_sts)

    gt_p64_rgb = _decode(p64_tok[:, 76 * 64 :].view(32, 16, 64))
    gt_p64_prev = _decode(p64_tok[:, 75 * 64 : 76 * 64].view(32, 1, 64))
    gt_p64_r2p1d, _, gt_p64_i3d = _extract_video_feats(gt_p64_rgb)

    def _score_set(
        gen_t: torch.Tensor,
        last_prompt_tok: torch.Tensor,
        gt_rgb: torch.Tensor,
        gt_prev: torch.Tensor,
        ref_f1: torch.Tensor,
        ref_i3: torch.Tensor,
        ref_f2: Optional[torch.Tensor] = None,
        ref_d: Optional[torch.Tensor] = None,
        save_ep: bool = True,
    ) -> Dict[str, Any]:
        pred_rgb = _decode(gen_t)
        sq = (pred_rgb - gt_rgb).pow(2)
        psnr_ep = (-10.0 * torch.log10(sq.mean(dim=(2, 3, 4)).clamp(min=1e-8))).mean(dim=1)
        ssim_ep = gaussian_ssim_11x11(pred_rgb, gt_rgb).mean(dim=1)
        lp_ep = _lpips(pred_rgb, gt_rgb).mean(dim=1)
        pix_diff = (gt_rgb - gt_prev).abs().mean(dim=2, keepdim=True)
        mot_m = (pix_diff > 0.05).expand_as(gt_rgb)
        mse_mot = float(sq[mot_m].mean().clamp(min=1e-8).item()) if mot_m.any() else 1e-8
        copy_tok = last_prompt_tok.unsqueeze(1).expand_as(gen_t)
        same_frac = (gen_t == copy_tok).float().mean(dim=(1, 2))
        ex_ep = (same_frac >= 0.999).int()
        nr_ep = (same_frac >= 0.95).int()
        f1, f2, f3 = _extract_video_feats(pred_rgb)
        out: Dict[str, Any] = {
            "psnr": round(float(psnr_ep.mean().item()), 3),
            "psnr_motion": round(float(-10.0 * math.log10(mse_mot)), 3),
            "ssim11": round(float(ssim_ep.mean().item()), 4),
            "lpips": round(float(lp_ep.mean().item()), 4),
            "fvd_r2plus1d18": round(_frechet_distance(f1, ref_f1), 3),
            "fvd_i3d": round(_frechet_distance(f3, ref_i3), 3),
            "kvd_r2plus1d18_x1e3": round(_unbiased_rbf_mmd2(f1, ref_f1) * 1000.0, 4),
            "exact_freeze_cnt": int(ex_ep.sum().item()),
            "near_freeze_cnt": int(nr_ep.sum().item()),
            "mean_static_vs_prompt_pct": round(float(same_frac.mean().item() * 100.0), 2),
        }
        if ref_f2 is not None:
            out["fvd_r3d18"] = round(_frechet_distance(f2, ref_f2), 3)
        if ref_d is not None:
            out["dino_app_mmd2_x1e3"] = round(_unbiased_rbf_mmd2(_extract_dino_app(pred_rgb), ref_d) * 1000.0, 4)
        if save_ep:
            out["psnr_ep"] = [round(float(x), 3) for x in psnr_ep.tolist()]
            out["ssim11_ep"] = [round(float(x), 4) for x in ssim_ep.tolist()]
            out["lpips_ep"] = [round(float(x), 4) for x in lp_ep.tolist()]
            out["exact_freeze_ep"] = [int(x) for x in ex_ep.tolist()]
            out["near_freeze_ep"] = [int(x) for x in nr_ep.tolist()]
        return out

    specs = [
        ("standard_mrope_2tier_w4", "standard_mrope_2tier_w4", None, None),
        ("standard_mrope_2tier_w4_sink2_w22", "standard_mrope_2tier_w4", (2, 22), None),
        ("fox_dekker_2tier_w4", "fox_dekker_2tier_w4", None, None),
        ("cope_frame_2tier_w4", "cope_frame_2tier_w4", None, None),
        ("jacobian_helical_2tier_w4", "jacobian_helical_2tier_w4", None, None),
        ("jacobian_2tier_evict_tau005", "jacobian_helical_2tier_w4", None, 0.05),
        ("jacobian_2tier_evict_tau0005", "jacobian_helical_2tier_w4", None, 0.005),
    ]

    def _flush(complete: bool = False) -> Dict[str, Any]:
        el = time.time() - t0
        payload = {
            "seed": seed,
            "steps": steps,
            "complete": complete,
            "noise_floor": noise_floor,
            "n128_T085": n128_res,
            "pause64_3p2s_T085": p64_85_res,
            "pause64_3p2s_T050": p64_50_res,
            "elapsed_s": round(el, 1),
            "est_cost_usd": round(el * H100_RATE_PER_HR / 3600.0, 3),
        }
        cache_path.write_text(json.dumps(payload, indent=2))
        vol.commit()
        return payload

    loaded_arm: Optional[str] = None
    cur_m: Optional[VideoWorldModel] = None
    for label, ck_arm, sw, ev in specs:
        if label in n128_res and label in p64_85_res and label in p64_50_res:
            print(f"[Stage 11A s{seed}] Reusing cached {label}", flush=True)
            continue
        if loaded_arm != ck_arm:
            if cur_m is not None:
                del cur_m
                gc.collect()
                torch.cuda.empty_cache()
            cur_m = _load_ckpt(ck_arm)
            loaded_arm = ck_arm
        assert cur_m is not None
        cb = 8 if ck_arm == "cope_frame_2tier_w4" else 32

        if label not in n128_res:
            g128, ret128 = _rollout(cur_m, n128_tok, n128_act, 112, 16, sw=sw, ev=ev, temperature=0.85, top_p=0.90, base_seed=8000, chunk_bs=cb)
            sc = _score_set(g128, n128_tok[:, 111 * 64 : 112 * 64], gt128_rgb, gt128_prev, ref_r2p1d, ref_i3d, ref_f2=ref_r3d, ref_d=ref_dino)
            sc["kv_retention_frac"] = round(ret128, 4)
            n128_res[label] = sc
            print(
                f"  [11A s{seed} n128 {label:33s}] FVD_i3d={sc['fvd_i3d']:6.1f} FVD_r2p1d={sc['fvd_r2plus1d18']:5.1f} "
                f"AppMMD={sc['dino_app_mmd2_x1e3']:5.2f} PSNR={sc['psnr']:.2f} Mot={sc['psnr_motion']:.2f}",
                flush=True,
            )

        for t_val, target_d, tag in ((0.85, p64_85_res, "P64-T85"), (0.50, p64_50_res, "P64-T50")):
            if label not in target_d:
                gp, retp = _rollout(cur_m, p64_tok, p64_act, 76, 16, sw=sw, ev=ev, temperature=t_val, top_p=0.90, base_seed=8300, chunk_bs=cb)
                scp = _score_set(gp, p64_tok[:, 75 * 64 : 76 * 64], gt_p64_rgb, gt_p64_prev, gt_p64_r2p1d, gt_p64_i3d)
                scp["kv_retention_frac"] = round(retp, 4)
                target_d[label] = scp
                print(
                    f"  [11A s{seed} {tag} {label:33s}] FVD_i3d={scp['fvd_i3d']:6.1f} FVD_r2p1d={scp['fvd_r2plus1d18']:5.1f} "
                    f"ex={scp['exact_freeze_cnt']:2d}/32 nr={scp['near_freeze_cnt']:2d}/32 KV={retp*100:4.1f}%",
                    flush=True,
                )

        _flush(complete=False)

    return _flush(complete=True)


@app.local_entrypoint()
def main(seeds: str = "42,101,202", steps: int = 3000) -> None:
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    print(f"[Stage 11A] Launching 3-seed flagship evals in parallel for seeds={seed_list}...", flush=True)
    handles = [(sd, eval_one_seed.spawn(seed=sd, steps=steps)) for sd in seed_list]
    by_seed: Dict[str, Any] = {}
    total_cost = 0.0
    for sd, h in handles:
        res = h.get()
        by_seed[str(sd)] = res
        total_cost += float(res.get("est_cost_usd", 0.0))
        print(f"[Stage 11A] Finished seed={sd} (${res.get('est_cost_usd', 0.0):.3f})", flush=True)

    out = {
        "stage": "11A_3seed_flagship_rollouts",
        "seeds": seed_list,
        "steps": steps,
        "by_seed": by_seed,
        "total_est_cost_usd": round(total_cost, 3),
    }
    out_p = Path("results/stage11a_3seed_flagship_rollouts.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[Stage 11A] Saved {out_p} | total_est_cost_usd=${total_cost:.3f}", flush=True)
