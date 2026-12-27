"""Stage 7C — Oracle `YaRN-T` + `berkeley_rpt` Moving Wrist-Camera Rollouts + DROID `82M` Best-of-4 / DINOv2 / JEDi Audit.

Pre-registered in `PREREG_STAGE7_PHASE1_SYSTEMS_AND_GENERALITY.md` Section 3 (Cap: $2.50, expected ~$0.90-$1.40):
  Part 1: Oracle `YaRN-T` temporal-only scaling (`s=3.0` for 3x FPS, `s=6.0` for 144f, + `Pause64` stress test,
          with `apply_mscale` both True & False) on saved `82M` DROID `standard_mrope_w2ruler` & `standard_mrope_2tier_w4`
          checkpoints (local sliding-window rulers kept strictly untouched!).
  Part 2: `berkeley_rpt` moving wrist-camera closed-loop AR rollouts (`n=16` held-out eps, `T=0.85, p=0.90`,
          `fps3x_48to56` & `long_120to128`) across `copy_last_frame`, all 5 converged `1,400`-step arms,
          matched `Sink(2)+W(22)` baselines, and physically compacted `jacobian_2tier_evict_tau005`, reporting
          canonical `11x11` Gaussian SSIM, real AlexNet LPIPS, PSNR (all/motion/static), Sobel sharpness,
          paired win counts, and side-by-side PNG visual strips (`results/rollout_visuals_berkeley_rpt/`).
  Part 3: DROID `82M` `n=32` `16`-frame Best-of-4 (`K=4`, total `n=128` rollouts/arm!) closed-loop audit on
          `long_112to128` (`pf=112, gf=16`) using fast physically compacted decode (`generate_frames_compacted`):
          reports Mean-of-4 & Best-of-4 PSNR/SSIM11/LPIPS, `DINOv2-small` frame-feature cosine similarity &
          temporal motion-delta distance, and unbiased `n=128` JEDi (RBF-kernel DINOv2 MMD^2).

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run modal_stage7c_rollouts_and_yarn.py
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

APP_NAME = "helical-mrope-stage7c-rollouts-yarn"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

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
        "pillow>=10.0.0",
    )
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)


def _unbiased_rbf_mmd2(x: "Any", y: "Any", sigmas: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)) -> float:
    """Multi-scale unbiased RBF-kernel MMD^2 (JEDi on DINOv2 clip embeddings, unbiased at small `n=128`)."""
    import torch

    x = x.float()
    y = y.float()
    # Normalize features by median pairwise distance of real distribution for scale-stable bandwidths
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
        # Unbiased diagonal-free U-statistic
        t_xx = (k_xx.sum() - k_xx.diag().sum()) / max(1, n * (n - 1))
        t_yy = (k_yy.sum() - k_yy.diag().sum()) / max(1, m * (m - 1))
        t_xy = k_xy.mean()
        mmd_sum += float((t_xx + t_yy - 2.0 * t_xy).item())
    return mmd_sum / float(len(sigmas))


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage7c_all() -> Dict[str, Any]:
    import gc
    import sys

    import lpips
    import numpy as np
    import torch
    import torch.nn.functional as F
    from diffusers import VQModel
    from PIL import Image, ImageDraw
    from transformers import AutoImageProcessor, AutoModel

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.video_wm import (
        VideoWorldModel,
        gaussian_ssim_11x11,
        sobel_sharpness,
        strict_mid_reexp_mask,
    )

    t0_all = time.time()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["TORCH_HOME"] = "/vol/torch_cache"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    mgqa.USE_FLEX_ATTENTION = True
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()

    def _load_ckpt(
        ckpt_path: Path,
        arm: str,
        n_layers: int,
        d_model: int,
        n_heads: int,
        n_kv_heads: int = 4,
    ) -> VideoWorldModel:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]
        dff = VideoWorldModel.infer_dff_from_state_dict(sd)
        m = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=n_layers, d_model=d_model, n_heads=n_heads,
            n_kv_heads=n_kv_heads, d_head=64, d_ff=dff, grid_hw=(8, 8), rope_base=10_000.0,
            slot_pool_mode="mean", ruler_window_frames=2,
        )
        m.load_state_dict(sd)
        return m.to(device=device, dtype=torch.bfloat16).eval()

    # =========================================================================
    # PART 1: Oracle `YaRN-T` Temporal-Axis Scaling on Saved 82M DROID Baselines
    # =========================================================================
    print("=== PART 1: Oracle YaRN-T on Saved 82M DROID Baselines ===", flush=True)
    droid_dir = Path("/vol/droid_vq8x8_v1")
    droid_ckpt = Path("/vol/droid_wm_82m_v1")
    droid_idx = json.loads((droid_dir / "index.json").read_text())
    droid_tok = torch.load(droid_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    val_160 = [e for e in droid_idx["episodes"] if e["is_val"] and e["length"] >= 160]
    rng_d = np.random.default_rng(2026)
    perm_d = rng_d.permutation(len(val_160))
    eps_64 = [val_160[int(i)] for i in perm_d[:64]]
    eps_48 = eps_64[:48]

    def _build_clips(ep_list: List[Dict[str, Any]], all_t: torch.Tensor, n_frames: int, stride: int) -> torch.Tensor:
        span = (n_frames - 1) * stride + 1
        return torch.stack([all_t[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0).to(torch.long)

    d_id24 = _build_clips(eps_64, droid_tok, 24, 3)
    d_fps72 = _build_clips(eps_64, droid_tok, 72, 1)
    d_long144 = _build_clips(eps_48, droid_tok, 144, 1)
    d_pause88 = torch.cat([d_id24[:, : 12 * 64], d_id24[:, 11 * 64 : 12 * 64].repeat(1, 64), d_id24[:, 12 * 64 : 24 * 64]], dim=1)
    mid144, non144 = strict_mid_reexp_mask(d_long144, n_frames=144, patches_per_frame=64, min_gap=24, exclude_sink_frames=2)

    @torch.no_grad()
    def _ce_matrix(model: VideoWorldModel, clips: torch.Tensor, n_frames: int, eval_bs: int) -> torch.Tensor:
        N, T = clips.shape
        out = torch.empty((N, T - 1), dtype=torch.float32)
        for s in range(0, N, eval_bs):
            xb = clips[s : s + eval_bs].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = model(xb, n_frames=n_frames, grid_hw=(8, 8))
            ce = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1), reduction="none")
            out[s : s + eval_bs] = ce.view(xb.shape[0], T - 1).cpu()
        return out

    def _summarize_ce(ce_2d: torch.Tensor, clips: torch.Tensor, f_start: int, f_end: int) -> Dict[str, float]:
        N = clips.shape[0]
        F_len = clips.shape[1] // 64
        ce_f = torch.zeros((N, F_len, 64), dtype=torch.float32)
        ce_f.view(N, -1)[:, 1:] = ce_2d
        cf = clips.view(N, F_len, 64)
        ch = torch.zeros((N, F_len, 64), dtype=torch.bool)
        ch[:, 1:, :] = cf[:, 1:, :] != cf[:, :-1, :]
        sl = ce_f[:, f_start:f_end, :]
        ch_sl = ch[:, f_start:f_end, :]
        st_sl = ~ch_sl
        return {
            "overall": round(float(sl.mean().item()), 4),
            "changed": round(float(sl[ch_sl].mean().item()), 4) if ch_sl.any() else 0.0,
            "static": round(float(sl[st_sl].mean().item()), 4) if st_sl.any() else 0.0,
        }

    yarn_results: Dict[str, Any] = {}
    for arm in ("standard_mrope_w2ruler", "standard_mrope_2tier_w4"):
        m = _load_ckpt(droid_ckpt / f"{arm}_82m_s2100.pt", arm, n_layers=12, d_model=768, n_heads=12)
        arm_res: Dict[str, Any] = {}
        for scale, apply_ms in ((1.0, True), (3.0, True), (3.0, False), (6.0, True), (6.0, False)):
            tag = f"s{int(scale)}_ms{int(apply_ms)}" if scale > 1.0 else "base_s1"
            m.set_yarn_t_scale(scale=scale, orig_frames=24, apply_mscale=apply_ms)
            ce_id = _ce_matrix(m, d_id24, 24, eval_bs=16)
            ce_fps = _ce_matrix(m, d_fps72, 72, eval_bs=8)
            ce_144 = _ce_matrix(m, d_long144, 144, eval_bs=4)
            ce_p88 = _ce_matrix(m, d_pause88, 88, eval_bs=8)

            ce_144_f = torch.zeros((d_long144.shape[0], 144, 64), dtype=torch.float32)
            ce_144_f.view(d_long144.shape[0], -1)[:, 1:] = ce_144
            mid_nll = round(float(ce_144_f[mid144].mean().item()), 4)
            non_nll = round(float(ce_144_f[non144].mean().item()), 4)

            p_f76 = _summarize_ce(ce_p88, d_pause88, 76, 77)
            p_post = _summarize_ce(ce_p88, d_pause88, 76, 88)
            id_f12 = _summarize_ce(ce_id, d_id24, 12, 13)
            rec = {
                "id24_f4_24": _summarize_ce(ce_id, d_id24, 4, 24),
                "fps3x_f48_72": _summarize_ce(ce_fps, d_fps72, 48, 72),
                "long144_f96_144": _summarize_ce(ce_144, d_long144, 96, 144),
                "long144_mid_reexp_24plus": mid_nll,
                "long144_non_reexp_ch": non_nll,
                "pause64_f76_all": p_f76["overall"],
                "pause64_f76_delta_vs_id_f12": round(p_f76["overall"] - id_f12["overall"], 4),
                "pause64_post_ch": p_post["changed"],
            }
            arm_res[tag] = rec
            print(
                f"  [YaRN-T {arm:24s} {tag:8s}] ID={rec['id24_f4_24']['overall']:.4f} | "
                f"FPS3x={rec['fps3x_f48_72']['overall']:.4f}/{rec['fps3x_f48_72']['changed']:.4f} | "
                f"144f={rec['long144_f96_144']['overall']:.4f}/{rec['long144_f96_144']['changed']:.4f} "
                f"Mid={mid_nll:.4f} | Pause64 f76={p_f76['overall']:.4f} (d={rec['pause64_f76_delta_vs_id_f12']:+.4f})",
                flush=True,
            )
        yarn_results[arm] = arm_res
        del m
        gc.collect()
        torch.cuda.empty_cache()

    # Load shared VQ-VAE + LPIPS + DINOv2-small ONCE for Parts 2 & 3!
    print("\nLoading VQ-VAE, AlexNet LPIPS, & DINOv2-small...", flush=True)
    vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()
    vq_emb_dim = int(vq.quantize.embedding.weight.shape[1])
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)
    dino_model = AutoModel.from_pretrained("facebook/dinov2-small").to(device=device, dtype=torch.bfloat16).eval()
    for p in dino_model.parameters():
        p.requires_grad_(False)
    dino_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    dino_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def _decode_frames(tok_ids: torch.Tensor) -> torch.Tensor:
        """`(B, F, 64)` -> `(B, F, 3, 128, 128)` float32 in `[0, 1]` on CPU."""
        B, F_len, _ = tok_ids.shape
        flat = tok_ids.reshape(B * F_len, 64).to(device=device, dtype=torch.long)
        imgs = []
        for s in range(0, B * F_len, 64):
            chunk = flat[s : s + 64]
            nb = chunk.shape[0]
            dec = vq.decode(chunk.reshape(-1), force_not_quantize=True, shape=(nb, 8, 8, vq_emb_dim)).sample.float()
            imgs.append(((dec.clamp(-1, 1) + 1.0) * 0.5).cpu())
        return torch.cat(imgs, dim=0).view(B, F_len, 3, 128, 128)

    @torch.no_grad()
    def _compute_lpips(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        B, F_len, C, H, W = pred.shape
        p_flat = (pred.reshape(B * F_len, C, H, W) * 2.0 - 1.0).to(device)
        g_flat = (gt.reshape(B * F_len, C, H, W) * 2.0 - 1.0).to(device)
        outs = []
        for s in range(0, B * F_len, 64):
            outs.append(lpips_fn(p_flat[s : s + 64], g_flat[s : s + 64]).reshape(-1).cpu())
        return torch.cat(outs, dim=0).view(B, F_len)

    @torch.no_grad()
    def _extract_dinov2_feats(imgs: torch.Tensor) -> torch.Tensor:
        """`(B, F, 3, 128, 128)` in `[0, 1]` -> `(B, F, 384)` L2-normalized CLS embeddings on CPU."""
        B, F_len, C, H, W = imgs.shape
        flat = imgs.reshape(B * F_len, C, H, W)
        outs = []
        for s in range(0, B * F_len, 64):
            ch = flat[s : s + 64].to(device=device, dtype=torch.float32)
            ch = F.interpolate(ch, size=(224, 224), mode="bilinear", align_corners=False)
            ch = ((ch - dino_mean) / dino_std).to(torch.bfloat16)
            cls_tok = dino_model(pixel_values=ch).last_hidden_state[:, 0, :].float()
            outs.append(F.normalize(cls_tok, dim=-1).cpu())
        return torch.cat(outs, dim=0).view(B, F_len, -1)

    @torch.no_grad()
    def _run_rollout_compacted(
        model: VideoWorldModel,
        gt_seq: torch.Tensor,
        prompt_frames: int,
        gen_frames: int,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        temperature: float = 0.85,
        top_p: float = 0.90,
        base_seed: int = 2026,
        chunk_bs: int = 16,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        B_tot = gt_seq.shape[0]
        outs = []
        last_stats: Dict[str, Any] = {}
        for s in range(0, B_tot, chunk_bs):
            e = min(B_tot, s + chunk_bs)
            pr = gt_seq[s:e, : prompt_frames * 64].to(device=device, dtype=torch.long)
            ep_seeds = [base_seed + idx for idx in range(s, e)]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                g_toks, _, st = model.generate_frames_compacted(
                    pr, prompt_frames=prompt_frames, gen_frames=gen_frames, grid_hw=(8, 8),
                    sink_window_frames=sink_window_frames, evict_gate_threshold=evict_gate_threshold,
                    evict_protect_recent_frames=0, prefill_chunk_frames=32,
                    temperature=temperature, top_p=top_p, episode_seeds=ep_seeds, return_stats=True,
                )
            outs.append(g_toks.cpu())
            last_stats = st
        return torch.cat(outs, dim=0), last_stats

    # =========================================================================
    # PART 2: `berkeley_rpt` Moving Wrist-Camera Closed-Loop Rollouts (n=16)
    # =========================================================================
    print("\n=== PART 2: berkeley_rpt Moving Wrist-Camera Closed-Loop Rollouts (n=16, T=0.85, p=0.90) ===", flush=True)
    brpt_dir = Path("/vol/stage5_berkeley_rpt_vq8x8_v1")
    brpt_ckpt = Path("/vol/stage5_berkeley_rpt_wm30m_v1")
    brpt_idx = json.loads((brpt_dir / "index.json").read_text())
    brpt_tok = torch.load(brpt_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    brpt_val160 = [e for e in brpt_idx["episodes"] if e["is_val"] and e["length"] >= 160]
    rng_b = np.random.default_rng(2026)
    brpt_eps16 = [brpt_val160[int(i)] for i in rng_b.permutation(len(brpt_val160))[:16]]

    brpt_fps56 = _build_clips(brpt_eps16, brpt_tok, 56, 1)
    brpt_long128 = _build_clips(brpt_eps16, brpt_tok, 128, 1)
    brpt_regimes = [
        ("fps3x_48to56", brpt_fps56, 48, 8),
        ("long_120to128", brpt_long128, 120, 8),
    ]
    brpt_gt_rgb: Dict[str, torch.Tensor] = {}
    brpt_gt_prev: Dict[str, torch.Tensor] = {}
    brpt_results: Dict[str, Any] = {"copy_last_frame": {}, "arms": {}}
    brpt_vis_rgb: Dict[str, Dict[str, torch.Tensor]] = {"fps3x_48to56": {}, "long_120to128": {}}

    def _score_brpt(gen_t: torch.Tensor, gt_s: torch.Tensor, rname: str, pf: int, gf: int) -> Tuple[Dict[str, Any], torch.Tensor]:
        pred_rgb = _decode_frames(gen_t)
        gt_rgb = brpt_gt_rgb[rname]
        mse_bf = (pred_rgb - gt_rgb).pow(2).mean(dim=(2, 3, 4)).clamp(min=1e-8)
        psnr_ep = (-10.0 * torch.log10(mse_bf)).mean(dim=1)
        ssim_ep = gaussian_ssim_11x11(pred_rgb, gt_rgb).mean(dim=1)
        lpips_ep = _compute_lpips(pred_rgb, gt_rgb).mean(dim=1)
        sob_p = float(sobel_sharpness(pred_rgb).mean().item())
        sob_g = float(sobel_sharpness(gt_rgb).mean().item())
        pix_diff = (gt_rgb - brpt_gt_prev[rname]).abs().mean(dim=2, keepdim=True)
        mot_m = (pix_diff > 0.05).expand_as(gt_rgb)
        mse_mot = float(((pred_rgb - gt_rgb).pow(2)[mot_m]).mean().clamp(min=1e-8).item()) if mot_m.any() else 1e-8
        return {
            "psnr": round(float(psnr_ep.mean().item()), 3),
            "psnr_ep": [round(float(v), 3) for v in psnr_ep.tolist()],
            "psnr_motion": round(float(-10.0 * math.log10(mse_mot)), 3),
            "ssim11": round(float(ssim_ep.mean().item()), 4),
            "ssim11_ep": [round(float(v), 4) for v in ssim_ep.tolist()],
            "lpips": round(float(lpips_ep.mean().item()), 4),
            "lpips_ep": [round(float(v), 4) for v in lpips_ep.tolist()],
            "sobel_ratio_vs_gt": round(sob_p / max(sob_g, 1e-6), 4),
        }, pred_rgb

    for rname, gt_s, pf, gf in brpt_regimes:
        brpt_gt_rgb[rname] = _decode_frames(gt_s[:, pf * 64 :].view(16, gf, 64))
        brpt_gt_prev[rname] = _decode_frames(gt_s[:, (pf - 1) * 64 : pf * 64].view(16, 1, 64))
        brpt_vis_rgb[rname]["GT"] = brpt_gt_rgb[rname][:4]
        copy_t = gt_s[:, (pf - 1) * 64 : pf * 64].view(16, 1, 64).repeat(1, gf, 1)
        cm, _ = _score_brpt(copy_t, gt_s, rname, pf, gf)
        brpt_results["copy_last_frame"][rname] = cm
        print(f"  [brpt copy_last_frame            {rname:14s}] PSNR={cm['psnr']:.2f} SSIM11={cm['ssim11']:.4f} LPIPS={cm['lpips']:.4f}", flush=True)

    brpt_specs = [
        ("standard_mrope_w2ruler", "standard_mrope_w2ruler", None, None),
        ("standard_mrope_w2ruler_sink2_w22", "standard_mrope_w2ruler", (2, 22), None),
        ("standard_mrope_2tier_w4", "standard_mrope_2tier_w4", None, None),
        ("standard_mrope_2tier_w4_sink2_w22", "standard_mrope_2tier_w4", (2, 22), None),
        ("hope_hybrid_t_w2ruler", "hope_hybrid_t_w2ruler", None, None),
        ("hope_hybrid_t_w2ruler_sink2_w22", "hope_hybrid_t_w2ruler", (2, 22), None),
        ("naive_helical_mean_rot", "naive_helical_mean_rot", None, None),
        ("jacobian_helical_2tier_w4", "jacobian_helical_2tier_w4", None, None),
        ("jacobian_2tier_evict_tau005", "jacobian_helical_2tier_w4", None, 0.05),
    ]
    loaded_brpt_arm: Optional[str] = None
    cur_m: Optional[VideoWorldModel] = None
    for label, ck_arm, sw, ev in brpt_specs:
        if loaded_brpt_arm != ck_arm:
            if cur_m is not None:
                del cur_m
                gc.collect()
                torch.cuda.empty_cache()
            cur_m = _load_ckpt(brpt_ckpt / f"{ck_arm}_s1400_seed42.pt", ck_arm, n_layers=8, d_model=512, n_heads=8)
            loaded_brpt_arm = ck_arm
        assert cur_m is not None
        brpt_results["arms"][label] = {}
        for rname, gt_s, pf, gf in brpt_regimes:
            gen_t, st = _run_rollout_compacted(
                cur_m, gt_s, pf, gf, sink_window_frames=sw, evict_gate_threshold=ev,
                temperature=0.85, top_p=0.90, base_seed=3000, chunk_bs=16,
            )
            sc, prgb = _score_brpt(gen_t, gt_s, rname, pf, gf)
            sc["kv_retention_frac"] = round(float(st["kv_retention_frac"]), 4)
            brpt_results["arms"][label][rname] = sc
            if label in ("standard_mrope_w2ruler", "standard_mrope_2tier_w4", "standard_mrope_2tier_w4_sink2_w22", "jacobian_helical_2tier_w4", "jacobian_2tier_evict_tau005"):
                brpt_vis_rgb[rname][label] = prgb[:4]
            print(
                f"  [brpt {label:33s} {rname:14s}] PSNR={sc['psnr']:.2f} SSIM11={sc['ssim11']:.4f} "
                f"LPIPS={sc['lpips']:.4f} ret={sc['kv_retention_frac']*100:.1f}%",
                flush=True,
            )
    if cur_m is not None:
        del cur_m
        gc.collect()
        torch.cuda.empty_cache()

    # Paired win-rate table on berkeley_rpt long_120to128
    def _wins(a_ep: List[float], b_ep: List[float], higher_better: bool = True) -> int:
        return sum(1 for x, y in zip(a_ep, b_ep) if (x > y if higher_better else x < y))

    brpt_wins = {}
    for cmp_arm in ("jacobian_helical_2tier_w4", "jacobian_2tier_evict_tau005", "naive_helical_mean_rot"):
        brpt_wins[cmp_arm] = {}
        for base_a in ("standard_mrope_w2ruler", "standard_mrope_2tier_w4", "hope_hybrid_t_w2ruler"):
            a_r = brpt_results["arms"][cmp_arm]["long_120to128"]
            b_r = brpt_results["arms"][base_a]["long_120to128"]
            brpt_wins[cmp_arm][f"vs_{base_a}"] = {
                "psnr_wins_of_16": _wins(a_r["psnr_ep"], b_r["psnr_ep"], True),
                "ssim11_wins_of_16": _wins(a_r["ssim11_ep"], b_r["ssim11_ep"], True),
                "lpips_wins_of_16": _wins(a_r["lpips_ep"], b_r["lpips_ep"], False),
            }
    brpt_results["paired_wins_long_120to128"] = brpt_wins

    # Render side-by-side PNG strips for berkeley_rpt long_120to128 (4 episodes)
    png_strips: Dict[str, bytes] = {}
    row_order = [
        ("GT", "GT"),
        ("w2ruler (dense)", "standard_mrope_w2ruler"),
        ("2tier_w4 (dense)", "standard_mrope_2tier_w4"),
        ("2tier+Sink+W", "standard_mrope_2tier_w4_sink2_w22"),
        ("Jac-2tier (dense)", "jacobian_helical_2tier_w4"),
        ("Jac-2tier (evict)", "jacobian_2tier_evict_tau005"),
    ]
    for ep_i in range(4):
        cell, pad, lbl_w = 128, 4, 150
        n_cols = 8
        n_rows = len(row_order)
        canvas = Image.new("RGB", (lbl_w + n_cols * (cell + pad), n_rows * (cell + pad) + 24), (20, 20, 20))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 4), f"berkeley_rpt Moving Wrist-Cam long_120to128 (ep {ep_i}, T=0.85, p=0.90)", fill=(240, 240, 240))
        for ri, (rlabel, rkey) in enumerate(row_order):
            y0 = 24 + ri * (cell + pad)
            draw.text((8, y0 + 52), rlabel, fill=(235, 235, 235))
            frames_t = brpt_vis_rgb["long_120to128"][rkey][ep_i]  # (8, 3, 128, 128)
            for ci in range(n_cols):
                arr = (frames_t[ci].permute(1, 2, 0).clamp(0, 1).numpy() * 255.0).astype(np.uint8)
                canvas.paste(Image.fromarray(arr), (lbl_w + ci * (cell + pad), y0))
        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        png_strips[f"berkeley_rpt_long120to128_ep{ep_i}.png"] = buf.getvalue()

    # =========================================================================
    # PART 3: DROID 82M n=32 16-Frame Best-of-4 + DINOv2 + Unbiased n=128 JEDi
    # =========================================================================
    print("\n=== PART 3: DROID 82M n=32 16-Frame Best-of-4 + DINOv2 + n=128 JEDi (long_112to128) ===", flush=True)
    eps_32 = eps_64[:32]
    d_roll32 = _build_clips(eps_32, droid_tok, 128, 1)  # pf=112, gf=16!
    pf3, gf3, K_samp = 112, 16, 4
    gt3_rgb = _decode_frames(d_roll32[:, pf3 * 64 :].view(32, gf3, 64))
    gt3_dino = _extract_dinov2_feats(gt3_rgb)  # (32, 16, 384)
    # Also extract real clip-level DINOv2 distributions across 128 real held-out 16f clips (for n=128 JEDi reference!)
    val_all_long = [e for e in val_160 if e["length"] >= 128]
    ref_128_clips = []
    rng_ref = np.random.default_rng(777)
    for e in [val_all_long[int(i)] for i in rng_ref.permutation(len(val_all_long))[:128]]:
        st_f = min(112, e["length"] - 16)
        ref_128_clips.append(droid_tok[e["offset"] + st_f : e["offset"] + st_f + 16].reshape(16, 64))
    ref128_rgb = _decode_frames(torch.stack(ref_128_clips, dim=0).to(torch.long))
    ref128_dino = _extract_dinov2_feats(ref128_rgb)  # (128, 16, 384)
    # Clip-level embedding: [mean_frame_feat, mean_motion_delta_feat] -> 768-d spatiotemporal DINOv2 descriptor for JEDi!
    def _clip_jedi_emb(f_dino: torch.Tensor) -> torch.Tensor:
        mean_f = f_dino.mean(dim=1)  # (N, 384)
        mot_f = (f_dino[:, 1:] - f_dino[:, :-1]).mean(dim=1) * 4.0  # (N, 384) temporal dynamics
        return torch.cat([mean_f, mot_f], dim=-1)

    ref128_clip_emb = _clip_jedi_emb(ref128_dino)
    # Ground-truth motion deltas for paired temporal dynamics comparison
    gt3_mot = gt3_dino[:, 1:] - gt3_dino[:, :-1]  # (32, 15, 384)

    droid_p3_specs = [
        ("standard_mrope_w2ruler", "standard_mrope_w2ruler", None, None),
        ("standard_mrope_2tier_w4", "standard_mrope_2tier_w4", None, None),
        ("standard_mrope_2tier_w4_sink2_w22", "standard_mrope_2tier_w4", (2, 22), None),
        ("hope_hybrid_t_w2ruler", "hope_hybrid_t_w2ruler", None, None),
        ("naive_helical_mean_rot", "naive_helical_mean_rot", None, None),
        ("jacobian_helical_2tier_w4", "jacobian_helical_2tier_w4", None, None),
        ("jacobian_2tier_evict_tau005", "jacobian_helical_2tier_w4", None, 0.05),
    ]

    # Copy-last-frame anchor on 16-frame horizon
    copy3_tok = d_roll32[:, (pf3 - 1) * 64 : pf3 * 64].view(32, 1, 64).repeat(1, gf3, 1)
    copy3_rgb = _decode_frames(copy3_tok)
    copy3_dino = _extract_dinov2_feats(copy3_rgb)
    copy3_mse = (copy3_rgb - gt3_rgb).pow(2).mean(dim=(2, 3, 4)).clamp(min=1e-8)
    copy3_psnr = float((-10.0 * torch.log10(copy3_mse)).mean().item())
    copy3_ssim = float(gaussian_ssim_11x11(copy3_rgb, gt3_rgb).mean().item())
    copy3_lpips = float(_compute_lpips(copy3_rgb, gt3_rgb).mean().item())
    copy3_cos = float((copy3_dino * gt3_dino).sum(dim=-1).mean().item())
    copy3_jedi = _unbiased_rbf_mmd2(_clip_jedi_emb(copy3_dino.repeat(4, 1, 1)), ref128_clip_emb)

    droid_p3: Dict[str, Any] = {
        "n_episodes": 32,
        "gen_frames": gf3,
        "prompt_frames": pf3,
        "K_samples": K_samp,
        "n_jedi_clips": 32 * K_samp,
        "copy_last_frame": {
            "psnr": round(copy3_psnr, 3),
            "ssim11": round(copy3_ssim, 4),
            "lpips": round(copy3_lpips, 4),
            "dinov2_cos": round(copy3_cos, 4),
            "jedi_mmd2_x1e3": round(copy3_jedi * 1000.0, 4),
        },
        "arms": {},
    }
    print(f"  [DROID 16f copy_last_frame] PSNR={copy3_psnr:.2f} SSIM11={copy3_ssim:.4f} LPIPS={copy3_lpips:.4f} DINO={copy3_cos:.4f} JEDi*1e3={copy3_jedi*1000:.3f}", flush=True)

    loaded_d_arm: Optional[str] = None
    cur_dm: Optional[VideoWorldModel] = None
    for label, ck_arm, sw, ev in droid_p3_specs:
        if loaded_d_arm != ck_arm:
            if cur_dm is not None:
                del cur_dm
                gc.collect()
                torch.cuda.empty_cache()
            cur_dm = _load_ckpt(droid_ckpt / f"{ck_arm}_82m_s2100.pt", ck_arm, n_layers=12, d_model=768, n_heads=12)
            loaded_d_arm = ck_arm
        assert cur_dm is not None

        # K=4 independent rollouts of 32 episodes (chunk_bs=32 -> 4 fast passes = 128 total 16f clips!)
        psnr_k, ssim_k, lpips_k, dino_cos_k, dino_mot_k = [], [], [], [], []
        all_128_clip_embs = []
        last_ret = 1.0
        for ki in range(K_samp):
            gen_t, st = _run_rollout_compacted(
                cur_dm, d_roll32, pf3, gf3, sink_window_frames=sw, evict_gate_threshold=ev,
                temperature=0.85, top_p=0.90, base_seed=5000 + ki * 100, chunk_bs=32,
            )
            last_ret = float(st["kv_retention_frac"])
            pred_rgb = _decode_frames(gen_t)
            mse_bf = (pred_rgb - gt3_rgb).pow(2).mean(dim=(2, 3, 4)).clamp(min=1e-8)
            psnr_ep = (-10.0 * torch.log10(mse_bf)).mean(dim=1)  # (32,)
            ssim_ep = gaussian_ssim_11x11(pred_rgb, gt3_rgb).mean(dim=1)
            lpips_ep = _compute_lpips(pred_rgb, gt3_rgb).mean(dim=1)
            pred_dino = _extract_dinov2_feats(pred_rgb)  # (32, 16, 384)
            dcos_ep = (pred_dino * gt3_dino).sum(dim=-1).mean(dim=1)
            pmot = pred_dino[:, 1:] - pred_dino[:, :-1]
            dmot_ep = (pmot - gt3_mot).pow(2).sum(dim=-1).sqrt().mean(dim=1)  # L2 motion-delta error

            psnr_k.append(psnr_ep)
            ssim_k.append(ssim_ep)
            lpips_k.append(lpips_ep)
            dino_cos_k.append(dcos_ep)
            dino_mot_k.append(dmot_ep)
            all_128_clip_embs.append(_clip_jedi_emb(pred_dino))

        psnr_mat = torch.stack(psnr_k, dim=0)       # (4, 32)
        ssim_mat = torch.stack(ssim_k, dim=0)       # (4, 32)
        lpips_mat = torch.stack(lpips_k, dim=0)     # (4, 32)
        dcos_mat = torch.stack(dino_cos_k, dim=0)   # (4, 32)
        dmot_mat = torch.stack(dino_mot_k, dim=0)   # (4, 32)
        jedi_val = _unbiased_rbf_mmd2(torch.cat(all_128_clip_embs, dim=0), ref128_clip_emb)

        rec3 = {
            "mean4_psnr": round(float(psnr_mat.mean().item()), 3),
            "best4_psnr": round(float(psnr_mat.max(dim=0).values.mean().item()), 3),
            "mean4_ssim11": round(float(ssim_mat.mean().item()), 4),
            "best4_ssim11": round(float(ssim_mat.max(dim=0).values.mean().item()), 4),
            "mean4_lpips": round(float(lpips_mat.mean().item()), 4),
            "best4_lpips": round(float(lpips_mat.min(dim=0).values.mean().item()), 4),
            "mean4_dinov2_cos": round(float(dcos_mat.mean().item()), 4),
            "best4_dinov2_cos": round(float(dcos_mat.max(dim=0).values.mean().item()), 4),
            "mean4_dinov2_motion_l2": round(float(dmot_mat.mean().item()), 4),
            "jedi_mmd2_n128_x1e3": round(jedi_val * 1000.0, 4),
            "kv_retention_frac": round(last_ret, 4),
            "best4_lpips_ep": [round(float(v), 4) for v in lpips_mat.min(dim=0).values.tolist()],
            "best4_psnr_ep": [round(float(v), 3) for v in psnr_mat.max(dim=0).values.tolist()],
        }
        droid_p3["arms"][label] = rec3
        print(
            f"  [DROID 16f {label:33s}] Best4 PSNR={rec3['best4_psnr']:.2f} SSIM11={rec3['best4_ssim11']:.4f} "
            f"LPIPS={rec3['best4_lpips']:.4f} DINO={rec3['best4_dinov2_cos']:.4f} MotL2={rec3['mean4_dinov2_motion_l2']:.4f} "
            f"JEDi*1e3={rec3['jedi_mmd2_n128_x1e3']:.3f} ret={last_ret*100:.1f}%",
            flush=True,
        )

    elapsed_s = time.time() - t0_all
    est_cost = elapsed_s / 3600.0 * H100_RATE_PER_HR
    print(f"\n[Stage 7C DONE] elapsed={elapsed_s:.1f}s (~${est_cost:.3f})", flush=True)
    return {
        "part1_oracle_yarn_t_82m_droid": yarn_results,
        "part2_berkeley_rpt_moving_cam_rollouts": brpt_results,
        "part3_droid_82m_16f_bestof4_dinov2_jedi": droid_p3,
        "png_strips": png_strips,
        "elapsed_s": round(elapsed_s, 1),
        "est_cost_usd": round(est_cost, 3),
    }


@app.local_entrypoint()
def main() -> None:
    res = run_stage7c_all.remote()
    strips = res.pop("png_strips", {})
    vis_dir = Path("results/rollout_visuals_berkeley_rpt")
    vis_dir.mkdir(parents=True, exist_ok=True)
    for fname, data in strips.items():
        (vis_dir / fname).write_bytes(data)
    out_p = Path("results/stage7c_rollouts_and_yarn.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved {out_p} + {len(strips)} PNGs in {vis_dir} | cost=${res['est_cost_usd']}")
