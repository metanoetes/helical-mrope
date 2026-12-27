"""Stage 9D-2 (Est $0.85, Cap $1.20 H100): Trained `197M d_head=128` Closed-Loop Rollouts (Canonical 3D FVD
+ `DINOv2 AppMMD²` + `5fps 3.2s Pause64`) AND Real Trained-Weight `197M` Inductor+CUDAGraph Decode Roofline!

Pre-registered in `PREREG_STAGE9_PHASE3_SCALING_AND_HIGHRES.md` Section 5 (Gate #9 approved):
  - Uses REAL trained Stage 9A `197M d_head=128` (`s3500`) checkpoints at `/vol/droid_wm_197m_act_v1/`!
  - Part 1: `n=128, K=1` `long_112to128` (`pf=112, gf=16, T=0.50, p=0.90` + `T=0.85` FVD check) AND
    `n=32` `5fps 3.2s` Zero-Action `Pause64` (`pf=76, gf=16, T=0.85`) across `copy_last_frame`, `197M w2ruler`,
    `197M 2tier_w4`, `197M 2tier_w4+Sink(2)+W(22)`, `197M naive_helical`, `197M jac_2tier (dense)`,
    `197M jac_2tier_evict_tau005`, and `197M jac_2tier_evict_tau0005`.
  - Part 2: Real trained-weight `197M d_head=128` Inductor-fused manual `CUDAGraph` `T=1` decode roofline
    (`B=16, pf=512/1024` contiguous & simulated-paged + `B=1, pf=1024`) comparing trained `2tier_w4` vs
    trained `jac_2tier_evict_tau005` — completely eliminating Stage 7A's untrained-`197M`-weights footnote!

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run --detach modal_stage9d2_197m_closure.py
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage9d2-197m-closure"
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

    x, y = x.float(), y.float()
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
        mmd_sum += float((t_xx + t_yy - 2.0 * k_xy.mean()).item())
    return mmd_sum / float(len(sigmas))


@app.function(
    image=eval_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage9d2_197m_closure(steps: int = 3500) -> Dict[str, Any]:
    import gc
    import sys

    import lpips
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from diffusers import VQModel
    from torchvision.models.video import R2Plus1D_18_Weights, R3D_18_Weights, r2plus1d_18, r3d_18
    from transformers import AutoModel

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.mrope_gqa import _apply_rotary_interleaved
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
    ckpt_dir = Path("/vol/droid_wm_197m_act_v1")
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

    def _build_clips(ep_list: List[Dict[str, Any]], nf: int, stride: int) -> Tuple[torch.Tensor, torch.Tensor]:
        span = (nf - 1) * stride + 1
        toks = torch.stack([all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0).to(torch.long)
        sts = torch.stack([all_states[e["offset"] : e["offset"] + span : stride] for e in ep_list], dim=0)
        return toks, _build_act(sts)

    def _load_197m(arm: str) -> VideoWorldModel:
        sd = torch.load(ckpt_dir / f"{arm}_197m_act_s{steps}_seed42.pt", map_location="cpu", weights_only=False)["model"]
        dff = VideoWorldModel.infer_dff_from_state_dict(sd)
        m = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=16, d_model=1024, n_heads=8, n_kv_heads=4,
            d_head=128, d_ff=dff, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
            ruler_window_frames=2, action_dim=16,
        )
        m.load_state_dict(sd)
        if arm.startswith("jacobian_"):
            m.set_jacobian_eps(1e-4)
        return m.to(device=device, dtype=torch.bfloat16).eval()

    # =========================================================================
    # PART 1: Trained 197M Closed-Loop Rollouts (n=128 3D FVD + Pause64 3.2s)
    # =========================================================================
    print("=== PART 1: Trained 197M d_head=128 Rollouts & Canonical 3D FVD ===", flush=True)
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
    def _extract_3d(imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, F_len, C, H, W = imgs.shape
        f1_l, f2_l = [], []
        for s in range(0, B, 16):
            ch = imgs[s : s + 16].to(device=device, dtype=torch.float32)
            bn = ch.shape[0]
            ch112 = F.interpolate(ch.reshape(bn * F_len, C, H, W), size=(112, 112), mode="bilinear", align_corners=False)
            vid = (ch112.view(bn, F_len, C, 112, 112).permute(0, 2, 1, 3, 4) - k400_mean) / k400_std
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                f1_l.append(r2p1d(vid).float().cpu())
                f2_l.append(r3d(vid).float().cpu())
        return torch.cat(f1_l, dim=0), torch.cat(f2_l, dim=0)

    @torch.no_grad()
    def _extract_dino(imgs: torch.Tensor) -> torch.Tensor:
        B, F_len, C, H, W = imgs.shape
        flat = imgs.reshape(B * F_len, C, H, W)
        outs = []
        for s in range(0, B * F_len, 64):
            ch = F.interpolate(flat[s : s + 64].to(device=device, dtype=torch.float32), size=(224, 224), mode="bilinear", align_corners=False)
            ch = ((ch - dino_mean) / dino_std).to(torch.bfloat16)
            outs.append(F.normalize(dino(pixel_values=ch).last_hidden_state[:, 0, :].float(), dim=-1).cpu())
        return torch.cat(outs, dim=0).view(B, F_len, -1).mean(dim=1)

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
    ref_r2p1d, ref_r3d = _extract_3d(ref128_rgb)
    ref_dino = _extract_dino(ref128_rgb)

    f5_40_tok, _ = _build_clips(eps_32, 40, 3)
    f5_40_sts = torch.stack([all_states[e["offset"] : e["offset"] + 39 * 3 + 1 : 3] for e in eps_32], dim=0)
    p64_tok = torch.cat([f5_40_tok[:, : 12 * 64], f5_40_tok[:, 11 * 64 : 12 * 64].repeat(1, 64), f5_40_tok[:, 12 * 64 : 28 * 64]], dim=1)
    p64_sts = torch.cat([f5_40_sts[:, :12, :], f5_40_sts[:, 11:12, :].repeat(1, 64, 1), f5_40_sts[:, 12:28, :]], dim=1)
    p64_act = _build_act(p64_sts)
    gt_p64_rgb = _decode(p64_tok[:, 76 * 64 :].view(32, 16, 64))
    gt_p64_prev = _decode(p64_tok[:, 75 * 64 : 76 * 64].view(32, 1, 64))
    gt_p64_r2p1d, _ = _extract_3d(gt_p64_rgb)

    @torch.no_grad()
    def _rollout(m: VideoWorldModel, gt_s: torch.Tensor, act_s: torch.Tensor, pf: int, gf: int, sw=None, ev=None, temp: float = 0.85, base_seed: int = 8000, chunk_bs: int = 32) -> Tuple[torch.Tensor, float]:
        outs, ret = [], 1.0
        for s in range(0, gt_s.shape[0], chunk_bs):
            e = min(gt_s.shape[0], s + chunk_bs)
            pr = gt_s[s:e, : pf * 64].to(device=device, dtype=torch.long)
            ab = act_s[s:e, : pf + gf, :].to(device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gtok, _, st = m.generate_frames_compacted(
                    pr, prompt_frames=pf, gen_frames=gf, grid_hw=(8, 8),
                    sink_window_frames=sw, evict_gate_threshold=ev, evict_protect_recent_frames=0,
                    prefill_chunk_frames=32, temperature=temp, top_p=0.90,
                    episode_seeds=[base_seed + i for i in range(s, e)], return_stats=True, action_cond=ab,
                )
            outs.append(gtok.cpu())
            ret = float(st["kv_retention_frac"])
        return torch.cat(outs, dim=0), ret

    def _score(gen_t: torch.Tensor, last_pt: torch.Tensor, gt_rgb: torch.Tensor, gt_prev: torch.Tensor, rf1: torch.Tensor, rf2=None, rd=None) -> Dict[str, Any]:
        pred_rgb = _decode(gen_t)
        sq = (pred_rgb - gt_rgb).pow(2)
        psnr_ep = (-10.0 * torch.log10(sq.mean(dim=(2, 3, 4)).clamp(min=1e-8))).mean(dim=1)
        ssim_ep = gaussian_ssim_11x11(pred_rgb, gt_rgb).mean(dim=1)
        lp_ep = _lpips(pred_rgb, gt_rgb).mean(dim=1)
        mot_m = ((gt_rgb - gt_prev).abs().mean(dim=2, keepdim=True) > 0.05).expand_as(gt_rgb)
        mse_mot = float(sq[mot_m].mean().clamp(min=1e-8).item()) if mot_m.any() else 1e-8
        same_f = (gen_t == last_pt.unsqueeze(1).expand_as(gen_t)).float().mean(dim=(1, 2))
        f1, f2 = _extract_3d(pred_rgb)
        out: Dict[str, Any] = {
            "psnr": round(float(psnr_ep.mean().item()), 3),
            "psnr_motion": round(float(-10.0 * math.log10(mse_mot)), 3),
            "ssim11": round(float(ssim_ep.mean().item()), 4),
            "lpips": round(float(lp_ep.mean().item()), 4),
            "fvd_r2plus1d18": round(_frechet_distance(f1, rf1), 3),
            "exact_freeze_cnt": int((same_f >= 0.999).sum().item()),
            "near_freeze_cnt": int((same_f >= 0.95).sum().item()),
        }
        if rf2 is not None:
            out["fvd_r3d18"] = round(_frechet_distance(f2, rf2), 3)
        if rd is not None:
            out["dino_app_mmd2_x1e3"] = round(_unbiased_rbf_mmd2(_extract_dino(pred_rgb), rd) * 1000.0, 4)
        return out

    specs = [
        ("standard_mrope_w2ruler", "standard_mrope_w2ruler", None, None),
        ("standard_mrope_2tier_w4", "standard_mrope_2tier_w4", None, None),
        ("standard_mrope_2tier_w4_sink2_w22", "standard_mrope_2tier_w4", (2, 22), None),
        ("naive_helical_mean_rot", "naive_helical_mean_rot", None, None),
        ("jacobian_helical_2tier_w4", "jacobian_helical_2tier_w4", None, None),
        ("jacobian_2tier_evict_tau005", "jacobian_helical_2tier_w4", None, 0.05),
        ("jacobian_2tier_evict_tau0005", "jacobian_helical_2tier_w4", None, 0.005),
    ]
    rollout_res: Dict[str, Any] = {"n128_T085": {}, "n128_T050": {}, "pause64_3p2s_T085": {}}
    loaded_a: Optional[str] = None
    cur_m: Optional[VideoWorldModel] = None
    for label, ck_a, sw, ev in specs:
        if loaded_a != ck_a:
            if cur_m is not None:
                del cur_m
                gc.collect()
                torch.cuda.empty_cache()
            cur_m = _load_197m(ck_a)
            loaded_a = ck_a
        assert cur_m is not None
        g85, r85 = _rollout(cur_m, n128_tok, n128_act, 112, 16, sw=sw, ev=ev, temp=0.85, base_seed=8000, chunk_bs=32)
        sc85 = _score(g85, n128_tok[:, 111 * 64 : 112 * 64], gt128_rgb, gt128_prev, ref_r2p1d, ref_r3d, ref_dino)
        sc85["kv_retention_frac"] = round(r85, 4)
        rollout_res["n128_T085"][label] = sc85

        g50, r50 = _rollout(cur_m, n128_tok, n128_act, 112, 16, sw=sw, ev=ev, temp=0.50, base_seed=8100, chunk_bs=32)
        sc50 = _score(g50, n128_tok[:, 111 * 64 : 112 * 64], gt128_rgb, gt128_prev, ref_r2p1d, ref_r3d, ref_dino)
        sc50["kv_retention_frac"] = round(r50, 4)
        rollout_res["n128_T050"][label] = sc50

        gp, rp = _rollout(cur_m, p64_tok, p64_act, 76, 16, sw=sw, ev=ev, temp=0.85, base_seed=8300, chunk_bs=32)
        scp = _score(gp, p64_tok[:, 75 * 64 : 76 * 64], gt_p64_rgb, gt_p64_prev, gt_p64_r2p1d)
        scp["kv_retention_frac"] = round(rp, 4)
        rollout_res["pause64_3p2s_T085"][label] = scp
        print(
            f"  [197M {label:33s}] T0.85 FVD={sc85['fvd_r2plus1d18']:5.1f} App={sc85['dino_app_mmd2_x1e3']:5.2f} Mot={sc85['psnr_motion']:.2f} | "
            f"T0.50 PSNR={sc50['psnr']:.2f} FVD={sc50['fvd_r2plus1d18']:5.1f} | "
            f"P64-3.2s FVD={scp['fvd_r2plus1d18']:5.1f} Mot={scp['psnr_motion']:.2f} frz={scp['exact_freeze_cnt']:2d}/32 ret={rp*100:.1f}%",
            flush=True,
        )
    if cur_m is not None:
        del cur_m
    del vq, lpips_fn, dino, r2p1d, r3d
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: REAL Trained-Weight 197M d_head=128 Inductor+CUDAGraph Roofline!
    # =========================================================================
    print("\n=== PART 2: Real Trained-Weight 197M Inductor+CUDAGraph Decode Roofline ===", flush=True)
    # Build tiled real DROID prompts of length 512f and 1024f (B=16)
    def _make_prompt_and_act(B: int, pf: int) -> Tuple[torch.Tensor, torch.Tensor]:
        t_rows, a_rows = [], []
        for bi in range(B):
            e = eps_128[bi]
            tk_ep = all_tokens[e["offset"] : e["offset"] + e["length"]]
            st_ep = all_states[e["offset"] : e["offset"] + e["length"]]
            reps = (pf + e["length"] - 1) // e["length"]
            tk_l = tk_ep.repeat(reps, 1)[:pf].reshape(-1)
            st_l = st_ep.repeat(reps, 1)[: pf + 2]
            t_rows.append(tk_l)
            a_rows.append(st_l)
        return torch.stack(t_rows, dim=0).to(device=device, dtype=torch.long), _build_act(torch.stack(a_rows, dim=0)).to(device=device)

    def _bench_197m_inductor_cg(model: VideoWorldModel, B: int, pf: int, evict_thr: Optional[float], use_paged_sim: bool) -> Dict[str, Any]:
        gc.collect()
        torch.cuda.empty_cache()
        torch._dynamo.reset()
        pr, ab = _make_prompt_and_act(B, pf)
        P = 64
        with torch.no_grad():
            last_lg, cache = model.prefill_compacted_cache(
                pr, prompt_frames=pf, evict_gate_threshold=evict_thr, evict_protect_recent_frames=0,
                prefill_chunk_frames=16, gen_frames_hint=2, action_cond=ab,
            )
            stats_post = model.kv_cache_stats(cache)
            is_hel = cache["layers"][0]["kind"] == "helical"
            n_L = len(model.blocks)
            mem_ks, mem_vs, rul_ks, rul_vs = [], [], [], []
            emas, clks, taus, kaps, flrs, jacbs = [], [], [], [], [], []
            for st in cache["layers"]:
                if is_hel:
                    l_len = max(int(round(float(mg["L_arch_t"].float().mean().item()))) for mg in st["mem_groups"]) if (use_paged_sim and evict_thr is not None) else max(int(mg["L_max"]) for mg in st["mem_groups"])
                    static_l = l_len + P
                    n_m = len(st["mem_groups"])
                    D_h = int(st["mem_groups"][0]["k"].shape[-1])
                    dt_k = st["mem_groups"][0]["k"].dtype
                    km_p, vm_p = VideoWorldModel._alloc_dekker_kv(B, n_m, static_l, D_h, device, dt_k)
                    for hk, mg in enumerate(st["mem_groups"]):
                        cl = min(int(mg["L_max"]), l_len)
                        if cl > 0:
                            km_p[:, hk : hk + 1, :cl] = mg["k"][:, :, :cl]
                            vm_p[:, hk : hk + 1, :cl] = mg["v"][:, :, :cl]
                    mem_ks.append(km_p)
                    mem_vs.append(vm_p)
                    emas.append(st["ema"].clone())
                    clks.append(st["clock"].clone())
                    taus.append(st["tau"])
                    kaps.append(st["kappa"])
                    flrs.append(st["floors"])
                    jacbs.append(st["jac_betas"])
                else:
                    static_l = int(st["mem_live_tok"]) + 1
                    mem_ks.append(st["mem_k"][:, :, :static_l].contiguous())
                    mem_vs.append(st["mem_v"][:, :, :static_l].contiguous())
                rul_ks.append([rs["k"].contiguous() for rs in st["rulers"]])
                rul_vs.append([rs["v"].contiguous() for rs in st["rulers"]])

            compact_ms = 0.0
            if is_hel and evict_thr is not None:
                for st in cache["layers"]:
                    for mg in st["mem_groups"]:
                        mg["keep_q"].append(torch.rand((B, P), device=device) > 0.89)
                torch.cuda.synchronize()
                cs, ce = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                cs.record()
                for st in cache["layers"]:
                    for mg in st["mem_groups"]:
                        VideoWorldModel._compact_mem_group(mg, n_new_frames=1, P=P, w_prot=0, do_evict=True, tighten_hint=False)
                ce.record()
                torch.cuda.synchronize()
                compact_ms = float(cs.elapsed_time(ce))

            act_step_emb = cache["act_emb_full"][:, pf : pf + 1, :].contiguous()
            del cache, pr, ab
            gc.collect()
            torch.cuda.empty_cache()

            packed_bytes = sum(t.numel() * t.element_size() for s in (mem_ks, mem_vs) for t in s) + sum(
                t.numel() * t.element_size() for lst in (rul_ks, rul_vs) for sub in lst for t in sub
            )
            dense_bytes = int(stats_post["dense_kv_bytes"])
            t_f_c = torch.tensor([float(pf)], device=device, dtype=torch.float32)
            h_p_c = torch.tensor([3.0], device=device, dtype=torch.float32)
            w_p_c = torch.tensor([4.0], device=device, dtype=torch.float32)
            pos_c = torch.tensor([pf * P + 32], device=device, dtype=torch.long)

            @torch.compile
            def _step_ind(tok_in: torch.Tensor) -> torch.Tensor:
                xt = model.tok_emb(tok_in).unsqueeze(1) + act_step_emb
                for li in range(n_L):
                    blk = model.blocks[li]
                    h_in = blk.norm1(xt)
                    attn = blk.attn
                    G = attn.gqa_groups
                    if is_hel:
                        q_raw, k_raw, v_raw, u_tok = attn._project_qkvu(h_in)
                        u_p = F.normalize(u_tok.reshape(B, attn.n_kv_heads, attn.d_gate).float(), p=2.0, dim=-1, eps=1e-8)
                        s_prev_p = emas[li][:, :, 0, :]
                        s_norm_p = torch.sqrt(s_prev_p.pow(2).sum(dim=-1) + 1e-6)
                        nu_p = (1.0 - (u_p * s_prev_p).sum(dim=-1) / s_norm_p).clamp(min=0.0, max=2.0)
                        g_p = flrs[li] + (1.0 - flrs[li]) * torch.tanh(kaps[li] * F.relu(nu_p - taus[li]))
                        jb = jacbs[li] * torch.log(g_p.unsqueeze(-1).clamp(min=0.0) + attn.jacobian_eps_buf) if jacbs[li] is not None else None
                        q_full, k_full, v_in, _ = attn._assemble_dekker_qk_and_rotate_v(
                            q_raw, k_raw, v_raw, clks[li].unsqueeze(-1), h_p_c, w_p_c, token_positions=pos_c, key_jacobian_bias=jb
                        )
                        n_m = mem_ks[li].shape[1]
                        mem_ks[li][:, :, -1:] = k_full[:, :n_m]
                        mem_vs[li][:, :, -1:] = v_in[:, :n_m]
                        outs = [F.scaled_dot_product_attention(q_full[:, : n_m * G], mem_ks[li], mem_vs[li], is_causal=False, enable_gqa=True)]
                        for r_off in range(len(rul_ks[li])):
                            kv_i = n_m + r_off
                            rul_ks[li][r_off][:, :, -1:] = k_full[:, kv_i : kv_i + 1]
                            rul_vs[li][r_off][:, :, -1:] = v_in[:, kv_i : kv_i + 1]
                            outs.append(F.scaled_dot_product_attention(q_full[:, kv_i * G : (kv_i + 1) * G], rul_ks[li][r_off], rul_vs[li][r_off], is_causal=False, enable_gqa=True))
                        ao = torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]
                        h_att = attn.o_proj(ao.transpose(1, 2).contiguous().view(B, 1, attn.n_heads * attn.d_head))
                    else:
                        q_f, k_f, v_f = torch.split(attn.qkv(h_in), [attn.q_dim, attn.kv_dim, attn.kv_dim], dim=-1)
                        q = attn.q_norm(q_f.reshape(B, 1, attn.n_heads, attn.d_head).transpose(1, 2))
                        k = attn.k_norm(k_f.reshape(B, 1, attn.n_kv_heads, attn.d_head).transpose(1, 2))
                        v = v_f.reshape(B, 1, attn.n_kv_heads, attn.d_head).transpose(1, 2)
                        cos, sin = attn._compute_cos_sin(t_f_c, h_p_c, w_p_c, use_base_t=False)
                        q = _apply_rotary_interleaved(q, cos, sin)
                        k = _apply_rotary_interleaved(k, cos, sin)
                        n_m = mem_ks[li].shape[1]
                        mem_ks[li][:, :, -1:] = k[:, :n_m]
                        mem_vs[li][:, :, -1:] = v[:, :n_m]
                        outs = [F.scaled_dot_product_attention(q[:, : n_m * G], mem_ks[li], mem_vs[li], is_causal=False, enable_gqa=True)]
                        for r_off in range(len(rul_ks[li])):
                            kv_i = n_m + r_off
                            rul_ks[li][r_off][:, :, -1:] = k[:, kv_i : kv_i + 1]
                            rul_vs[li][r_off][:, :, -1:] = v[:, kv_i : kv_i + 1]
                            outs.append(F.scaled_dot_product_attention(q[:, kv_i * G : (kv_i + 1) * G], rul_ks[li][r_off], rul_vs[li][r_off], is_causal=False, enable_gqa=True))
                        ao = torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]
                        h_att = attn.o_proj(ao.transpose(1, 2).contiguous().view(B, 1, attn.q_dim))
                    xt = xt + h_att
                    xt = xt + blk.mlp(blk.norm2(xt))
                return model.lm_head(model.final_norm(xt))[:, 0, :]

            static_tok = last_lg.argmax(dim=-1).contiguous()
            s_cap = torch.cuda.Stream()
            s_cap.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_cap):
                for _ in range(4):
                    _ = _step_ind(static_tok)
            torch.cuda.current_stream().wait_stream(s_cap)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static_out = _step_ind(static_tok)
            for _ in range(4):
                g.replay()
            torch.cuda.synchronize()
            ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev_s.record()
            for _ in range(64):
                g.replay()
            ev_e.record()
            torch.cuda.synchronize()
            step_ms = float(ev_s.elapsed_time(ev_e)) / 64.0
            frame_ms = step_ms * 64.0 + compact_ms
            return {
                "ms_per_tok": round(step_ms, 3),
                "compact_ms": round(compact_ms, 3),
                "ms_per_frame": round(frame_ms, 2),
                "kv_retention_frac": round(float(stats_post["kv_retention_frac"]), 4),
                "packed_kv_mb": round(packed_bytes / (1024.0 ** 2), 2),
                "dense_4grp_mb": round(dense_bytes / (1024.0 ** 2), 2),
                "vram_cut_vs_4grp": round(float(dense_bytes) / max(1, packed_bytes), 2),
            }

    sys_res: Dict[str, Any] = {}
    m_base = _load_197m("standard_mrope_2tier_w4")
    m_jac = _load_197m("jacobian_helical_2tier_w4")
    for B_v, pf_v in ((16, 512), (16, 1024), (1, 1024)):
        r_b = _bench_197m_inductor_cg(m_base, B_v, pf_v, None, False)
        r_jc = _bench_197m_inductor_cg(m_jac, B_v, pf_v, 0.05, False)
        rec_k = {"base2_dense": r_b, "jac_evict_contig": r_jc, "speedup_contig": round(r_b["ms_per_frame"] / max(r_jc["ms_per_frame"], 1e-6), 2)}
        if B_v == 16:
            r_jp = _bench_197m_inductor_cg(m_jac, B_v, pf_v, 0.05, True)
            rec_k["jac_evict_paged_sim"] = r_jp
            rec_k["speedup_paged_sim"] = round(r_b["ms_per_frame"] / max(r_jp["ms_per_frame"], 1e-6), 2)
        sys_res[f"197M_B{B_v}_pf{pf_v}"] = rec_k
        print(f"  [Trained 197M CG B={B_v:2d} pf={pf_v:4d}] base={r_b['ms_per_frame']:.1f}ms -> contig={r_jc['ms_per_frame']:.1f}ms ({rec_k['speedup_contig']:.2f}x, ret={r_jc['kv_retention_frac']*100:.1f}%, {r_jc['vram_cut_vs_4grp']:.1f}x vs 4grp)" + (f" | paged_sim={rec_k['jac_evict_paged_sim']['ms_per_frame']:.1f}ms ({rec_k['speedup_paged_sim']:.2f}x)" if B_v == 16 else ""), flush=True)

    elapsed_s = time.time() - t0
    est_cost = elapsed_s / 3600.0 * H100_RATE_PER_HR
    out = {"part1_197m_rollouts": rollout_res, "part2_trained_197m_inductor_cg": sys_res, "elapsed_s": round(elapsed_s, 1), "est_cost_usd": round(est_cost, 3)}
    torch.save(out, ckpt_dir / "stage9d2_197m_closure_cache.pt")
    vol.commit()
    print(f"[Stage 9D-2 DONE] {elapsed_s:.1f}s (~${est_cost:.3f})", flush=True)
    return out


@app.local_entrypoint()
def main() -> None:
    res = run_stage9d2_197m_closure.remote()
    out_p = Path("results/stage9d2_197m_closure.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved {out_p} | cost=${res['est_cost_usd']}")
