"""Stage 12A (Est $2.50, Cap $4.50 H100): Genuine Distant Causal Memory, Non-Duplicate Robustness,
Static Negative Control, Removed Attention-Mass Audit, & Missing 2x2 Factorial Arm (`helical_2tier_w4`).

Pre-registered in `PREREG_STAGE12_MEMORY_ROBUSTNESS_STREAMING_256PX.md`:
  - Function 1 (`train_helical_2tier_w4`, ~$0.80, ~11 min):
      Trains `helical_2tier_w4` (`81.62M`, exact 2-tier `(W=4,W=2)` + EMA clock + T-RoPE, `β=0`)
      on `/vol/droid_vq8x8_4m_act_v1` (3,000 steps, seed=42, bit-identical Stage 8B-v2 / Stage 10 setup),
      completing the exact 2x2 factorial (`M-RoPE 2-tier`, `EMA-FoX`, `Helical 2-tier β=0`, `Jacobian 2-tier`).
  - Function 2 (`eval_stage12a_seed`, 3 parallel H100s across seeds `{42, 101, 202}`, ~$1.50 total):
      1. `strict_distant_only_reexp_mask` audit (exact contamination % of old `strict_mid_reexp_mask` +
         distant-only NLL across all arms & equal-KV `PatchChangeEvict` heuristic).
      2. Controlled counterfactual distant-history swap (`n=64` interventions across 48 clips: identical
         sinks `[0..1]`, recent 24 frames `[f-24..f-1]`, and 16-d actions; swapping ONLY distant `[2, f-24)`
         patch token `A -> A'`; verifies `Sink+W` == `0.0000` sanity check).
      3. Empirical removed softmax attention-mass `alpha` audit (`p50/p90/p95/p99/max` + `||y-y_kept||_2`
         vs analytical `2*alpha*max||v||_2`) across all 12 layers on `144f` and `Pause64`.
      4. Jittered / noisy `Pause64` (`±1px` random shift + `σ=4/255` Gaussian noise re-encoded via VQ-VAE,
         `n=32, T=0.85`): compares all trained arms against `M-RoPE + ExactFrameSkip` & `M-RoPE + PatchChangeEvict`.
      5. Naturally occurring low-motion DROID pauses (`n=32` real un-synthesized stationary spans from
         `val_160`, zero artificial frame repeats!).
      6. Genuinely static zero-action negative control (`n=32`, 64f pause + 16f `Δq=0` static GT)
         measuring spurious motion rate (`1 - same_frac`, pixel L1, PSNR vs static GT).

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run --detach modal_stage12a_memory_and_robustness.py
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

APP_NAME = "helical-mrope-stage12a-memory-robustness"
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


@app.function(
    image=eval_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    single_use_containers=True,
    volumes={"/vol": vol},
)
def train_helical_2tier_w4(seed: int = 42, steps: int = 3000) -> Dict[str, Any]:
    """Train missing 2x2 factorial arm `helical_2tier_w4` (`β=0`, 2-tier `(W=4,W=2)` + EMA clock + T-RoPE)."""
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.video_wm import VideoWorldModel

    t0 = time.time()
    device = torch.device("cuda")
    torch._dynamo.reset()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    mgqa.USE_FLEX_ATTENTION = True
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()

    arm = "helical_2tier_w4"
    data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_act_v2")
    ckpt_path = ckpt_dir / f"{arm}_82m_act_s{steps}_seed{seed}.pt"

    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        print(f"[Stage 12A Train] Reusing cached {ckpt_path.name}", flush=True)
        return {"arm": arm, "seed": seed, "reused": True, "train_s": ck.get("train_s", 0.0), "best_val": ck.get("best_val", None)}

    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    all_states = torch.load(data_dir / "states_f16.pt", map_location="cpu", weights_only=True)
    ns = index["norm_stats"]
    s_mean = torch.tensor(ns["state_mean"], dtype=torch.float32).view(1, 1, 8)
    s_std = torch.tensor(ns["state_std"], dtype=torch.float32).view(1, 1, 8)
    dq3_std = torch.tensor(ns["dq3_std"], dtype=torch.float32).view(1, 1, 8)

    eps_all = index["episodes"]
    train_eps = [e for e in eps_all if (not e["is_val"]) and e["length"] >= 72]
    val_160 = [e for e in eps_all if e["is_val"] and e["length"] >= 160]
    perm = np.random.default_rng(2026).permutation(len(val_160))
    eval_64 = [val_160[int(i)] for i in perm[:64]]

    clips_id24 = torch.stack([all_tokens[e["offset"] : e["offset"] + 23 * 3 + 1 : 3].reshape(-1) for e in eval_64], dim=0).to(torch.long)
    act_id24 = _build_act(torch.stack([all_states[e["offset"] : e["offset"] + 23 * 3 + 1 : 3] for e in eval_64], dim=0), s_mean, s_std, dq3_std)

    torch.manual_seed(seed)
    model = VideoWorldModel(
        arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
        d_head=64, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
        ruler_window_frames=2, action_dim=16,
    ).to(device)
    n_params = model.count_parameters()

    decay_p, no_decay_p = [], []
    for nm, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in nm or "emb" in nm or any(
            k in nm for k in ("gamma_logit", "alpha", "deadzone", "eps_logit", "spiral_eta", "jac_logit")
        ):
            no_decay_p.append(p)
        else:
            decay_p.append(p)
    lr_max, lr_min = 4e-4, 4e-5
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": no_decay_p, "weight_decay": 0.0}],
        lr=lr_max, betas=(0.9, 0.95), fused=True,
    )
    mgqa.prewarm_flex_block_masks(24, 64, ((2, 0), (4, 0)), device)
    run_m = torch.compile(model)

    rng_tr = np.random.default_rng(1000 + 37 * seed)
    tr_w = np.array([max(1, e["length"] - 70) for e in train_eps], dtype=np.float64)
    tr_w /= tr_w.sum()
    s_mean_g, s_std_g, dq3_std_g = s_mean.to(device), s_std.to(device), dq3_std.to(device)

    def _sample_batch(bs: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ch = rng_tr.choice(len(train_eps), size=bs, replace=True, p=tr_w)
        t_rows, s_rows = [], []
        for ci in ch:
            e = train_eps[int(ci)]
            max_st = max(0, e["length"] - 23 * 3 - 1)
            st_f = int(rng_tr.integers(0, max_st + 1)) if max_st > 0 else 0
            sl = slice(e["offset"] + st_f, e["offset"] + st_f + 24 * 3, 3)
            t_rows.append(all_tokens[sl].reshape(-1))
            s_rows.append(all_states[sl])
        xb = torch.stack(t_rows, dim=0).to(device=device, dtype=torch.long)
        ab = _build_act(torch.stack(s_rows, dim=0).to(device), s_mean_g, s_std_g, dq3_std_g)
        return xb, ab

    warmup_st = 300
    best_val, best_step, best_sd = 1e9, 0, None
    n_skipped_nan = 0
    t_tr0 = time.time()
    print(f"[Stage 12A Train] Training {arm} ({n_params/1e6:.2f}M, s{steps}, seed={seed})...", flush=True)
    for step in range(1, steps + 1):
        if step <= warmup_st:
            lr = lr_max * (step / float(warmup_st))
        else:
            prog = (step - warmup_st) / max(1.0, float(steps - warmup_st))
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr
        model.train()
        opt.zero_grad(set_to_none=True)
        for _ in range(4):  # BS=32, micro_bs=8
            xb, ab = _sample_batch(8)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = run_m(xb, n_frames=24, grid_hw=(8, 8), action_cond=ab)
                loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1)) / 4.0
            loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
        else:
            n_skipped_nan += 1
            opt.zero_grad(set_to_none=True)
        if step % 500 == 0 or step == steps:
            model.eval()
            ce_sum, n_tok = 0.0, 0
            with torch.no_grad():
                for s in range(0, 64, 16):
                    xb = clips_id24[s : s + 16].to(device)
                    ab = act_id24[s : s + 16].to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg, _ = model(xb, n_frames=24, grid_hw=(8, 8), action_cond=ab)
                    ce = F.cross_entropy(lg[:, 63:-1].float().reshape(-1, 8192), xb[:, 64:].reshape(-1), reduction="sum")
                    ce_sum += float(ce.item())
                    n_tok += int(xb[:, 64:].numel())
            v_ov = ce_sum / max(1, n_tok)
            if v_ov < best_val:
                best_val, best_step = v_ov, step
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [12A {arm}] step {step:4d}/{steps} | val={v_ov:.4f} (best={best_val:.4f}@{best_step}) | nan={n_skipped_nan} | {time.time()-t_tr0:.1f}s", flush=True)

    train_s = time.time() - t_tr0
    if best_sd is not None:
        model.load_state_dict(best_sd)
    torch.save(
        {
            "model": model.state_dict(),
            "best_val": best_val,
            "best_step": best_step,
            "train_s": train_s,
            "n_params": n_params,
            "action_dim": 16,
            "n_skipped_nan": n_skipped_nan,
        },
        ckpt_path,
    )
    vol.commit()
    elapsed = time.time() - t0
    return {
        "arm": arm,
        "seed": seed,
        "n_params": n_params,
        "best_val": round(best_val, 4),
        "best_step": best_step,
        "train_s": round(train_s, 1),
        "n_skipped_nan": n_skipped_nan,
        "est_cost_usd": round((elapsed / 3600.0) * H100_RATE_PER_HR, 3),
    }


@app.function(
    image=eval_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    single_use_containers=True,
    volumes={"/vol": vol},
)
def eval_stage12a_seed(seed: int, steps: int = 3000) -> Dict[str, Any]:
    """Run all Stage 12A rigor audits (P1 + P2) on ONE seed (`42`, `101`, or `202`)."""
    import sys

    import lpips
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from diffusers import VQModel
    from huggingface_hub import hf_hub_download
    from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.video_wm import (
        VideoWorldModel,
        audit_removed_attention_mass,
        gaussian_ssim_11x11,
        strict_distant_only_reexp_mask,
        strict_mid_reexp_mask,
    )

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
    eps_48 = eps_64[:48]
    eps_32 = eps_64[:32]

    def _build_clips(ep_list: List[Dict[str, Any]], nf: int, stride: int) -> Tuple[torch.Tensor, torch.Tensor]:
        span = (nf - 1) * stride + 1
        toks = torch.stack([all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0).to(torch.long)
        sts = torch.stack([all_states[e["offset"] : e["offset"] + span : stride] for e in ep_list], dim=0)
        return toks, _build_act(sts, s_mean, s_std, dq3_std)

    # Load VQ-VAE + K400 evaluators
    vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()
    vq_emb_dim = int(vq.quantize.embedding.weight.shape[1])
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    r2p1d = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1)
    r2p1d.fc = nn.Identity()
    r2p1d = r2p1d.to(device).eval()
    i3d_p = hf_hub_download("flateon/FVD-I3D-torchscript", "i3d_torchscript.pt")
    i3d = torch.jit.load(i3d_p, map_location=device).eval()
    for mod in (vq, lpips_fn, r2p1d, i3d):
        for p in mod.parameters():
            p.requires_grad_(False)

    k400_mean = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
    k400_std = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)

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
        """Encode `(B, F, 3, 128, 128)` float `[0, 1]` -> `(B, F, 64)` int64 tokens (matches Stage 8A amused VQ)."""
        B, F_len, C, H, W = imgs.shape
        flat = imgs.reshape(B * F_len, C, H, W)
        toks = []
        for s in range(0, B * F_len, 128):
            ch = (flat[s : s + 128].to(device=device, dtype=torch.bfloat16) * 2.0 - 1.0)
            lat = vq.encode(ch).latents
            _, _, (_, _, indices) = vq.quantize(lat)
            toks.append(indices.reshape(ch.shape[0], 64).long().cpu())
        return torch.cat(toks, dim=0).view(B, F_len, 64)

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

    def _load(arm: str) -> VideoWorldModel:
        p = ckpt_dir / f"{arm}_82m_act_s{steps}_seed{seed}.pt"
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

    # =========================================================================
    # Build shared datasets for Audits 1-4
    # =========================================================================
    clips_id24, act_id24 = _build_clips(eps_64, 24, 3)
    clips_144, act_144 = _build_clips(eps_48, 144, 1)
    old_mid144, _ = strict_mid_reexp_mask(clips_144, n_frames=144, patches_per_frame=64, min_gap=24, exclude_sink_frames=2)
    dist_mid144, _ = strict_distant_only_reexp_mask(clips_144, n_frames=144, patches_per_frame=64, min_gap=24, exclude_sink_frames=2)

    # Exact leak decomposition on DROID 144f (48 clips)
    cf144 = clips_144.view(48, 144, 64)
    recent_leak_cnt, sink_leak_cnt, both_leak_cnt = 0, 0, 0
    for f in range(27, 144):
        om = old_mid144[:, f, :]
        if not om.any():
            continue
        cur = cf144[:, f, :]
        in_rec = (cf144[:, f - 24 : f, :] == cur.unsqueeze(1)).any(dim=1)
        in_snk = (cf144[:, :2, :] == cur.unsqueeze(1)).any(dim=1)
        recent_leak_cnt += int((om & in_rec).sum().item())
        sink_leak_cnt += int((om & in_snk).sum().item())
        both_leak_cnt += int((om & in_rec & in_snk).sum().item())
    n_old = int(old_mid144.sum().item())
    n_dist = int(dist_mid144.sum().item())
    mask_audit = {
        "n_clips": 48,
        "n_old_mid_reexp": n_old,
        "n_distant_only": n_dist,
        "n_contaminated": n_old - n_dist,
        "pct_contaminated": round(100.0 * (n_old - n_dist) / max(1, n_old), 2),
        "n_recent_window_leaked": recent_leak_cnt,
        "n_sink_leaked": sink_leak_cnt,
        "n_both_leaked": both_leak_cnt,
    }
    print(f"[12A s{seed} Mask Audit] {json.dumps(mask_audit)}", flush=True)

    # Build 64 Controlled Counterfactual Distant-History Swap Interventions (Audit 2)
    # Each intervention picks a `(clip, f_q, p)` passing `dist_mid144`:
    #   - Target token `A = cf144[c, f_q, p]` appears in `[2, f_q - 24)`, NEVER in `[0, 1]` or `[f_q - 24, f_q - 1]`.
    #   - Swap token `A'` chosen deterministically from another clip's real background token at patch `p`
    #     that NEVER appears anywhere in `[0, f_q)` of clip `c`.
    #   - `x_swap` replaces ONLY distant occurrences of `A` at patch `p` in `[2, f_q - 24)` with `A'`.
    #     All sink frames `[0..1]`, ALL recent 24 frames `[f_q - 24 .. f_q - 1]`, and ALL 16-d actions are BIT-IDENTICAL!
    rng_sw = np.random.default_rng(12000)
    cand_coords = torch.nonzero(dist_mid144, as_tuple=False)  # (K, 3) -> (c, f, p)
    # Filter to f in [32, 136] for clean sequence length and strong distant signal
    valid_idx = [i for i in range(cand_coords.shape[0]) if 32 <= int(cand_coords[i, 1]) <= 136]
    rng_sw.shuffle(valid_idx)
    swap_cases: List[Dict[str, Any]] = []
    used_cf = set()
    for idx_i in valid_idx:
        c_i, f_i, p_i = int(cand_coords[idx_i, 0]), int(cand_coords[idx_i, 1]), int(cand_coords[idx_i, 2])
        if (c_i, f_i) in used_cf:
            continue
        tok_a = int(cf144[c_i, f_i, p_i].item())
        prefix_p = cf144[c_i, :f_i, p_i]
        # Verify strict invariants explicitly
        if (prefix_p[:2] == tok_a).any() or (prefix_p[f_i - 24 : f_i] == tok_a).any():
            continue
        dist_occ = (prefix_p[2 : f_i - 24] == tok_a)
        if not dist_occ.any():
            continue
        # Pick real in-distribution background token A' at same spatial patch p_i from another clip, absent from prefix_p
        tok_aprime: Optional[int] = None
        for off_c in range(1, 48):
            cand_tok = int(cf144[(c_i + off_c) % 48, 10, p_i].item())
            if cand_tok != tok_a and not (prefix_p == cand_tok).any():
                tok_aprime = cand_tok
                break
        if tok_aprime is None:
            continue
        used_cf.add((c_i, f_i))
        swap_cases.append({"c": c_i, "f": f_i, "p": p_i, "A": tok_a, "A_prime": tok_aprime, "n_dist_occ": int(dist_occ.sum().item())})
        if len(swap_cases) >= 64:
            break
    print(f"[12A s{seed}] Constructed {len(swap_cases)} strict counterfactual distant-history swap cases.", flush=True)

    # Build Pause64 Exact + Jittered/Noisy Pause64 + Static Negative Control (all n=32, 5 fps)
    f5_40_tok, _ = _build_clips(eps_32, 40, 3)
    f5_40_sts = torch.stack([all_states[e["offset"] : e["offset"] + 39 * 3 + 1 : 3] for e in eps_32], dim=0)
    # Exact Pause64 (12f + 64f pause + 16f resume = 92f; pf=76, gf=16)
    p64_tok = torch.cat([f5_40_tok[:, : 12 * 64], f5_40_tok[:, 11 * 64 : 12 * 64].repeat(1, 64), f5_40_tok[:, 12 * 64 : 28 * 64]], dim=1)
    p64_sts = torch.cat([f5_40_sts[:, :12, :], f5_40_sts[:, 11:12, :].repeat(1, 64, 1), f5_40_sts[:, 12:28, :]], dim=1)
    p64_act = _build_act(p64_sts, s_mean, s_std, dq3_std)
    gt_p64_rgb = _decode(p64_tok[:, 76 * 64 :].view(32, 16, 64))
    gt_p64_prev = _decode(p64_tok[:, 75 * 64 : 76 * 64].view(32, 1, 64))
    gt_p64_r2, gt_p64_i3 = _extract_k400(gt_p64_rgb)

    # Jittered / Noisy Pause64: decode frame 11 RGB -> apply ±1px random shift + σ=4/255 Gaussian noise across 64 pause frames -> re-encode VQ!
    f11_rgb = _decode(f5_40_tok[:, 11 * 64 : 12 * 64].view(32, 1, 64))[:, 0]  # (32, 3, 128, 128)
    g_jit = torch.Generator().manual_seed(12123)
    jit_frames = torch.empty((32, 64, 3, 128, 128), dtype=torch.float32)
    for fi in range(64):
        dx = torch.randint(-1, 2, (32,), generator=g_jit)
        dy = torch.randint(-1, 2, (32,), generator=g_jit)
        noise = torch.randn((32, 3, 128, 128), generator=g_jit) * (4.0 / 255.0)
        for bi in range(32):
            sx, sy = int(dx[bi].item()), int(dy[bi].item())
            # Pad replicate by 1px and slice shifted crop (zero black border artifact!)
            padded = F.pad(f11_rgb[bi : bi + 1], (1, 1, 1, 1), mode="replicate")
            shifted = padded[0, :, 1 + sy : 1 + sy + 128, 1 + sx : 1 + sx + 128]
            jit_frames[bi, fi] = (shifted + noise[bi]).clamp(0.0, 1.0)
    jit_pause_tok = _encode_rgb_128(jit_frames)  # (32, 64, 64)
    # Measure exact frame-duplicate fraction & per-patch change rate inside jittered pause!
    jit_all_p = torch.cat([f5_40_tok[:, 11 * 64 : 12 * 64].view(32, 1, 64), jit_pause_tok], dim=1)  # (32, 65, 64)
    jit_exact_dup_frac = float((jit_all_p[:, 1:] == jit_all_p[:, :-1]).all(dim=-1).float().mean().item())
    jit_patch_chg_frac = float((jit_all_p[:, 1:] != jit_all_p[:, :-1]).float().mean().item())
    p64_jit_tok = torch.cat([f5_40_tok[:, : 12 * 64], jit_pause_tok.reshape(32, 64 * 64), f5_40_tok[:, 12 * 64 : 28 * 64]], dim=1)
    p64_jit_act = p64_act.clone()  # zero-action during jittered pause, same real resume actions!
    print(f"[12A s{seed} Jittered Pause64] exact_dup_frame_frac={jit_exact_dup_frac*100:.2f}%, patch_chg_frac={jit_patch_chg_frac*100:.2f}%", flush=True)

    # Static Zero-Action Negative Control: 12f + 64f pause + 16f MORE static (Δq = 0)!
    stat_tok = torch.cat([f5_40_tok[:, : 12 * 64], f5_40_tok[:, 11 * 64 : 12 * 64].repeat(1, 80)], dim=1)
    stat_sts = torch.cat([f5_40_sts[:, :12, :], f5_40_sts[:, 11:12, :].repeat(1, 80, 1)], dim=1)
    stat_act = _build_act(stat_sts, s_mean, s_std, dq3_std)
    gt_stat_rgb = _decode(stat_tok[:, 76 * 64 :].view(32, 16, 64))

    # Naturally Occurring Low-Motion DROID Pauses (scan all 1,536 val_160 eps at 5 fps stride=3, ZERO synthetic repeats!)
    # Find episodes with >= 20 consecutive 5fps frames (4.0s) of low motion followed by >= 16 active frames!
    nat_candidates = []
    for e in val_160:
        n5 = (e["length"] - 1) // 3 + 1
        if n5 < 64:
            continue
        tk5 = all_tokens[e["offset"] : e["offset"] + (n5 - 1) * 3 + 1 : 3].to(torch.long)  # (n5, 64)
        st5 = all_states[e["offset"] : e["offset"] + (n5 - 1) * 3 + 1 : 3].float()  # (n5, 8)
        dq5 = torch.zeros(n5)
        dq5[1:] = (st5[1:] - st5[:-1]).norm(dim=-1)
        chg5 = torch.zeros(n5)
        chg5[1:] = (tk5[1:] != tk5[:-1]).float().mean(dim=-1)
        # Search for window [f_res - 24 : f_res] with minimal motion AND [f_res : f_res + 16] with active motion,
        # requiring f_res >= 48 (so we can slice a uniform pf=48 prompt ending right at f_res + gf=16 = 64 frames!)
        best_score = -1e9
        best_fres = -1
        for f_res in range(48, n5 - 16):
            pause_dq = float(dq5[f_res - 24 : f_res].mean().item())
            pause_chg = float(chg5[f_res - 24 : f_res].mean().item())
            post_dq = float(dq5[f_res : f_res + 16].mean().item())
            post_chg = float(chg5[f_res : f_res + 16].mean().item())
            if pause_dq < 0.025 and pause_chg < 0.20 and post_dq > 0.05 and post_chg > 0.12:
                sc = post_dq - 5.0 * pause_dq - 2.0 * pause_chg
                if sc > best_score:
                    best_score = sc
                    best_fres = f_res
        if best_fres >= 48:
            nat_candidates.append((best_score, e, best_fres, float(dq5[best_fres - 24 : best_fres].mean()), float(chg5[best_fres - 24 : best_fres].mean()), float(dq5[best_fres : best_fres + 16].mean())))
    if len(nat_candidates) < 32:
        # Relaxed fallback if fewer than 32 strict pauses exist: rank remaining episodes by natural pause-to-motion contrast
        used_ids = {id(r[1]) for r in nat_candidates}
        extra = []
        for e in val_160:
            if id(e) in used_ids:
                continue
            n5 = (e["length"] - 1) // 3 + 1
            if n5 < 65:
                continue
            tk5 = all_tokens[e["offset"] : e["offset"] + (n5 - 1) * 3 + 1 : 3].to(torch.long)
            st5 = all_states[e["offset"] : e["offset"] + (n5 - 1) * 3 + 1 : 3].float()
            dq5 = torch.zeros(n5)
            dq5[1:] = (st5[1:] - st5[:-1]).norm(dim=-1)
            chg5 = torch.zeros(n5)
            chg5[1:] = (tk5[1:] != tk5[:-1]).float().mean(dim=-1)
            best_sc, best_f = -1e9, -1
            for f_res in range(48, n5 - 16):
                pdq = float(dq5[f_res - 24 : f_res].mean().item())
                pchg = float(chg5[f_res - 24 : f_res].mean().item())
                adq = float(dq5[f_res : f_res + 16].mean().item())
                if adq > pdq + 0.02:
                    sc = adq - 5.0 * pdq - 2.0 * pchg
                    if sc > best_sc:
                        best_sc, best_f = sc, f_res
            if best_f >= 48:
                extra.append((best_sc, e, best_f, float(dq5[best_f - 24 : best_f].mean()), float(chg5[best_f - 24 : best_f].mean()), float(dq5[best_f : best_f + 16].mean())))
        extra.sort(key=lambda r: r[0], reverse=True)
        nat_candidates.extend(extra[: max(0, 32 - len(nat_candidates))])
    nat_candidates.sort(key=lambda r: r[0], reverse=True)
    nat_sel = nat_candidates[:32]
    nat_meta = {
        "n_found_in_val160": len(nat_candidates),
        "n_eval": len(nat_sel),
        "mean_pause24_dq": round(float(np.mean([r[3] for r in nat_sel])), 5) if nat_sel else 0.0,
        "mean_pause24_patch_chg_pct": round(100.0 * float(np.mean([r[4] for r in nat_sel])), 2) if nat_sel else 0.0,
        "mean_post16_dq": round(float(np.mean([r[5] for r in nat_sel])), 5) if nat_sel else 0.0,
    }
    print(f"[12A s{seed} Natural DROID Pauses] {json.dumps(nat_meta)}", flush=True)
    nat_tok = torch.stack(
        [all_tokens[r[1]["offset"] + (r[2] - 48) * 3 : r[1]["offset"] + (r[2] + 16) * 3 : 3].reshape(-1) for r in nat_sel], dim=0
    ).to(torch.long)
    nat_sts = torch.stack(
        [all_states[r[1]["offset"] + (r[2] - 48) * 3 : r[1]["offset"] + (r[2] + 16) * 3 : 3] for r in nat_sel], dim=0
    )
    nat_act = _build_act(nat_sts, s_mean, s_std, dq3_std)
    gt_nat_rgb = _decode(nat_tok[:, 48 * 64 :].view(len(nat_sel), 16, 64))
    gt_nat_prev = _decode(nat_tok[:, 47 * 64 : 48 * 64].view(len(nat_sel), 1, 64))
    gt_nat_r2, gt_nat_i3 = _extract_k400(gt_nat_rgb)

    # Helper: compute CE & optional logprobs (supports external_evict_mask for M-RoPE heuristic!)
    @torch.no_grad()
    def _ce_and_lp(
        m: VideoWorldModel, clips: torch.Tensor, act: torch.Tensor, nf: int, bs: int,
        sw=None, ev=None, ext_ev=None, lp_slice=None
    ) -> Tuple[torch.Tensor, float, Optional[torch.Tensor]]:
        m.eval()
        N, T = clips.shape
        out_ce = torch.empty((N, T - 1), dtype=torch.float32)
        lp_l, rets = [], []
        for s in range(0, N, bs):
            xb = clips[s : s + bs].to(device)
            ab = act[s : s + bs].to(device)
            em = ext_ev[s : s + bs].to(device) if ext_ev is not None else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, diags = m(
                    xb, n_frames=nf, grid_hw=(8, 8), return_diagnostics=True,
                    sink_window_frames=sw, evict_gate_threshold=ev, evict_protect_recent_frames=0,
                    action_cond=ab, external_evict_mask=em,
                )
            ce = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1), reduction="none")
            out_ce[s : s + bs] = ce.view(xb.shape[0], T - 1).cpu()
            if diags and "kv_retention_frac" in diags[0]:
                rets.append(float(sum(float(d["kv_retention_frac"].item()) for d in diags) / len(diags)))
            if lp_slice is not None:
                f0, f1 = lp_slice
                lp_l.append(F.log_softmax(lg[:, f0 * 64 - 1 : f1 * 64 - 1].float(), dim=-1).cpu())
        return out_ce, (float(sum(rets) / len(rets)) if rets else 1.0), (torch.cat(lp_l, dim=0) if lp_l else None)

    def _kl(lp_ref: torch.Tensor, lp_q: torch.Tensor) -> float:
        return round(float((lp_ref.exp() * (lp_ref - lp_q)).sum(dim=-1).mean().item()), 6)

    def _mask_nll(ce_2d: torch.Tensor, mask_3d: torch.Tensor) -> float:
        N, F_len, P = mask_3d.shape
        ce_f = torch.zeros((N, F_len, P), dtype=torch.float32)
        ce_f.view(N, -1)[:, 1:] = ce_2d
        return round(float(ce_f[mask_3d].mean().item()), 4) if mask_3d.any() else 0.0

    # Patch-change-detector external eviction mask (evicts unchanged patches tok[f,p] == tok[f-1,p], frame 0 kept!)
    def _patch_change_evict_mask(clips: torch.Tensor, nf: int) -> torch.Tensor:
        cf = clips.view(clips.shape[0], nf, 64)
        ev = torch.zeros_like(cf, dtype=torch.bool)
        ev[:, 1:, :] = (cf[:, 1:, :] == cf[:, :-1, :])
        return ev.view(clips.shape[0], nf * 64)

    ev_pcd_144 = _patch_change_evict_mask(clips_144, 144)
    ev_pcd_p64_jit = _patch_change_evict_mask(p64_jit_tok, 92)

    # Helper: Counterfactual distant-history swap evaluator
    @torch.no_grad()
    def _eval_counterfactual_swap(m: VideoWorldModel, sw=None, ev=None, ext_mode: Optional[str] = None) -> Dict[str, Any]:
        m.eval()
        d_swaps, drops, gains, flips = [], [], [], []
        for sc in swap_cases:
            c_i, f_i, p_i, tok_a, tok_ap = sc["c"], sc["f"], sc["p"], sc["A"], sc["A_prime"]
            nf = f_i + 1
            x_orig = clips_144[c_i : c_i + 1, : nf * 64].clone()
            x_swap = x_orig.clone()
            xf_sw = x_swap.view(1, nf, 64)
            dist_mask = (xf_sw[0, 2 : f_i - 24, p_i] == tok_a)
            xf_sw[0, 2 : f_i - 24, p_i] = torch.where(dist_mask, torch.tensor(tok_ap, dtype=torch.long), xf_sw[0, 2 : f_i - 24, p_i])
            ab = act_144[c_i : c_i + 1, :nf].to(device)
            pair_x = torch.cat([x_orig, x_swap], dim=0).to(device)
            pair_a = ab.repeat(2, 1, 1)
            ext_m = _patch_change_evict_mask(pair_x.cpu(), nf).to(device) if ext_mode == "pcd" else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = m(
                    pair_x, n_frames=nf, grid_hw=(8, 8), sink_window_frames=sw,
                    evict_gate_threshold=ev, evict_protect_recent_frames=0,
                    action_cond=pair_a, external_evict_mask=ext_m,
                )
            pred_pos = f_i * 64 + p_i - 1  # position predicting (f_i, p_i)
            lp = F.log_softmax(lg[:, pred_pos, :].float(), dim=-1)
            lp_a_orig = float(lp[0, tok_a].item())
            lp_a_swap = float(lp[1, tok_a].item())
            lp_ap_orig = float(lp[0, tok_ap].item())
            lp_ap_swap = float(lp[1, tok_ap].item())
            drop_a = lp_a_orig - lp_a_swap
            gain_ap = lp_ap_swap - lp_ap_orig
            d_swaps.append(drop_a + gain_ap)
            drops.append(drop_a)
            gains.append(gain_ap)
            flips.append(1.0 if (lp_ap_swap - lp_a_swap) > (lp_ap_orig - lp_a_orig) else 0.0)
        return {
            "n_cases": len(swap_cases),
            "delta_swap_mean": round(float(np.mean(d_swaps)), 4),
            "delta_swap_median": round(float(np.median(d_swaps)), 4),
            "logp_A_drop": round(float(np.mean(drops)), 4),
            "logp_Aprime_gain": round(float(np.mean(gains)), 4),
            "directional_flip_acc": round(float(np.mean(flips)), 4),
        }

    # Helper: Rollout scorer (exact weighted chunk KV retention!)
    @torch.no_grad()
    def _rollout_and_score(
        m: VideoWorldModel, gt_seq: torch.Tensor, act_seq: torch.Tensor, pf: int, gf: int,
        gt_rgb: torch.Tensor, gt_prev: torch.Tensor, rf_r2, rf_i3,
        sw=None, ev=None, temp: float = 0.85, base_seed: int = 12300, chunk_bs: int = 32,
        static_neg_ctrl: bool = False,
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
                    pr, prompt_frames=pf, gen_frames=gf, grid_hw=(8, 8),
                    sink_window_frames=sw, evict_gate_threshold=ev, evict_protect_recent_frames=0,
                    prefill_chunk_frames=32, temperature=temp, top_p=0.90,
                    episode_seeds=[base_seed + i for i in range(s, e)], return_stats=True, action_cond=ab,
                )
            outs.append(gtok.cpu())
            tot_live += float(st["mean_live_kv_tokens"]) * float(e - s)
            tot_dense += float(st["dense_tokens"]) * float(e - s)
        gen_t = torch.cat(outs, dim=0)
        last_pt = gt_seq[:, (pf - 1) * 64 : pf * 64]
        same_f = (gen_t == last_pt.unsqueeze(1).expand_as(gen_t)).float().mean(dim=(1, 2))
        pred_rgb = _decode(gen_t)
        sq = (pred_rgb - gt_rgb).pow(2)
        psnr_ep = (-10.0 * torch.log10(sq.mean(dim=(2, 3, 4)).clamp(min=1e-8))).mean(dim=1)
        out: Dict[str, Any] = {
            "psnr": round(float(psnr_ep.mean().item()), 3),
            "psnr_ep": [round(float(v), 4) for v in psnr_ep.tolist()],
            "mean_same_frac": round(float(same_f.mean().item()), 4),
            "exact_freeze_cnt": int((same_f >= 0.999).sum().item()),
            "near_freeze_cnt": int((same_f >= 0.95).sum().item()),
            "exact_freeze_ep": [int(v) for v in (same_f >= 0.999).long().tolist()],
            "near_freeze_ep": [int(v) for v in (same_f >= 0.95).long().tolist()],
            "kv_retention_frac": round(tot_live / max(1.0, tot_dense), 4),
        }
        if static_neg_ctrl:
            out["spurious_move_frac"] = round(float((1.0 - same_f).mean().item()), 4)
            out["spurious_ep_lt90pct"] = int((same_f < 0.90).sum().item())
            out["rgb_l1_vs_static"] = round(float((pred_rgb - gt_rgb).abs().mean().item()), 5)
        else:
            ssim_ep = gaussian_ssim_11x11(pred_rgb, gt_rgb).mean(dim=1)
            lp_ep = _lpips(pred_rgb, gt_rgb).mean(dim=1)
            mot_m = ((gt_rgb - gt_prev).abs().mean(dim=2, keepdim=True) > 0.05).expand_as(gt_rgb)
            mse_mot = float(sq[mot_m].mean().clamp(min=1e-8).item()) if mot_m.any() else 1e-8
            r2_p, i3_p = _extract_k400(pred_rgb)
            out.update(
                {
                    "psnr_motion": round(float(-10.0 * math.log10(mse_mot)), 3),
                    "ssim11": round(float(ssim_ep.mean().item()), 4),
                    "lpips": round(float(lp_ep.mean().item()), 4),
                    "fvd_r2plus1d18": round(_frechet_distance(r2_p, rf_r2), 3),
                    "fvd_i3d": round(_frechet_distance(i3_p, rf_i3), 3),
                }
            )
        return out

    # Helper: M-RoPE + Exact-Frame-Duplicate Skipper (front-end exact dedup baseline!)
    @torch.no_grad()
    def _rollout_exact_frame_skip(
        m: VideoWorldModel, gt_seq: torch.Tensor, act_seq: torch.Tensor, pf: int, gf: int,
        gt_rgb: torch.Tensor, gt_prev: torch.Tensor, rf_r2, rf_i3,
        temp: float = 0.85, base_seed: int = 12300,
    ) -> Dict[str, Any]:
        """Exact-frame-duplicate front-end skipper: drops prompt frames f>=1 identical to f-1 before M-RoPE."""
        N = gt_seq.shape[0]
        gen_list = []
        tot_kept_f = 0
        for i in range(N):
            pr_f = gt_seq[i, : pf * 64].view(pf, 64)
            keep_idx = [0]
            for f in range(1, pf):
                if not bool((pr_f[f] == pr_f[f - 1]).all().item()):
                    keep_idx.append(f)
            tot_kept_f += len(keep_idx)
            k_t = torch.tensor(keep_idx, dtype=torch.long)
            pr_comp = pr_f.index_select(0, k_t).reshape(1, len(keep_idx) * 64).to(device)
            act_comp = torch.cat([act_seq[i : i + 1, k_t], act_seq[i : i + 1, pf : pf + gf]], dim=1).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gtok, _, _ = m.generate_frames_compacted(
                    pr_comp, prompt_frames=len(keep_idx), gen_frames=gf, grid_hw=(8, 8),
                    prefill_chunk_frames=32, temperature=temp, top_p=0.90,
                    episode_seeds=[base_seed + i], return_stats=True, action_cond=act_comp,
                )
            gen_list.append(gtok.cpu())
        gen_t = torch.cat(gen_list, dim=0)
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
        mean_kept = tot_kept_f / float(N)
        return {
            "mean_kept_prompt_frames": round(mean_kept, 2),
            "prompt_skip_pct": round(100.0 * (1.0 - mean_kept / float(pf)), 2),
            "psnr": round(float(psnr_ep.mean().item()), 3),
            "psnr_motion": round(float(-10.0 * math.log10(mse_mot)), 3),
            "ssim11": round(float(ssim_ep.mean().item()), 4),
            "lpips": round(float(lp_ep.mean().item()), 4),
            "fvd_r2plus1d18": round(_frechet_distance(r2_p, rf_r2), 3),
            "fvd_i3d": round(_frechet_distance(i3_p, rf_i3), 3),
            "exact_freeze_cnt": int((same_f >= 0.999).sum().item()),
            "near_freeze_cnt": int((same_f >= 0.95).sum().item()),
            "exact_freeze_ep": [int(v) for v in (same_f >= 0.999).long().tolist()],
            "near_freeze_ep": [int(v) for v in (same_f >= 0.95).long().tolist()],
        }

    # Core arms across all 3 seeds + extra 2x2 factorial arms on seed 42
    arm_list = ["standard_mrope_2tier_w4", "fox_dekker_2tier_w4", "cope_frame_2tier_w4", "jacobian_helical_2tier_w4"]
    if seed == 42:
        arm_list.extend(["ema_fox_2tier_w4", "helical_2tier_w4"])

    res: Dict[str, Any] = {
        "seed": seed,
        "mask_audit_144f": mask_audit,
        "jittered_pause64_meta": {
            "exact_dup_frame_frac": round(jit_exact_dup_frac, 4),
            "patch_chg_frac": round(jit_patch_chg_frac, 4),
        },
        "natural_pause_meta": nat_meta,
        "arms": {},
    }

    for arm in arm_list:
        print(f"\n[Stage 12A s{seed}] === Evaluating {arm} ===", flush=True)
        m = _load(arm)
        bs_144 = 2 if arm == "cope_frame_2tier_w4" else 4
        bs_ro = 8 if arm == "cope_frame_2tier_w4" else 32
        arm_out: Dict[str, Any] = {}

        # (1) Teacher-forced 144f old vs strict distant-only re-exposure + eviction KL
        ce144_d, _, lp144_d = _ce_and_lp(m, clips_144, act_144, 144, bs_144, lp_slice=(120, 144))
        arm_out["tf_144f_dense"] = {
            "ov": round(float(ce144_d.mean().item()), 4),
            "old_mid_reexp": _mask_nll(ce144_d, old_mid144),
            "distant_only_reexp": _mask_nll(ce144_d, dist_mid144),
        }
        if arm == "helical_2tier_w4":
            # Full 2x2 factorial TF metrics for the new arm!
            ce_id, _, _ = _ce_and_lp(m, clips_id24, act_id24, 24, 16)
            clips_fps, act_fps = _build_clips(eps_64, 72, 1)
            ce_fps, _, _ = _ce_and_lp(m, clips_fps, act_fps, 72, 8)
            ce_p64_tf, _, _ = _ce_and_lp(m, p64_tok, p64_act, 92, 4)
            cf_p = p64_tok.view(32, 92, 64)
            ce_pf = torch.zeros((32, 92, 64))
            ce_pf.view(32, -1)[:, 1:] = ce_p64_tf
            ch_p = torch.zeros((32, 92, 64), dtype=torch.bool)
            ch_p[:, 1:, :] = cf_p[:, 1:, :] != cf_p[:, :-1, :]
            # Compute unpaused ID f12..24 Ov for exact Pause64 Δall
            ce_idf = torch.zeros((64, 24, 64))
            ce_idf.view(64, -1)[:, 1:] = ce_id
            id_post_ov = float(ce_idf[:32, 12:24, :].mean().item())
            p64_post_ov = float(ce_pf[:, 76:88, :].mean().item())
            arm_out["tf_2x2_full"] = {
                "id24_ov": round(float(ce_idf[:, 1:, :].mean().item()), 4),
                "fps3x_ov": round(float(ce_fps.mean().item()), 4),
                "pause64_f76_ch": round(float(ce_pf[:, 76, :][ch_p[:, 76, :]].mean().item()), 4),
                "pause64_dall": round(p64_post_ov - id_post_ov, 4),
            }

        # (2) Evicted / Sink+W / Equal-KV Heuristic on 144f + Counterfactual swap
        arm_out["swap_dense"] = _eval_counterfactual_swap(m)
        if arm == "standard_mrope_2tier_w4":
            ce_sw, ret_sw, lp_sw = _ce_and_lp(m, clips_144, act_144, 144, bs_144, sw=(2, 22), lp_slice=(120, 144))
            arm_out["tf_144f_sink2_w22"] = {
                "ret": round(ret_sw, 4),
                "distant_only_reexp": _mask_nll(ce_sw, dist_mid144),
                "kl": _kl(lp144_d, lp_sw),
            }
            arm_out["swap_sink2_w22"] = _eval_counterfactual_swap(m, sw=(2, 22))
            # Equal-KV patch-change-detector eviction on M-RoPE 2-tier
            ce_pcd, ret_pcd, lp_pcd = _ce_and_lp(m, clips_144, act_144, 144, 2, ext_ev=ev_pcd_144, lp_slice=(120, 144))
            arm_out["tf_144f_patch_change_evict"] = {
                "ret": round(ret_pcd, 4),
                "old_mid_reexp": _mask_nll(ce_pcd, old_mid144),
                "distant_only_reexp": _mask_nll(ce_pcd, dist_mid144),
                "kl": _kl(lp144_d, lp_pcd),
            }
            arm_out["swap_patch_change_evict"] = _eval_counterfactual_swap(m, ext_mode="pcd")
            # Jittered Pause64 TF KL under PatchChangeEvict
            _, _, lp_jit_d = _ce_and_lp(m, p64_jit_tok[:16], p64_jit_act[:16], 92, 4, lp_slice=(76, 92))
            _, ret_jpcd, lp_jit_pcd = _ce_and_lp(m, p64_jit_tok[:16], p64_jit_act[:16], 92, 4, ext_ev=ev_pcd_p64_jit[:16], lp_slice=(76, 92))
            arm_out["tf_p64_jit_patch_change_evict"] = {"ret": round(ret_jpcd, 4), "kl": _kl(lp_jit_d, lp_jit_pcd)}
        elif arm in ("jacobian_helical_2tier_w4", "helical_2tier_w4", "ema_fox_2tier_w4", "fox_dekker_2tier_w4"):
            for thr_s, thr_v in (("tau005", 0.05), ("tau0005", 0.005)):
                if arm == "fox_dekker_2tier_w4" and thr_s == "tau0005":
                    continue
                ce_ev, ret_ev, lp_ev = _ce_and_lp(m, clips_144, act_144, 144, bs_144, ev=thr_v, lp_slice=(120, 144))
                arm_out[f"tf_144f_evict_{thr_s}"] = {
                    "ret": round(ret_ev, 4),
                    "old_mid_reexp": _mask_nll(ce_ev, old_mid144),
                    "distant_only_reexp": _mask_nll(ce_ev, dist_mid144),
                    "kl": _kl(lp144_d, lp_ev),
                }
                if arm in ("jacobian_helical_2tier_w4", "helical_2tier_w4") and thr_s == "tau005":
                    arm_out["swap_evict_tau005"] = _eval_counterfactual_swap(m, ev=0.05)

            # (3) Removed Softmax Attention Mass `alpha` Audit (144f & Pause64, n=4 clips)
            arm_out["alpha_audit_144f_tau005"] = audit_removed_attention_mass(
                m, clips_144[:4].to(device), n_frames=144, evict_gate_threshold=0.05,
                evict_protect_recent_frames=0, action_cond=act_144[:4].to(device),
                query_frame_stride=8, query_patch_stride=8,
            )
            arm_out["alpha_audit_p64_tau005"] = audit_removed_attention_mass(
                m, p64_tok[:4].to(device), n_frames=92, evict_gate_threshold=0.05,
                evict_protect_recent_frames=0, action_cond=p64_act[:4].to(device),
                query_frame_stride=4, query_patch_stride=8,
            )
            if arm == "jacobian_helical_2tier_w4":
                arm_out["alpha_audit_144f_tau0005"] = audit_removed_attention_mass(
                    m, clips_144[:4].to(device), n_frames=144, evict_gate_threshold=0.005,
                    evict_protect_recent_frames=0, action_cond=act_144[:4].to(device),
                    query_frame_stride=8, query_patch_stride=8,
                )

        # (4) Rollout Audits: Jittered Pause64, Natural DROID Pauses, Static Negative Control (+ Exact Pause64 for helical_2tier_w4)
        eval_variants: List[Tuple[str, Optional[Tuple[int, int]], Optional[float]]] = [("dense", None, None)]
        if arm == "standard_mrope_2tier_w4":
            eval_variants.append(("sink2_w22", (2, 22), None))
        elif arm == "jacobian_helical_2tier_w4":
            eval_variants.extend([("evict_tau005", None, 0.05), ("evict_tau0005", None, 0.005)])
        elif arm == "helical_2tier_w4":
            eval_variants.append(("evict_tau005", None, 0.05))

        for v_lbl, sw_v, ev_v in eval_variants:
            arm_out[f"jittered_pause64_{v_lbl}"] = _rollout_and_score(
                m, p64_jit_tok, p64_jit_act, 76, 16, gt_p64_rgb, gt_p64_prev, gt_p64_r2, gt_p64_i3,
                sw=sw_v, ev=ev_v, temp=0.85, base_seed=12400, chunk_bs=bs_ro,
            )
            arm_out[f"natural_pause_{v_lbl}"] = _rollout_and_score(
                m, nat_tok, nat_act, 48, 16, gt_nat_rgb, gt_nat_prev, gt_nat_r2, gt_nat_i3,
                sw=sw_v, ev=ev_v, temp=0.85, base_seed=12500, chunk_bs=bs_ro,
            )
            arm_out[f"static_neg_ctrl_{v_lbl}"] = _rollout_and_score(
                m, stat_tok, stat_act, 76, 16, gt_stat_rgb, gt_p64_prev, None, None,
                sw=sw_v, ev=ev_v, temp=0.85, base_seed=12600, chunk_bs=bs_ro, static_neg_ctrl=True,
            )
            if arm == "helical_2tier_w4":
                arm_out[f"exact_pause64_T085_{v_lbl}"] = _rollout_and_score(
                    m, p64_tok, p64_act, 76, 16, gt_p64_rgb, gt_p64_prev, gt_p64_r2, gt_p64_i3,
                    sw=sw_v, ev=ev_v, temp=0.85, base_seed=8300, chunk_bs=bs_ro,
                )

        if arm == "standard_mrope_2tier_w4":
            # Exact-frame-duplicate front-end skipper on BOTH exact Pause64 and Jittered Pause64!
            arm_out["exact_pause64_exact_frame_skip"] = _rollout_exact_frame_skip(
                m, p64_tok, p64_act, 76, 16, gt_p64_rgb, gt_p64_prev, gt_p64_r2, gt_p64_i3, temp=0.85, base_seed=8300
            )
            arm_out["jittered_pause64_exact_frame_skip"] = _rollout_exact_frame_skip(
                m, p64_jit_tok, p64_jit_act, 76, 16, gt_p64_rgb, gt_p64_prev, gt_p64_r2, gt_p64_i3, temp=0.85, base_seed=12400
            )

        res["arms"][arm] = arm_out
        print(
            f"  [12A s{seed} {arm:24s}] distReExp={arm_out['tf_144f_dense']['distant_only_reexp']:.4f} "
            f"swap={arm_out['swap_dense']['delta_swap_mean']:+.3f} (acc={arm_out['swap_dense']['directional_flip_acc']*100:.1f}%) | "
            f"JitP64 FVD={arm_out['jittered_pause64_dense']['fvd_r2plus1d18']:.1f} frz={arm_out['jittered_pause64_dense']['exact_freeze_cnt']}/32 | "
            f"NatP FVD={arm_out['natural_pause_dense']['fvd_r2plus1d18']:.1f} | "
            f"StaticNeg same={arm_out['static_neg_ctrl_dense']['mean_same_frac']*100:.1f}%",
            flush=True,
        )
        del m
        gc.collect()
        torch.cuda.empty_cache()

    elapsed = time.time() - t0
    res["elapsed_s"] = round(elapsed, 1)
    res["est_cost_usd"] = round((elapsed / 3600.0) * H100_RATE_PER_HR, 3)
    return res


@app.local_entrypoint()
def main() -> None:
    # Spawn train_helical_2tier_w4 (s42) in parallel with eval_stage12a_seed(101) & (202), then eval_stage12a_seed(42)!
    h_tr = train_helical_2tier_w4.spawn(seed=42, steps=3000)
    h_101 = eval_stage12a_seed.spawn(seed=101, steps=3000)
    h_202 = eval_stage12a_seed.spawn(seed=202, steps=3000)

    tr_res = h_tr.get()
    print(f"[Stage 12A] helical_2tier_w4 trained: {json.dumps(tr_res)}", flush=True)
    h_42 = eval_stage12a_seed.spawn(seed=42, steps=3000)

    r42, r101, r202 = h_42.get(), h_101.get(), h_202.get()
    tot_cost = float(tr_res.get("est_cost_usd", 0.0)) + sum(float(r["est_cost_usd"]) for r in (r42, r101, r202))
    out = {
        "stage": "12A_memory_robustness_2x2",
        "train_helical_2tier_w4": tr_res,
        "seeds": {"42": r42, "101": r101, "202": r202},
        "total_est_cost_usd": round(tot_cost, 3),
    }
    out_p = Path("results/stage12a_memory_and_robustness.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[Stage 12A] DONE! Total est cost = ${tot_cost:.3f} (saved {out_p})", flush=True)
